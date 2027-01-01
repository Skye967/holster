import asyncio
import json
import logging
from collections.abc import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import main
from chat import _wire
from holster_catalog import Intent, RowCache, TitleCache, build_turn
from holster_catalog.testing import (
    MOVIE_A,
    FakeTMDB,
    ScriptedChatModel,
    make_intent,
    ok_compose,
    rank_reply,
    raw_movie,
    scripted,
    search_call,
)
from main import (
    CORRELATION_ID_HEADER,
    CorrelationIdMiddleware,
    app,
    asgi_app,
    get_agent,
    get_row_cache,
    get_title_cache,
    get_tmdb_client,
    lifespan,
)

client = TestClient(asgi_app)


def test_health_ok() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_health_mints_correlation_id() -> None:
    resp = client.get("/health")
    assert resp.headers[CORRELATION_ID_HEADER]


def test_health_echoes_incoming_correlation_id() -> None:
    resp = client.get("/health", headers={CORRELATION_ID_HEADER: "corr-123"})
    assert resp.headers[CORRELATION_ID_HEADER] == "corr-123"


def test_correlation_id_survives_server_error() -> None:
    err_app = FastAPI()

    @err_app.get("/boom")
    async def boom() -> None:
        raise RuntimeError("boom")

    err_client = TestClient(
        CorrelationIdMiddleware(err_app), raise_server_exceptions=False
    )
    resp = err_client.get("/boom", headers={CORRELATION_ID_HEADER: "trace-me"})
    assert resp.status_code == 500
    assert resp.headers[CORRELATION_ID_HEADER] == "trace-me"


# --- /chat -------------------------------------------------------------
#
# Real TMDBClient/model construction happens in lifespan(), and the models it
# builds call the live API, which no test in this repo reaches. These tests
# never trigger it: they override the Depends() seams directly, handing the
# route an agent around a scripted model, the same way TMDBClient's
# transport= does for everything else in this codebase.


@pytest.fixture(autouse=True)
def _overrides() -> Iterator[None]:
    """Each test gets its own RowCache and TitleCache, one of each for all its
    requests, as lifespan() gives the process. The other overrides are the
    test's to set."""
    row_cache = RowCache()
    title_cache = TitleCache()
    app.dependency_overrides[get_row_cache] = lambda: row_cache
    app.dependency_overrides[get_title_cache] = lambda: title_cache
    yield
    app.dependency_overrides.clear()


def test_chat_streams_ndjson_events() -> None:
    fake_tmdb = FakeTMDB()
    fake_tmdb.ok("/discover/movie", {"results": [MOVIE_A]})

    agent = build_turn(
        scripted(search_call(keywords=["heist"]), rank_reply(101)), ok_compose
    )

    app.dependency_overrides[get_tmdb_client] = fake_tmdb.client
    app.dependency_overrides[get_agent] = lambda: agent

    resp = client.post(
        "/chat",
        json={"message": "a heist movie", "watch_region": "US", "watch_providers": [8]},
    )

    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/x-ndjson"
    lines = [json.loads(line) for line in resp.text.splitlines() if line]
    assert [e["type"] for e in lines] == ["intent", "results", "done"]


def test_chat_requires_a_message() -> None:
    # FastAPI resolves Depends() alongside body validation rather than only
    # after it succeeds, so the route's dependencies still need a value even
    # on a request this test expects to fail on the body — see main.py's
    # get_tmdb_client/get_agent.
    app.dependency_overrides[get_tmdb_client] = FakeTMDB().client
    app.dependency_overrides[get_agent] = lambda: build_turn(scripted(), ok_compose)

    resp = client.post("/chat", json={"watch_region": "US", "watch_providers": [8]})

    assert resp.status_code == 422


# --- /providers ----------------------------------------------------------
#
# Feeds the gateway's streaming_providers cache refresh. No
# LangChain/model dependency here, just the TMDB client seam.


def test_providers_merges_movie_and_tv() -> None:
    fake_tmdb = FakeTMDB()
    fake_tmdb.ok(
        "/watch/providers/movie",
        {
            "results": [
                {
                    "provider_id": 8,
                    "provider_name": "Netflix",
                    "logo_path": "/n.jpg",
                    "display_priorities": {"US": 1},
                }
            ]
        },
    )
    fake_tmdb.ok("/watch/providers/tv", {"results": []})
    app.dependency_overrides[get_tmdb_client] = fake_tmdb.client

    resp = client.get("/providers", params={"region": "US"})

    assert resp.status_code == 200
    assert resp.json() == [
        {
            "provider_id": 8,
            "provider_name": "Netflix",
            "logo_url": "https://image.tmdb.org/t/p/w92/n.jpg",
            "display_priority": 1,
        }
    ]


def test_providers_requires_region() -> None:
    app.dependency_overrides[get_tmdb_client] = FakeTMDB().client

    resp = client.get("/providers")

    assert resp.status_code == 422


# --- /titles ---------------------------------------------------------------
#
# The watchlist's read path. No LLM dependency — same seam
# shape as /providers, just POST with a body of already-known ids.


def test_titles_enriches_known_ids_and_keeps_the_answer() -> None:
    fake_tmdb = FakeTMDB()
    fake_tmdb.ok(
        "/movie/101",
        {
            "id": 101,
            "title": "Fake Heist",
            "release_date": "2020-01-01",
            "credits": {},
            "watch/providers": {"results": {}},
        },
    )
    app.dependency_overrides[get_tmdb_client] = fake_tmdb.client
    body = {
        "watch_region": "US",
        "watch_providers": [8],
        "items": [{"tmdb_id": 101, "media_type": "movie"}],
    }

    first = client.post("/titles", json=body)
    second = client.post("/titles", json=body)

    assert first.status_code == second.status_code == 200
    [pick] = first.json()
    assert pick["tmdb_id"] == 101
    assert pick["title"] == "Fake Heist"
    assert pick["available_on"] == []
    assert pick["unavailable"] is False
    assert second.json() == first.json()
    assert fake_tmdb.count("/movie/101") == 1


def test_titles_rejects_a_malformed_region() -> None:
    app.dependency_overrides[get_tmdb_client] = FakeTMDB().client

    resp = client.post(
        "/titles",
        json={"watch_region": "usa", "items": [{"tmdb_id": 1, "media_type": "movie"}]},
    )

    assert resp.status_code == 422


def test_titles_requires_items() -> None:
    app.dependency_overrides[get_tmdb_client] = FakeTMDB().client

    resp = client.post("/titles", json={"watch_region": "US"})

    assert resp.status_code == 422


def _turn_intent() -> dict[str, object]:
    """The intent a turn sent, as chat.py put it on the wire."""
    event = _wire(Intent(make_intent(recent=True, keywords=["heist"])))
    intent = event["intent"]
    assert isinstance(intent, dict)
    return intent


def test_results_page_returns_one_page_of_a_turns_search() -> None:
    fake_tmdb = FakeTMDB()
    fake_tmdb.ok(
        "/discover/movie",
        {"results": [MOVIE_A], "total_pages": 62, "total_results": 1240},
    )
    app.dependency_overrides[get_tmdb_client] = fake_tmdb.client

    resp = client.post(
        "/results/page",
        json={
            "intent": _turn_intent(),
            "relaxed": ["keywords"],
            "page": 2,
            "watch_region": "US",
            "watch_providers": [8],
        },
    )

    assert resp.status_code == 200
    body = resp.json()
    assert [p["tmdb_id"] for p in body["picks"]] == [MOVIE_A["id"]]
    assert {k: body[k] for k in ("page", "total_pages", "total_results")} == {
        "page": 2,
        "total_pages": 62,
        "total_results": 1240,
    }
    params = fake_tmdb.params_for("/discover/movie")
    assert params["page"] == "2"
    assert "with_keywords" not in params


def test_results_page_rejects_a_field_it_does_not_know() -> None:
    app.dependency_overrides[get_tmdb_client] = FakeTMDB().client

    resp = client.post(
        "/results/page",
        json={
            "intent": _turn_intent(),
            "page": 1,
            "watch_region": "US",
            "min_vote_count": 0,
        },
    )

    assert resp.status_code == 422


# --- /rows -----------------------------------------------------------------
#
# The browse page's rows. The body names a row by id and never a search; the
# table and its rules are tested in the library.


def _poster_page(
    *tmdb_ids: int, total_pages: int, total_results: int
) -> dict[str, object]:
    return {
        "results": [raw_movie(i, poster=True) for i in tmdb_ids],
        "total_pages": total_pages,
        "total_results": total_results,
    }


def test_rows_lists_ids_and_headings() -> None:
    resp = client.get("/rows")

    assert resp.status_code == 200
    body = resp.json()
    assert body[0] == {"id": "popular-new-movies", "heading": "Popular new movies"}
    assert body[-1] == {"id": "todays-pick", "heading": "Today's pick"}


def test_rows_lists_one_sides_rows_with_its_headings() -> None:
    resp = client.get("/rows", params={"side": "shows"})

    assert resp.status_code == 200
    body = resp.json()
    assert body[0] == {"id": "popular-new-shows", "heading": "Popular new"}
    assert "todays-pick" not in [e["id"] for e in body]


def test_rows_refuses_an_unknown_side() -> None:
    assert client.get("/rows", params={"side": "tv"}).status_code == 422


def test_row_cards_returns_slim_cards() -> None:
    fake_tmdb = FakeTMDB()
    fake_tmdb.pages(
        "/discover/movie", _poster_page(1, 2, total_pages=1, total_results=2)
    )
    app.dependency_overrides[get_tmdb_client] = fake_tmdb.client

    resp = client.post(
        "/rows/cards",
        json={"row_id": "comedy-movies", "watch_region": "US", "watch_providers": [8]},
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["id"] == "comedy-movies"
    assert body["heading"] == "Comedy movies"
    assert body["total_results"] == 2
    assert sorted(c["tmdb_id"] for c in body["cards"]) == [1, 2]


def test_a_second_request_for_a_row_makes_no_tmdb_request() -> None:
    fake_tmdb = FakeTMDB()
    fake_tmdb.pages(
        "/discover/movie", _poster_page(1, 2, total_pages=1, total_results=2)
    )
    app.dependency_overrides[get_tmdb_client] = fake_tmdb.client
    body = {"row_id": "comedy-movies", "watch_region": "US", "watch_providers": [8, 9]}

    first = client.post("/rows/cards", json=body)
    second = client.post("/rows/cards", json={**body, "watch_providers": [9, 8]})
    see_all = client.post("/rows/page", json={**body, "page": 1})

    assert first.json() == second.json()
    assert [c["tmdb_id"] for c in see_all.json()["cards"]] == [1, 2]
    assert fake_tmdb.count("/discover/movie") == 1


def test_row_page_returns_one_page() -> None:
    fake_tmdb = FakeTMDB()
    fake_tmdb.ok(
        "/discover/movie", _poster_page(1, 2, total_pages=9, total_results=170)
    )
    app.dependency_overrides[get_tmdb_client] = fake_tmdb.client

    resp = client.post(
        "/rows/page",
        json={
            "row_id": "comedy-movies",
            "page": 4,
            "watch_region": "US",
            "watch_providers": [8],
        },
    )

    assert resp.status_code == 200
    body = resp.json()
    assert [c["tmdb_id"] for c in body["cards"]] == [1, 2]
    assert {k: body[k] for k in ("page", "total_pages", "total_results")} == {
        "page": 4,
        "total_pages": 9,
        "total_results": 170,
    }
    assert fake_tmdb.params_for("/discover/movie")["page"] == "4"


@pytest.mark.parametrize(
    ("path", "body"),
    [
        (
            "/rows/cards",
            {"row_id": "comedy-movies", "watch_region": "US", "sort_by": "newest"},
        ),
        ("/rows/page", {"row_id": "todays-pick", "page": 1, "watch_region": "US"}),
        (
            "/rows/cards",
            {"row_id": "comedy-movies", "watch_region": "usa", "watch_providers": [8]},
        ),
    ],
)
def test_row_routes_reject_a_body_outside_the_table(
    path: str, body: dict[str, object]
) -> None:
    fake_tmdb = FakeTMDB()
    app.dependency_overrides[get_tmdb_client] = fake_tmdb.client

    resp = client.post(path, json=body)

    assert resp.status_code == 422
    assert fake_tmdb.requests == []


async def _run_lifespan(test_app: FastAPI) -> None:
    async with lifespan(test_app):
        pass


def test_lifespan_requires_google_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("TMDB_API_KEY", "t")
    with pytest.raises(SystemExit, match="GOOGLE_API_KEY"):
        asyncio.run(_run_lifespan(FastAPI(lifespan=lifespan)))


def test_lifespan_requires_tmdb_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "a")
    monkeypatch.delenv("TMDB_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="TMDB_API_KEY"):
        asyncio.run(_run_lifespan(FastAPI(lifespan=lifespan)))


def test_lifespan_logs_model(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "a")
    monkeypatch.setenv("TMDB_API_KEY", "t")
    monkeypatch.setenv("GOOGLE_MODEL", "gemini-other")
    with caplog.at_level(logging.INFO, logger="holster.main"):
        asyncio.run(_run_lifespan(FastAPI(lifespan=lifespan)))
    assert "agent model gemini-other" in caplog.messages


def test_lifespan_gives_the_turn_a_composer_with_no_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The second model lifespan builds is the compose call's, and
    google_composer binds it once, with no tools."""
    monkeypatch.setenv("GOOGLE_API_KEY", "a")
    monkeypatch.setenv("TMDB_API_KEY", "t")
    built: list[ScriptedChatModel] = []

    def fake_init_chat_model(*args: object, **kwargs: object) -> ScriptedChatModel:
        built.append(scripted())
        return built[-1]

    monkeypatch.setattr(main, "init_chat_model", fake_init_chat_model)
    asyncio.run(_run_lifespan(FastAPI(lifespan=lifespan)))

    _agent_model, compose_model = built
    assert [b["tools"] for b in compose_model.bound] == [[]]
