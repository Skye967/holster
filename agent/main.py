"""Holster agent — FastAPI service.

Turns a message plus the caller's streaming subscriptions into TMDB catalog
queries and an answer. This module is the HTTP surface — POST /chat, GET
/providers, POST /titles, POST /results/page, GET /rows, POST /rows/cards, POST
/rows/page and /health — plus structured
logging and correlation-ID propagation; the pipeline itself lives in
holster_catalog and chat.py.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from contextvars import ContextVar
from datetime import UTC, date, datetime
from typing import Any, cast

from fastapi import Depends, FastAPI, Request
from fastapi.responses import StreamingResponse
from langchain.chat_models import init_chat_model
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from chat import ChatRequest, stream_chat
from holster_catalog import (
    BrowseSide,
    CatalogGraph,
    RegionProvider,
    ResultsPageRequest,
    RowCache,
    RowCards,
    RowCardsRequest,
    RowEntry,
    RowPage,
    RowPageRequest,
    TitleCache,
    TitlesRequest,
    TMDBClient,
    build_turn,
    enrich_watchlist,
    google_composer,
    results_page,
    row_cards,
    row_list,
    row_page,
)

# Lower-case because the ASGI server lower-cases header names in scope, so the
# byte-exact lookup in CorrelationIdMiddleware matches a sender's X-Correlation-ID.
CORRELATION_ID_HEADER = "x-correlation-id"
# packages/holster-catalog/evals/run.py's DEFAULT_MODEL, and the model it builds,
# mirror this and lifespan's `model`.
DEFAULT_MODEL = "gemini-3.5-flash-lite"

# Set per request by CorrelationIdMiddleware, read by JsonFormatter so every line
# emitted while handling a request carries the same id.
_correlation_id: ContextVar[str | None] = ContextVar("correlation_id", default=None)

logger = logging.getLogger("holster.main")


class JsonFormatter(logging.Formatter):
    """One JSON object per line on stdout — the shape the gateway already emits."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "time": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname.lower(),
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if cid := _correlation_id.get():
            payload["correlation_id"] = cid
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def _log_level() -> str:
    """LOG_LEVEL validated against the stdlib's own set, which already accepts the
    gateway's spellings (debug/info/warn/error). Unknown values stop startup."""
    level = os.getenv("LOG_LEVEL", "info").strip().upper() or "INFO"
    if level not in logging.getLevelNamesMapping():
        sys.exit(f"LOG_LEVEL: unknown value {level!r}")
    return level


def logging_config() -> dict[str, Any]:
    """Passed to uvicorn as its own logging config, so every logger — ours and
    uvicorn's — writes one JSON object per line to stdout from the first line on."""
    return {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {"json": {"()": JsonFormatter}},
        "handlers": {
            "stdout": {
                "class": "logging.StreamHandler",
                "stream": sys.stdout,
                "formatter": "json",
            }
        },
        "root": {"handlers": ["stdout"], "level": _log_level()},
        "loggers": {
            # Drop uvicorn's own handlers and let its records propagate to root.
            "uvicorn": {"handlers": [], "propagate": True},
            "uvicorn.error": {"handlers": [], "propagate": True},
            "uvicorn.access": {"handlers": [], "propagate": True},
        },
    }


class CorrelationIdMiddleware:
    """Adopt the incoming X-Correlation-ID or mint one, echo it on the response,
    and bind it for the request so log lines can pick it up.

    Wrapped around the app at the ASGI boundary (see ``asgi_app``) rather than via
    add_middleware, so it also covers the response and access-log line that
    Starlette's error handling produces. Pure ASGI rather than BaseHTTPMiddleware,
    which mishandles streaming responses and background tasks.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming = dict(scope["headers"]).get(CORRELATION_ID_HEADER.encode("latin-1"))
        adopted = incoming.decode("latin-1").strip() if incoming else ""
        cid = adopted or str(uuid.uuid4())
        token = _correlation_id.set(cid)

        async def send_with_header(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = [
                    *message.get("headers", []),
                    (CORRELATION_ID_HEADER.encode("latin-1"), cid.encode("latin-1")),
                ]
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, send_with_header)
        finally:
            _correlation_id.reset(token)


def _require_env(key: str) -> str:
    """Fail startup on a missing app-level key, same as the gateway's mustEnv —
    a bad deploy should not surface as the first chat request's error."""
    value = os.environ.get(key, "").strip()
    if not value:
        sys.exit(f"{key} not set")
    return value


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # GOOGLE_API_KEY is read by ChatGoogleGenerativeAI itself, not passed
    # explicitly — checked here anyway so a missing key stops startup rather
    # than the first /chat request.
    _require_env("GOOGLE_API_KEY")
    app.state.tmdb_client = TMDBClient(_require_env("TMDB_API_KEY"))
    app.state.row_cache = RowCache()
    app.state.title_cache = TitleCache()
    # `or`, not getenv's own default: docker-compose's ${GOOGLE_MODEL}
    # substitutes an empty string when unset in .env, not an absent key, so
    # getenv's default would never fire under compose.
    model_name = os.getenv("GOOGLE_MODEL") or DEFAULT_MODEL
    logger.info("agent model %s", model_name)
    model_id = f"google_genai:{model_name}"
    # max_retries is total attempts here (2 = one retry), not
    # retries-beyond-initial. It helps with transient 5xx/network errors. It
    # does not help against a free-tier rate limit: the SDK's backoff is fixed
    # exponential and ignores the Retry-After the response carries, so the one
    # retry fires too soon to land.
    model = init_chat_model(model_id, timeout=15.0, max_retries=2)
    # One attempt where the interpret and rank calls get a retry: this call's
    # answer already exists in the template beside it (holster_catalog.graph's
    # compose_fallback), so a retry against a free-tier refusal spends a second
    # request of the same minute to arrive at the sentence that was already there.
    # Its timeout couples to that module's COMPOSE_TIMEOUT_SECONDS.
    compose_llm = init_chat_model(model_id, timeout=15.0, max_retries=1)
    app.state.agent = build_turn(model, google_composer(compose_llm))
    try:
        yield
    finally:
        await app.state.tmdb_client.aclose()


app = FastAPI(title="holster-agent", lifespan=lifespan)
asgi_app = CorrelationIdMiddleware(app)


# Plain functions, not a class: request.app.state is the one instance-per-process
# TMDBClient, the RowCache, the TitleCache and the graph built in lifespan()
# above. Depends() (rather than reading request.app.state directly in the route)
# is what lets tests swap in fakes via app.dependency_overrides, the same seam
# TMDBClient's transport= and the graph's Composer callable already use.
def get_tmdb_client(request: Request) -> TMDBClient:
    return cast(TMDBClient, request.app.state.tmdb_client)


def get_row_cache(request: Request) -> RowCache:
    return cast(RowCache, request.app.state.row_cache)


def get_title_cache(request: Request) -> TitleCache:
    return cast(TitleCache, request.app.state.title_cache)


def get_agent(request: Request) -> CatalogGraph:
    return cast(CatalogGraph, request.app.state.agent)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat")
async def chat(
    req: ChatRequest,
    tmdb_client: TMDBClient = Depends(get_tmdb_client),
    agent: CatalogGraph = Depends(get_agent),
) -> StreamingResponse:
    """Streams chat.stream_chat()'s events as newline-delimited JSON. A plain
    chunked HTTP response, not a second WebSocket — the browser's socket is the
    gateway's alone; this is a plain HTTP call, just with a body streamed as
    it becomes available
    rather than buffered, which is what lets the gateway forward an
    "interpreting" line before the full pipeline finishes.
    """

    async def events() -> AsyncIterator[bytes]:
        async for event in stream_chat(
            req,
            client=tmdb_client,
            agent=agent,
            correlation_id=_correlation_id.get(),
        ):
            yield json.dumps(event, default=str).encode() + b"\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


@app.get("/providers")
async def providers(
    region: str, tmdb_client: TMDBClient = Depends(get_tmdb_client)
) -> list[RegionProvider]:
    """Every provider available in one country, across movies and TV. Feeds
    the gateway's streaming_providers cache — internal only,
    like /chat; the gateway decides staleness and owns the write. A bad
    region or an unreachable TMDB surfaces as a plain 500, which is exactly
    what the gateway's refresh treats as "agent call failed, serve stale."
    """
    return await tmdb_client.watch_provider_list(watch_region=region)


@app.post("/titles")
async def titles(
    req: TitlesRequest,
    tmdb_client: TMDBClient = Depends(get_tmdb_client),
    title_cache: TitleCache = Depends(get_title_cache),
) -> list[dict[str, Any]]:
    """Batched enrichment for already-known tmdb_ids — the watchlist's read
    path, and one title's details for the browse page. No LLM call: the ids
    are already known, so there's nothing to interpret or rank. A title in
    the TitleCache makes no TMDB call; the rest make one each, a list's at a
    paced rate that can outlast the gateway's wait. Internal only, like /chat
    and /providers.
    """
    return await enrich_watchlist(
        tmdb_client,
        cache=title_cache,
        watch_region=req.watch_region,
        watch_providers=req.watch_providers,
        items=req.items,
        now=datetime.now(UTC),
    )


@app.post("/results/page")
async def results_page_route(
    req: ResultsPageRequest, tmdb_client: TMDBClient = Depends(get_tmdb_client)
) -> dict[str, Any]:
    """One page of a search a turn already ran, rebuilt from the intent and
    relaxed constraints the browser kept — "View all results". No LLM call:
    the query is already known, so there is nothing to interpret or rank.
    An unreachable TMDB surfaces as a plain 500. Internal only, like /chat,
    /providers and /titles.
    """
    return await results_page(
        tmdb_client,
        intent=req.intent,
        relaxed=req.relaxed,
        page=req.page,
        watch_region=req.watch_region,
        watch_providers=req.watch_providers,
        today=date.today(),
    )


@app.get("/rows")
async def rows(side: BrowseSide = "mix") -> list[RowEntry]:
    """One side of the browse page's rows for today, in order: each one's id
    and the heading it has on that side. No side is Mix; an unknown one is a
    422. No TMDB call. Internal only, like the routes above.
    """
    return row_list(datetime.now(UTC), side)


@app.post("/rows/cards")
async def row_cards_route(
    req: RowCardsRequest,
    tmdb_client: TMDBClient = Depends(get_tmdb_client),
    row_cache: RowCache = Depends(get_row_cache),
) -> RowCards:
    """One row's cards for today. The body names a row by id and carries no
    search, so an id outside the library's table is a 422 from the request
    model. No LLM call. A row in the RowCache makes no TMDB call; for one that
    is not, an unreachable TMDB surfaces as a plain 500.
    """
    return await row_cards(
        tmdb_client,
        cache=row_cache,
        row_id=req.row_id,
        watch_region=req.watch_region,
        watch_providers=req.watch_providers,
        now=datetime.now(UTC),
    )


@app.post("/rows/page")
async def row_page_route(
    req: RowPageRequest,
    tmdb_client: TMDBClient = Depends(get_tmdb_client),
    row_cache: RowCache = Depends(get_row_cache),
) -> RowPage:
    """One page of a row's whole list, in the row's own order — "See all".
    The same body rule as /rows/cards. A page in the RowCache makes no TMDB
    call; for any other, an unreachable TMDB surfaces as a plain 500.
    """
    return await row_page(
        tmdb_client,
        cache=row_cache,
        row_id=req.row_id,
        page=req.page,
        watch_region=req.watch_region,
        watch_providers=req.watch_providers,
        now=datetime.now(UTC),
    )


if __name__ == "__main__":
    import uvicorn

    # One worker, so one RowCache. A second would keep its own, fetch again rows
    # the first already holds, and could show other cards for the same row. The
    # same holds for the TitleCache, and a second worker would also run a
    # second queue, doubling the watchlist's rate against TMDB.
    uvicorn.run(asgi_app, host="0.0.0.0", port=8000, log_config=logging_config())
