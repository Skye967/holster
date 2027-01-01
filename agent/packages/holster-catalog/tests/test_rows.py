"""Browse row tests — offline, against FakeTMDB."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Coroutine
from datetime import UTC, date, datetime, timedelta, timezone
from typing import Any
from unittest.mock import AsyncMock

import httpx2
import pytest
from pydantic import ValidationError

from holster_catalog import rows, tmdb
from holster_catalog.rows import (
    PICK_ID,
    PICK_POOL,
    ROWS,
    SIDES,
    RowCache,
    RowCardsRequest,
    RowPageRequest,
    browse_day,
    row_cards,
    row_list,
    row_page,
)
from holster_catalog.testing import FakeTMDB, raw_movie
from holster_catalog.tmdb import (
    LAST_PAGE,
    MIN_VOTE_COUNT_NEWEST,
    PAGE_SIZE,
    TMDBUnavailable,
    is_genre_resolved,
)


def run[T](coro: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coro)


def noon(day: date) -> datetime:
    """A moment whose browse day is ``day``."""
    return datetime(day.year, day.month, day.day, 12, tzinfo=UTC)


JUNE = noon(date(2026, 6, 1))


def page(*tmdb_ids: int, total_results: int = 0) -> dict[str, Any]:
    total = total_results or len(tmdb_ids)
    return {
        "results": [raw_movie(i, poster=True) for i in tmdb_ids],
        "total_pages": -(-total // PAGE_SIZE),
        "total_results": total,
    }


def full_pool() -> list[dict[str, Any]]:
    """Five full pages: ids 1..100."""
    return [
        page(*range(start, start + PAGE_SIZE), total_results=4000)
        for start in range(1, 100, PAGE_SIZE)
    ]


def cards_of(
    fake: FakeTMDB,
    row_id: str,
    now: datetime = JUNE,
    providers: list[int] | None = None,
    cache: RowCache | None = None,
    region: str = "US",
) -> Coroutine[Any, Any, rows.RowCards]:
    return row_cards(
        fake.client(),
        cache=cache or RowCache(),
        row_id=row_id,
        watch_region=region,
        watch_providers=[8, 9] if providers is None else providers,
        now=now,
    )


def cards(
    fake: FakeTMDB,
    row_id: str,
    now: datetime = JUNE,
    providers: list[int] | None = None,
    cache: RowCache | None = None,
    region: str = "US",
) -> rows.RowCards:
    return run(cards_of(fake, row_id, now, providers, cache, region))


def ids(result: rows.RowCards | rows.RowPage) -> list[int]:
    return [c["tmdb_id"] for c in result["cards"]]


def pick_day(*media_types: str) -> tuple[datetime, list[rows.Row]]:
    """A browse day whose pick tries rows of these media types, in this
    order, and the rows it tries."""
    day = date(2026, 6, 1)
    while [r.media_type for r in rows._pick_tries(day)][: len(media_types)] != [
        *media_types
    ]:
        day += timedelta(days=1)
    return noon(day), rows._pick_tries(day)


# --- the browse day ---------------------------------------------------------


def test_the_browse_day_changes_at_ten_utc() -> None:
    assert browse_day(datetime(2026, 12, 15, 9, 59, tzinfo=UTC)) == date(2026, 12, 14)
    assert browse_day(datetime(2026, 12, 15, 10, 0, tzinfo=UTC)) == date(2026, 12, 15)


def test_the_browse_day_reads_another_timezone_as_utc() -> None:
    eastern = timezone(timedelta(hours=-5))
    assert browse_day(datetime(2026, 12, 15, 4, 59, tzinfo=eastern)) == date(
        2026, 12, 14
    )
    assert browse_day(datetime(2026, 12, 15, 5, 0, tzinfo=eastern)) == date(
        2026, 12, 15
    )


def test_the_browse_day_refuses_a_naive_datetime() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        browse_day(datetime(2026, 12, 15, 12))


# --- the table --------------------------------------------------------------


def test_row_ids_are_unique_lowercase_slugs() -> None:
    all_ids = [r.id for r in ROWS]
    assert len(set(all_ids)) == len(all_ids)
    assert PICK_ID not in all_ids
    for row_id in [*all_ids, PICK_ID]:
        assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", row_id), row_id


def test_every_rows_genres_exist_for_its_media_type() -> None:
    """discover_page() drops a genre it does not know and searches without it."""
    for row in ROWS:
        for name in row.genres + row.without_genres:
            assert is_genre_resolved(row.media_type, name), (row.id, name)


def test_a_row_sorted_by_rating_sets_its_own_vote_minimum() -> None:
    """The rating sort's own floor is sized for a narrow chat search; across a
    whole catalog it lets in titles few people have rated."""
    for row in ROWS:
        if row.sort_by == "vote_average.desc":
            assert row.min_vote_count is not None, row.id


def test_a_row_sorted_by_newest_is_not_shuffled() -> None:
    """Its heading promises an order."""
    for row in ROWS:
        if row.sort_by == "newest":
            assert not row.shuffled, row.id


def test_a_season_starts_before_it_ends() -> None:
    """One that ran past 31 December would never be in season."""
    for row in ROWS:
        if row.season is not None:
            start, end = row.season
            assert start <= end, row.id


# --- the row list -----------------------------------------------------------


MIX_OUT_OF_SEASON = [
    ("popular-new-movies", "Popular new movies"),
    ("popular-new-shows", "Popular new shows"),
    ("comedy-movies", "Comedy movies"),
    ("drama-shows", "Drama shows"),
    ("action-movies", "Action movies"),
    ("crime-shows", "Crime shows"),
    ("critically-acclaimed-movies", "Critically acclaimed movies"),
    ("comedy-shows", "Comedy shows"),
    ("hidden-gem-movies", "Hidden gem movies"),
    ("critically-acclaimed-shows", "Critically acclaimed shows"),
    ("rom-coms", "Rom-coms"),
    ("horror-movies", "Horror movies"),
    ("documentary-series", "Documentary series"),
    ("family-movie-night", "Family movie night"),
    ("90s-throwback-movies", "90s throwback movies"),
    (PICK_ID, "Today's pick"),
]
MOVIES_OUT_OF_SEASON = [
    ("popular-new-movies", "Popular new"),
    ("comedy-movies", "Comedy"),
    ("action-movies", "Action"),
    ("thriller-movies", "Thriller"),
    ("critically-acclaimed-movies", "Critically acclaimed"),
    ("hidden-gem-movies", "Hidden gems"),
    ("horror-movies", "Horror"),
    ("newest-movies", "Newest"),
    ("rom-coms", "Rom-coms"),
    ("sci-fi-movies", "Sci-fi"),
    ("family-movie-night", "Family movie night"),
    ("drama-movies", "Drama"),
    ("90s-throwback-movies", "90s throwback"),
    ("true-stories", "True stories"),
    ("world-cinema", "World cinema"),
    ("documentary-movies", "Documentaries"),
]
TV_SHOWS = [
    ("popular-new-shows", "Popular new"),
    ("drama-shows", "Drama"),
    ("crime-shows", "Crime"),
    ("comedy-shows", "Comedy"),
    ("critically-acclaimed-shows", "Critically acclaimed"),
    ("hidden-gem-shows", "Hidden gems"),
    ("reality-shows", "Reality"),
    ("newest-shows", "Newest"),
    ("sci-fi-shows", "Sci-fi"),
    ("mystery-shows", "Mystery"),
    ("the-friend-group", "The friend group"),
    ("anime-series", "Anime"),
    ("documentary-series", "Documentaries"),
    ("action-shows", "Action"),
    ("family-shows", "Family"),
    ("90s-throwback-shows", "90s throwback"),
]


def entries(pairs: list[tuple[str, str]]) -> list[rows.RowEntry]:
    return [rows.RowEntry(id=row_id, heading=heading) for row_id, heading in pairs]


@pytest.mark.parametrize(
    ("side", "expected"),
    [
        ("mix", MIX_OUT_OF_SEASON),
        ("movies", MOVIES_OUT_OF_SEASON),
        ("shows", TV_SHOWS),
    ],
)
def test_each_sides_rows_out_of_season_in_page_order(
    side: rows.BrowseSide, expected: list[tuple[str, str]]
) -> None:
    assert row_list(JUNE, side) == entries(expected)


def test_no_side_is_mix() -> None:
    assert row_list(JUNE) == row_list(JUNE, "mix")


def test_the_holiday_row_is_third_on_mix_and_movies_in_season() -> None:
    day = noon(date(2026, 12, 15))
    mix, movies, tv = (row_list(day, side) for side in ("mix", "movies", "shows"))

    assert mix == entries(
        [
            *MIX_OUT_OF_SEASON[:2],
            ("holiday-movies", "Holiday movies"),
            *MIX_OUT_OF_SEASON[2:],
        ]
    )
    assert movies == entries(
        [
            *MOVIES_OUT_OF_SEASON[:2],
            ("holiday-movies", "Holiday"),
            *MOVIES_OUT_OF_SEASON[2:],
        ]
    )
    assert tv == entries(TV_SHOWS)


@pytest.mark.parametrize("side", ["mix", "movies", "shows"])
def test_no_side_lists_a_row_twice(side: rows.BrowseSide) -> None:
    ids = [row_id for row_id, _ in SIDES[side]]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize(("side", "media_type"), [("movies", "movie"), ("shows", "tv")])
def test_a_type_side_lists_only_its_type(
    side: rows.BrowseSide, media_type: str
) -> None:
    assert {rows._row(row_id).media_type for row_id, _ in SIDES[side]} == {media_type}


def test_the_pick_is_every_row_not_on_mix() -> None:
    assert sorted(row.id for row in PICK_POOL) == sorted(
        [
            # On Movies.
            "thriller-movies",
            "newest-movies",
            "sci-fi-movies",
            "drama-movies",
            "true-stories",
            "world-cinema",
            "documentary-movies",
            # On TV shows.
            "hidden-gem-shows",
            "reality-shows",
            "newest-shows",
            "sci-fi-shows",
            "mystery-shows",
            "the-friend-group",
            "anime-series",
            "action-shows",
            "family-shows",
            "90s-throwback-shows",
            # On no side.
            "2000s-movies",
            "korean-dramas",
            "80s-classic-movies",
            "western-movies",
            "war-movies",
            "music-movies",
            "history-movies",
        ]
    )


@pytest.mark.parametrize(
    ("day", "in_season"),
    [
        (date(2026, 11, 19), False),
        (date(2026, 11, 20), True),
        (date(2026, 12, 26), True),
        (date(2026, 12, 27), False),
    ],
)
def test_the_season_includes_both_boundary_days(day: date, in_season: bool) -> None:
    listed = [e["id"] for e in row_list(noon(day))]
    assert ("holiday-movies" in listed) is in_season


def test_the_season_goes_by_the_browse_day() -> None:
    before_ten = datetime(2026, 11, 20, 9, 0, tzinfo=UTC)
    assert "holiday-movies" not in [e["id"] for e in row_list(before_ten)]


# --- a shuffled row ---------------------------------------------------------


def test_a_shuffled_row_shows_twenty_of_its_first_hundred() -> None:
    fake = FakeTMDB()
    fake.pages("/discover/movie", *full_pool())

    result = cards(fake, "comedy-movies")

    assert result["id"] == "comedy-movies"
    assert result["heading"] == "Comedy movies"
    assert result["total_results"] == 4000
    shown = ids(result)
    assert len(shown) == len(set(shown)) == PAGE_SIZE
    assert set(shown) <= set(range(1, 101))
    assert shown != list(range(1, 21))
    assert sorted(int(p["page"]) for p in fake.all_params_for("/discover/movie")) == [
        1,
        2,
        3,
        4,
        5,
    ]


def test_the_shuffle_holds_for_a_day_and_changes_the_next() -> None:
    fake = FakeTMDB()
    fake.pages("/discover/movie", *full_pool())

    morning = ids(cards(fake, "comedy-movies", datetime(2026, 6, 1, 10, tzinfo=UTC)))
    night = ids(cards(fake, "comedy-movies", datetime(2026, 6, 2, 9, 59, tzinfo=UTC)))
    next_day = ids(cards(fake, "comedy-movies", datetime(2026, 6, 2, 10, tzinfo=UTC)))

    assert morning == night
    assert morning != next_day


def test_a_pool_in_another_order_shuffles_the_same() -> None:
    """TMDB documents no order for ties, so a fetch can return the same
    titles in another order."""
    ascending, descending = FakeTMDB(), FakeTMDB()
    ascending.pages("/discover/movie", *full_pool())
    descending.pages(
        "/discover/movie",
        *(
            page(*range(stop, stop - PAGE_SIZE, -1), total_results=4000)
            for stop in range(100, 0, -PAGE_SIZE)
        ),
    )

    assert ids(cards(ascending, "hidden-gem-movies")) == ids(
        cards(descending, "hidden-gem-movies")
    )


def test_a_title_out_of_the_pool_changes_one_card() -> None:
    """A title tied at the pool's edge can be in one fetch and not the next."""
    full, short = FakeTMDB(), FakeTMDB()
    full.pages("/discover/movie", *full_pool())
    a = ids(cards(full, "hidden-gem-movies"))
    gone = a[0]
    short.pages(
        "/discover/movie",
        *(
            page(
                *(i for i in range(start, start + PAGE_SIZE) if i != gone),
                total_results=4000,
            )
            for start in range(1, 100, PAGE_SIZE)
        ),
    )

    b = ids(cards(short, "hidden-gem-movies"))

    assert set(a) - set(b) == {gone}
    assert len(set(b) - set(a)) == 1
    assert [x for x in a if x in b] == [x for x in b if x in a]


def test_two_rows_shuffle_differently_on_one_day() -> None:
    fake = FakeTMDB()
    fake.pages("/discover/movie", *full_pool())

    assert ids(cards(fake, "comedy-movies")) != ids(cards(fake, "action-movies"))


def test_a_pool_under_a_hundred_shuffles_what_there_is() -> None:
    fake = FakeTMDB()
    fake.pages(
        "/discover/movie",
        page(*range(1, 21), total_results=50),
        page(*range(21, 41), total_results=50),
        page(*range(41, 51), total_results=50),
    )

    result = cards(fake, "comedy-movies")

    assert len(result["cards"]) == PAGE_SIZE
    assert set(ids(result)) <= set(range(1, 51))
    assert result["total_results"] == 50
    assert fake.count("/discover/movie") == 3


def test_a_row_under_one_page_is_one_request() -> None:
    fake = FakeTMDB()
    fake.pages("/discover/movie", page(1, 2, 3, 4, 5))

    result = cards(fake, "comedy-movies")

    assert sorted(ids(result)) == [1, 2, 3, 4, 5]
    assert fake.count("/discover/movie") == 1


def test_a_title_with_no_poster_is_left_out() -> None:
    fake = FakeTMDB()
    fake.pages(
        "/discover/movie",
        {
            "results": [
                raw_movie(1, poster=True),
                raw_movie(2),
                raw_movie(3, poster=True),
            ],
            "total_results": 3,
        },
    )

    result = cards(fake, "comedy-movies")

    assert sorted(ids(result)) == [1, 3]
    assert result["total_results"] == 3
    assert all(c["poster_url"] for c in result["cards"])


def test_a_title_tmdb_repeats_across_pages_is_shown_once() -> None:
    fake = FakeTMDB()
    fake.pages(
        "/discover/movie",
        page(*range(1, 21), total_results=40),
        page(*range(1, 21), total_results=40),
    )

    shown = ids(cards(fake, "comedy-movies"))

    assert sorted(shown) == list(range(1, 21))
    assert fake.count("/discover/movie") == 2


def test_a_card_is_slim() -> None:
    fake = FakeTMDB()
    fake.pages("/discover/movie", page(7))

    [card] = cards(fake, "comedy-movies")["cards"]

    assert card == {
        "tmdb_id": 7,
        "media_type": "movie",
        "title": "Title 7",
        "year": 2020,
        "poster_url": "https://image.tmdb.org/t/p/w342/7.jpg",
        "vote_average": 7.5,
    }


# --- a fixed-order row ------------------------------------------------------


def test_a_fixed_order_row_is_page_one_in_tmdbs_order() -> None:
    fake = FakeTMDB()
    fake.pages("/discover/movie", *full_pool())

    result = cards(fake, "critically-acclaimed-movies")

    assert ids(result) == list(range(1, 21))
    assert fake.count("/discover/movie") == 1


def test_an_acclaimed_row_sends_its_own_vote_minimum() -> None:
    fake = FakeTMDB()

    cards(fake, "critically-acclaimed-movies")
    cards(fake, "critically-acclaimed-shows")

    movie = fake.params_for("/discover/movie")
    tv = fake.params_for("/discover/tv")
    assert movie["vote_count.gte"] == tv["vote_count.gte"] == "1000"
    assert movie["sort_by"] == tv["sort_by"] == "vote_average.desc"
    assert movie["without_genres"] == "99"
    assert "without_genres" not in tv


def test_a_row_searches_the_callers_services_and_region() -> None:
    fake = FakeTMDB()

    cards(fake, "comedy-movies")

    params = fake.params_for("/discover/movie")
    assert params["watch_region"] == "US"
    assert params["with_watch_providers"] == "8|9"
    assert params["with_watch_monetization_types"] == "flatrate"
    assert params["with_genres"] == "35"
    assert params["sort_by"] == "vote_count.desc"
    assert "vote_count.gte" not in params


def test_popular_new_reads_ninety_one_days_back_from_the_browse_day() -> None:
    fake = FakeTMDB()

    cards(fake, "popular-new-shows", datetime(2026, 6, 2, 9, 0, tzinfo=UTC))

    params = fake.params_for("/discover/tv")
    assert params["first_air_date.gte"] == "2026-03-02"
    assert params["sort_by"] == "vote_count.desc"
    assert params["vote_count.gte"] == str(MIN_VOTE_COUNT_NEWEST)


@pytest.mark.parametrize(
    ("row_id", "first", "last"),
    [("90s-throwback-movies", "1990", "1999"), ("2000s-movies", "2000", "2009")],
)
def test_a_decade_row_sends_both_year_bounds(
    row_id: str, first: str, last: str
) -> None:
    fake = FakeTMDB()

    cards(fake, row_id)

    params = fake.params_for("/discover/movie")
    assert params["primary_release_date.gte"] == f"{first}-01-01"
    assert params["primary_release_date.lte"] == f"{last}-12-31"


def test_rom_coms_sends_romance_and_comedy_both() -> None:
    fake = FakeTMDB()

    cards(fake, "rom-coms")

    # 10749 is romance and 35 comedy; a comma is TMDB's "and".
    assert fake.params_for("/discover/movie")["with_genres"] == "10749,35"


@pytest.mark.parametrize(
    ("row_id", "keywords"),
    [
        ("holiday-movies", "207317"),
        ("true-stories", "9672"),
        ("the-friend-group", "155939|6054|9713|1253|347903|5248|3230|295959"),
    ],
)
def test_a_keyword_row_sends_its_keyword_ids_with_no_lookup(
    row_id: str, keywords: str
) -> None:
    path = f"/discover/{rows._row(row_id).media_type}"
    fake = FakeTMDB()
    fake.pages(path, *full_pool())

    result = cards(fake, row_id)

    assert len(result["cards"]) == PAGE_SIZE
    assert fake.count("/search/keyword") == 0
    for params in fake.all_params_for(path):
        assert params["with_keywords"] == keywords


def test_the_friend_group_sends_english_comedy_without_its_six_genres() -> None:
    fake = FakeTMDB()

    cards(fake, "the-friend-group")

    params = fake.params_for("/discover/tv")
    assert params["with_genres"] == "35"
    # Animation, kids, family, mystery, crime, sci-fi & fantasy.
    assert params["without_genres"] == "16,10762,10751,9648,80,10765"
    assert params["with_original_language"] == "en"


@pytest.mark.parametrize("row_id", ["korean-dramas", "anime-series", "world-cinema"])
def test_a_world_row_sends_its_languages(row_id: str) -> None:
    row = rows._row(row_id)
    fake = FakeTMDB()

    cards(fake, row_id)

    params = fake.params_for(f"/discover/{row.media_type}")
    assert params["with_original_language"] == "|".join(row.original_languages)


@pytest.mark.parametrize(
    ("row_id", "path", "ceiling"),
    [
        ("hidden-gem-movies", "/discover/movie", "2000"),
        ("hidden-gem-shows", "/discover/tv", "1000"),
    ],
)
def test_a_hidden_gem_row_sends_its_rating_and_vote_band(
    row_id: str, path: str, ceiling: str
) -> None:
    fake = FakeTMDB()

    cards(fake, row_id)

    params = fake.params_for(path)
    assert params["sort_by"] == "vote_average.desc"
    assert params["vote_average.gte"] == "7.0"
    assert params["vote_count.gte"] == "200"
    assert params["vote_count.lte"] == ceiling
    assert "without_genres" not in params


# --- the pick ---------------------------------------------------------------


def one_run() -> list[date]:
    n = len(PICK_POOL)
    first = date.fromordinal(date(2026, 6, 1).toordinal() // n * n)
    return [first + timedelta(days=i) for i in range(n)]


def test_the_pick_starts_at_every_pool_row_once_a_run() -> None:
    starts = [rows._pick_tries(day)[0] for day in one_run()]
    assert sorted(r.id for r in starts) == sorted(r.id for r in PICK_POOL)


def test_a_days_tries_are_three_different_rows() -> None:
    for day in one_run():
        assert len({r.id for r in rows._pick_tries(day)}) == rows.PICK_TRIES


def test_a_fallback_is_not_the_start_of_the_day_before_or_after() -> None:
    """A thin row would otherwise hand over the pick its caller sees a day
    either side."""
    run = one_run()
    for before, day, after in zip(run, run[1:], run[2:], strict=False):
        fallbacks = rows._pick_tries(day)[1:]
        assert rows._pick_tries(before)[0] not in fallbacks
        assert rows._pick_tries(after)[0] not in fallbacks


def test_the_pick_is_a_pool_row_under_its_own_id() -> None:
    fake = FakeTMDB()
    fake.pages("/discover/movie", *full_pool())
    now, tries = pick_day("movie")

    result = cards(fake, PICK_ID, now)

    assert result["id"] == tries[0].id
    assert result["heading"] == f"Today's pick: {tries[0].heading}"
    assert len(result["cards"]) == PAGE_SIZE


def test_the_pick_moves_past_a_thin_row() -> None:
    fake = FakeTMDB()
    fake.pages("/discover/movie", page(1, 2, 3, 4, 5))
    fake.pages("/discover/tv", page(*range(1, 7)))
    now, tries = pick_day("movie", "tv")

    result = cards(fake, PICK_ID, now)

    assert result["id"] == tries[1].id
    assert result["heading"] == f"Today's pick: {tries[1].heading}"
    assert len(result["cards"]) == 6


def test_the_pick_gives_up_after_three_rows() -> None:
    fake = FakeTMDB()
    fake.pages("/discover/movie", page(1, 2, 3, 4, 5))
    now, _ = pick_day("movie", "movie", "movie")

    result = cards(fake, PICK_ID, now)

    assert result == {
        "id": PICK_ID,
        "heading": "Today's pick",
        "cards": [],
        "total_results": 0,
    }
    assert fake.count("/discover/movie") == 3


def test_a_page_that_fails_fails_the_row(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tmdb, "_sleep", AsyncMock())
    fake = FakeTMDB()
    # Page 1 is read alone, so it takes the 200. Pages 2-5 are read together
    # and each is sent MAX_RETRIES + 1 times; a 500 for every one of those,
    # so the test does not depend on which page takes which.
    fake.queue(
        "/discover/movie",
        httpx2.Response(200, json=page(*range(1, 21), total_results=4000)),
        *[httpx2.Response(500) for _ in range(4 * (tmdb.MAX_RETRIES + 1))],
    )

    with pytest.raises(TMDBUnavailable):
        cards(fake, "comedy-movies")

    assert fake.count("/discover/movie") == 1 + 4 * (tmdb.MAX_RETRIES + 1)


def test_the_pick_does_not_move_past_a_row_that_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tmdb, "_sleep", AsyncMock())
    fake = FakeTMDB()
    fake.queue(
        "/discover/movie",
        *[httpx2.Response(500) for _ in range(tmdb.MAX_RETRIES + 1)],
    )
    # A second row tried would be answered: an emptied queue answers 200.
    fake.pages("/discover/tv", *full_pool())
    now, _ = pick_day("movie", "tv")

    with pytest.raises(TMDBUnavailable):
        cards(fake, PICK_ID, now)

    assert len(fake.requests) == tmdb.MAX_RETRIES + 1


# --- a row's page -----------------------------------------------------------


def row_page_of(
    fake: FakeTMDB,
    row_id: str,
    page_number: int,
    providers: list[int] | None = None,
    cache: RowCache | None = None,
    now: datetime = JUNE,
) -> rows.RowPage:
    return run(
        row_page(
            fake.client(),
            cache=cache or RowCache(),
            row_id=row_id,
            page=page_number,
            watch_region="US",
            watch_providers=[8, 9] if providers is None else providers,
            now=now,
        )
    )


def test_a_rows_page_is_in_the_rows_own_order_and_never_shuffled() -> None:
    fake = FakeTMDB()
    fake.ok("/discover/movie", page(*range(1, 21), total_results=18000))

    result = row_page_of(fake, "comedy-movies", 3)

    assert ids(result) == list(range(1, 21))
    assert result["page"] == 3
    assert result["total_pages"] == LAST_PAGE
    assert result["total_results"] == 18000
    params = fake.params_for("/discover/movie")
    assert params["page"] == "3"
    assert params["sort_by"] == "vote_count.desc"
    assert fake.count("/discover/movie") == 1


def test_a_rows_page_keeps_the_rows_vote_minimum() -> None:
    fake = FakeTMDB()

    row_page_of(fake, "critically-acclaimed-shows", 2)

    assert fake.params_for("/discover/tv")["vote_count.gte"] == "1000"


def test_a_rows_page_leaves_out_a_title_with_no_poster() -> None:
    fake = FakeTMDB()
    fake.ok(
        "/discover/movie",
        {"results": [raw_movie(1), raw_movie(2, poster=True)], "total_pages": 1},
    )

    assert ids(row_page_of(fake, "comedy-movies", 1)) == [2]


def test_every_row_in_the_table_builds_a_search_tmdb_accepts() -> None:
    """discover_page() refuses some pairs of arguments, such as a release
    window beside a year."""
    for row in ROWS:
        row_page_of(FakeTMDB(), row.id, 1)


def test_a_rows_page_does_not_take_the_pick() -> None:
    with pytest.raises(ValueError, match="the pick has no row of its own"):
        row_page_of(FakeTMDB(), PICK_ID, 1)


# --- the cache --------------------------------------------------------------


@pytest.mark.parametrize(
    ("row_id", "path", "requests"),
    [
        ("comedy-movies", "/discover/movie", rows.POOL_PAGES),
        ("newest-shows", "/discover/tv", 1),
    ],
)
def test_a_cached_row_makes_no_request(row_id: str, path: str, requests: int) -> None:
    fake = FakeTMDB()
    fake.pages(path, *full_pool())
    cache = RowCache()

    first = cards(fake, row_id, cache=cache)
    second = cards(fake, row_id, cache=cache)

    assert first == second
    assert fake.count(path) == requests


def test_the_pick_reads_the_cache() -> None:
    fake = FakeTMDB()
    fake.pages("/discover/movie", page(1, 2, 3, 4, 5))
    fake.pages("/discover/tv", page(*range(1, 7)))
    cache = RowCache()
    now, _ = pick_day("movie", "tv")

    first = cards(fake, PICK_ID, now, cache=cache)
    second = cards(fake, PICK_ID, now, cache=cache)

    assert first == second
    assert len(fake.requests) == 2


def test_the_order_of_services_does_not_change_the_key() -> None:
    fake = FakeTMDB()
    fake.pages("/discover/movie", page(1))
    cache = RowCache()

    cards(fake, "comedy-movies", providers=[9, 8], cache=cache)
    cards(fake, "comedy-movies", providers=[8, 9], cache=cache)

    assert fake.count("/discover/movie") == 1


def test_another_row_region_or_list_of_services_is_a_miss() -> None:
    fake = FakeTMDB()
    fake.pages("/discover/movie", page(1))
    cache = RowCache()

    cards(fake, "comedy-movies", cache=cache)
    cards(fake, "action-movies", cache=cache)
    cards(fake, "comedy-movies", region="GB", cache=cache)
    cards(fake, "comedy-movies", providers=[8], cache=cache)

    assert fake.count("/discover/movie") == 4


def test_a_row_is_fetched_again_after_the_ttl() -> None:
    fake = FakeTMDB()
    fake.pages("/discover/movie", *full_pool())
    cache = RowCache()

    first = cards(fake, "comedy-movies", JUNE, cache=cache)
    just_before = JUNE + rows.ROW_TTL - timedelta(seconds=1)
    cards(fake, "comedy-movies", just_before, cache=cache)
    assert fake.count("/discover/movie") == 5

    # Counted from the fetch, not from the last read.
    refetched = cards(fake, "comedy-movies", JUNE + rows.ROW_TTL, cache=cache)
    assert fake.count("/discover/movie") == 10
    # Still the same browse day, so the same shuffle.
    assert refetched == first


def test_a_new_browse_day_reshuffles_a_cached_row() -> None:
    fake = FakeTMDB()
    fake.pages("/discover/movie", *full_pool())
    cache = RowCache()
    before = datetime(2026, 6, 2, 9, 59, tzinfo=UTC)
    after = datetime(2026, 6, 2, 10, 0, tzinfo=UTC)

    first = cards(fake, "comedy-movies", before, cache=cache)
    second = cards(fake, "comedy-movies", after, cache=cache)

    assert ids(first) != ids(second)
    assert fake.count("/discover/movie") == 5


def test_a_new_browse_day_is_a_miss_for_a_row_with_a_window() -> None:
    fake = FakeTMDB()
    fake.pages("/discover/movie", page(1))
    cache = RowCache()
    before = datetime(2026, 6, 2, 9, 59, tzinfo=UTC)
    after = datetime(2026, 6, 2, 10, 0, tzinfo=UTC)

    cards(fake, "popular-new-movies", before, cache=cache)
    cards(fake, "popular-new-movies", after, cache=cache)

    windows = [
        p["primary_release_date.gte"] for p in fake.all_params_for("/discover/movie")
    ]
    assert windows == ["2026-03-02", "2026-03-03"]


def test_a_full_cache_drops_the_least_recently_used_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rows, "ROW_CACHE_MAX_ENTRIES", 2)
    fake = FakeTMDB()
    fake.pages("/discover/movie", page(1))
    cache = RowCache()

    cards(fake, "comedy-movies", cache=cache)
    cards(fake, "action-movies", cache=cache)
    cards(fake, "comedy-movies", cache=cache)
    cards(fake, "horror-movies", cache=cache)  # drops action-movies
    assert fake.count("/discover/movie") == 3

    cards(fake, "comedy-movies", cache=cache)
    assert fake.count("/discover/movie") == 3
    cards(fake, "action-movies", cache=cache)
    assert fake.count("/discover/movie") == 4


def test_concurrent_calls_for_a_cold_row_share_one_fetch() -> None:
    fake = FakeTMDB()
    fake.pages("/discover/movie", *full_pool())
    cache = RowCache()

    async def both() -> tuple[rows.RowCards, rows.RowCards]:
        return await asyncio.gather(
            cards_of(fake, "comedy-movies", cache=cache),
            cards_of(fake, "comedy-movies", cache=cache),
        )

    first, second = run(both())

    assert first == second
    assert fake.count("/discover/movie") == 5


def test_a_cancelled_caller_leaves_the_shared_fetch_running() -> None:
    fake = FakeTMDB()
    fake.pages("/discover/movie", page(1))
    cache = RowCache()

    async def cancel_the_first() -> rows.RowCards:
        first = asyncio.create_task(cards_of(fake, "comedy-movies", cache=cache))
        second = asyncio.create_task(cards_of(fake, "comedy-movies", cache=cache))
        while not cache._pending:
            await asyncio.sleep(0)
        first.cancel()
        result = await second
        assert first.cancelled()
        return result

    # The timeout ends the loop above if no fetch is ever pending.
    assert ids(run(asyncio.wait_for(cancel_the_first(), timeout=2))) == [1]
    assert fake.count("/discover/movie") == 1


def test_a_failed_fetch_fails_every_caller_and_is_not_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tmdb, "_sleep", AsyncMock())
    fake = FakeTMDB()
    fake.queue(
        "/discover/movie",
        *[httpx2.Response(500) for _ in range(tmdb.MAX_RETRIES + 1)],
        httpx2.Response(200, json=page(1)),
    )
    cache = RowCache()

    async def both() -> list[rows.RowCards | BaseException]:
        results = await asyncio.gather(
            cards_of(fake, "comedy-movies", cache=cache),
            cards_of(fake, "comedy-movies", cache=cache),
            return_exceptions=True,
        )
        return list(results)

    assert [type(r) for r in run(both())] == [TMDBUnavailable, TMDBUnavailable]
    assert fake.count("/discover/movie") == tmdb.MAX_RETRIES + 1

    assert ids(cards(fake, "comedy-movies", cache=cache)) == [1]


@pytest.mark.parametrize(
    ("pages", "shown", "requests"),
    [
        # The only title on page 2 has no poster.
        (
            [
                page(*range(1, 21), total_results=21),
                {"results": [raw_movie(21)], "total_pages": 2, "total_results": 21},
            ],
            PAGE_SIZE,
            2,
        ),
        ([page()], 0, 1),
    ],
)
def test_a_row_with_a_page_of_no_cards_is_cached(
    pages: list[dict[str, Any]], shown: int, requests: int
) -> None:
    fake = FakeTMDB()
    fake.pages("/discover/movie", *pages)
    cache = RowCache()

    for _ in range(2):
        assert len(ids(cards(fake, "comedy-movies", cache=cache))) == shown

    assert fake.count("/discover/movie") == requests


@pytest.mark.parametrize("bad_page", [1, 3])
def test_an_error_body_fails_the_row_and_is_not_cached(bad_page: int) -> None:
    broken = full_pool()
    broken[bad_page - 1] = {"success": False, "status_code": 11}
    failing, healthy = FakeTMDB(), FakeTMDB()
    failing.pages("/discover/movie", *broken)
    healthy.pages("/discover/movie", *full_pool())
    cache = RowCache()

    with pytest.raises(TMDBUnavailable):
        cards(failing, "comedy-movies", cache=cache)

    assert len(ids(cards(healthy, "comedy-movies", cache=cache))) == PAGE_SIZE


def test_an_expired_row_read_for_a_page_is_dropped_before_a_live_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rows, "ROW_CACHE_MAX_ENTRIES", 2)
    fake = FakeTMDB()
    fake.pages("/discover/movie", page(1))
    cache = RowCache()
    later = JUNE + rows.ROW_TTL

    cards(fake, "comedy-movies", JUNE, cache=cache)
    cards(fake, "action-movies", JUNE + timedelta(hours=3), cache=cache)
    row_page_of(fake, "comedy-movies", 1, cache=cache, now=later)
    cards(fake, "horror-movies", later, cache=cache)
    assert fake.count("/discover/movie") == 4

    cards(fake, "action-movies", later, cache=cache)
    assert fake.count("/discover/movie") == 4


@pytest.mark.parametrize("page_number", [0, -1])
def test_a_cached_row_still_refuses_a_page_below_one(page_number: int) -> None:
    fake = FakeTMDB()
    fake.pages("/discover/movie", *full_pool())
    cache = RowCache()
    cards(fake, "comedy-movies", cache=cache)

    with pytest.raises(ValueError, match="page must be between"):
        row_page_of(fake, "comedy-movies", page_number, cache=cache)


def test_a_rows_page_inside_a_cached_pool_makes_no_request() -> None:
    fake = FakeTMDB()
    fake.pages("/discover/movie", *full_pool())
    cache = RowCache()
    cards(fake, "comedy-movies", cache=cache)

    pages = [row_page_of(fake, "comedy-movies", n, cache=cache) for n in range(1, 6)]

    assert fake.count("/discover/movie") == 5
    # What TMDB would have answered, in its order.
    assert pages == [row_page_of(fake, "comedy-movies", n) for n in range(1, 6)]
    assert [i for p in pages for i in ids(p)] == list(range(1, 101))


def test_a_cached_page_caps_total_pages() -> None:
    fake = FakeTMDB()
    fake.pages(
        "/discover/movie",
        *[page(i, total_results=18000) for i in range(1, 6)],
    )
    cache = RowCache()
    cards(fake, "comedy-movies", cache=cache)

    result = row_page_of(fake, "comedy-movies", 1, cache=cache)

    assert result["total_pages"] == LAST_PAGE
    assert fake.count("/discover/movie") == 5


def test_a_rows_page_outside_the_pool_is_fetched_every_time() -> None:
    fake = FakeTMDB()
    fake.pages("/discover/movie", *full_pool(), page(200, total_results=4000))
    cache = RowCache()
    cards(fake, "comedy-movies", cache=cache)

    for _ in range(2):
        assert ids(row_page_of(fake, "comedy-movies", 6, cache=cache)) == [200]

    assert fake.count("/discover/movie") == 5 + 2


def test_a_rows_page_is_not_kept_when_the_row_is_not_cached() -> None:
    fake = FakeTMDB()
    fake.pages("/discover/movie", *full_pool())
    cache = RowCache()

    row_page_of(fake, "comedy-movies", 1, cache=cache)
    row_page_of(fake, "comedy-movies", 1, cache=cache)

    assert fake.count("/discover/movie") == 2


# --- no services, and ids nobody declared -----------------------------------


@pytest.mark.parametrize("row_id", ["comedy-movies", PICK_ID])
def test_no_providers_is_an_empty_row_and_no_request(row_id: str) -> None:
    fake = FakeTMDB()

    result = cards(fake, row_id, providers=[])

    assert result["id"] == row_id
    assert result["cards"] == []
    assert result["total_results"] == 0
    assert fake.requests == []


def test_no_providers_is_an_empty_page_and_no_request() -> None:
    fake = FakeTMDB()

    result = row_page_of(fake, "comedy-movies", 2, providers=[])

    assert result == {"cards": [], "page": 2, "total_pages": 0, "total_results": 0}
    assert fake.requests == []


def test_an_unknown_row_id_raises() -> None:
    with pytest.raises(ValueError, match="unknown row id"):
        cards(FakeTMDB(), "no-such-row")


def test_the_request_models_know_the_table() -> None:
    RowCardsRequest(row_id="comedy-movies", watch_region="US")
    RowCardsRequest(row_id=PICK_ID, watch_region="US")
    RowCardsRequest(row_id="drama-movies", watch_region="US")
    RowPageRequest(row_id="drama-movies", page=1, watch_region="US")

    with pytest.raises(ValidationError):
        RowCardsRequest(row_id="no-such-row", watch_region="US")
    with pytest.raises(ValidationError):
        RowPageRequest(row_id="no-such-row", page=1, watch_region="US")
    with pytest.raises(ValidationError):
        RowPageRequest(row_id=PICK_ID, page=1, watch_region="US")


@pytest.mark.parametrize("page_number", [0, LAST_PAGE + 1])
def test_the_page_request_caps_its_page(page_number: int) -> None:
    with pytest.raises(ValidationError):
        RowPageRequest(row_id="comedy-movies", page=page_number, watch_region="US")


@pytest.mark.parametrize("region", ["usa", "us", ""])
def test_the_request_models_reject_a_malformed_region(region: str) -> None:
    with pytest.raises(ValidationError, match="watch_region"):
        RowCardsRequest(row_id="comedy-movies", watch_region=region)
    with pytest.raises(ValidationError, match="watch_region"):
        RowPageRequest(row_id="comedy-movies", page=1, watch_region=region)


def test_the_request_models_reject_a_field_they_do_not_know() -> None:
    with pytest.raises(ValidationError):
        RowCardsRequest.model_validate(
            {"row_id": "comedy-movies", "watch_region": "US", "genres": ["horror"]}
        )
    with pytest.raises(ValidationError):
        RowPageRequest.model_validate(
            {
                "row_id": "comedy-movies",
                "page": 1,
                "watch_region": "US",
                "min_vote_count": 0,
            }
        )
