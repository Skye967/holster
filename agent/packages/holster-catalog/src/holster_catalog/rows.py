"""The browse page's rows: a fixed table of searches, and what each returns.

A row is a search written here, in code. A caller names one by id and never
sends a search, so a row's vote minimum and how many TMDB requests it costs
are not a caller's to set (``../CLAUDE.md``: "A browse row is a search written
in code"). No model is involved.

- **Slim cards.** A row returns only what the discover call already carries:
  poster, title, year and rating. No per-title lookup, so a shuffled row
  costs up to ``POOL_PAGES`` requests, and the pick up to ``PICK_TRIES`` rows'
  worth, where a page of enriched picks costs about two per title. A title
  with no poster is left out, since a card is its poster.
- **The browse day.** Every date here comes from ``browse_day()``: the
  shuffle's seed, the pick, a season and a release window.
- **No row is cached.** Nothing fetched for one call is kept for the next.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Annotated, TypedDict

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator

from holster_catalog.tmdb import (
    LAST_PAGE,
    PAGE_SIZE,
    DiscoverPage,
    DiscoverSort,
    MediaType,
    Title,
    TMDBClient,
    _validate_region,
    gather_all,
)

# The browse day turns over at 10:00 UTC, not midnight: midnight UTC is early
# evening in New York, and the rows would change in the middle of an evening.
BROWSE_DAY_OFFSET = timedelta(hours=10)

# How many pages of a shuffled row are read before shuffling: its first 100
# titles by vote count.
POOL_PAGES = 5

# Below this a row cannot fill a screen, so a caller should not show it. Here
# it only decides when the pick moves on to its next row.
MIN_ROW_CARDS = 6

# How many pool rows the pick tries before it comes back empty.
PICK_TRIES = 3

PICK_ID = "todays-pick"
PICK_HEADING = "Today's pick"

# "Popular new" reads this many days back. The number is the row's own: a row
# never widens, where a chat search widens a thin "new" window.
POPULAR_NEW_DAYS = 91

# The rating sort's own floors (tmdb.MIN_VOTE_COUNT_TOP_RATED, 50 and 100) are
# set low so a narrow chat request still fills. A row is the whole catalog of
# the user's services, and at a few hundred votes a quarter of its first 20
# were recent releases few people had rated.
ACCLAIMED_MIN_VOTES = 1000


@dataclass(frozen=True)
class Row:
    """One row: its heading and the search behind it. The search fields are
    passed to discover_page() under the same names, except recent_days, which
    becomes its released_since."""

    id: str
    heading: str
    media_type: MediaType
    genres: tuple[str, ...] = ()
    without_genres: tuple[str, ...] = ()
    # TMDB keyword ids, not names: a name is looked up by text search, and a
    # lookup that came back empty or with another keyword first would change
    # what the row is.
    keyword_ids: tuple[int, ...] = ()
    release_year_gte: int | None = None
    release_year_lte: int | None = None
    # A release window this many days back from the browse day.
    recent_days: int | None = None
    sort_by: DiscoverSort = "vote_count.desc"
    min_vote_count: int | None = None
    # A row whose heading promises an order ("Newest", "Critically acclaimed")
    # is not shuffled.
    shuffled: bool = False
    # (month, day) of the first and last browse day the row is listed, both
    # included. It cannot run past 31 December into January.
    season: tuple[tuple[int, int], tuple[int, int]] | None = None


# The page's rows, in page order. The pick comes last and is not in this table.
ROWS: tuple[Row, ...] = (
    Row(
        "popular-new-movies",
        "Popular new movies",
        "movie",
        recent_days=POPULAR_NEW_DAYS,
    ),
    Row("popular-new-shows", "Popular new shows", "tv", recent_days=POPULAR_NEW_DAYS),
    Row(
        "holiday-movies",
        "Holiday movies",
        "movie",
        # TMDB's "christmas", from /search/keyword, 2026-12.
        keyword_ids=(207317,),
        shuffled=True,
        season=((11, 20), (12, 26)),
    ),
    Row("comedy-movies", "Comedy movies", "movie", genres=("comedy",), shuffled=True),
    Row("drama-shows", "Drama shows", "tv", genres=("drama",), shuffled=True),
    Row("action-movies", "Action movies", "movie", genres=("action",), shuffled=True),
    Row("crime-shows", "Crime shows", "tv", genres=("crime",), shuffled=True),
    Row(
        "critically-acclaimed-movies",
        "Critically acclaimed movies",
        "movie",
        without_genres=("documentary",),
        sort_by="vote_average.desc",
        min_vote_count=ACCLAIMED_MIN_VOTES,
    ),
    Row("comedy-shows", "Comedy shows", "tv", genres=("comedy",), shuffled=True),
    Row("horror-movies", "Horror movies", "movie", genres=("horror",), shuffled=True),
    Row(
        "critically-acclaimed-shows",
        "Critically acclaimed shows",
        "tv",
        sort_by="vote_average.desc",
        min_vote_count=ACCLAIMED_MIN_VOTES,
    ),
    Row(
        "family-movie-night",
        "Family movie night",
        "movie",
        genres=("family",),
        shuffled=True,
    ),
    Row(
        "documentary-series",
        "Documentary series",
        "tv",
        genres=("documentary",),
        shuffled=True,
    ),
    Row(
        "90s-throwback-movies",
        "90s throwback movies",
        "movie",
        release_year_gte=1990,
        release_year_lte=1999,
        shuffled=True,
    ),
    Row("newest-shows", "Newest shows", "tv", sort_by="newest"),
    Row(
        "sci-fi-movies",
        "Sci-fi movies",
        "movie",
        genres=("science fiction",),
        shuffled=True,
    ),
)

# The rows the pick chooses from. None of them is on the page in its own right.
PICK_POOL: tuple[Row, ...] = (
    Row("newest-movies", "Newest movies", "movie", sort_by="newest"),
    Row("drama-movies", "Drama movies", "movie", genres=("drama",), shuffled=True),
    Row(
        "thriller-movies",
        "Thriller movies",
        "movie",
        genres=("thriller",),
        shuffled=True,
    ),
    Row(
        "80s-classic-movies",
        "80s classic movies",
        "movie",
        release_year_gte=1980,
        release_year_lte=1989,
        shuffled=True,
    ),
    Row(
        "documentary-movies",
        "Documentary movies",
        "movie",
        genres=("documentary",),
        shuffled=True,
    ),
    Row(
        "western-movies",
        "Western movies",
        "movie",
        genres=("western",),
        shuffled=True,
    ),
    Row("war-movies", "War movies", "movie", genres=("war",), shuffled=True),
    Row("music-movies", "Music movies", "movie", genres=("music",), shuffled=True),
    Row(
        "history-movies",
        "History movies",
        "movie",
        genres=("history",),
        shuffled=True,
    ),
    Row(
        "action-shows",
        "Action shows",
        "tv",
        genres=("action & adventure",),
        shuffled=True,
    ),
    Row(
        "sci-fi-shows",
        "Sci-fi shows",
        "tv",
        genres=("sci-fi & fantasy",),
        shuffled=True,
    ),
    Row("reality-shows", "Reality shows", "tv", genres=("reality",), shuffled=True),
    Row("family-shows", "Family shows", "tv", genres=("family",), shuffled=True),
    Row(
        "90s-throwback-shows",
        "90s throwback shows",
        "tv",
        release_year_gte=1990,
        release_year_lte=1999,
        shuffled=True,
    ),
)

_BY_ID = {row.id: row for row in ROWS + PICK_POOL}


class RowEntry(TypedDict):
    id: str
    heading: str


class RowCard(TypedDict):
    tmdb_id: int
    media_type: MediaType
    title: str
    year: int | None
    poster_url: str
    vote_average: float


class RowCards(TypedDict):
    # The row the cards came from. For the pick that is the pool row chosen,
    # whose id is what row_page() takes.
    id: str
    heading: str
    cards: list[RowCard]
    # TMDB's count for the whole search, poster-less titles included.
    total_results: int


class RowPage(TypedDict):
    cards: list[RowCard]
    page: int
    total_pages: int
    total_results: int


def _row(row_id: str) -> Row:
    if row_id == PICK_ID:
        raise ValueError("the pick has no row of its own; use the id its cards carry")
    try:
        return _BY_ID[row_id]
    except KeyError:
        raise ValueError(f"unknown row id {row_id!r}") from None


def _checked_region(region: str) -> str:
    _validate_region(region)
    return region


class _RowRequest(BaseModel):
    """What both row request bodies carry besides their row id. A malformed
    region fails here, as a 422, rather than inside discover_page() as a 500."""

    model_config = ConfigDict(extra="forbid")

    watch_region: Annotated[str, AfterValidator(_checked_region)]
    watch_providers: list[int] = Field(default_factory=list)


class RowCardsRequest(_RowRequest):
    """POST /rows/cards' request body. row_id is a row's or the pick's."""

    row_id: str

    @field_validator("row_id")
    @classmethod
    def _known_row(cls, value: str) -> str:
        if value != PICK_ID:
            _row(value)
        return value


class RowPageRequest(_RowRequest):
    """POST /rows/page's request body. row_id is a row's own, never the pick's:
    the pick's cards arrive with the id of the row they came from."""

    row_id: str
    page: int = Field(ge=1, le=LAST_PAGE)

    @field_validator("row_id")
    @classmethod
    def _known_row(cls, value: str) -> str:
        _row(value)
        return value


def browse_day(now: datetime) -> date:
    """The day the browse page is on at ``now``: the UTC date, BROWSE_DAY_OFFSET
    behind. ``now`` must carry a timezone, since a naive one would be read as
    the machine's local time."""
    if now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    return (now.astimezone(UTC) - BROWSE_DAY_OFFSET).date()


def _in_season(row: Row, day: date) -> bool:
    if row.season is None:
        return True
    start, end = row.season
    return start <= (day.month, day.day) <= end


def row_list(now: datetime) -> list[RowEntry]:
    """The page's rows for the browse day, in order: ROWS without any row out
    of season, then the pick under PICK_ID. The pick's heading here is the
    plain one; which pool row it is depends on the caller's services, so it
    arrives with row_cards()."""
    day = browse_day(now)
    entries = [
        RowEntry(id=row.id, heading=row.heading) for row in ROWS if _in_season(row, day)
    ]
    return [*entries, RowEntry(id=PICK_ID, heading=PICK_HEADING)]


async def _discover(
    client: TMDBClient,
    row: Row,
    day: date,
    watch_region: str,
    watch_providers: list[int],
    page: int,
) -> DiscoverPage:
    """One page of a row's search, in the row's own order."""
    return await client.discover_page(
        media_type=row.media_type,
        watch_region=watch_region,
        watch_providers=watch_providers,
        keyword_ids=list(row.keyword_ids) or None,
        genres=list(row.genres) or None,
        without_genres=list(row.without_genres) or None,
        release_year_gte=row.release_year_gte,
        release_year_lte=row.release_year_lte,
        released_since=(
            None if row.recent_days is None else day - timedelta(days=row.recent_days)
        ),
        sort_by=row.sort_by,
        min_vote_count=row.min_vote_count,
        page=page,
    )


def _slim(titles: list[Title]) -> list[RowCard]:
    """Cards for the titles that have a poster, each title once: a pool's
    pages are separate requests, so a title whose place changes between them
    can be on two."""
    cards: dict[int, RowCard] = {}
    for title in titles:
        if title["poster_url"] is None:
            continue
        cards.setdefault(
            title["tmdb_id"],
            RowCard(
                tmdb_id=title["tmdb_id"],
                media_type=title["media_type"],
                title=title["title"],
                year=title["year"],
                poster_url=title["poster_url"],
                vote_average=title["vote_average"],
            ),
        )
    return list(cards.values())


async def _cards(
    client: TMDBClient,
    row: Row,
    day: date,
    watch_region: str,
    watch_providers: list[int],
) -> tuple[list[RowCard], int]:
    """A row's cards for the day, and TMDB's count for its whole search.

    A shuffled row reads its first POOL_PAGES pages, shuffles them and keeps
    PAGE_SIZE. Page 1 is read alone because it carries total_pages; the rest
    of the pool is then read together, so no page past the last is asked for.
    A row of more than one page pays for that with a second round trip.

    The shuffle is seeded on the browse day and the row id, so two callers
    with the same region and services get the same cards for as long as TMDB
    returns the same pool. A page that fails fails the row: a pool short of a
    page would shuffle into cards other callers with the same services do not
    get."""
    first = await _discover(client, row, day, watch_region, watch_providers, 1)
    titles = first["results"]
    if not row.shuffled:
        return _slim(titles), first["total_results"]
    rest = await gather_all(
        *(
            _discover(client, row, day, watch_region, watch_providers, page)
            for page in range(2, min(POOL_PAGES, first["total_pages"]) + 1)
        )
    )
    titles = [*titles, *(t for found in rest for t in found["results"])]
    cards = _slim(titles)
    random.Random(f"{day.isoformat()}:{row.id}").shuffle(cards)
    return cards[:PAGE_SIZE], first["total_results"]


def _pick_tries(day: date) -> list[Row]:
    """The pool rows the pick tries on this browse day, in order.

    Each run of len(PICK_POOL) days puts the pool in an order shuffled for
    that run. A day starts at its own place in that order, so every row
    starts once a run, and falls back to the rows a third and two thirds of
    a run further on. The fallback is not the next row in the table or in
    the run's order: a caller whose services are thin on one row would get
    its table neighbour every time, a run of thin neighbours (the niche
    genres sit together) would hide the pick where other rows could fill it,
    and the next row in the run's order is the next day's start, so the same
    pick two days running. A row can still be the pick twice within a few
    days where one run ends and the next begins."""
    run, place = divmod(day.toordinal(), len(PICK_POOL))
    order = list(PICK_POOL)
    random.Random(run).shuffle(order)
    step = len(PICK_POOL) // PICK_TRIES
    return [order[(place + i * step) % len(PICK_POOL)] for i in range(PICK_TRIES)]


async def row_cards(
    client: TMDBClient,
    *,
    row_id: str,
    watch_region: str,
    watch_providers: list[int],
    now: datetime,
) -> RowCards:
    """A row's cards for the browse day at ``now``: up to PAGE_SIZE, shuffled
    if the row is. A row out of season still answers; row_list() is what
    leaves it off the page.

    PICK_ID answers with one of PICK_POOL instead. The browse day picks
    PICK_TRIES pool rows to try, the same for every caller (_pick_tries), and
    the first of them with MIN_ROW_CARDS or more cards on the caller's
    services is returned under its own id, headed "Today's pick: <heading>".
    If none has, the pick comes back empty under PICK_ID. The rows are tried
    one after another, not together: most days the first row has enough, and
    trying them together would spend PICK_TRIES rows' requests on every call.
    The worst day costs PICK_TRIES rows' in sequence, and nothing here puts a
    deadline over that: each request has only tmdb's own timeout and retries,
    as in results_page().

    No providers is an empty row rather than discover_page()'s ValueError, as
    in results_page(). An unknown row id raises ValueError. A TMDB failure
    raises, and the pick does not move past a row that failed."""
    row = None if row_id == PICK_ID else _row(row_id)
    empty = RowCards(
        id=row_id,
        heading=PICK_HEADING if row is None else row.heading,
        cards=[],
        total_results=0,
    )
    if not watch_providers:
        return empty
    day = browse_day(now)
    if row is not None:
        cards, total = await _cards(client, row, day, watch_region, watch_providers)
        return RowCards(
            id=row.id, heading=row.heading, cards=cards, total_results=total
        )
    for tried in _pick_tries(day):
        cards, total = await _cards(client, tried, day, watch_region, watch_providers)
        if len(cards) >= MIN_ROW_CARDS:
            return RowCards(
                id=tried.id,
                heading=f"{PICK_HEADING}: {tried.heading}",
                cards=cards,
                total_results=total,
            )
    return empty


async def row_page(
    client: TMDBClient,
    *,
    row_id: str,
    page: int,
    watch_region: str,
    watch_providers: list[int],
    now: datetime,
) -> RowPage:
    """One page of a row's whole list, in the row's own order and never
    shuffled. A page holds fewer than PAGE_SIZE cards when a title on it has
    no poster; total_results is TMDB's count and includes those. total_pages
    stops at LAST_PAGE, the last page that can be asked for.

    ``row_id`` is a row's own, not PICK_ID. No providers is an empty page. An
    unknown row id raises ValueError, and a TMDB failure raises."""
    row = _row(row_id)
    if not watch_providers:
        return RowPage(cards=[], page=page, total_pages=0, total_results=0)
    found = await _discover(
        client, row, browse_day(now), watch_region, watch_providers, page
    )
    return RowPage(
        cards=_slim(found["results"]),
        page=page,
        total_pages=min(found["total_pages"], LAST_PAGE),
        total_results=found["total_results"],
    )
