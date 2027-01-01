"""The browse page's rows: a fixed table of searches, and what each returns.

A row is a search written here, in code. A caller names one by id and never
sends a search, so a row's vote minimum and how many TMDB requests it costs
are not a caller's to set (``../CLAUDE.md``: "A browse row is a search written
in code"). No model is involved.

- **Sides.** The page has three: Mix, Movies and TV shows (``SIDES``). A row
  is written once, in ``ROWS``, and a side lists it by id with the heading it
  shows there. So a row one side shares with another is one search and one
  cache entry, whichever side asked for it.
- **Slim cards.** A row returns only what the discover call already carries:
  poster, title, year and rating. No per-title lookup, so a shuffled row that
  is not cached costs up to ``POOL_PAGES`` requests, and the pick up to
  ``PICK_TRIES`` rows' worth, where a page of enriched picks costs one more
  per title. A title with no poster is left out, since a card is its poster.
- **The browse day.** Every date here comes from ``browse_day()``: a
  shuffled row's order, the pick, a season and a release window.
- **What a row fetched is cached, not what it showed.** ``RowCache`` keeps a
  row's pages for ``ROW_TTL``, shared by every caller with the same region and
  services. The shuffle runs on them afterwards, so a new browse day reorders
  a shuffled row without fetching it again. A row with a release window is
  fetched again, since the day is part of its search.
"""

from __future__ import annotations

import asyncio
import hashlib
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Annotated, Literal, TypedDict

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator

from holster_catalog.tmdb import (
    LAST_PAGE,
    PAGE_SIZE,
    DiscoverPage,
    DiscoverSort,
    MediaType,
    OriginalLanguage,
    Title,
    TMDBClient,
    _checked_region,
    _recall,
    _remember,
    gather_all,
)

# The browse day turns over at 10:00 UTC, not midnight: midnight UTC is early
# evening in New York, and the rows would change in the middle of an evening.
BROWSE_DAY_OFFSET = timedelta(hours=10)

# How many pages of a shuffled row are read before shuffling: its first 100
# titles in the row's own order.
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

# The hidden gem rows: well rated, by enough people to trust the rating, and
# too few to be famous. Each row's ceiling is in the table. Measured in
# December 2026 on six large US services, these matched 1,235 movies and
# 1,014 shows, and a 100-vote minimum let clips and specials into the shows
# row.
HIDDEN_GEM_MIN_RATING = 7.0
HIDDEN_GEM_MIN_VOTES = 200

# How long a fetched row is served before it is fetched again. TMDBClient's
# person and keyword caches never expire, and hold no list results. A row is
# a list, and which titles a service carries changes.
ROW_TTL = timedelta(hours=6)

# The most rows a RowCache holds, least recently used dropped first. A guest
# sends their own list of services, so without a bound the keys have no limit.
# A full pool of 100 cards measures about 50 KB, so a full cache is at most about 50 MB.
# A side loaded in full uses 16 to 19 entries, the pick's tries included, and
# all three about 35, since a row shared between sides is one entry: so the
# cache holds the rows of about 28 different lists of services.
ROW_CACHE_MAX_ENTRIES = 1000


@dataclass(frozen=True)
class Row:
    """One row: its heading and the search behind it. The heading is the long one,
    as Mix shows it: row_cards() answers with it, and the pick's heading ends
    with it. The search fields are passed to discover_page() under the same
    names, except recent_days, which becomes its released_since."""

    id: str
    heading: str
    media_type: MediaType
    genres: tuple[str, ...] = ()
    without_genres: tuple[str, ...] = ()
    original_languages: tuple[OriginalLanguage, ...] = ()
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
    max_vote_count: int | None = None
    min_vote_average: float | None = None
    # A row whose heading promises an order ("Newest", "Critically acclaimed")
    # is not shuffled.
    shuffled: bool = False
    # (month, day) of the first and last browse day the row is listed, both
    # included. It cannot run past 31 December into January.
    season: tuple[tuple[int, int], tuple[int, int]] | None = None


# Every row, once. Which side lists a row, and where, is SIDES'; the pick is
# not in this table. The order is not the page's. Among rows not on Mix it is
# the pick's: PICK_POOL keeps this order, and _pick_tries() shuffles the pool
# from it, so moving one of those rows changes which rows the pick tries.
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
        "hidden-gem-movies",
        "Hidden gem movies",
        "movie",
        sort_by="vote_average.desc",
        min_vote_count=HIDDEN_GEM_MIN_VOTES,
        max_vote_count=2000,
        min_vote_average=HIDDEN_GEM_MIN_RATING,
        shuffled=True,
    ),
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
    Row(
        "korean-dramas",
        "Korean dramas",
        "tv",
        genres=("drama",),
        original_languages=("ko",),
        shuffled=True,
    ),
    Row(
        "anime-series",
        "Anime series",
        "tv",
        genres=("animation",),
        original_languages=("ja",),
        shuffled=True,
    ),
    # A list because TMDB has no "any language but English" filter.
    Row(
        "world-cinema",
        "World cinema",
        "movie",
        original_languages=("fr", "es", "de", "it", "ja", "ko", "zh", "hi", "pt", "sv"),
        shuffled=True,
    ),
    Row(
        "sci-fi-movies",
        "Sci-fi movies",
        "movie",
        genres=("science fiction",),
        shuffled=True,
    ),
    Row(
        "hidden-gem-shows",
        "Hidden gem shows",
        "tv",
        sort_by="vote_average.desc",
        min_vote_count=HIDDEN_GEM_MIN_VOTES,
        max_vote_count=1000,
        min_vote_average=HIDDEN_GEM_MIN_RATING,
        shuffled=True,
    ),
    # Both genres: discover_page() joins them with a comma, which TMDB reads as
    # "and".
    Row(
        "rom-coms",
        "Rom-coms",
        "movie",
        genres=("romance", "comedy"),
        shuffled=True,
    ),
    Row(
        "2000s-movies",
        "2000s movies",
        "movie",
        release_year_gte=2000,
        release_year_lte=2009,
        shuffled=True,
    ),
    Row("mystery-shows", "Mystery shows", "tv", genres=("mystery",), shuffled=True),
    Row(
        "true-stories",
        "True stories",
        "movie",
        # TMDB's "based on true story", from /search/keyword, 2026-12.
        keyword_ids=(9672,),
        shuffled=True,
    ),
    # Comedies about a group of friends. TMDB has no such genre, so keyword_ids
    # are TMDB's "group of friends", "friendship", "friends", "roommates",
    # "roommate", "female friendship", "male friendship" and "best friends", from
    # /search/keyword, 2026-12. A show with any without_genres genre is left out,
    # so drama stays in, or Girls and Broad City go.
    Row(
        "the-friend-group",
        "The friend group",
        "tv",
        genres=("comedy",),
        without_genres=(
            "animation",
            "kids",
            "family",
            "mystery",
            "crime",
            "sci-fi & fantasy",
        ),
        original_languages=("en",),
        keyword_ids=(155939, 6054, 9713, 1253, 347903, 5248, 3230, 295959),
        shuffled=True,
    ),
)

_BY_ID = {row.id: row for row in ROWS}

BrowseSide = Literal["mix", "movies", "shows"]

# Each side's rows, in page order: a row's id and the heading it has on that
# side. Mix uses each row's own heading; Movies and TV shows give most rows a
# shorter one, since the side already says which. Only Mix ends with the pick,
# which row_list() adds and which is not listed here.
SIDES: dict[BrowseSide, tuple[tuple[str, str], ...]] = {
    "mix": tuple(
        (row_id, _BY_ID[row_id].heading)
        for row_id in (
            "popular-new-movies",
            "popular-new-shows",
            "holiday-movies",
            "comedy-movies",
            "drama-shows",
            "action-movies",
            "crime-shows",
            "critically-acclaimed-movies",
            "comedy-shows",
            "hidden-gem-movies",
            "critically-acclaimed-shows",
            "rom-coms",
            "horror-movies",
            "documentary-series",
            "family-movie-night",
            "90s-throwback-movies",
        )
    ),
    "movies": (
        ("popular-new-movies", "Popular new"),
        ("comedy-movies", "Comedy"),
        ("holiday-movies", "Holiday"),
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
    ),
    "shows": (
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
    ),
}

# The rows the pick chooses from: every row not on Mix, since Mix is the one
# side with a pick and a row already on it would show twice. Putting a row on
# Mix or taking one off changes the pool, and so the pick on most days.
PICK_POOL: tuple[Row, ...] = tuple(
    row for row in ROWS if row.id not in {row_id for row_id, _ in SIDES["mix"]}
)


class RowEntry(TypedDict):
    id: str
    # The side's heading for the row, shorter on Movies and TV shows for most
    # rows.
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
    # The row's own, long heading, whichever side listed it. The pick's is
    # "Today's pick: " and the chosen row's, or plain "Today's pick" when it
    # found none.
    heading: str
    cards: list[RowCard]
    # TMDB's count for the whole search, poster-less titles included.
    total_results: int


class RowPage(TypedDict):
    cards: list[RowCard]
    page: int
    total_pages: int
    total_results: int


@dataclass(frozen=True)
class _Pool:
    """What one fetch of a row returned: the cards of each TMDB page it read,
    from page 1, in TMDB's order, and TMDB's totals for the whole search. A
    cached pool answers many calls, so its pages are tuples, and an answer is a
    new list built from them."""

    pages: tuple[tuple[RowCard, ...], ...]
    total_pages: int
    total_results: int


# Row id, region, sorted services, and the browse day for a row with a window.
type _PoolKey = tuple[str, str, tuple[int, ...], date | None]


def _pool_key(
    row: Row, day: date, watch_region: str, watch_providers: list[int]
) -> _PoolKey:
    """Services are sorted because TMDB matches any of them, whatever their
    order. The day is part of the key only where it is part of the search."""
    return (
        row.id,
        watch_region,
        tuple(sorted(set(watch_providers))),
        None if row.recent_days is None else day,
    )


class RowCache:
    """What rows fetched, each served for ROW_TTL, up to ROW_CACHE_MAX_ENTRIES
    of them. One instance per process, like TMDBClient, passed to row_cards()
    and row_page(). An entry's age is read from the ``now`` those two take. An
    expired one holds its memory until it is read again or is the least
    recently used of a full cache.

    The cards those two return are the cached ones, not copies. Changing one
    changes it for every caller the entry answers."""

    def __init__(self) -> None:
        self._pools: dict[_PoolKey, tuple[datetime, _Pool]] = {}
        # Fetches still running, so that callers of a cold key share one.
        self._pending: dict[_PoolKey, asyncio.Task[_Pool]] = {}

    def peek(self, key: _PoolKey, now: datetime) -> _Pool | None:
        """The key's pool if it is cached, without fetching one. An expired
        pool is dropped here rather than left as the most recently used."""
        if key not in self._pools:
            return None
        fetched_at, pool = _recall(self._pools, key)
        if now - fetched_at >= ROW_TTL:
            del self._pools[key]
            return None
        return pool

    async def get(
        self, key: _PoolKey, now: datetime, fetch: Callable[[], Awaitable[_Pool]]
    ) -> _Pool:
        """The key's pool, from ``fetch`` when it is not cached. A fetch that
        raises is not cached, and raises for every caller waiting on it."""
        if (pool := self.peek(key, now)) is not None:
            return pool
        task = self._pending.get(key)
        if task is None:
            task = asyncio.create_task(self._fill(key, now, fetch))
            self._pending[key] = task
        # Cancelling a caller that awaits a task cancels the task, and with it
        # the other callers' fetch. shield() stops that.
        return await asyncio.shield(task)

    async def _fill(
        self, key: _PoolKey, now: datetime, fetch: Callable[[], Awaitable[_Pool]]
    ) -> _Pool:
        try:
            pool = await fetch()
        finally:
            del self._pending[key]
        _remember(self._pools, key, (now, pool), ROW_CACHE_MAX_ENTRIES)
        return pool


def _row(row_id: str) -> Row:
    if row_id == PICK_ID:
        raise ValueError("the pick has no row of its own; use the id its cards carry")
    try:
        return _BY_ID[row_id]
    except KeyError:
        raise ValueError(f"unknown row id {row_id!r}") from None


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


def row_list(now: datetime, side: BrowseSide = "mix") -> list[RowEntry]:
    """One side's rows for the browse day, in order: its SIDES entry without
    any row out of season, and on Mix then the pick under PICK_ID. The pick's
    heading here is the plain one; which pool row it is depends on the
    caller's services, so it arrives with row_cards()."""
    day = browse_day(now)
    entries = [
        RowEntry(id=row_id, heading=heading)
        for row_id, heading in SIDES[side]
        if _in_season(_BY_ID[row_id], day)
    ]
    if side != "mix":
        return entries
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
        original_languages=list(row.original_languages) or None,
        release_year_gte=row.release_year_gte,
        release_year_lte=row.release_year_lte,
        released_since=(
            None if row.recent_days is None else day - timedelta(days=row.recent_days)
        ),
        sort_by=row.sort_by,
        min_vote_count=row.min_vote_count,
        max_vote_count=row.max_vote_count,
        min_vote_average=row.min_vote_average,
        page=page,
    )


def _slim(titles: list[Title]) -> list[RowCard]:
    """Cards for the titles that have a poster."""
    return [
        RowCard(
            tmdb_id=title["tmdb_id"],
            media_type=title["media_type"],
            title=title["title"],
            year=title["year"],
            poster_url=title["poster_url"],
            vote_average=title["vote_average"],
        )
        for title in titles
        if title["poster_url"] is not None
    ]


async def _fetch_pool(
    client: TMDBClient,
    row: Row,
    day: date,
    watch_region: str,
    watch_providers: list[int],
) -> _Pool:
    """A shuffled row's first POOL_PAGES pages, or a fixed-order row's page 1.

    Page 1 is read alone because it carries total_pages; the rest of the pool
    is then read together, so no page past the last is asked for. A shuffled
    row of more than one page pays for that with a second round trip. A page
    that fails fails the pool: one short of a page would shuffle into
    different cards."""
    first = await _discover(client, row, day, watch_region, watch_providers, 1)
    last = min(POOL_PAGES, first["total_pages"]) if row.shuffled else 1
    rest = await gather_all(
        *(
            _discover(client, row, day, watch_region, watch_providers, page)
            for page in range(2, last + 1)
        )
    )
    return _Pool(
        pages=tuple(tuple(_slim(found["results"])) for found in [first, *rest]),
        total_pages=first["total_pages"],
        total_results=first["total_results"],
    )


async def _cards(
    client: TMDBClient,
    cache: RowCache,
    row: Row,
    now: datetime,
    watch_region: str,
    watch_providers: list[int],
) -> tuple[list[RowCard], int]:
    """A row's cards for the browse day at ``now``, and TMDB's count for its
    whole search.

    A shuffled row is ordered by a hash of the browse day, the row id and
    each title's id, so two callers with the same region and services get
    the same cards."""
    day = browse_day(now)
    pool = await cache.get(
        _pool_key(row, day, watch_region, watch_providers),
        now,
        lambda: _fetch_pool(client, row, day, watch_region, watch_providers),
    )
    # By id, so each title is shown once: a pool's pages are separate requests,
    # and a title whose place changes between them can be on two.
    cards = list({c["tmdb_id"]: c for page in pool.pages for c in page}.values())
    if row.shuffled:
        # Ordered by a hash of the day, the row and the title, not shuffled
        # in place: each title's place then depends on nothing else. TMDB
        # documents no order for ties, and a row sorted by rating has them,
        # so a fetch can return the pool in another order or with a tied
        # title in or out. Every other title keeps its order either way, and
        # each title in or out changes at most one card.
        cards.sort(
            key=lambda c: hashlib.sha256(
                f"{day.isoformat()}:{row.id}:{c['tmdb_id']}".encode()
            ).digest()
        )
    return cards[:PAGE_SIZE], pool.total_results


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
    cache: RowCache,
    row_id: str,
    watch_region: str,
    watch_providers: list[int],
    now: datetime,
) -> RowCards:
    """A row's cards for the browse day at ``now``: up to PAGE_SIZE, shuffled
    if the row is. They come from ``cache`` when it holds the row, and what is
    fetched goes into it. A row out of season still answers; row_list() is
    what leaves it off the page.

    PICK_ID answers with one of PICK_POOL instead. The browse day picks
    PICK_TRIES pool rows to try, the same for every caller (_pick_tries), and
    the first of them with MIN_ROW_CARDS or more cards on the caller's
    services is returned under its own id, headed "Today's pick: <heading>".
    If none has, the pick comes back empty under PICK_ID. The rows are tried
    one after another, not together: most days the first row has enough, and
    trying them together would spend PICK_TRIES rows' requests where one's do.
    The worst day costs PICK_TRIES rows' in sequence when none is cached, and
    nothing here puts a deadline over that: each request has only tmdb's own
    timeout and retries, as in results_page().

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
    if row is not None:
        cards, total = await _cards(
            client, cache, row, now, watch_region, watch_providers
        )
        return RowCards(
            id=row.id, heading=row.heading, cards=cards, total_results=total
        )
    for tried in _pick_tries(browse_day(now)):
        cards, total = await _cards(
            client, cache, tried, now, watch_region, watch_providers
        )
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
    cache: RowCache,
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

    A page row_cards() already fetched into ``cache`` is answered from there.
    Any other is fetched and not kept. So a cached page can be up to ROW_TTL
    older than the fetched one after it, and a title whose place changed in
    between can be on both or on neither. On a row sorted by rating that can
    happen between two fresh pages too, since TMDB documents no order for
    ties.

    ``row_id`` is a row's own, not PICK_ID. No providers is an empty page. An
    unknown row id raises ValueError, and a TMDB failure raises."""
    row = _row(row_id)
    if not watch_providers:
        return RowPage(cards=[], page=page, total_pages=0, total_results=0)
    day = browse_day(now)
    pool = cache.peek(_pool_key(row, day, watch_region, watch_providers), now)
    if pool is not None and 1 <= page <= len(pool.pages):
        cards = list(pool.pages[page - 1])
        total_pages, total_results = pool.total_pages, pool.total_results
    else:
        found = await _discover(client, row, day, watch_region, watch_providers, page)
        cards = _slim(found["results"])
        total_pages, total_results = found["total_pages"], found["total_results"]
    return RowPage(
        cards=cards,
        page=page,
        total_pages=min(total_pages, LAST_PAGE),
        total_results=total_results,
    )
