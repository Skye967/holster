# Changelog

All notable changes to `holster-catalog`. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the package follows
[semver](https://semver.org/spec/v2.0.0.html). `holster_catalog.testing` is outside the
version and is not listed here.

## 0.18.0 - 2026-12-31

### Added

- Two rows, both shuffled: True stories (movies with TMDB's "based on true story"
  keyword) and The friend group (English-language comedy shows with a friendship
  keyword, without animation, kids, family, mystery, crime or sci-fi & fantasy).

### Changed

- On Movies, True stories is in place of 2000s movies; on TV shows, The friend
  group is in place of Korean dramas. The other rows stay put.
- Today's pick keeps 2000s movies and Korean dramas, and the two new rows join it,
  which changes which row is the pick on most days.

## 0.17.0 - 2026-12-31

### Added

- `BrowseSide`, the browse page's three sides: `"mix"`, `"movies"` and `"shows"`.
  `row_list(now, side)` answers one side's rows, each with the heading it has
  there, shorter on Movies and TV shows for most rows ("Comedy", "Popular new").
  With no side it answers Mix. Only Mix ends with the pick. `row_cards()` still
  answers with the row's long heading.
- Three rows: Rom-coms (movies in both romance and comedy), 2000s movies (2000 to
  2009) and Mystery shows, all shuffled.

### Changed

- Mix's rows are in a new order: movie and show rows take turns for the first
  ten, with Holiday movies third, just before Comedy movies, while it is listed.
  Rom-coms joins it and Newest shows leaves it.
- Today's pick draws from every row not on Mix: Newest shows, 2000s movies and
  Mystery shows join it, which changes which row is the pick on most days.

## 0.16.0 - 2026-12-28

### Added

- `seasons` and `status` on every pick, `Results.picks` and what `results_page`
  returns: a show's number of seasons and TMDB's status for it, null for a movie.

### Changed

- A pick's runtime, cast, show facts and availability come from one
  `TMDBClient.full_title()` call, where they took up to two. A failed call now
  costs the pick its availability along with its runtime and cast; it keeps its
  name. A pick whose page TMDB no longer has reads as availability unknown,
  where it read as on none of the caller's services.
- `FullTitle.details` is null when the runtime or cast can't be read, and the
  rest of the answer is kept, for a pick and for what `enrich_watchlist`
  returns alike. `TitleCache` does not keep such an answer.

### Removed

- `TMDBClient.title_details()` and `TMDBClient.watch_providers()`, which nothing
  calls any more, and the runtime and cast cache behind `title_details()`.

## 0.15.0 - 2026-12-28

### Added

- `TitleCache`: what `enrich_watchlist` fetched, kept for 6 hours per title and
  region, and the queue a list's new titles wait in, about 25 TMDB calls a second.
  Every list's first new title goes before any list's second, so a short list is
  not held behind a long one. A failed call, or an answer whose streaming part
  could not be read, is not kept.
- `TMDBClient.full_title()`: a known id's title, runtime and cast, a show's
  seasons and status, and where it streams in one region, from one call.
- `seasons` and `status` on what `enrich_watchlist` returns: a show's number of
  seasons and TMDB's status for it, null for a movie.

### Changed

- `enrich_watchlist` takes `cache` and `now`, and makes one TMDB call per title,
  none for a title it kept. A list's calls are paced; a single title is not.
- `TitlesRequest.watch_region` must be a two-letter country code.
- `cast` is up to 5 names, from 3: on every pick, on what `enrich_watchlist`
  returns, and from `TMDBClient.title_details()` and `title_with_details()`.

## 0.14.0 - 2026-12-28

### Changed

- The rank call returns only the ids it picks, best first. It no longer writes a
  sentence or two about each one, and its prompt no longer carries the assistant's
  voice.

### Removed

- `blurb` from every pick: `Results.picks`, and what `results_page` and
  `enrich_watchlist` return. A pick's `overview` is TMDB's description.

## 0.13.1 - 2026-12-18

### Fixed

- "The past year" and "this past year" read as last year, the previous calendar
  year alone, like "last year" does.

### Changed

- `google_composer` asks for `method="json_schema"` explicitly, as `rank_node` does;
  this was already the Google provider's default.

## 0.13.0 - 2026-12-18

### Added

- `Turn.question`: the type of clarifying question an assistant turn asked, `None`
  on every other turn. A caller that stores a turn sends it back in history; the
  graph counts the questions the conversation ends on from it. A plain string, so a
  type later retired still loads.
- `Message.question`: the type a clarifying answer asked, one of `genre`, `mood`,
  `new_or_classic`, `decade`, `setting` or `interest`; `None` for any other answer.
- `TurnState.question`: the same type, written by the interpret node on a clarifying
  answer alone.

### Changed

- A message with nothing to search on gets a clarifying question up to three times in
  a row, each about a topic the code picks and the run has not asked: a genre, a
  mood, new or a classic, a throwback decade (the 1980s, 1990s, 2000s or 2010s, picked
  at random), a setting or a subject. A fourth vague message is searched; if the model
  asks again anyway, a movie search with no other fields runs in its place. Before, a
  second vague message was searched. The cap counts `Turn.question` on the history a
  caller sends back, so a caller that drops it gets no cap: ship the caller's change
  with or before this version.
- "Classic" with no year reads as 2009 or earlier, and a yes to a throwback as that
  decade.
- The note above a widened search and the nothing-found sentence call dropped
  keywords "the theme", where they said "the mood".

## 0.12.0 - 2026-12-17

### Added

- `SearchArgs.origin_countries`: the countries a search asks for as where its titles
  were made, as codes from a fixed list of 75, any of them matching. It is set by a
  place, nationality or film industry that is not a listed language's name, such as
  "Mexican horror", "British crime shows" or "Irish comedies"; a language word such
  as "Korean" still sets `original_languages` alone. A
  search never widens past it, and a `ResultsPageRequest` carries it; one without it
  searches every country, as before. Like `original_languages` it is not cut to ten.
- `TMDBClient.discover()` and `discover_page()` take `origin_countries`.

### Changed

- "Bollywood" asks for titles made in India, where it asked for Hindi, and "Hong Kong"
  for titles made in Hong Kong, where it asked for Cantonese. "British" and "Irish"
  set a country, where they were keywords.

## 0.11.0 - 2026-12-17

### Added

- `TMDBClient.discover_page()` takes `max_vote_count`, a vote ceiling, and
  `min_vote_average`, a rating minimum out of 10. Like `min_vote_count` they are for the
  browse rows; `discover()`, `SearchArgs` and `ResultsPageRequest` do not take them. A
  ceiling below the vote floor, the caller's or the one the sort or `released_since`
  sets, raises `ValueError`.
- Two hidden gem rows, rated 7.0 or more and shuffled daily from their first 100 by
  rating: "Hidden gem movies" (200 to 2,000 votes), in the row list, and "Hidden gem
  shows" (200 to 1,000 votes), which "Today's pick" can choose.

### Changed

- "Hidden gem movies" takes "Sci-fi movies"' place in the row list. "Sci-fi movies"
  and "Hidden gem shows" join the rows "Today's pick" chooses from, so the pick for a
  given day changes. `sci-fi-movies` still answers `row_cards()` and `row_page()`.
- A shuffled row orders its pool by a hash of the browse day, the row and each title,
  in place of a seeded shuffle. A fetch that returns the pool in another order shows
  the same cards, and each title in or out changes at most one card. Every
  shuffled row's cards for the day change once when this ships.

## 0.10.0 - 2026-12-17

### Added

- `SearchArgs.original_languages`: the original languages a search asks for, as TMDB
  codes from a fixed list of 52, any of them matching. "Korean horror" filters on the
  language, where it searched TMDB's sparse `korean` keyword. A search never widens past
  it, and a `ResultsPageRequest` carries it; one without it searches every language, as
  before.
  Unlike the name lists it is not cut to ten, so "not in English" can list every
  other language. "Not Korean" is an excluded keyword, as before.
- `TMDBClient.discover()` and `discover_page()` take `original_languages`.
- Three browse rows that "Today's pick" can choose: "Korean dramas", "Anime series" and
  "World cinema".

### Changed

- `SearchArgs` drops a genre from `without_genres` when `genres` asks for it too. The
  pair matched no title.

## 0.9.0 - 2026-12-16

### Added

- `RowCache`, which keeps what a browse row fetched for six hours, for every caller with
  the same region and services. It holds up to 1,000 rows, at most about 50 MB, and
  drops the least recently used first. Concurrent `row_cards()` calls for the same uncached
  row share one fetch, and a fetch that fails is not kept.

### Changed

- `row_cards()` and `row_page()` require `cache`, a `RowCache`. `row_cards()` makes no TMDB
  request for a cached row. `row_page()` answers from the cache the pages the row's cards
  were drawn from, the first five of a shuffled row, and fetches any other without keeping
  it.

### Fixed

- `TMDBClient.discover_page()` raises `TMDBUnavailable` for a 200 whose body has no
  `results`, TMDB's error body, where it read as a search that matched nothing. A chat
  search, a results page and a browse row now fail on it as they do when TMDB is
  unreachable, and a search past its first page keeps what it found instead of widening.

## 0.8.0 - 2026-12-16

### Added

- `holster_catalog.rows`, the browse page's rows: a fixed table of searches, each named
  by an id. `row_list()` is the page's rows for the day, `row_cards()` a row's cards
  (shuffled once a day for a genre, decade or keyword row) and `row_page()` one page of
  a row's whole list. `browse_day()` is the day they go by, which changes at 10:00 UTC.
  With them come the request models `RowCardsRequest` and `RowPageRequest` and the
  return types `RowEntry`, `RowCards` and `RowPage`.
- `TMDBClient.discover_page()` takes `min_vote_count`, which replaces the sort's own
  vote floor, and `keyword_ids`, TMDB keyword IDs sent without a name lookup. Only a
  row sets them: `discover()`, `SearchArgs` and `ResultsPageRequest` take neither.

### Fixed

- `TMDBClient.discover_page()` reads a `null` `results`, `total_pages` or
  `total_results` from TMDB as empty or 0, where a `null` `results` raised `TypeError`.

## 0.7.1 - 2026-12-08

### Fixed

- A "show me more" stays a rent search after the user's own request has left the
  history window: `SearchArgs.monetization` reads the gateway's "Suggested to rent or
  buy:" line as that request, and the interpret prompt counts that line's titles as
  already in the conversation.

## 0.7.0 - 2026-12-08

### Added

- `SearchArgs.popular`: true when the user asks for the most popular titles. Cleared
  beside any `sort_by` but `"vote_count.desc"`.

### Changed

- A search on the rating sort shows its picks highest rated first, and one with
  `popular` most voted first, as a `newest` search already showed its picks newest
  first. Exact matches still lead a widened search, and each step of a widened search
  reads in the order asked for. A search that names no order, and "the best new …",
  still show their picks best fit first.
- `Candidates` (the type of `TurnState.found`): `newest_first` is now `asked_order`,
  the sort when the user asked for its order, otherwise `None`.

## 0.6.0 - 2026-12-08

### Changed

- A search below the result floor widens only its mood keywords, then a `recent`
  search's release-date window. Genres, a year and a runtime are never dropped, so a
  search they leave short shows what it found.
- A search with neither a resolved keyword nor a `recent` window pages under the whole
  `LADDER_BUDGET_SECONDS`, not `PAGING_BUDGET_SECONDS`, since it has no rung to save
  time for.

### Removed

- `"runtime"`, `"year"` and `"genres"` from `RelaxedConstraint`, so a
  `ResultsPageRequest` carrying one in `relaxed` is rejected.
- `TMDBClient.is_person_resolved()`.

## 0.5.1 - 2026-12-07

### Fixed

- `TMDBClient`'s person, keyword and title-details caches hold at most 10,000 entries
  each, dropping the least recently used first. They were unbounded, and a results
  page's names and titles come from the caller.

## 0.5.0 - 2026-12-06

### Added

- `results_page()` and its request body, `ResultsPageRequest`: one page of a search a
  turn already ran, rebuilt from its `SearchArgs` and `relaxed` and enriched like a
  turn's picks, with no model call. The request rejects unknown fields. `total_pages`
  stops at 500, the last page TMDB serves; `total_results` is TMDB's own count.
- `TMDBClient.discover_page()`: `discover()`'s rows plus TMDB's `total_pages` and
  `total_results`. `discover()` now calls it.

### Changed

- `SearchArgs` keeps the first 10 names of each name list and drops a name over 100
  characters, rather than searching on every one.

## 0.4.0 - 2026-12-06

### Added

- `SearchArgs.recent`: "new" or "recent" with no year named searches the last 3 months
  of releases, widening to 6 months, 12 months, then no window, a step at a time, only
  when too few unseen titles are left. Validation clears it beside a year bound or the
  `newest` sort, which already say which dates are wanted.
- `RelaxedConstraint` gains `last_3_months`, `last_6_months` and `last_year`, the window
  each step dropped. They reach `Results.relaxed`, and the note says how far back the
  results go.
- `TMDBClient.discover(released_since=)`: a release-date lower bound, to the day. It
  carries the 10-vote floor on `vote_count.desc` and raises `ValueError` alongside
  `release_year_gte`.

### Changed

- The interpret call reads "new" and "recent" as `recent` rather than a current-year
  range, and "last year" as the previous year alone. The best of a past year, last year
  included, sorts by `vote_average.desc`.

## 0.3.0 - 2026-11-23

### Changed

- `TMDBClient.discover()`'s vote floor follows the sort: none on `vote_count.desc`, 50
  votes for movies and 100 for TV on `vote_average.desc`, and 10 on `newest` (was 200 on
  `vote_count.desc` and `newest`, 1000 on `vote_average.desc`).
- The catalog ladder no longer lowers the rating sort's floor; a rating query too narrow
  to fill widens only what the user asked for.

### Removed

- `"rating"` from `RelaxedConstraint`.
- `TMDBClient.discover()`'s `min_vote_count` parameter.

## 0.2.0 - 2026-11-07

### Added

- The package: `holster_catalog.tmdb` and `holster_catalog.catalog_tool`, moved out of
  the agent service with no change in behaviour.
- `holster_catalog.graph`: the turn as a LangGraph `StateGraph`, built by
  `build_turn(model, composer)` as a `CatalogGraph`, with `TurnContext` and `TurnState`
  moved into it. `finish` and `compose` are nodes, and `compose` degrades to its template
  through a node timeout and error handler.
- `holster_catalog.turn`: `stream_turn`, `Turn`, the events `Opener` and `Intent`, and
  the outcomes `Results` and `Message`.
- The public API, as `__all__` at the package root.

### Changed

- `CATALOG_TOOLS` is three Pydantic schemas; nothing executes a tool.
- `Composer` takes three arguments: the turn's config reaches it from the graph step it
  runs in.
- Requires `langgraph>=1.2.18`, the first whose async runs honour a node's error handler.

### Removed

- `catalog_tool.catalog_agent`, `CatalogAgent`, `TwoCallTurn`, `MODEL_CALLS_PER_TURN`,
  the `search_catalog`, `look_up_title` and `answer` tool functions, `catalog_tool.compose`,
  `CatalogResult.cause`, and the `langchain` dependency.
