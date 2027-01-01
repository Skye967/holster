import { describe, expect, test } from "bun:test"

import type { AgentPick } from "./chat-socket"
import { verdictKey, type Verdict, type VerdictEntry } from "./verdicts"
import {
  browseWatchlist,
  groupByRow,
  hasLeftWatchlist,
  planWatchlist,
  rowIdsFor,
  splitByType,
} from "./watchlist"

let nextId = 1

function pick(
  media_type: "movie" | "tv",
  genre_ids: number[] = [18],
  extra: Partial<AgentPick> = {},
): AgentPick {
  return {
    tmdb_id: nextId++,
    media_type,
    title: "A title",
    year: 2020,
    overview: "",
    poster_url: null,
    vote_average: 7,
    vote_count: 10,
    genre_ids,
    genre_names: [],
    runtime_minutes: null,
    cast: [],
    available_on: [],
    rent_on: [],
    watch_link: null,
    ...extra,
  }
}

// As the agent marks a title that couldn't load; rowIdsFor reads only the
// flag.
function unavailable(media_type: "movie" | "tv"): AgentPick {
  return pick(media_type, [], { unavailable: true })
}

function many(n: number, media_type: "movie" | "tv", genres?: number[]) {
  return Array.from({ length: n }, () => pick(media_type, genres))
}

const ids = (rows: { id: string }[]) => rows.map((r) => r.id)

describe("which rows a title is in", () => {
  // Written out rather than read from GENRE_ROWS, so a wrong id there fails.
  test.each([
    [28, "action"],
    [12, "action"],
    [10759, "action"],
    [35, "comedy"],
    [18, "drama"],
    [10766, "drama"],
    [80, "crime"],
    [53, "crime"],
    [9648, "crime"],
    [878, "scifi"],
    [14, "scifi"],
    [10765, "scifi"],
    [27, "horror"],
    [10749, "romance"],
    [16, "animation"],
    [10751, "kids"],
    [10762, "kids"],
    [99, "documentary"],
    [36, "history"],
    [10752, "history"],
    [10768, "history"],
    [10764, "reality"],
    [10767, "reality"],
    [10763, "reality"],
    [10402, "music"],
    [37, "western"],
  ])("genre %i goes in %s", (genre, row) => {
    expect(rowIdsFor(pick("movie", [genre]))).toEqual([row])
  })

  test("TV Movie alone, or no genre at all, goes in More", () => {
    expect(rowIdsFor(pick("movie", [10770]))).toEqual(["more"])
    expect(rowIdsFor(pick("movie", []))).toEqual(["more"])
  })

  test("a title is in every row that fits, once each", () => {
    expect(rowIdsFor(pick("movie", [28, 12, 35, 10770]))).toEqual([
      "action",
      "comedy",
    ])
  })

  test("a title that couldn't load goes in More", () => {
    expect(rowIdsFor(unavailable("tv"))).toEqual(["more"])
  })
})

describe("sorting the list into rows", () => {
  test("each row keeps the list's newest-first order", () => {
    const a = pick("movie", [35])
    const b = pick("tv", [18])
    const c = pick("tv", [35, 18])
    const groups = groupByRow([a, b, c])
    expect(groups.get("comedy")).toEqual([a, c])
    expect(groups.get("drama")).toEqual([b, c])
  })

  test("a title in several rows is in each of them", () => {
    const a = pick("movie", [28, 35])
    const groups = groupByRow([a])
    expect(groups.get("action")).toEqual([a])
    expect(groups.get("comedy")).toEqual([a])
  })

  test("titles that couldn't load, or fit no row, are in More", () => {
    const a = unavailable("movie")
    const b = pick("movie", [10770])
    expect(groupByRow([a, b]).get("more")).toEqual([a, b])
  })

  test("rows with no titles have no entry", () => {
    expect(groupByRow([pick("movie", [35])]).has("drama")).toBe(false)
    expect(groupByRow([]).size).toBe(0)
  })
})

describe("splitting movies from shows", () => {
  test("each side keeps the list's order, titles that couldn't load included", () => {
    const a = pick("tv")
    const b = pick("movie")
    const c = unavailable("tv")
    const d = pick("movie")
    expect(splitByType([a, b, c, d])).toEqual({ movies: [b, d], shows: [a, c] })
  })
})

describe("the layout", () => {
  test("20 titles are one grid, 21 are rows", () => {
    expect(planWatchlist(many(20, "movie")).kind).toBe("grid")
    expect(planWatchlist(many(21, "movie")).kind).toBe("rows")
  })

  test("titles that couldn't load count toward the 20", () => {
    const items = [...many(20, "movie"), unavailable("movie")]
    expect(planWatchlist(items)).toEqual({
      kind: "rows",
      rows: [
        { id: "drama", heading: "Drama", seeAll: false },
        { id: "more", heading: "More", seeAll: false },
      ],
    })
  })

  test("the switch needs 15 movies and 15 shows", () => {
    expect(planWatchlist([...many(14, "movie"), ...many(15, "tv")]).kind).toBe(
      "rows",
    )
    expect(planWatchlist([...many(15, "movie"), ...many(14, "tv")]).kind).toBe(
      "rows",
    )
    expect(planWatchlist([...many(15, "movie"), ...many(15, "tv")]).kind).toBe(
      "split",
    )
  })

  test("titles that couldn't load count toward the 15", () => {
    const items = [
      ...many(14, "movie"),
      unavailable("movie"),
      ...many(15, "tv"),
    ]
    const layout = planWatchlist(items)
    expect(layout.kind).toBe("split")
    if (layout.kind !== "split") return
    expect(ids(layout.movies)).toEqual(["drama", "more"])
    expect(ids(layout.shows)).toEqual(["drama"])
  })

  test("the switch opens on the side holding the newest title", () => {
    const movies = many(15, "movie")
    const shows = many(15, "tv")
    const newestMovie = planWatchlist([...movies, ...shows])
    const newestShow = planWatchlist([...shows, ...movies])
    expect(newestMovie.kind === "split" && newestMovie.opening).toBe("movie")
    expect(newestShow.kind === "split" && newestShow.opening).toBe("tv")
  })

  test("each side has its own rows", () => {
    const layout = planWatchlist([
      ...many(15, "movie", [27]),
      ...many(15, "tv", [10764]),
    ])
    expect(layout.kind === "split" && ids(layout.movies)).toEqual(["horror"])
    expect(layout.kind === "split" && ids(layout.shows)).toEqual(["reality"])
  })

  test("biggest row first, ties in the table's order, More last", () => {
    const items = [
      ...many(3, "movie", [37]), // western
      ...many(2, "movie", [27]), // horror
      ...many(2, "movie", [35]), // comedy, tied with horror, earlier in the table
      ...many(9, "movie", []), // More, the biggest
      ...many(5, "movie", [28, 37]), // action, and western again
    ]
    const layout = planWatchlist(items)
    expect(layout.kind === "rows" && ids(layout.rows)).toEqual([
      "western",
      "action",
      "comedy",
      "horror",
      "more",
    ])
  })

  test("a row past 20 titles gets See all", () => {
    const layout = planWatchlist([
      ...many(21, "movie", [35]),
      ...many(20, "movie", [18]),
    ])
    expect(layout).toEqual({
      kind: "rows",
      rows: [
        { id: "comedy", heading: "Comedy", seeAll: true },
        { id: "drama", heading: "Drama", seeAll: false },
      ],
    })
  })
})

describe("Browse's watchlist row", () => {
  const netflix = { provider_id: 8, provider_name: "Netflix", logo_url: null }
  const on = (media_type: "movie" | "tv") =>
    pick(media_type, [18], { available_on: [netflix] })
  const onNone = (media_type: "movie" | "tv") => pick(media_type)
  const unknown = (media_type: "movie" | "tv") =>
    pick(media_type, [18], { available_on: null })
  const keep = () => false
  const gone =
    (...picks: AgentPick[]) =>
    (key: string) =>
      picks.some((p) => verdictKey(p.tmdb_id, p.media_type) === key)

  test("holds only titles on the caller's services, newest first", () => {
    const a = on("tv")
    const b = on("movie")
    const items = [onNone("movie"), a, unknown("movie"), unavailable("tv"), b]
    expect(browseWatchlist(items, "mix", keep)).toEqual([a, b])
  })

  test("Mix has both types, the other sides their own", () => {
    const movie = on("movie")
    const show = on("tv")
    const items = [movie, show]
    expect(browseWatchlist(items, "mix", keep)).toEqual(items)
    expect(browseWatchlist(items, "movies", keep)).toEqual([movie])
    expect(browseWatchlist(items, "shows", keep)).toEqual([show])
  })

  test("is empty with nothing saved, or nothing on the services", () => {
    expect(browseWatchlist([], "mix", keep)).toEqual([])
    expect(browseWatchlist([on("movie")], "shows", keep)).toEqual([])
    expect(
      browseWatchlist([onNone("movie"), unknown("movie")], "mix", keep),
    ).toEqual([])
  })

  test("fails when none of the side's titles could be checked", () => {
    const items = [unknown("movie"), unavailable("movie"), on("tv")]
    expect(browseWatchlist(items, "movies", keep)).toBe("failed")
    expect(browseWatchlist(items, "shows", keep)).toEqual([items[2]])
  })

  test("leaves out titles gone since it loaded", () => {
    const a = on("movie")
    const b = on("movie")
    expect(browseWatchlist([a, b], "mix", gone(a))).toEqual([b])
    expect(browseWatchlist([a, b], "mix", gone(a, b))).toEqual([])
  })

  test("removing the only title that could be checked isn't a failure", () => {
    const a = on("movie")
    expect(browseWatchlist([a, unknown("movie")], "mix", gone(a))).toEqual([])
  })

  test("with every unchecked title gone, there is nothing to fail", () => {
    const a = unknown("movie")
    expect(browseWatchlist([a], "mix", gone(a))).toEqual([])
  })

  test("isn't cut, so the row can tell 20 titles from 21", () => {
    for (const n of [20, 21]) {
      const items = Array.from({ length: n }, () => on("movie"))
      expect(browseWatchlist(items, "mix", keep)).toHaveLength(n)
    }
  })
})

describe("whether a title has left Browse's watchlist row", () => {
  const stored = (verdict: Verdict): VerdictEntry[] => [
    { tmdb_id: 550, media_type: "movie", verdict },
  ]
  const saved = stored("want_to_watch")
  const left = (
    change: Verdict | null | undefined,
    from: VerdictEntry[] | "failed" | null,
  ) => hasLeftWatchlist("movie:550", change, from)

  test("untouched, it stays", () => {
    expect(left(undefined, saved)).toBe(false)
    expect(left(undefined, null)).toBe(false)
  })

  test("removed or rated, it leaves, whatever was stored", () => {
    for (const from of [saved, "failed" as const, null]) {
      expect(left(null, from)).toBe(true)
      expect(left("liked", from)).toBe(true)
      expect(left("not_interested", from)).toBe(true)
    }
  })

  test("newly saved, it waits for the next visit", () => {
    expect(left("want_to_watch", [])).toBe(true)
    expect(left("want_to_watch", stored("liked"))).toBe(true)
  })

  test("saved again, or with no telling, it stays", () => {
    expect(left("want_to_watch", saved)).toBe(false)
    expect(left("want_to_watch", "failed")).toBe(false)
    expect(left("want_to_watch", null)).toBe(false)
  })
})
