import {
  afterAll,
  afterEach,
  beforeAll,
  describe,
  expect,
  setSystemTime,
  test,
} from "bun:test"

import {
  NO_LANDING_DATA,
  browsePosters,
  fetchLandingData,
  getLandingData,
  mergePosters,
} from "./landing"
import { BROWSE_NAMES } from "./landing-content"
import type { RowCard } from "./rows"

function card(tmdb_id: number, media_type: "movie" | "tv" = "movie"): RowCard {
  return {
    tmdb_id,
    media_type,
    title: `Title ${tmdb_id}`,
    year: 2026,
    poster_url: `https://image.tmdb.org/t/p/w342/${tmdb_id}.jpg`,
    vote_average: 7,
  }
}

const catalog = [
  { provider_id: 8, provider_name: "Netflix", logo_url: "https://x/n.jpg" },
  { provider_id: 15, provider_name: "Hulu", logo_url: "https://x/h.jpg" },
  { provider_id: 9, provider_name: "Prime Video", logo_url: null },
]

// The row requests one fetch makes, two per service and three browse rows;
// the catalog is one more.
const ROW_CALLS = 15

// A different title for each row, so each can have a poster of its own.
const ROW_CARDS: Record<string, RowCard> = {
  "popular-new-shows": card(5, "tv"),
  "the-friend-group": card(2, "tv"),
  "anime-series": card(3, "tv"),
  "hidden-gem-shows": card(4, "tv"),
}

describe("fetchLandingData", () => {
  const originalFetch = globalThis.fetch
  afterEach(() => {
    globalThis.fetch = originalFetch
  })

  // Answers the catalog and every row; `fail` picks the one URL and body
  // that gets the error status instead.
  function stub(fail: (url: string, body: string) => number | null) {
    globalThis.fetch = (async (url: unknown, init?: RequestInit) => {
      const body = String(init?.body ?? "")
      const status = fail(String(url), body)
      if (status !== null) return new Response("{}", { status })
      const rowCard = ROW_CARDS[JSON.parse(body || "{}").row_id] ?? card(1)
      const json = String(url).endsWith("/guest/providers")
        ? catalog
        : { id: "r", heading: "R", cards: [rowCard], total_results: 1 }
      return new Response(JSON.stringify(json), { status: 200 })
    }) as typeof fetch
  }

  test("every row the Browse section names gets a poster", async () => {
    stub(() => null)
    const data = await fetchLandingData()
    expect(data.posters.length).toBeGreaterThan(0)
    expect(Object.keys(data.browse).sort()).toEqual(
      BROWSE_NAMES.flatMap((n) => (n.rowId ? [n.rowId] : [])).sort(),
    )
  })

  // Netflix and Hulu have logos in the catalog; Prime Video does not.
  test("the posters take turns between services and between movies and shows", async () => {
    globalThis.fetch = (async (url: unknown, init?: RequestInit) => {
      if (String(url).endsWith("/guest/providers")) {
        return new Response(JSON.stringify(catalog), { status: 200 })
      }
      const { row_id, providers } = JSON.parse(String(init?.body))
      const kind = row_id === "popular-new-shows" ? "tv" : "movie"
      const cards = [card(providers[0] * 10 + (kind === "tv" ? 2 : 1), kind)]
      return new Response(
        JSON.stringify({ id: row_id, heading: "R", cards, total_results: 1 }),
        { status: 200 },
      )
    }) as typeof fetch
    const { posters } = await fetchLandingData()
    expect(posters.slice(0, 4).map((p) => [p.services, p.media_type])).toEqual([
      [[8], "movie"],
      [[15], "tv"],
      [[8], "tv"],
      [[15], "movie"],
    ])
  })

  test("a browse row failing leaves only its poster out", async () => {
    stub((url, body) => (body.includes("the-friend-group") ? 500 : null))
    const data = await fetchLandingData()
    expect(data.posters.map((p) => p.tmdb_id)).toEqual([1, 5])
    expect(data.browse).not.toHaveProperty("the-friend-group")
    expect(data.browse["popular-new-movies"]).toBe(card(1).poster_url)
  })

  // getLandingData keeps the last data only when a refresh throws.
  test("rejects when one service's row fails", async () => {
    stub((url, body) =>
      url.endsWith("/guest/rows/cards") && body.includes('"providers":[15]')
        ? 500
        : null,
    )
    await expect(fetchLandingData()).rejects.toThrow()
  })

  test("rejects when a row is rate limited", async () => {
    stub((url, body) =>
      body.includes("popular-new-shows") && body.includes('"providers":[8]')
        ? 429
        : null,
    )
    await expect(fetchLandingData()).rejects.toThrow()
  })

  test("rejects when the catalog fails", async () => {
    stub((url) => (url.endsWith("/guest/providers") ? 503 : null))
    await expect(fetchLandingData()).rejects.toThrow()
  })
})

describe("mergePosters", () => {
  test("takes one card from each row in turn", () => {
    const { posters } = mergePosters(catalog, [
      { providerId: 8, cards: [card(1), card(2)] },
      { providerId: 8, cards: [card(3, "tv")] },
      { providerId: 15, cards: [card(4)] },
      { providerId: 15, cards: [card(5, "tv")] },
    ])
    expect(posters.map((p) => [p.tmdb_id, p.media_type])).toEqual([
      [1, "movie"],
      [3, "tv"],
      [4, "movie"],
      [5, "tv"],
      [2, "movie"],
    ])
  })

  test("a title on two services lists both, wherever it is in the row", () => {
    const deep = [card(10), card(11), card(12), card(13), card(14), card(1)]
    const { posters } = mergePosters(catalog, [
      { providerId: 8, cards: [card(1)] },
      { providerId: 15, cards: deep },
    ])
    expect(posters.find((p) => p.tmdb_id === 1)?.services).toEqual([8, 15])
    expect(posters.find((p) => p.tmdb_id === 10)?.services).toEqual([15])
  })

  test("lists a title's services in the services' order", () => {
    const { posters } = mergePosters(catalog, [
      { providerId: 15, cards: [card(1, "tv")] },
      { providerId: 8, cards: [card(2)] },
      { providerId: 8, cards: [card(1, "tv")] },
    ])
    expect(posters[0].services).toEqual([15, 8])
    const { posters: flipped } = mergePosters(catalog, [
      { providerId: 8, cards: [card(2)] },
      { providerId: 15, cards: [card(1, "tv")] },
      { providerId: 8, cards: [card(1, "tv")] },
    ])
    expect(flipped[1].services).toEqual([8, 15])
  })

  test("keeps a movie and a show with the same id apart", () => {
    const { posters } = mergePosters(catalog, [
      { providerId: 8, cards: [card(1)] },
      { providerId: 15, cards: [card(1), card(1, "tv")] },
    ])
    expect(posters.map((p) => [p.media_type, p.services])).toEqual([
      ["movie", [8, 15]],
      ["tv", [15]],
    ])
  })

  test("leaves out a service with no logo or not in the catalog", () => {
    const { services, posters } = mergePosters(catalog, [
      { providerId: 9, cards: [card(1)] },
      { providerId: 350, cards: [card(2)] },
      { providerId: 8, cards: [card(3)] },
    ])
    expect(services.map((s) => s.provider_id)).toEqual([8])
    expect(posters.map((p) => p.tmdb_id)).toEqual([3])
  })

  test("takes four from each row", () => {
    const many = Array.from({ length: 20 }, (_, i) => card(i + 1))
    const { posters } = mergePosters(catalog, [{ providerId: 8, cards: many }])
    expect(posters).toHaveLength(4)
  })
})

describe("browsePosters", () => {
  const { posters } = mergePosters(catalog, [
    { providerId: 8, cards: [card(1)] },
    { providerId: 8, cards: [card(2, "tv")] },
  ])

  test("skips a poster already used in the section", () => {
    const browse = browsePosters(posters, [
      { rowId: "the-friend-group", cards: [card(2, "tv"), card(3, "tv")] },
      { rowId: "hidden-gem-shows", cards: [card(3, "tv"), card(4, "tv")] },
    ])
    expect(browse).toEqual({
      "popular-new-movies": card(1).poster_url,
      "popular-new-shows": card(2).poster_url,
      "the-friend-group": card(3).poster_url,
      "hidden-gem-shows": card(4).poster_url,
    })
  })

  test("leaves out a row that failed or has nothing left", () => {
    const browse = browsePosters(posters, [
      { rowId: "the-friend-group", cards: null },
      { rowId: "anime-series", cards: [card(2, "tv")] },
    ])
    expect(Object.keys(browse)).toEqual([
      "popular-new-movies",
      "popular-new-shows",
    ])
  })
})

// Last, and in order: getLandingData keeps what it saved, and when it last
// failed, in module state, so each test starts where the one before left off.
// The clock moves forward from START and is not reset between them: going back to
// real time would put what was saved in the future.
describe("getLandingData", () => {
  const originalFetch = globalThis.fetch
  const START = new Date("2030-01-01T00:00:00Z").getTime()
  let status = 200
  let calls = 0

  beforeAll(() => {
    globalThis.fetch = (async (url: unknown) => {
      calls++
      const body = String(url).endsWith("/guest/providers")
        ? catalog
        : { id: "r", heading: "R", cards: [card(1)], total_results: 1 }
      return new Response(JSON.stringify(body), { status })
    }) as typeof fetch
  })
  afterAll(() => {
    globalThis.fetch = originalFetch
    setSystemTime()
  })

  test("with nothing saved, visitors together share one failing fetch", async () => {
    setSystemTime(new Date(START))
    status = 500
    expect(await Promise.all([getLandingData(), getLandingData()])).toEqual([
      NO_LANDING_DATA,
      NO_LANDING_DATA,
    ])
    expect(calls).toBe(ROW_CALLS + 1)
  })

  test("within a minute of a failure, nothing is asked", async () => {
    setSystemTime(new Date(START + 30_000))
    status = 200
    calls = 0
    expect(await getLandingData()).toEqual(NO_LANDING_DATA)
    expect(calls).toBe(0)
  })

  test("after the minute, the posters are fetched and saved", async () => {
    setSystemTime(new Date(START + 61_000))
    calls = 0
    expect((await getLandingData()).posters.length).toBeGreaterThan(0)
    expect(calls).toBe(ROW_CALLS + 1)
  })

  test("within the day, the saved posters come back without a call", async () => {
    setSystemTime(new Date(START + 12 * 60 * 60_000))
    calls = 0
    expect((await getLandingData()).posters.length).toBeGreaterThan(0)
    expect(calls).toBe(0)
  })

  test("after the day, a failed refresh keeps the saved posters", async () => {
    setSystemTime(new Date(START + 25 * 60 * 60_000))
    status = 500
    calls = 0
    const first = await getLandingData()
    expect(first.posters.length).toBeGreaterThan(0)
    await Bun.sleep(0)
    expect(calls).toBe(ROW_CALLS + 1)
    expect(await getLandingData()).toEqual(first)
  })
})
