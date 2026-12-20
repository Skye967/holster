import {
  afterAll,
  afterEach,
  beforeAll,
  describe,
  expect,
  setSystemTime,
  test,
} from "bun:test"

import { fetchLandingPosters, getLandingPosters, mergePosters } from "./landing"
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

describe("fetchLandingPosters", () => {
  const originalFetch = globalThis.fetch
  afterEach(() => {
    globalThis.fetch = originalFetch
  })

  // Answers the catalog and every row; `fail` picks the one URL and body
  // that gets the error status instead.
  function stub(fail: (url: string, body: string) => number | null) {
    globalThis.fetch = (async (url: unknown, init?: RequestInit) => {
      const status = fail(String(url), String(init?.body ?? ""))
      if (status !== null) return new Response("{}", { status })
      const body = String(url).endsWith("/guest/providers")
        ? catalog
        : { id: "r", heading: "R", cards: [card(1)], total_results: 1 }
      return new Response(JSON.stringify(body), { status: 200 })
    }) as typeof fetch
  }

  test("resolves when every call succeeds", async () => {
    stub(() => null)
    expect((await fetchLandingPosters()).length).toBeGreaterThan(0)
  })

  // getLandingPosters keeps the last posters only when a refresh throws.
  test("rejects when one service's row fails", async () => {
    stub((url, body) =>
      url.endsWith("/guest/rows/cards") && body.includes('"providers":[15]')
        ? 500
        : null,
    )
    await expect(fetchLandingPosters()).rejects.toThrow()
  })

  test("rejects when a row is rate limited", async () => {
    stub((url, body) =>
      body.includes("popular-new-shows") && body.includes('"providers":[8]')
        ? 429
        : null,
    )
    await expect(fetchLandingPosters()).rejects.toThrow()
  })

  test("rejects when the catalog fails", async () => {
    stub((url) => (url.endsWith("/guest/providers") ? 503 : null))
    await expect(fetchLandingPosters()).rejects.toThrow()
  })
})

describe("mergePosters", () => {
  test("takes one card from each service in turn", () => {
    const posters = mergePosters(catalog, [
      { providerId: 8, cards: [card(1), card(2)] },
      { providerId: 15, cards: [card(3), card(4)] },
    ])
    expect(posters.map((p) => [p.tmdb_id, p.service])).toEqual([
      [1, "Netflix"],
      [3, "Hulu"],
      [2, "Netflix"],
      [4, "Hulu"],
    ])
    expect(posters[1].logo_url).toBe("https://x/h.jpg")
  })

  test("keeps a title once, with the first service's logo", () => {
    const posters = mergePosters(catalog, [
      { providerId: 8, cards: [card(1)] },
      { providerId: 15, cards: [card(1), card(1, "tv")] },
    ])
    expect(posters.map((p) => [p.tmdb_id, p.media_type, p.service])).toEqual([
      [1, "movie", "Netflix"],
      [1, "tv", "Hulu"],
    ])
  })

  test("leaves out a service with no logo or not in the catalog", () => {
    const posters = mergePosters(catalog, [
      { providerId: 9, cards: [card(1)] },
      { providerId: 350, cards: [card(2)] },
      { providerId: 8, cards: [card(3)] },
    ])
    expect(posters.map((p) => p.tmdb_id)).toEqual([3])
  })

  test("stops at a row's worth", () => {
    const many = Array.from({ length: 30 }, (_, i) => card(i + 1))
    expect(
      mergePosters(catalog, [{ providerId: 8, cards: many }]),
    ).toHaveLength(20)
  })
})

// Last, and in order: getLandingPosters keeps what it saved, and when it last
// failed, in module state, so each test starts where the one before left off.
// The clock moves forward from START and is not reset between them: going back to
// real time would put what was saved in the future.
describe("getLandingPosters", () => {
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
    expect(
      await Promise.all([getLandingPosters(), getLandingPosters()]),
    ).toEqual([[], []])
    expect(calls).toBe(13)
  })

  test("within a minute of a failure, nothing is asked", async () => {
    setSystemTime(new Date(START + 30_000))
    status = 200
    calls = 0
    expect(await getLandingPosters()).toEqual([])
    expect(calls).toBe(0)
  })

  test("after the minute, the posters are fetched and saved", async () => {
    setSystemTime(new Date(START + 61_000))
    calls = 0
    expect((await getLandingPosters()).length).toBeGreaterThan(0)
    expect(calls).toBe(13)
  })

  test("within the day, the saved posters come back without a call", async () => {
    setSystemTime(new Date(START + 12 * 60 * 60_000))
    calls = 0
    expect((await getLandingPosters()).length).toBeGreaterThan(0)
    expect(calls).toBe(0)
  })

  test("after the day, a failed refresh keeps the saved posters", async () => {
    setSystemTime(new Date(START + 25 * 60 * 60_000))
    status = 500
    calls = 0
    const first = await getLandingPosters()
    expect(first.length).toBeGreaterThan(0)
    await Bun.sleep(0)
    expect(calls).toBe(13)
    expect(await getLandingPosters()).toEqual(first)
  })
})
