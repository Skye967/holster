import { afterEach, describe, expect, test } from "bun:test"

import {
  RowsRateLimitedError,
  fetchRowCards,
  fetchRowPage,
  fetchRows,
  fetchTitleDetails,
  parseSide,
  retryRateLimited,
} from "./rows"

const getToken = async () => "token"
const card = {
  tmdb_id: 550,
  media_type: "movie" as const,
  title: "Fight Club",
  year: 1999,
  poster_url: "https://image.tmdb.org/t/p/w342/poster.jpg",
  vote_average: 8.4,
}
const noToken = (() => {
  throw new Error("a guest request asked for a token")
}) as never

describe("parseSide", () => {
  test("accepts the three sides", () => {
    expect(["mix", "movies", "shows"].map(parseSide)).toEqual([
      "mix",
      "movies",
      "shows",
    ])
  })

  test("treats anything else as not there", () => {
    for (const value of [null, undefined, "", "Movies", "tv", ["mix"]]) {
      expect(parseSide(value)).toBeNull()
    }
  })
})

describe("the row requests", () => {
  const originalFetch = globalThis.fetch
  afterEach(() => {
    globalThis.fetch = originalFetch
  })

  function stub(status: number, body: unknown = {}) {
    const calls: { url: string; init: RequestInit }[] = []
    globalThis.fetch = (async (url: unknown, init?: RequestInit) => {
      calls.push({ url: String(url), init: init ?? {} })
      return new Response(JSON.stringify(body), { status })
    }) as typeof fetch
    return calls
  }

  test("an account's list is a GET with a token", async () => {
    const rows = [{ id: "comedy-movies", heading: "Comedy movies" }]
    const calls = stub(200, rows)

    expect(await fetchRows("movies", null, getToken)).toEqual(rows)

    const { url, init } = calls[0]
    expect(url.endsWith("/api/rows?side=movies")).toBe(true)
    expect(init.method ?? "GET").toBe("GET")
    expect(new Headers(init.headers).get("Authorization")).toBe("Bearer token")
  })

  test("a guest's list uses the guest route with no token", async () => {
    const calls = stub(200, [])

    await fetchRows("shows", [8], noToken)

    expect(calls[0].url.endsWith("/guest/rows?side=shows")).toBe(true)
    expect(new Headers(calls[0].init.headers).has("Authorization")).toBe(false)
  })

  const posts = [
    {
      name: "cards",
      path: "/rows/cards",
      send: (providers: number[] | null, token: typeof getToken) =>
        fetchRowCards("comedy-movies", providers, token),
      body: { row_id: "comedy-movies" },
    },
    {
      name: "a page",
      path: "/rows/page",
      send: (providers: number[] | null, token: typeof getToken) =>
        fetchRowPage("comedy-movies", 3, providers, token),
      body: { row_id: "comedy-movies", page: 3 },
    },
    {
      name: "a title's details",
      path: "/titles/details",
      send: (providers: number[] | null, token: typeof getToken) =>
        fetchTitleDetails(card, providers, token),
      body: { tmdb_id: 550, media_type: "movie" },
    },
  ]

  for (const { name, path, send, body } of posts) {
    test(`an account posts for ${name} with a token and no providers`, async () => {
      const reply = { cards: [], total_results: 0 }
      const calls = stub(200, reply)

      expect(await send(null, getToken)).toEqual(reply as never)

      const { url, init } = calls[0]
      expect(url.endsWith(`/api${path}`)).toBe(true)
      expect(init.method).toBe("POST")
      const headers = new Headers(init.headers)
      expect(headers.get("Authorization")).toBe("Bearer token")
      expect(headers.get("Content-Type")).toBe("application/json")
      expect(JSON.parse(init.body as string)).toEqual(body)
    })

    test(`a guest posts for ${name} with its providers and no token`, async () => {
      const calls = stub(200)

      await send([8, 337], noToken)

      const { url, init } = calls[0]
      expect(url.endsWith(`/guest${path}`)).toBe(true)
      const headers = new Headers(init.headers)
      expect(headers.has("Authorization")).toBe(false)
      expect(headers.get("Content-Type")).toBe("application/json")
      expect(JSON.parse(init.body as string)).toEqual({
        ...body,
        providers: [8, 337],
      })
    })
  }

  test("details marked unavailable are a failure", async () => {
    stub(200, { tmdb_id: 550, media_type: "movie", unavailable: true })
    await expect(fetchTitleDetails(card, null, getToken)).rejects.toThrow()
  })

  test("a 429 is a RowsRateLimitedError", async () => {
    stub(429)
    await expect(fetchRows("mix", [8], getToken)).rejects.toBeInstanceOf(
      RowsRateLimitedError,
    )
  })

  test("any other failure is a plain error", async () => {
    stub(503)
    const err = await fetchRowCards("comedy-movies", null, getToken)
      .then(() => null)
      .catch((e: unknown) => e)
    expect(err).toBeInstanceOf(Error)
    expect(err).not.toBeInstanceOf(RowsRateLimitedError)
  })
})

describe("retryRateLimited", () => {
  const live = new AbortController().signal

  // Answers each call with the next outcome, repeating the last one.
  function sequence(...outcomes: (Error | string)[]) {
    const request = async () => {
      const outcome = outcomes[Math.min(request.calls++, outcomes.length - 1)]
      if (outcome instanceof Error) throw outcome
      return outcome
    }
    request.calls = 0
    return request
  }

  test("succeeds after several 429s", async () => {
    const limited = new RowsRateLimitedError()
    const request = sequence(limited, limited, limited, "cards")

    expect(await retryRateLimited(request, live, 0)).toBe("cards")
    expect(request.calls).toBe(4)
  })

  test("gives up after 20 retries", async () => {
    const request = sequence(new RowsRateLimitedError())

    await expect(retryRateLimited(request, live, 0)).rejects.toBeInstanceOf(
      RowsRateLimitedError,
    )
    expect(request.calls).toBe(21)
  })

  test("does not retry any other error", async () => {
    const failure = new Error("status 503")
    const request = sequence(failure, "cards")

    await expect(retryRateLimited(request, live, 0)).rejects.toBe(failure)
    expect(request.calls).toBe(1)
  })

  test("stops once aborted", async () => {
    const controller = new AbortController()
    const request = sequence(new RowsRateLimitedError())

    const result = retryRateLimited(request, controller.signal, 0)
    controller.abort()

    await expect(result).rejects.toBe(controller.signal.reason)
    expect(request.calls).toBe(1)
  })
})
