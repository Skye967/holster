import { afterEach, describe, expect, test } from "bun:test"

import {
  ResultsRateLimitedError,
  ResultsRejectedError,
  fetchResultsPage,
} from "./results"

const search = { genres: ["comedy"], media_type: "movie" }
const page = { picks: [], page: 2, total_pages: 62, total_results: 1240 }

describe("fetchResultsPage", () => {
  const originalFetch = globalThis.fetch
  afterEach(() => {
    globalThis.fetch = originalFetch
  })

  function stub(status: number) {
    const calls: { url: string; init: RequestInit }[] = []
    globalThis.fetch = (async (url: unknown, init?: RequestInit) => {
      calls.push({ url: String(url), init: init ?? {} })
      return new Response(JSON.stringify(page), { status })
    }) as typeof fetch
    return calls
  }

  const getToken = async () => "token"

  test("an account posts to its route with a token and no providers", async () => {
    const calls = stub(200)

    const res = await fetchResultsPage(search, ["recent"], 2, null, getToken)

    expect(res).toEqual(page)
    expect(calls).toHaveLength(1)
    const { url, init } = calls[0]
    expect(url.endsWith("/api/results/page")).toBe(true)
    expect(init.method).toBe("POST")
    const headers = new Headers(init.headers)
    expect(headers.get("Authorization")).toBe("Bearer token")
    expect(headers.get("Content-Type")).toBe("application/json")
    expect(JSON.parse(init.body as string)).toEqual({
      search,
      relaxed: ["recent"],
      page: 2,
    })
  })

  test("a guest posts to the guest route with its providers and no token", async () => {
    const calls = stub(200)
    const noToken = (() => {
      throw new Error("a guest page asked for a token")
    }) as never

    await fetchResultsPage(search, undefined, 1, [8, 337], noToken)

    const { url, init } = calls[0]
    expect(url.endsWith("/guest/results/page")).toBe(true)
    const headers = new Headers(init.headers)
    expect(headers.has("Authorization")).toBe(false)
    expect(headers.get("Content-Type")).toBe("application/json")
    expect(JSON.parse(init.body as string)).toEqual({
      search,
      page: 1,
      providers: [8, 337],
    })
  })

  test("a 429 is a ResultsRateLimitedError", async () => {
    stub(429)
    await expect(
      fetchResultsPage(search, undefined, 1, [8], getToken),
    ).rejects.toBeInstanceOf(ResultsRateLimitedError)
  })

  test("a 400 is a ResultsRejectedError", async () => {
    stub(400)
    await expect(
      fetchResultsPage(search, undefined, 1, null, getToken),
    ).rejects.toBeInstanceOf(ResultsRejectedError)
  })

  test("any other failure is a plain error", async () => {
    stub(503)
    const err = await fetchResultsPage(search, undefined, 1, null, getToken)
      .then(() => null)
      .catch((e: unknown) => e)
    expect(err).toBeInstanceOf(Error)
    expect(err).not.toBeInstanceOf(ResultsRateLimitedError)
    expect(err).not.toBeInstanceOf(ResultsRejectedError)
  })
})
