import { afterEach, describe, expect, test } from "bun:test"

import {
  GatewaySessionExpiredError,
  SESSION_EXPIRED_TEXT,
  gatewayErrorText,
  gatewayFetch,
  withTimeout,
} from "./gateway"

const originalFetch = globalThis.fetch
afterEach(() => {
  globalThis.fetch = originalFetch
  Reflect.deleteProperty(globalThis, "window")
})

describe("gatewayFetch with getToken null", () => {
  test("sends no Authorization header and does not retry a 401", async () => {
    const calls: RequestInit[] = []
    globalThis.fetch = (async (_url: unknown, init?: RequestInit) => {
      calls.push(init ?? {})
      return new Response("", { status: 401 })
    }) as typeof fetch

    const res = await gatewayFetch("/guest/providers", {}, null)

    expect(res.status).toBe(401)
    expect(calls).toHaveLength(1)
    expect(new Headers(calls[0].headers).has("Authorization")).toBe(false)
  })
})

describe("gatewayFetch with a session", () => {
  function stub(...statuses: number[]) {
    const sent: (string | null)[] = []
    globalThis.fetch = (async (_url: unknown, init?: RequestInit) => {
      sent.push(new Headers(init?.headers).get("Authorization"))
      return new Response("", {
        status: statuses[sent.length - 1],
        headers: { "X-Correlation-ID": "id-1" },
      })
    }) as typeof fetch
    const asked: unknown[][] = []
    const getToken = async (...args: unknown[]) => {
      asked.push(args)
      return `token-${asked.length}`
    }
    return { sent, asked, getToken }
  }

  test("on the server, sends the session token, and throws on a 401 without retrying", async () => {
    const { sent, asked, getToken } = stub(401)

    const err = await gatewayFetch("/api/conversations", {}, getToken).catch(
      (e) => e,
    )

    expect(err).not.toBeInstanceOf(GatewaySessionExpiredError)
    expect(err.message).toBe(
      "gateway refused the session token for /api/conversations, correlation id id-1",
    )
    expect(asked).toEqual([[]])
    expect(sent).toEqual(["Bearer token-1"])
  })

  test("in the browser, sends a template token and retries a 401 with a fresh one", async () => {
    Object.assign(globalThis, { window: {} })
    const { sent, asked, getToken } = stub(401, 200)

    const res = await gatewayFetch("/api/conversations", {}, getToken)

    expect(res.status).toBe(200)
    expect(asked).toEqual([
      [{ template: "gateway" }],
      [{ template: "gateway", skipCache: true }],
    ])
    expect(sent).toEqual(["Bearer token-1", "Bearer token-2"])
  })
})

describe("gatewayErrorText", () => {
  test("returns the shared session-expired text for a GatewaySessionExpiredError", () => {
    expect(gatewayErrorText(new GatewaySessionExpiredError(), "fallback")).toBe(
      SESSION_EXPIRED_TEXT,
    )
  })

  test("returns the caller's fallback for any other error", () => {
    expect(gatewayErrorText(new Error("boom"), "fallback")).toBe("fallback")
  })
})

describe("withTimeout", () => {
  test("resolves with the promise's value when it settles first", async () => {
    const fast = new Promise<string>((resolve) =>
      setTimeout(() => resolve("done"), 5),
    )
    await expect(withTimeout(fast, 50)).resolves.toBe("done")
  })

  test("rejects once the timeout elapses before the promise settles", async () => {
    const slow = new Promise<string>((resolve) =>
      setTimeout(() => resolve("too late"), 50),
    )
    await expect(withTimeout(slow, 5)).rejects.toThrow("gateway call timed out")
  })

  test("propagates the wrapped promise's own rejection, not a timeout error", async () => {
    const failing = Promise.reject(new Error("boom"))
    await expect(withTimeout(failing, 50)).rejects.toThrow("boom")
  })
})
