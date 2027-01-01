import { describe, expect, test } from "bun:test"

import type { AgentProvider } from "./chat-socket"
import { SERVICES, serviceLinks } from "./service-links"

function provider(id: number): AgentProvider {
  return { provider_id: id, provider_name: `Service ${id}`, logo_url: null }
}

const links = (...ids: number[]) => serviceLinks(ids.map(provider))

describe("serviceLinks", () => {
  test("a service's other plans open the service", () => {
    expect(links(10)).toEqual([
      { name: "Prime Video", url: "https://www.primevideo.com" },
    ])
    expect(links(2)).toEqual([
      { name: "Apple TV", url: "https://tv.apple.com" },
    ])
  })

  test("two ids with one address make one line", () => {
    expect(links(8, 1796)).toEqual([
      { name: "Netflix", url: "https://www.netflix.com/browse" },
    ])
  })

  test("an unlisted service gets no line", () => {
    // 1794: Starz Amazon Channel, an add-on channel.
    expect(links(1794)).toEqual([])
    expect(links(1794, 15).map((l) => l.name)).toEqual(["Hulu"])
  })

  test("keeps the providers' order", () => {
    expect(links(337, 8, 15).map((l) => l.name)).toEqual([
      "Disney+",
      "Netflix",
      "Hulu",
    ])
  })

  test("each id belongs to one service, and there are 21", () => {
    const ids = SERVICES.flatMap((s) => s.ids)
    expect(new Set(ids).size).toBe(ids.length)
    expect(SERVICES).toHaveLength(21)
  })
})
