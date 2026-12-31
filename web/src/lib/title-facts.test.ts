import { describe, expect, test } from "bun:test"

import type { AgentProvider } from "./chat-socket"
import {
  CARD_LOGO_LIMIT,
  isRated,
  showFacts,
  whereToWatch,
} from "./title-facts"

function provider(id: number, logo = true): AgentProvider {
  return {
    provider_id: id,
    provider_name: `Service ${id}`,
    logo_url: logo ? `https://image.tmdb.org/t/p/w92/${id}.jpg` : null,
  }
}

const services = (n: number) =>
  Array.from({ length: n }, (_, i) => provider(i + 1))

function ids(where: ReturnType<typeof whereToWatch>): number[] {
  if (where.kind === "streaming") return where.shown.map((p) => p.provider_id)
  if (where.kind === "rent") return where.stores.map((p) => p.provider_id)
  return []
}

describe("whereToWatch on a card", () => {
  const card = (
    available_on: AgentProvider[] | null,
    rent_on: AgentProvider[] | null,
  ) => whereToWatch({ available_on, rent_on }, CARD_LOGO_LIMIT)

  test("one service", () => {
    const where = card(services(1), [])
    expect(where).toMatchObject({ kind: "streaming", more: 0 })
    expect(ids(where)).toEqual([1])
  })

  test("four services fill the row with nothing over", () => {
    const where = card(services(4), [])
    expect(where).toMatchObject({ kind: "streaming", more: 0 })
    expect(ids(where)).toEqual([1, 2, 3, 4])
  })

  test("six services show four, then two more", () => {
    const where = card(services(6), [])
    expect(where).toMatchObject({ kind: "streaming", more: 2 })
    expect(ids(where)).toEqual([1, 2, 3, 4])
  })

  test("a service with no logo is kept", () => {
    const where = card([provider(1), provider(2, false)], [])
    expect(where.kind === "streaming" && where.shown[1].logo_url).toBeNull()
    expect(ids(where)).toEqual([1, 2])
  })

  test("none of the user's services, with stores, offers the stores", () => {
    const where = card([], [provider(10), provider(11)])
    expect(where.kind).toBe("rent")
    expect(ids(where)).toEqual([10, 11])
  })

  test("none of the user's services, and no store", () => {
    expect(card([], [])).toEqual({ kind: "none" })
  })

  test("a failed check is unknown, not none", () => {
    expect(card(null, null)).toEqual({ kind: "unknown" })
  })

  test("stores past the card's limit are cut", () => {
    const where = card([], services(6))
    expect(where.kind).toBe("rent")
    expect(ids(where)).toEqual([1, 2, 3, 4])
  })

  test("a service the user has wins over a store", () => {
    expect(card(services(1), [provider(10)]).kind).toBe("streaming")
  })
})

test("the details window names every service", () => {
  const where = whereToWatch({ available_on: services(6), rent_on: [] })
  expect(where).toMatchObject({ kind: "streaming", more: 0 })
  expect(ids(where)).toHaveLength(6)
})

describe("showFacts", () => {
  test("an ended show", () => {
    expect(showFacts({ seasons: 5, status: "Ended" })).toBe("5 seasons · Ended")
  })

  test("a canceled show", () => {
    expect(showFacts({ seasons: 1, status: "Canceled" })).toBe(
      "1 season · Canceled",
    )
  })

  test("a running show shows only the count", () => {
    expect(showFacts({ seasons: 3, status: "Returning Series" })).toBe(
      "3 seasons",
    )
  })

  test("a movie, or a status with no count, says nothing", () => {
    expect(showFacts({})).toBeNull()
    expect(showFacts({ status: "Ended" })).toBeNull()
  })
})

describe("whether a title shows a rating", () => {
  test("a 0.0 average is no rating, not the worst one", () => {
    expect(isRated({ vote_average: 0 })).toBe(false)
    expect(isRated({ vote_average: 0.5 })).toBe(true)
    expect(isRated({ vote_average: 7.3 })).toBe(true)
  })
})
