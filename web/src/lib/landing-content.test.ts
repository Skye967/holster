import { describe, expect, test } from "bun:test"

import {
  answerCards,
  isLit,
  shownService,
  type LandingPoster,
  type LandingService,
} from "./landing-content"

function poster(
  tmdb_id: number,
  media_type: "movie" | "tv",
  services: number[],
): LandingPoster {
  return {
    tmdb_id,
    media_type,
    title: `Title ${tmdb_id}`,
    year: 2026,
    poster_url: `https://image.tmdb.org/t/p/w342/${tmdb_id}.jpg`,
    vote_average: 7,
    services,
  }
}

const services: LandingService[] = [
  { provider_id: 8, provider_name: "Netflix", logo_url: "https://x/n.jpg" },
  { provider_id: 15, provider_name: "Hulu", logo_url: "https://x/h.jpg" },
  { provider_id: 9, provider_name: "Prime Video", logo_url: "https://x/p.jpg" },
  { provider_id: 350, provider_name: "Apple TV", logo_url: "https://x/a.jpg" },
]

// Alternating movies and shows, each title on one or two services: the
// shape mergePosters gives, though not its exact order of services.
const posters = [
  poster(1, "movie", [8]),
  poster(2, "tv", [8]),
  poster(3, "movie", [15, 9]),
  poster(4, "tv", [15]),
  poster(5, "movie", [9]),
  poster(6, "tv", [9]),
  poster(7, "movie", [8]),
  poster(8, "tv", [8]),
  poster(9, "movie", [15]),
]

const ids = (cards: LandingPoster[]) => cards.map((p) => p.tmdb_id)

describe("answerCards", () => {
  test("with no picks, the first posters, movies and shows alike", () => {
    expect(ids(answerCards(posters, [], null))).toEqual([1, 2, 3, 4])
    expect(ids(answerCards(posters, [], "movie"))).toEqual([1, 3, 5, 7])
    expect(ids(answerCards(posters, [], "tv"))).toEqual([2, 4, 6, 8])
  })

  test("with one service picked, only its titles", () => {
    expect(ids(answerCards(posters, [8], null))).toEqual([1, 2, 7, 8])
    expect(ids(answerCards(posters, [8], "movie"))).toEqual([1, 7])
  })

  test("with several picked, the titles on any of them", () => {
    expect(ids(answerCards(posters, [8, 9], "movie"))).toEqual([1, 3, 5, 7])
    expect(ids(answerCards(posters, [15, 9], "tv"))).toEqual([4, 6])
  })

  test("a service with nothing gives no cards", () => {
    expect(answerCards(posters, [350], null)).toEqual([])
  })

  test("a title on two services answers for either", () => {
    expect(ids(answerCards(posters, [9], "movie"))).toEqual([3, 5])
    expect(ids(answerCards(posters, [15], "movie"))).toEqual([3, 9])
  })
})

describe("isLit", () => {
  test("every poster with nothing picked, then only the picked services'", () => {
    expect(posters.every((p) => isLit(p, []))).toBe(true)
    expect(posters.filter((p) => isLit(p, [9])).map((p) => p.tmdb_id)).toEqual([
      3, 5, 6,
    ])
  })
})

describe("shownService", () => {
  test("a picked service's logo, else the first", () => {
    expect(shownService(posters[2], [9], services)?.provider_name).toBe(
      "Prime Video",
    )
    expect(shownService(posters[2], [], services)?.provider_name).toBe("Hulu")
    expect(shownService(posters[2], [8], services)?.provider_name).toBe("Hulu")
  })
})
