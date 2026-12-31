import type { AgentPick } from "@/lib/chat-socket"
import { gatewayFetch, type GetToken } from "@/lib/gateway"
import type { RowEntry } from "@/lib/rows"

// No withTimeout/AbortSignal.timeout here, unlike verdicts.ts's fetchVerdicts
// or subscriptions.ts's needsOnboarding — those endpoints are DB-only and
// fast. GET /api/watchlist can legitimately block up to
// gateway/watchlist.go's own watchlistTimeout (20s, TMDB-backed),
// so this follows streaming-picker.tsx's pattern for the same reason: a
// client-side bound shorter than the server's own would abort a request
// that was always going to succeed.
export async function fetchWatchlist(getToken: GetToken): Promise<AgentPick[]> {
  const res = await gatewayFetch("/api/watchlist", {}, getToken)
  if (!res.ok) throw new Error(`status ${res.status}`)
  return res.json()
}

// How the page lays out as the list grows. The numbers are judgment calls,
// not taken from any study: a list this size or smaller is one grid, newest
// first; a longer one is genre rows; with at least SPLIT_MIN movies and
// SPLIT_MIN shows, a switch splits the two, each side with its own rows.
// web/README.md's /watchlist row states both numbers.
const GRID_LIMIT = 20
const SPLIT_MIN = 15
// The cards a row shows before its "See all".
export const WATCHLIST_ROW_SIZE = 20

// TMDB genre ids, movie and TV merged: the lists share the ids of the genres
// they have in common (holster_catalog's MOVIE_GENRES and TV_GENRES). In
// table order, which breaks ties between rows of the same size. TV Movie
// (10770) is in none: it says how a movie was released, not what it is about.
const GENRE_ROWS: (RowEntry & { genres: number[] })[] = [
  { id: "action", heading: "Action & Adventure", genres: [28, 12, 10759] },
  { id: "comedy", heading: "Comedy", genres: [35] },
  { id: "drama", heading: "Drama", genres: [18, 10766] },
  { id: "crime", heading: "Crime & Thriller", genres: [80, 53, 9648] },
  { id: "scifi", heading: "Sci-Fi & Fantasy", genres: [878, 14, 10765] },
  { id: "horror", heading: "Horror", genres: [27] },
  { id: "romance", heading: "Romance", genres: [10749] },
  { id: "animation", heading: "Animation", genres: [16] },
  { id: "kids", heading: "Kids & Family", genres: [10751, 10762] },
  { id: "documentary", heading: "Documentary", genres: [99] },
  { id: "history", heading: "History & War", genres: [36, 10752, 10768] },
  { id: "reality", heading: "Reality & Talk", genres: [10764, 10767, 10763] },
  { id: "music", heading: "Music", genres: [10402] },
  { id: "western", heading: "Western", genres: [37] },
]

const MORE_ROW: RowEntry = { id: "more", heading: "More" }

// seeAll is decided once, from the count at load, like the rest of the
// layout: a row that drops to WATCHLIST_ROW_SIZE during the visit keeps its
// "See all", so the window it opens never loses the triggers focus returns
// to.
export interface WatchlistRow extends RowEntry {
  seeAll: boolean
}

// Chosen once, when the page loads, and held for the visit.
export type WatchlistLayout =
  | { kind: "grid" }
  | { kind: "rows"; rows: WatchlistRow[] }
  | {
      kind: "split"
      movies: WatchlistRow[]
      shows: WatchlistRow[]
      opening: "movie" | "tv"
    }

// Every row a title belongs in: TMDB doesn't say which of its genres is the
// main one, so it goes in each that fits. A title that couldn't load goes in
// "More": its other fields are zero values.
export function rowIdsFor(pick: AgentPick): string[] {
  if (pick.unavailable) return [MORE_ROW.id]
  const ids = GENRE_ROWS.filter((row) =>
    row.genres.some((g) => pick.genre_ids.includes(g)),
  ).map((row) => row.id)
  return ids.length > 0 ? ids : [MORE_ROW.id]
}

// Each row's titles, by row id, in one pass; a row with no titles has no
// entry. items is newest first, as GET /api/watchlist sends it, and a row
// keeps that order.
export function groupByRow(items: AgentPick[]): Map<string, AgentPick[]> {
  const groups = new Map<string, AgentPick[]>()
  for (const pick of items) {
    for (const id of rowIdsFor(pick)) {
      const row = groups.get(id)
      if (row) row.push(pick)
      else groups.set(id, [pick])
    }
  }
  return groups
}

// The movies and the shows, each in the list's order. Titles that couldn't
// load are kept: they still carry their media_type.
export function splitByType(items: AgentPick[]): {
  movies: AgentPick[]
  shows: AgentPick[]
} {
  return {
    movies: items.filter((p) => p.media_type === "movie"),
    shows: items.filter((p) => p.media_type === "tv"),
  }
}

// The rows with any titles: biggest first, ties in GENRE_ROWS order (sort is
// stable), "More" always last.
function planRows(items: AgentPick[]): WatchlistRow[] {
  const groups = groupByRow(items)
  const size = (row: RowEntry) => groups.get(row.id)?.length ?? 0
  const genres = GENRE_ROWS.filter((row) => size(row) > 0).sort(
    (a, b) => size(b) - size(a),
  )
  const rows = size(MORE_ROW) > 0 ? [...genres, MORE_ROW] : genres
  return rows.map((row) => ({
    id: row.id,
    heading: row.heading,
    seeAll: size(row) > WATCHLIST_ROW_SIZE,
  }))
}

// Titles that couldn't load count toward both limits: they still carry their
// id and media_type.
export function planWatchlist(items: AgentPick[]): WatchlistLayout {
  if (items.length <= GRID_LIMIT) return { kind: "grid" }
  const { movies, shows } = splitByType(items)
  if (movies.length < SPLIT_MIN || shows.length < SPLIT_MIN) {
    return { kind: "rows", rows: planRows(items) }
  }
  return {
    kind: "split",
    movies: planRows(movies),
    shows: planRows(shows),
    opening: items[0].media_type,
  }
}
