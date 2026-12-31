import type { AgentPick, AgentProvider } from "@/lib/chat-socket"

// How many service logos a chat card's bottom row has room for, before "+2".
export const CARD_LOGO_LIMIT = 4
// The same for the watchlist's smaller cards.
export const POSTER_LOGO_LIMIT = 3

// What a card or the details window says about where to watch a title.
//
// One rule everywhere, with no per-turn flag: included, else rentable, else
// "none". Included wins and the two never show together: a title the user
// already pays for must not be offered to them for money again.
// available_on has already been cut to the user's own services by the
// agent; rent_on has not, because those are stores rather than
// subscriptions. The agent caps rent_on (holster_catalog's
// RENT_STORE_LIMIT); `limit` cuts it too, so a longer list still fits a
// card's one line.
export type WhereToWatch =
  // Where the title streams could not be read: null, not an empty list, and
  // never to be read as "on none of your services".
  | { kind: "unknown" }
  | { kind: "streaming"; shown: AgentProvider[]; more: number }
  | { kind: "rent"; stores: AgentProvider[] }
  | { kind: "none" }

export function whereToWatch(
  pick: Pick<AgentPick, "available_on" | "rent_on">,
  limit = Infinity,
): WhereToWatch {
  const { available_on, rent_on } = pick
  if (available_on === null) return { kind: "unknown" }
  if (available_on.length > 0) {
    return {
      kind: "streaming",
      shown: available_on.slice(0, limit),
      more: Math.max(0, available_on.length - limit),
    }
  }
  if (rent_on && rent_on.length > 0) {
    return { kind: "rent", stores: rent_on.slice(0, limit) }
  }
  return { kind: "none" }
}

// Whether a card or the details window shows a score: TMDB gives an unrated
// title a 0.0 average, which would read as the worst score rather than none.
// Read from the average, not vote_count: Browse's RowCard carries only the
// average. TMDB's scores start at 0.5, so a title with votes has an average
// above 0.
export function isRated(title: { vote_average: number }): boolean {
  return title.vote_average > 0
}

export function formatRuntime(minutes: number | null): string | null {
  if (minutes == null) return null
  const h = Math.floor(minutes / 60)
  const m = minutes % 60
  return h > 0 ? `${h}h ${m}m` : `${m}m`
}

// "5 seasons · Ended", for a show. Any other status ("Returning Series",
// "In Production", ...) shows as the count alone.
export function showFacts(
  pick: Pick<AgentPick, "seasons" | "status">,
): string | null {
  const { seasons, status } = pick
  if (seasons == null) return null
  const count = seasons === 1 ? "1 season" : `${seasons} seasons`
  return status === "Ended" || status === "Canceled"
    ? `${count} · ${status}`
    : count
}
