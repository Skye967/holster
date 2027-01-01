import type { RowCard } from "@/lib/rows"

// What the landing page shows, and the picks that choose among it. Shared by
// the page's client component and by landing.ts, which fetches it; nothing
// here touches the network.

// Shared by the landing page, its metadata and its link-preview image.
export const HEADLINE =
  "Find something to watch on the services you already pay for."
export const PITCH =
  "Holster searches all your streaming services at once. Say what you're in the mood for, or browse them all together. Free, no account needed."

// What /guest/providers returns for each service, as streaming-picker.tsx
// reads it.
export interface CatalogProvider {
  provider_id: number
  provider_name: string
  logo_url: string | null
}

// A service the page offers as a switch: one with a logo.
export type LandingService = CatalogProvider & { logo_url: string }

// services: the provider ids of every landing service the title is on, in
// LandingData.services order.
export type LandingPoster = RowCard & { services: number[] }

export interface LandingData {
  services: LandingService[]
  posters: LandingPoster[]
  // A browse row's id to the poster shown beside its name. A row is missing
  // when its request failed or it had nothing left to show.
  browse: Record<string, string>
}

// The browse rows named in the Browse section, in the order shown. Each
// rowId gets a poster beside its name: landing.ts fetches every one that
// isn't among its LANDING_ROWS. The headings are rows.py's ROWS and
// PICK_POOL headings.
export const BROWSE_NAMES: { heading: string; rowId?: string }[] = [
  { heading: "Popular new movies", rowId: "popular-new-movies" },
  { heading: "Hidden gem shows", rowId: "hidden-gem-shows" },
  { heading: "The friend group", rowId: "the-friend-group" },
  { heading: "Crime shows" },
  { heading: "Family movie night" },
  { heading: "World cinema" },
  { heading: "Popular new shows", rowId: "popular-new-shows" },
  { heading: "Critically acclaimed movies" },
  { heading: "Anime series", rowId: "anime-series" },
  { heading: "Newest shows" },
]

// The cards one sample answer shows.
const ANSWER_SIZE = 4

// With nothing picked every poster is lit; otherwise those on a picked service.
export function isLit(poster: LandingPoster, picks: number[]): boolean {
  return picks.length === 0 || poster.services.some((s) => picks.includes(s))
}

// A sample answer: the first ANSWER_SIZE lit posters, of one kind or both.
// Empty when the picks have nothing of that kind. The posters' order already
// takes turns between services and between movies and shows
// (fetchLandingData, mergePosters).
export function answerCards(
  posters: LandingPoster[],
  picks: number[],
  kind: RowCard["media_type"] | null,
): LandingPoster[] {
  return posters
    .filter((p) => isLit(p, picks) && (kind === null || p.media_type === kind))
    .slice(0, ANSWER_SIZE)
}

// The service whose logo a poster wears: a picked one when there is one.
// undefined only for a poster on no listed service, which mergePosters never
// makes.
export function shownService(
  poster: LandingPoster,
  picks: number[],
  services: LandingService[],
): LandingService | undefined {
  const id =
    poster.services.find((s) => picks.includes(s)) ?? poster.services[0]
  return services.find((s) => s.provider_id === id)
}
