import { gatewayFetch, withTimeout } from "@/lib/gateway"
import { ROW_SIZE, fetchRowCards, type RowCard } from "@/lib/rows"
import { verdictKey } from "@/lib/verdicts"

// Shared by the landing page, its metadata and its link-preview image.
export const HEADLINE =
  "Find something to watch on the services you already pay for."
export const PITCH =
  "Holster searches all your streaming services at once. Say what you're in the mood for, or browse them all together. Free, no account needed."

// TMDB provider ids, in the order the posters take turns. A subset of
// streaming-picker.tsx's DEFAULT_PROVIDER_IDS.
const LANDING_PROVIDER_IDS = [
  8, // Netflix
  15, // Hulu
  9, // Amazon Prime Video
  337, // Disney Plus
  1899, // HBO Max
  350, // Apple TV
]

// Row ids from holster_catalog's rows.py; neither is shuffled, so a refresh
// within the day gives the same posters.
const LANDING_ROWS = ["popular-new-movies", "popular-new-shows"]

export type LandingPoster = RowCard & { service: string; logo_url: string }

// What /guest/providers returns for each service, as streaming-picker.tsx
// reads it.
export interface CatalogProvider {
  provider_id: number
  provider_name: string
  logo_url: string | null
}

export interface ServiceRow {
  providerId: number
  cards: RowCard[]
}

// One row request per service, so each poster carries the logo of a service it
// is on: 12 calls plus the catalog. /guest/providers is not rate limited; the
// row calls all come from the web server's address, one bucket in the
// gateway's per-IP row limiter (gateway/rows.go: a burst of 20, refilled at
// one a second). That is a bucket of its own when the web server reaches the
// gateway on GATEWAY_SERVICE_URL; under `bun run dev` on the host it is
// localhost's, shared with the browser. getLandingPosters below keeps it to
// one fetch at a time.
//
// Throws if any call fails, never resolving to a partial or empty list, so a
// bad set is never saved over the last good one.
export async function fetchLandingPosters(): Promise<LandingPoster[]> {
  const catalog = gatewayFetch("/guest/providers", {}, null).then((res) => {
    if (!res.ok) throw new Error(`status ${res.status}`)
    return res.json() as Promise<CatalogProvider[]>
  })
  const rows = Promise.all(
    LANDING_ROWS.flatMap((rowId) =>
      LANDING_PROVIDER_IDS.map(async (providerId) => ({
        providerId,
        cards: (await fetchRowCards(rowId, [providerId], null)).cards,
      })),
    ),
  )
  const [providers, cards] = await Promise.all([catalog, rows])
  return mergePosters(providers, cards)
}

// Above the gateway's own bound on each row call, watchlistTimeout (20s). It
// bounds the promise, so the page stops waiting; the sockets close on their
// own.
const LANDING_TIMEOUT_MS = 25_000

// Longer than the row bucket takes to refill from empty (20 tokens at one a
// second): a fetch that fails part way has spent tokens on the calls that got
// through, and an immediate retry would meet 429s and drain it again.
const RETRY_AFTER_MS = 60_000

const DAY_MS = 24 * 60 * 60_000

// Kept in this module, one copy per server process, which is enough with one
// web container. Not Next's unstable_cache: its entries are read with the
// page's implicit tags, so guest-actions.ts's revalidatePath("/", "layout")
// on every guest tick would throw the posters away. Lost on a restart; the
// first visit after refetches.
let saved: { posters: LandingPoster[]; at: number } | null = null
let inflight: Promise<void> | null = null
let failedAt = -Infinity

// One fetch at a time however many visitors ask. A failure is logged here and
// leaves saved as it was.
function refresh(): Promise<void> {
  inflight ??= withTimeout(fetchLandingPosters(), LANDING_TIMEOUT_MS)
    .then((posters) => {
      saved = { posters, at: Date.now() }
    })
    .catch((err) => {
      failedAt = Date.now()
      console.error("landing posters failed", err)
    })
    .finally(() => {
      inflight = null
    })
  return inflight
}

// What the landing page shows, saved for a day and shared by every visitor.
// After the day the saved posters are returned at once while one refresh runs
// on past the response, which the self-hosted Node server allows. With
// nothing saved it waits on the fetch. Never rejects: with nothing saved and
// the fetch failed, or within RETRY_AFTER_MS of a failure, it is [], and the
// page shows without posters.
export async function getLandingPosters(): Promise<LandingPoster[]> {
  const fresh = saved !== null && Date.now() - saved.at < DAY_MS
  if (!fresh && Date.now() - failedAt >= RETRY_AFTER_MS) {
    const pending = refresh()
    if (!saved) await pending
  }
  return saved?.posters ?? []
}

// Takes one card from each row in turn, so the first few posters show one per
// service. A title on more than one service keeps the first one's logo. A
// service missing from the catalog, or with no logo, is left out: every
// poster carries a logo.
export function mergePosters(
  catalog: CatalogProvider[],
  rows: ServiceRow[],
): LandingPoster[] {
  const byId = new Map(catalog.map((p) => [p.provider_id, p]))
  const usable = rows.flatMap(({ providerId, cards }) => {
    const p = byId.get(providerId)
    return p?.logo_url
      ? [{ cards, service: p.provider_name, logo_url: p.logo_url }]
      : []
  })
  const longest = Math.max(0, ...usable.map((r) => r.cards.length))
  const seen = new Set<string>()
  const posters: LandingPoster[] = []
  for (let i = 0; i < longest; i++) {
    for (const { cards, service, logo_url } of usable) {
      const card = cards[i]
      if (!card) continue
      const key = verdictKey(card.tmdb_id, card.media_type)
      if (seen.has(key)) continue
      seen.add(key)
      posters.push({ ...card, service, logo_url })
      if (posters.length === ROW_SIZE) return posters
    }
  }
  return posters
}
