import { gatewayFetch, withTimeout } from "@/lib/gateway"
import {
  BROWSE_NAMES,
  type CatalogProvider,
  type LandingData,
  type LandingPoster,
  type LandingService,
} from "@/lib/landing-content"
import { fetchRowCards, type RowCard } from "@/lib/rows"
import { verdictKey } from "@/lib/verdicts"

// TMDB provider ids, in the order the posters and the switches take turns. A
// subset of streaming-picker.tsx's DEFAULT_PROVIDER_IDS.
const LANDING_PROVIDER_IDS = [
  8, // Netflix
  15, // Hulu
  9, // Amazon Prime Video
  337, // Disney Plus
  1899, // HBO Max
  350, // Apple TV
]

// Row ids from holster_catalog's rows.py, with the kind of title each holds.
// These two are asked once per service; the other browse rows are asked once
// for all six services.
const LANDING_ROWS: Record<string, RowCard["media_type"]> = {
  "popular-new-movies": "movie",
  "popular-new-shows": "tv",
}
const LANDING_ROW_IDS = Object.keys(LANDING_ROWS)

// The rest of the rows the Browse section shows a poster for.
const BROWSE_ROWS = BROWSE_NAMES.flatMap(({ rowId }) =>
  rowId && !(rowId in LANDING_ROWS) ? [rowId] : [],
)

// How many of each service's row become posters: enough for four answer cards
// of one kind with a single service picked. Every card of the row still counts
// for which services a title is on.
const PER_SERVICE_ROW = 4

export interface ServiceRow {
  providerId: number
  cards: RowCard[]
}

export interface BrowseRow {
  rowId: string
  cards: RowCard[] | null
}

// One request per service and row, so each poster knows every landing service
// it is on, plus one per BROWSE_ROWS row: 15 calls and the catalog, a count
// that BROWSE_NAMES sets. /guest/providers is not rate limited; the row calls
// all come from the web server's address, one bucket in the gateway's per-IP
// row limiter, whose burst is gateway/rows.go's defaultRowRateBurst (20),
// refilled at one a second. That is a bucket of its own when the web server
// reaches the gateway on GATEWAY_SERVICE_URL; under `bun run dev` on the host
// it is localhost's, shared with the browser. refresh() below keeps it to one
// fetch at a time.
//
// Throws if the catalog or any service's row fails, never resolving to a
// partial or empty set, so a bad set is never saved over the last good one. A
// browse row that fails only leaves its name without a poster.
export async function fetchLandingData(): Promise<LandingData> {
  const catalog = gatewayFetch("/guest/providers", {}, null).then((res) => {
    if (!res.ok) throw new Error(`status ${res.status}`)
    return res.json() as Promise<CatalogProvider[]>
  })
  // Each service's other row comes half the list later, and neighbours
  // alternate movies and shows, so the first few posters span both services
  // and kinds.
  const rows = Promise.all(
    [0, 1].flatMap((pass) =>
      LANDING_PROVIDER_IDS.map(async (providerId, i) => {
        const rowId = LANDING_ROW_IDS[(i + pass) % LANDING_ROW_IDS.length]
        return {
          providerId,
          cards: (await fetchRowCards(rowId, [providerId], null)).cards,
        }
      }),
    ),
  )
  const browse = Promise.all(
    BROWSE_ROWS.map(async (rowId) => {
      try {
        const { cards } = await fetchRowCards(rowId, LANDING_PROVIDER_IDS, null)
        return { rowId, cards }
      } catch (err) {
        console.error("landing browse row failed", rowId, err)
        return { rowId, cards: null }
      }
    }),
  )
  const [providers, cards, browseRows] = await Promise.all([
    catalog,
    rows,
    browse,
  ])
  const { services, posters } = mergePosters(providers, cards)
  return { services, posters, browse: browsePosters(posters, browseRows) }
}

export const NO_LANDING_DATA: LandingData = {
  services: [],
  posters: [],
  browse: {},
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
let saved: { data: LandingData; at: number } | null = null
let inflight: Promise<void> | null = null
let failedAt = -Infinity

// One fetch at a time however many visitors ask. A failure is logged here and
// leaves saved as it was.
function refresh(): Promise<void> {
  inflight ??= withTimeout(fetchLandingData(), LANDING_TIMEOUT_MS)
    .then((data) => {
      saved = { data, at: Date.now() }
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

// What the landing page shows, saved for a day and shared by every visitor;
// the sign-in and sign-up pages' poster wall ((auth)/layout.tsx) reads the
// same.
// After the day the saved data is returned at once while one refresh runs on
// past the response, which the self-hosted Node server allows. With nothing
// saved it waits on the fetch. Never rejects: with nothing saved and the fetch
// failed, or within RETRY_AFTER_MS of a failure, it is NO_LANDING_DATA, and
// the pages show without posters.
export async function getLandingData(): Promise<LandingData> {
  const fresh = saved !== null && Date.now() - saved.at < DAY_MS
  if (!fresh && Date.now() - failedAt >= RETRY_AFTER_MS) {
    const pending = refresh()
    if (!saved) await pending
  }
  return saved?.data ?? NO_LANDING_DATA
}

// The services with a logo, in the order they first appear in rows, and the
// first PER_SERVICE_ROW cards of each row, one from each row in turn, each
// title once. A poster lists every usable service whose row holds it
// anywhere, not only the row it was taken from, so a title on Netflix and
// Hulu is lit for someone who picks Hulu. A service missing from the catalog,
// or with no logo, is left out.
export function mergePosters(
  catalog: CatalogProvider[],
  rows: ServiceRow[],
): { services: LandingService[]; posters: LandingPoster[] } {
  const byId = new Map(catalog.map((p) => [p.provider_id, p]))
  const services: LandingService[] = []
  for (const { providerId } of rows) {
    const p = byId.get(providerId)
    if (p?.logo_url && !services.some((s) => s.provider_id === providerId)) {
      services.push({ ...p, logo_url: p.logo_url })
    }
  }
  const usable = rows.filter((r) =>
    services.some((s) => s.provider_id === r.providerId),
  )

  const onServices = new Map<string, Set<number>>()
  for (const { providerId, cards } of usable) {
    for (const card of cards) {
      const key = verdictKey(card.tmdb_id, card.media_type)
      onServices.set(key, (onServices.get(key) ?? new Set()).add(providerId))
    }
  }
  // In `services` order, which is the order LandingPoster promises.
  const servicesOf = (key: string) =>
    services
      .map((s) => s.provider_id)
      .filter((id) => onServices.get(key)?.has(id))

  const posters: LandingPoster[] = []
  const seen = new Set<string>()
  for (let i = 0; i < PER_SERVICE_ROW; i++) {
    for (const { cards } of usable) {
      const card = cards[i]
      if (!card) continue
      const key = verdictKey(card.tmdb_id, card.media_type)
      if (seen.has(key)) continue
      seen.add(key)
      posters.push({ ...card, services: servicesOf(key) })
    }
  }
  return { services, posters }
}

// One poster per browse row shown beside its name, none used twice in the
// section: rows overlap, and the LANDING_ROWS posters come from `posters`. A
// row with nothing left, or that failed, is left out.
export function browsePosters(
  posters: LandingPoster[],
  rows: BrowseRow[],
): Record<string, string> {
  const used = new Set<string>()
  const browse: Record<string, string> = {}
  const own = Object.entries(LANDING_ROWS).map(([rowId, kind]) => ({
    rowId,
    cards: posters.filter((p) => p.media_type === kind),
  }))
  for (const { rowId, cards } of [...own, ...rows]) {
    const card = cards?.find(
      (c) => !used.has(verdictKey(c.tmdb_id, c.media_type)),
    )
    if (!card) continue
    used.add(verdictKey(card.tmdb_id, card.media_type))
    browse[rowId] = card.poster_url
  }
  return browse
}
