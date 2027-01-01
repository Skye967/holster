import type { AgentPick } from "@/lib/chat-socket"
import { gatewayFetch, type GetToken } from "@/lib/gateway"

// These mirror gateway/rows.go's agentRowEntry, agentRowCard, agentRowCards
// and agentRowPage — field names must match their JSON tags exactly.
export interface RowEntry {
  id: string
  heading: string
}

// The sides of Browse, in the switch's order. The values mirror
// gateway/rows.go's rowSide, which refuses any other.
export const SIDES = [
  { value: "mix", label: "Mix" },
  { value: "movies", label: "Movies" },
  { value: "shows", label: "TV shows" },
] as const

export type Side = (typeof SIDES)[number]["value"]

// The side in Browse's link, and the cookie that holds the one last tapped.
export const SIDE_PARAM = "side"
export const SIDE_COOKIE = "browse_side"

// The only parser for both, which anyone can edit: anything but a side is
// null, as if it weren't there. An array is a parameter given twice.
export function parseSide(
  value: string | string[] | null | undefined,
): Side | null {
  return SIDES.find((side) => side.value === value)?.value ?? null
}

export function browseHref(side: Side): string {
  return `/browse?${SIDE_PARAM}=${side}`
}

export interface RowCard {
  tmdb_id: number
  media_type: "movie" | "tv"
  title: string
  year: number | null
  poster_url: string
  vote_average: number
}

// For "Today's pick", id is the chosen row's and heading is "Today's pick: "
// and that row's. A pick with no cards keeps "todays-pick".
export interface RowCards {
  id: string
  heading: string
  cards: RowCard[]
  total_results: number
}

export interface RowPage {
  cards: RowCard[]
  page: number
  total_pages: number
  total_results: number
}

// Mirrors rows.py's MIN_ROW_CARDS: a row with fewer can't fill a screen, so
// the page leaves it out.
export const MIN_ROW_CARDS = 6

// Mirrors tmdb.py's PAGE_SIZE: the most cards a row shows, and a page of
// everything it matches.
export const ROW_SIZE = 20

// Shown when nothing on the page could load; shared by the list and the rows.
export const ROWS_FAILED_TEXT =
  "Can't load titles right now — give it a minute and try again"

// Thrown on the gateway's 429 (its row limiter, or its separate one for
// details): a wait, not a failure.
export class RowsRateLimitedError extends Error {}

// providers is null for an account, whose services the gateway reads from its
// own rows; a guest has none there, so it uses the guest routes and sends its
// ticked services. getToken is never called for a guest, so a server-side
// guest caller with no session (landing.ts) passes null.
//
// No client timeout, for watchlist.ts's reason: the gateway gives its agent
// call watchlistTimeout (20s), after an account's own lookup of up to 2s, and a
// shorter bound here would abort a row that might still arrive.
//
// A null body is a GET. Content-Type is sent on both routes' POSTs, as the
// verdict PUTs do: the guest route 415s without it.
async function rowsFetch<T>(
  path: string,
  body: object | null,
  providers: number[] | null,
  getToken: GetToken | null,
): Promise<T> {
  const guest = providers !== null
  const res = await gatewayFetch(
    `${guest ? "/guest" : "/api"}${path}`,
    body === null
      ? {}
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ ...body, ...(guest && { providers }) }),
        },
    guest ? null : getToken,
  )
  if (res.status === 429) throw new RowsRateLimitedError()
  if (!res.ok) throw new Error(`status ${res.status}`)
  return res.json()
}

// One side's rows for today, in page order.
export function fetchRows(
  side: Side,
  providers: number[] | null,
  getToken: GetToken,
): Promise<RowEntry[]> {
  return rowsFetch(`/rows?side=${side}`, null, providers, getToken)
}

// The cards one row shows today.
export function fetchRowCards(
  rowId: string,
  providers: number[] | null,
  getToken: GetToken | null,
): Promise<RowCards> {
  return rowsFetch("/rows/cards", { row_id: rowId }, providers, getToken)
}

// One page of everything a row matches, in the row's own order. Takes a real
// row's id: the agent refuses "todays-pick" here.
export function fetchRowPage(
  rowId: string,
  page: number,
  providers: number[] | null,
  getToken: GetToken,
): Promise<RowPage> {
  return rowsFetch("/rows/page", { row_id: rowId, page }, providers, getToken)
}

// Everything about one title, with where to watch it on the caller's services.
// A TMDB failure, or an id TMDB no longer has, is a 200 marked unavailable
// whose other fields are zero values, so it is thrown like any other failure.
export async function fetchTitleDetails(
  { tmdb_id, media_type }: Pick<RowCard, "tmdb_id" | "media_type">,
  providers: number[] | null,
  getToken: GetToken,
): Promise<AgentPick> {
  const pick = await rowsFetch<AgentPick>(
    "/titles/details",
    { tmdb_id, media_type },
    providers,
    getToken,
  )
  if (pick.unavailable) throw new Error("title unavailable")
  return pick
}

// The gateway refills one request a second for all of a caller's rows
// together, so of the rows refused at the same moment only one gets through
// each second. The bound leaves room for all three sides opened at once: 3
// lists and 34 different rows in season (rows.py's SIDES), less the burst of 20
// (defaultRowRateBurst), leaves 17 to take turns. It is no guarantee: "See
// all" pages spend the same limit, and guests are counted by IP address, so
// those on one network share the refill.
const MAX_RETRIES = 20

// Repeats a request while the gateway answers 429, and only then: any other
// error is thrown at once. Aborting the signal stops the waiting, so a page
// the user has left doesn't keep spending the limit; it does not cancel a
// request already sent. delayMs is a parameter for the tests.
export async function retryRateLimited<T>(
  request: () => Promise<T>,
  signal: AbortSignal,
  delayMs = 1000,
): Promise<T> {
  for (let retries = 0; ; retries++) {
    try {
      return await request()
    } catch (err) {
      if (!(err instanceof RowsRateLimitedError) || retries === MAX_RETRIES) {
        throw err
      }
    }
    await new Promise((resolve) => setTimeout(resolve, delayMs))
    signal.throwIfAborted()
  }
}
