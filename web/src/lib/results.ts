import type { AgentPick } from "@/lib/chat-socket"
import { gatewayFetch, type GetToken } from "@/lib/gateway"

// Mirrors gateway/results.go's agentResultsPage — field names must match its
// JSON tags exactly. total_pages stops at TMDB's last page (500);
// total_results does not, so the caller can say "10,000+".
export interface ResultsPage {
  picks: AgentPick[]
  page: number
  total_pages: number
  total_results: number
}

// Thrown on the gateway's 429 (results.go's page limiter): a wait, not a
// failure, so the caller asks for a moment rather than reporting an error.
export class ResultsRateLimitedError extends Error {}

// Thrown on the gateway's 400: the request itself is wrong (one of
// results.go's checks, or the agent refusing the search), so sending it again
// can't succeed.
export class ResultsRejectedError extends Error {}

// One page of a search a results frame carried (chat-socket.ts's `search`
// and `relaxed`, sent back untouched). providers is null for an account,
// whose services the gateway reads from its own rows; a guest has none
// there, so it sends its ticked services and uses the guest route.
//
// No client timeout, for watchlist.ts's reason: the gateway bounds a page
// by watchlistTimeout (20s, TMDB-backed), and a shorter bound here would
// abort a page that was always going to arrive.
//
// Content-Type is sent on both routes, as the verdict PUTs do: the guest
// route 415s without it.
export async function fetchResultsPage(
  search: unknown,
  relaxed: string[] | undefined,
  page: number,
  providers: number[] | null,
  getToken: GetToken,
): Promise<ResultsPage> {
  const guest = providers !== null
  const res = await gatewayFetch(
    guest ? "/guest/results/page" : "/api/results/page",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        search,
        relaxed,
        page,
        ...(guest && { providers }),
      }),
    },
    guest ? null : getToken,
  )
  if (res.status === 429) throw new ResultsRateLimitedError()
  if (res.status === 400) throw new ResultsRejectedError()
  if (!res.ok) throw new Error(`status ${res.status}`)
  return res.json()
}
