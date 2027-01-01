import { useAuth } from "@clerk/nextjs"
import { useCallback } from "react"

import { useRowStatus } from "@/hooks/use-row-status"
import {
  deleteVerdict,
  putVerdict,
  SAVE_FAILED_TEXT,
  verdictErrorText,
  verdictKey,
  type Verdict,
} from "@/lib/verdicts"

// The writes a WatchlistCard or UnavailableCard makes, shared by the
// watchlist page and Browse's watchlist row. onSaved hears each one once the
// gateway confirms it, null for a removal; it must keep its identity between
// renders, or every memoized card redraws.
export function useWatchlistWrites(
  onSaved?: (
    tmdbId: number,
    mediaType: "movie" | "tv",
    verdict: Verdict | null,
  ) => void,
) {
  const { getToken } = useAuth()
  const { status: rowStatus, setPending, setFailure, clear } = useRowStatus()

  // Runs one of the writes below. Success leaves the title pending on
  // purpose: WatchlistCard relies on it so that no other WatchlistCard of the
  // title opens while it leaves, and the caller's onDrop ends it with clear.
  const write = useCallback(
    async (
      tmdbId: number,
      mediaType: "movie" | "tv",
      verdict: Verdict | null,
      send: () => Promise<void>,
      fallback: string,
    ) => {
      const key = verdictKey(tmdbId, mediaType)
      setPending(key)
      try {
        await send()
      } catch (err) {
        setFailure(key, verdictErrorText(err, fallback))
        return false
      }
      onSaved?.(tmdbId, mediaType, verdict)
      return true
    },
    [setPending, setFailure, onSaved],
  )

  // Clears a title_verdicts row: the details window's "Save to watchlist",
  // pressed again, and an UnavailableCard's "Remove". Deliberately
  // non-optimistic, unlike use-verdicts.ts's writeVerdict: the title leaves
  // every watchlist row and its window closes, which would need putting back
  // in place just to show a failure. So the window's buttons are disabled while in
  // flight, and this resolves true once the gateway confirms; the card then
  // closes its window and calls onDrop. A failure resolves false and shows
  // in the window, which stays open.
  // Every title here is want_to_watch, so the gateway's required ?expect= is
  // fixed rather than passed in: the window offers "Clear rating" only on a
  // judgment, which no title here has.
  const removeItem = useCallback(
    (tmdbId: number, mediaType: "movie" | "tv") =>
      write(
        tmdbId,
        mediaType,
        null,
        () => deleteVerdict(tmdbId, mediaType, "want_to_watch", getToken),
        "Couldn't remove that — try again",
      ),
    [write, getToken],
  )

  // Rates a title from its details window, the same write use-verdicts.ts
  // makes, resolving as removeItem does. want_to_watch never arrives here:
  // "Save to watchlist" on a saved title clears instead (verdicts.ts's
  // toggleSave). A judgment (e.g. "seen") replaces want_to_watch
  // server-side — a verdict is one row, one value — so the title leaves the
  // watchlist the same way a removal does.
  const setJudgment = useCallback(
    (tmdbId: number, mediaType: "movie" | "tv", verdict: Verdict) =>
      write(
        tmdbId,
        mediaType,
        verdict,
        () => putVerdict(tmdbId, mediaType, verdict, getToken),
        SAVE_FAILED_TEXT,
      ),
    [write, getToken],
  )

  return { rowStatus, removeItem, setJudgment, clear }
}
