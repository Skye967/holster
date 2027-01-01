"use client"

import { useAuth } from "@clerk/nextjs"
import Link from "next/link"
import { useCallback, useEffect, useEffectEvent, useRef, useState } from "react"

import { CardRow, RowItem, RowPlaceholder } from "@/components/browse/card-row"
import { LoadError } from "@/components/browse/load-error"
import {
  SEE_ALL_LINK_CLASS,
  SeeAllLinkTile,
} from "@/components/browse/see-all-dialog"
import { buttonVariants } from "@/components/ui/button"
import {
  WatchlistCard,
  WatchlistCardSkeleton,
} from "@/components/watchlist/watchlist-card"
import type { useVerdicts } from "@/hooks/use-verdicts"
import { useWatchlistWrites } from "@/hooks/use-watchlist-writes"
import type { AgentPick } from "@/lib/chat-socket"
import { gatewayErrorText } from "@/lib/gateway"
import type { Side } from "@/lib/rows"
import { cn } from "@/lib/utils"
import { verdictKey } from "@/lib/verdicts"
import {
  WATCHLIST_ROW_SIZE,
  browseWatchlist,
  fetchWatchlist,
  hasLeftWatchlist,
  isOnSide,
} from "@/lib/watchlist"

const HEADING = "Your watchlist"
const FAILED_TEXT = "Couldn't load your watchlist"

// The caller's saved titles on their services, above the open side's rows.
// One row for every side, so the list is asked for once a visit; side only
// picks which of its titles show. Not for a guest, who has no watchlist.
//
// Unlike the rows below, it says when it fails: a missing one could look like
// the saved titles are gone.
export function WatchlistRow({
  side,
  stored,
  changes,
  recordVerdict,
  onRetry,
}: {
  side: Side
  // Reads the stored verdicts again.
  onRetry: () => void
} & Pick<
  ReturnType<typeof useVerdicts>,
  "stored" | "changes" | "recordVerdict"
>) {
  const { getToken, isLoaded } = useAuth()
  const [items, setItems] = useState<AgentPick[] | null>(null)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [attempt, setAttempt] = useState(0)
  const { rowStatus, removeItem, setJudgment, clear } =
    useWatchlistWrites(recordVerdict)
  const wrapperRef = useRef<HTMLDivElement>(null)

  // An effect event so that a new getToken doesn't load the list again, as in
  // watchlist-view.tsx.
  const load = useEffectEvent(() => fetchWatchlist(getToken))
  useEffect(() => {
    if (!isLoaded) return
    let cancelled = false
    load()
      .then((data) => {
        if (!cancelled) setItems(data)
      })
      .catch((err) => {
        if (!cancelled) setLoadError(gatewayErrorText(err, FAILED_TEXT))
      })
    return () => {
      cancelled = true
    }
  }, [isLoaded, attempt])

  // Focus moves to the wrapper first: the button is about to unmount, which
  // would drop focus to the page.
  const retry = () => {
    wrapperRef.current?.focus()
    setItems(null)
    setLoadError(null)
    setAttempt((n) => n + 1)
    if (stored === "failed") onRetry()
  }

  // For when the row goes with focus still in it, such as on "See all" while
  // the list loads and turns out to have nothing to show. React runs this
  // cleanup before taking the row out of the page, so the row can still be
  // asked whether it holds focus.
  const keepFocus = useCallback((row: HTMLElement | null) => {
    return () => {
      if (row?.contains(document.activeElement)) {
        wrapperRef.current?.focus({ preventScroll: true })
      }
    }
  }, [])

  const dropItem = useCallback(
    (tmdbId: number, mediaType: "movie" | "tv") =>
      clear(verdictKey(tmdbId, mediaType)),
    [clear],
  )

  // A title this row wrote to is pending until its window has closed
  // (WatchlistCard), and its card has to stay mounted until then. One written
  // to in another row leaves at once, and comes back if that write fails.
  const isGone = (key: string) =>
    !rowStatus[key]?.pending && hasLeftWatchlist(key, changes[key], stored)

  const result = items && browseWatchlist(items, side, isGone)
  const error = result === "failed" ? FAILED_TEXT : loadError
  const titles = Array.isArray(result) ? result : null

  // Whether to hold the row's place, or say that it failed: only when there is
  // something saved to show. If the stored verdicts failed too there is no
  // telling, so a failure is shown, and the place held from "Try again" on.
  const expected = Array.isArray(stored)
    ? stored.some(
        (e) =>
          e.verdict === "want_to_watch" &&
          isOnSide(e, side) &&
          !isGone(verdictKey(e.tmdb_id, e.media_type)),
      )
    : stored === "failed" && (error !== null || attempt > 0)
  const shown = titles ? titles.length > 0 : expected

  // The wrapper stays when the row goes, so focus has somewhere to be.
  return (
    <div
      ref={wrapperRef}
      tabIndex={-1}
      role="group"
      aria-label={HEADING}
      className={cn(
        "outline-none",
        // No ring on an empty wrapper, which would be a line across the page.
        shown && "mb-6 focus-visible:ring-3 focus-visible:ring-ring/50",
      )}
    >
      {shown && (
        // Keyed so that a side doesn't open at another's sideways scroll.
        <CardRow
          key={side}
          heading={HEADING}
          sectionRef={keepFocus}
          aside={
            <Link
              href="/watchlist"
              aria-label={`See all ${HEADING}`}
              className={cn(
                buttonVariants({ variant: "link", size: "sm" }),
                SEE_ALL_LINK_CLASS,
              )}
            >
              See all
            </Link>
          }
          placeholder={
            error !== null ? (
              <LoadError text={error} onRetry={retry} />
            ) : (
              !titles && <RowPlaceholder card={<WatchlistCardSkeleton />} />
            )
          }
        >
          {titles?.slice(0, WATCHLIST_ROW_SIZE).map((pick) => {
            const key = verdictKey(pick.tmdb_id, pick.media_type)
            return (
              <RowItem key={key}>
                <WatchlistCard
                  pick={pick}
                  pending={rowStatus[key]?.pending ?? false}
                  error={rowStatus[key]?.error}
                  onSetVerdict={setJudgment}
                  onClearVerdict={removeItem}
                  onDrop={dropItem}
                  onClearStatus={clear}
                  fallbackFocus={wrapperRef}
                  eager
                />
              </RowItem>
            )
          })}
          {titles && titles.length > WATCHLIST_ROW_SIZE && (
            <RowItem>
              <SeeAllLinkTile heading={HEADING} href="/watchlist" />
            </RowItem>
          )}
        </CardRow>
      )}
    </div>
  )
}
