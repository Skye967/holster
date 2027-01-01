"use client"

import { memo, useEffect, useEffectEvent, useRef, useState } from "react"

import {
  BrowseDialogLayout,
  TitleWindowContent,
} from "@/components/browse/browse-dialog"
import {
  PosterCardSkeleton,
  PosterCardTrigger,
} from "@/components/browse/poster-card"
import { TitleWindow } from "@/components/chat/title-window"
import {
  POSTER_LOGO_ROW_CLASS,
  PosterWhereToWatch,
} from "@/components/chat/where-to-watch"
import { ErrorMessage } from "@/components/error-message"
import { Button } from "@/components/ui/button"
import { Drawer } from "@/components/ui/drawer"
import { usePosterFlight } from "@/hooks/use-poster-flight"
import type { AgentPick } from "@/lib/chat-socket"
import { verdictKey, type Verdict } from "@/lib/verdicts"

// Where focus goes when a card leaves the page with focus on it: the "See
// all" window's body inside one; outside, the watchlist page's list or the
// wrapper of Browse's row. All are tabIndex -1, so they take focus without
// joining the tab order.
export type FallbackFocus = React.RefObject<HTMLElement | null>

// Moves focus to fallback if it is left with nowhere to be: on the page body,
// or inside within, which is about to leave the page.
function focusFallbackIfLost(fallback: FallbackFocus, within?: Element | null) {
  const active = document.activeElement
  if (active === document.body || (active && within?.contains(active))) {
    fallback.current?.focus({ preventScroll: true })
  }
}

// A saved title: a poster card with the logos of the user's services it
// streams on, opening the details window from what the page already holds,
// with no request. Every title here is saved, so it has no saved mark.
//
// A remove or rating made in the window resolves true once it is saved. The
// window then closes as any other does, and only once it has finished
// closing does onDrop take the title out of the list, which unmounts this
// card: so the window animates out, and focus moves to fallbackFocus rather
// than to the trigger that is about to go. base-ui calls
// onOpenChangeComplete(false) as it unmounts the popup, before the commit
// that does it (popupStoreUtils.js's forceUnmount), and its own return of
// focus to the trigger is skipped when focus has already moved out of the
// window. Its finalFocus can't do this instead: given the page's list, it
// moves focus on to the list's first card, since a tabIndex -1 container
// isn't tabbable, and given anything but true it skips the check of whether
// focus moved elsewhere meanwhile. A card unmounted before its window finishes closing (the
// Movies/Shows side switched meanwhile) drops the title as it goes, and moves
// focus to fallbackFocus if it fell to the page body with the window. A write
// that resolves after its card is gone drops the title itself: nothing else
// would end its pending. The window can't close while pending, so this needs
// something else to unmount the card mid-write, such as a "See all" window
// it sits in closing; this keeps the title from being stuck if one does.
//
// The window refuses to close while its write is in flight, so a failure
// always has an open window to show its error in. No other
// WatchlistCard of the title (it is in every watchlist row that fits) opens
// while pending, which success never
// clears: it lasts until the title is dropped, so a copy tapped while the
// saved title's window is closing does nothing, rather than open and be
// torn down with it.
//
// onClearStatus runs when the window opens with an error left from an
// earlier try, so that error doesn't greet a later one from another copy.
//
// Memoized, with callbacks that take the title rather than close over it, so
// a change to one title's status redraws only that title's cards.
export const WatchlistCard = memo(function WatchlistCard({
  pick,
  pending,
  error,
  onSetVerdict,
  onClearVerdict,
  onDrop,
  onClearStatus,
  fallbackFocus,
  eager,
}: {
  pick: AgentPick
  pending: boolean
  error?: string
  onSetVerdict: (
    tmdbId: number,
    mediaType: "movie" | "tv",
    verdict: Verdict,
  ) => Promise<boolean>
  onClearVerdict: (
    tmdbId: number,
    mediaType: "movie" | "tv",
  ) => Promise<boolean>
  onDrop: (tmdbId: number, mediaType: "movie" | "tv") => void
  onClearStatus: (key: string) => void
  fallbackFocus: FallbackFocus
  eager: boolean
}) {
  const [open, setOpen] = useState(false)
  const leaving = useRef(false)
  const mounted = useRef(false)
  const bodyRef = useRef<HTMLDivElement>(null)
  const popupRef = useRef<HTMLDivElement>(null)
  const { posterRef, onOpenChange: flyPoster } = usePosterFlight(popupRef)

  const drop = () => onDrop(pick.tmdb_id, pick.media_type)
  const leave = () => {
    leaving.current = false
    drop()
  }
  // On unmount, effect cleanups run after the DOM is removed, so focus that
  // was in the closing window has already fallen to the page body. base-ui's
  // own return aims at this card's trigger, which is gone too, so it does
  // nothing.
  const onUnmount = useEffectEvent(() => {
    if (!leaving.current) return
    focusFallbackIfLost(fallbackFocus)
    leave()
  })
  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
      onUnmount()
    }
  }, [])

  const afterWrite = (saved: boolean) => {
    if (!saved) return
    if (!mounted.current) {
      drop()
      return
    }
    leaving.current = true
    setOpen(false)
  }

  return (
    <Drawer
      open={open}
      onOpenChange={(next, details) => {
        if (pending) {
          details.cancel()
          return
        }
        if (next && error)
          onClearStatus(verdictKey(pick.tmdb_id, pick.media_type))
        flyPoster(next)
        setOpen(next)
      }}
      onOpenChangeComplete={(next) => {
        if (next || !leaving.current) return
        // Only if focus is still in this window, or nowhere: the test base-ui
        // applies before returning focus itself. The page is live while the
        // window closes, so focus may already be in another one.
        focusFallbackIfLost(fallbackFocus, popupRef.current)
        leave()
      }}
    >
      <PosterCardTrigger title={pick} eager={eager} posterRef={posterRef}>
        <PosterWhereToWatch pick={pick} />
      </PosterCardTrigger>
      <TitleWindowContent ref={popupRef}>
        <BrowseDialogLayout
          title={pick.title}
          tint={pick.poster_url}
          bodyRef={bodyRef}
        >
          <TitleWindow
            pick={pick}
            verdict="want_to_watch"
            pending={pending}
            error={error}
            onSetVerdict={(id, type, verdict) => {
              void onSetVerdict(id, type, verdict).then(afterWrite)
            }}
            onClearVerdict={(id, type) => {
              void onClearVerdict(id, type).then(afterWrite)
            }}
            bodyRef={bodyRef}
          />
        </BrowseDialogLayout>
      </TitleWindowContent>
    </Drawer>
  )
})

// A saved title whose TMDB lookup failed or no longer resolves
// (AgentPick.unavailable). title_verdicts is stored data, which degrades
// rather than fails (ARCHITECTURE.md's Failure rules), so the title still
// appears, with a way to clear it. Its other fields are zero values, so
// there is no window to open, and its error shows here. The box fills a
// whole card's height: an invisible WatchlistCardSkeleton in the same grid
// cell sizes it, and a long error grows the cell rather than spilling out.
// Remove stays focusable while disabled, so a keyboard user keeps their
// place during the request. Memoized as WatchlistCard is.
export const UnavailableCard = memo(function UnavailableCard({
  pick,
  pending,
  error,
  onRemove,
  onDrop,
  fallbackFocus,
}: {
  pick: AgentPick
  pending: boolean
  error?: string
  // Resolves true once the removal is saved.
  onRemove: (tmdbId: number, mediaType: "movie" | "tv") => Promise<boolean>
  onDrop: (tmdbId: number, mediaType: "movie" | "tv") => void
  fallbackFocus: FallbackFocus
}) {
  const buttonRef = useRef<HTMLButtonElement>(null)
  // Focus moves only if it is still on Remove, or fell to the page body: the
  // user may have moved on while the removal was in flight.
  const remove = async () => {
    if (!(await onRemove(pick.tmdb_id, pick.media_type))) return
    focusFallbackIfLost(fallbackFocus, buttonRef.current)
    onDrop(pick.tmdb_id, pick.media_type)
  }
  return (
    <div className="grid">
      <div className="invisible col-start-1 row-start-1 **:animate-none">
        <WatchlistCardSkeleton />
      </div>
      <div className="col-start-1 row-start-1 flex flex-col justify-center gap-2 rounded-md border p-2 text-center">
        <p className="text-xs text-muted-foreground">
          Can&apos;t load this title right now
        </p>
        <Button
          ref={buttonRef}
          variant="outline"
          size="sm"
          className="h-11 aria-disabled:opacity-50 sm:h-7"
          disabled={pending}
          focusableWhenDisabled
          onClick={remove}
        >
          Remove
        </Button>
        {error && (
          <ErrorMessage className="justify-center text-xs">
            {error}
          </ErrorMessage>
        )}
      </div>
    </div>
  )
})

// A WatchlistCard's height while the list loads: PosterCardSkeleton, then the
// logo row's space, left blank as on a card with no logos.
export function WatchlistCardSkeleton() {
  return (
    <div>
      <PosterCardSkeleton />
      <div className={POSTER_LOGO_ROW_CLASS} />
    </div>
  )
}
