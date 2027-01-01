import { Bookmark, BookmarkCheck, RotateCcw, Star } from "lucide-react"
import Image from "next/image"
import { useState } from "react"

import type { TitleCardProps } from "@/components/chat/title-card"
import { WindowWhereToWatch } from "@/components/chat/where-to-watch"
import { ErrorMessage } from "@/components/error-message"
import { Button } from "@/components/ui/button"
import type { AgentPick } from "@/lib/chat-socket"
import { formatRuntime, isRated, showFacts } from "@/lib/title-facts"
import { cn } from "@/lib/utils"
import { JUDGMENTS, toggleSave, verdictState } from "@/lib/verdicts"

// Year, runtime, genres and rating, on the card (text-xs) and in the window
// (text-sm); the star is 1em so it scales with either.
export function TitleFacts({
  pick,
  className,
}: {
  pick: AgentPick
  className: string
}) {
  const runtime = formatRuntime(pick.runtime_minutes)
  return (
    <p
      className={cn(
        "flex flex-wrap items-center gap-x-2 gap-y-1 text-muted-foreground",
        className,
      )}
    >
      {pick.year != null && <span>{pick.year}</span>}
      {runtime && <span>{runtime}</span>}
      {pick.genre_names.length > 0 && (
        <span>{pick.genre_names.join(", ")}</span>
      )}
      {isRated(pick) && (
        <span className="flex items-center gap-0.5">
          <Star className="size-[1em] fill-current text-primary" aria-hidden />
          {pick.vote_average.toFixed(1)}
        </span>
      )}
    </p>
  )
}

// The window's poster on the left from sm up, above below it, and the column
// beside it. Shared with Browse's loading state, so the poster stays put when
// the details arrive. Asked for at 256px, a chat card's width, so a window
// opened from a chat card reuses the poster the card already loaded. Browse's
// and the watchlist's smaller cards match it at 1x and 3x; on a 2x screen they
// load a smaller one (w=384 against 640), so the window loads its own.
export function TitleWindowFrame({
  posterUrl,
  children,
}: {
  posterUrl: string | null
  children: React.ReactNode
}) {
  const poster =
    "aspect-2/3 w-32 shrink-0 self-center rounded-xl bg-muted object-cover sm:w-56 sm:self-start"
  return (
    <div className="flex flex-col gap-4 sm:flex-row sm:items-start">
      {posterUrl ? (
        // Hidden while use-poster-flight.ts's copy flies to or from it. Read
        // from the window rather than set on this image, because the loading
        // frame and the loaded one are two images, swapped mid-flight.
        <Image
          src={posterUrl}
          alt=""
          width={256}
          height={384}
          data-window-poster=""
          className={cn(poster, "in-data-poster-flight:invisible")}
        />
      ) : (
        <div className={poster} />
      )}
      <div className="min-w-0 flex-1 space-y-4">{children}</div>
    </div>
  )
}

// A save's bookmark pop, only for the press that saved: call pop() on that
// press, and spread popProps on the saved icon. A title already saved doesn't
// pop as it loads, and neither does a save made elsewhere later: the pop is
// cleared once it has played, or when the title is no longer saved, which
// unmounts the icon before its animation can end. Under "reduce motion" it
// still plays, in globals.css's 1ms, so it still clears.
export function useSavePop(saved: boolean) {
  const [popping, setPopping] = useState(false)
  if (popping && !saved) setPopping(false)
  return {
    pop: () => setPopping(true),
    popProps: {
      className: popping ? "animate-bookmark-pop" : undefined,
      onAnimationEnd: () => setPopping(false),
    },
  }
}

// What a title's details window shows below its title, which
// BrowseDialogLayout's header carries. Presentational, like TitleCard: the
// verdict and its writes are the caller's, so a save made here shows on the
// card behind it at once.
//
// bodyRef is the BrowseDialogLayout body this sits in. "Clear rating" moves
// focus there before it unmounts, which would otherwise drop focus to the
// page; the other buttons stay focusable while disabled for the same reason,
// since a press disables every one of them until the write lands.
export function TitleWindow({
  pick,
  verdict,
  pending,
  error,
  onSetVerdict,
  onClearVerdict,
  bodyRef,
}: TitleCardProps & {
  bodyRef: React.RefObject<HTMLDivElement | null>
}) {
  const show = showFacts(pick)
  const { saved, judgment, locked } = verdictState(verdict, pending)
  const { pop, popProps } = useSavePop(saved)
  const button = "h-11 aria-disabled:opacity-50 sm:h-8"

  return (
    <TitleWindowFrame posterUrl={pick.poster_url}>
      <div className="space-y-1">
        <TitleFacts pick={pick} className="text-sm" />
        {show && <p className="text-sm text-muted-foreground">{show}</p>}
      </div>

      <div className="flex flex-wrap gap-2">
        <Button
          variant={saved ? "default" : "outline"}
          className={button}
          aria-pressed={saved}
          disabled={locked}
          focusableWhenDisabled
          onClick={() => {
            if (!saved) pop()
            toggleSave(pick, verdict, onSetVerdict, onClearVerdict)
          }}
        >
          {saved ? <BookmarkCheck {...popProps} /> : <Bookmark />}
          Save to watchlist
        </Button>
        {JUDGMENTS.map((j) => (
          <Button
            key={j.value}
            variant={judgment?.value === j.value ? "default" : "outline"}
            className={button}
            aria-pressed={judgment?.value === j.value}
            disabled={locked}
            focusableWhenDisabled
            onClick={() => onSetVerdict(pick.tmdb_id, pick.media_type, j.value)}
          >
            <j.icon />
            {j.label}
          </Button>
        ))}
        {judgment && (
          <Button
            variant="ghost"
            className={button}
            disabled={pending}
            focusableWhenDisabled
            onClick={() => {
              bodyRef.current?.focus()
              onClearVerdict(pick.tmdb_id, pick.media_type, judgment.value)
            }}
          >
            <RotateCcw />
            Clear rating
          </Button>
        )}
      </div>
      {error && (
        <ErrorMessage role="alert" className="text-sm">
          {error}
        </ErrorMessage>
      )}

      {pick.overview && <p className="text-sm">{pick.overview}</p>}
      {pick.cast.length > 0 && (
        <p className="text-sm text-muted-foreground">{pick.cast.join(", ")}</p>
      )}
      <WindowWhereToWatch pick={pick} />
    </TitleWindowFrame>
  )
}
