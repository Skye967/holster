"use client"

import {
  Bookmark,
  BookmarkCheck,
  MoreHorizontal,
  RotateCcw,
} from "lucide-react"
import Image from "next/image"
import { useEffect, useRef, useState } from "react"

import {
  BrowseDialogLayout,
  TitleWindowContent,
} from "@/components/browse/browse-dialog"
import { markLoaded, POSTER_FADE_CLASS } from "@/components/browse/poster-card"
import {
  TitleFacts,
  TitleWindow,
  useSavePop,
} from "@/components/chat/title-window"
import { CardWhereToWatch } from "@/components/chat/where-to-watch"
import { ErrorMessage } from "@/components/error-message"
import { Button } from "@/components/ui/button"
import {
  Card,
  CardAction,
  CardContent,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu"
import { Drawer, DrawerTrigger } from "@/components/ui/drawer"
import { usePosterFlight } from "@/hooks/use-poster-flight"
import type { RowStatus } from "@/hooks/use-row-status"
import type { AgentPick } from "@/lib/chat-socket"
import { cn } from "@/lib/utils"
import {
  JUDGMENTS,
  toggleSave,
  verdictState,
  type Verdict,
} from "@/lib/verdicts"

// Whether the element's text is cut off by its line clamp, kept current as
// its width or text changes and once web fonts have loaded, which can rewrap
// the text without changing the clamped box's size. Starts false, so "More"
// never flashes on a description that fits.
function useClamped(text: string) {
  const ref = useRef<HTMLParagraphElement>(null)
  const [clamped, setClamped] = useState(false)
  useEffect(() => {
    const el = ref.current
    if (!el) return
    let live = true
    const measure = () => {
      if (live) setClamped(el.scrollHeight > el.clientHeight)
    }
    const observer = new ResizeObserver(measure)
    observer.observe(el)
    document.fonts.ready.then(measure)
    return () => {
      live = false
      observer.disconnect()
    }
  }, [text])
  return [ref, clamped] as const
}

export interface TitleCardProps {
  pick: AgentPick
  verdict?: Verdict
  pending?: boolean
  error?: string
  onSetVerdict: (
    tmdbId: number,
    mediaType: "movie" | "tv",
    verdict: Verdict,
  ) => void
  // expectedVerdict is the verdict this card is currently showing — the
  // caller sends it as a compare-and-delete guard, so a stale click (this
  // card re-rendered from state that's since changed elsewhere) clears
  // nothing instead of erasing whatever's actually there now.
  onClearVerdict: (
    tmdbId: number,
    mediaType: "movie" | "tv",
    expectedVerdict: Verdict,
  ) => void
}

// The MVP's main visual component, shared with "View all results". Meant to sit
// in a horizontal snap-scroll row (see chat-panel.tsx), which is why it has a
// fixed width rather than flexing to its container; a row stretches its cards
// to one height, and the logo row sits last so it lines up across them.
//
// Verdict state and its mutations live in the caller (use-verdicts.ts), not
// here — this stays a presentational component, and the same verdict map
// keys every card showing the same title, so a toggle on one instance is
// reflected on every other (e.g. a title repeated by "show me more"), and on
// the details window this card opens.
//
// The poster, the title and "More" each open that window, from what the card
// already holds, with no request; not the whole card, which also holds the
// save and rate buttons. The poster is out of the tab order, since the title
// opens the same window, but keeps the title as its label: base-ui returns
// focus to whichever trigger opened the window, so a screen reader lands on
// it after a poster tap.
export function TitleCard(props: TitleCardProps) {
  const { pick, verdict, pending, error, onSetVerdict, onClearVerdict } = props
  const cast = pick.cast.slice(0, 3)

  // locked disables the bookmark button and the radio group below, but *not*
  // the dropdown trigger (see its own disabled prop): the menu must stay
  // reachable so its "Clear rating" item can fire.
  const { saved, judgment, locked } = verdictState(verdict, pending)
  const [overviewRef, clamped] = useClamped(pick.overview)
  const windowBodyRef = useRef<HTMLDivElement>(null)
  const popupRef = useRef<HTMLDivElement>(null)
  // The poster grows into the window whichever trigger opened it.
  const { posterRef, onOpenChange: flyPoster } = usePosterFlight(popupRef)
  const { pop, popProps } = useSavePop(saved)

  return (
    <Drawer onOpenChange={flyPoster}>
      {/* pt-0 restated: Card drops its top padding only for a poster that is
          its first child, and this one sits inside a trigger. */}
      <Card className="w-64 shrink-0 snap-start pt-0">
        <DrawerTrigger
          tabIndex={-1}
          aria-label={pick.title}
          className="block cursor-pointer"
        >
          <span
            ref={posterRef}
            className="block aspect-2/3 w-full rounded-t-xl bg-muted transition-[filter] duration-180 hover:brightness-112 data-poster-flight:bg-transparent data-poster-flight:*:invisible"
          >
            {pick.poster_url && (
              <Image
                src={pick.poster_url}
                alt=""
                width={256}
                height={384}
                onLoad={markLoaded}
                onError={markLoaded}
                className={cn("size-full object-cover", POSTER_FADE_CLASS)}
              />
            )}
          </span>
        </DrawerTrigger>
        <CardHeader>
          <CardTitle className="min-w-0">
            {/* Padded and pulled back by the same amount, so the tap target
                grows without moving the line. */}
            <DrawerTrigger className="-my-2.5 block w-full cursor-pointer truncate rounded-sm py-2.5 text-left outline-none hover:underline focus-visible:ring-3 focus-visible:ring-ring/50">
              {pick.title}
            </DrawerTrigger>
          </CardTitle>
          <CardAction className="flex items-center gap-1">
            {/* The primary save control — one tap, toggles,
              saves immediately, no confirmation. Disabled once a judgment is
              locked — want_to_watch must not be silently set over a locked
              judgment, and the gateway rejects that write anyway. Unlike the
              dropdown trigger below, this stays disabled while locked: there
              is no "clear from the bookmark" path, only the dropdown's own
              clear item and the details window's "Clear rating". */}
            {/* shadow-none on this and the rating button: the card's edge
                would cut the default variant's glow off. */}
            <Button
              variant={saved ? "default" : "ghost"}
              size="icon-sm"
              className="shadow-none"
              disabled={locked}
              aria-label={saved ? "Remove from watchlist" : "Save to watchlist"}
              onClick={() => {
                if (!saved) pop()
                toggleSave(pick, verdict, onSetVerdict, onClearVerdict)
              }}
            >
              {saved ? (
                <BookmarkCheck
                  {...popProps}
                  className={cn("size-4", popProps.className)}
                />
              ) : (
                <Bookmark className="size-4" />
              )}
            </Button>
            {/* The smaller judgment control. Disabled only by `pending`, not
              `locked` — once one of the four judgments is set the menu must
              still open, so its "Clear rating" item (below) stays reachable:
              a locked judgment can be cleared (ARCHITECTURE.md). Swaps
              to that judgment's own icon so the locked state is still
              visible, not just inert. */}
            <DropdownMenu>
              <DropdownMenuTrigger
                render={
                  <Button
                    variant={judgment ? "default" : "ghost"}
                    size="icon-sm"
                    className="shadow-none"
                    disabled={pending}
                    aria-label={
                      judgment ? `Rated: ${judgment.label}` : "Rate this title"
                    }
                  >
                    {judgment ? (
                      <judgment.icon className="size-4" />
                    ) : (
                      <MoreHorizontal className="size-4" />
                    )}
                  </Button>
                }
              />
              <DropdownMenuContent align="end">
                {/* disabled here, not just on the trigger: switching directly
                  to a *different* judgment stays blocked (the gateway's
                  upsert guard still rejects it) — clearing first, below, is
                  the only path to a new judgment. Also closes the same gap
                  the trigger's disabled state can't: if the menu is already
                  open when a write locks the judgment (or a separate
                  bookmark click starts one), base-ui's MenuRadioGroup
                  disabled prop propagates to every item regardless. */}
                <DropdownMenuRadioGroup
                  value={judgment?.value}
                  disabled={locked}
                  onValueChange={(value) =>
                    onSetVerdict(
                      pick.tmdb_id,
                      pick.media_type,
                      value as Verdict,
                    )
                  }
                >
                  {JUDGMENTS.map((j) => (
                    <DropdownMenuRadioItem key={j.value} value={j.value}>
                      <j.icon />
                      {j.label}
                    </DropdownMenuRadioItem>
                  ))}
                </DropdownMenuRadioGroup>
                {judgment && (
                  <>
                    <DropdownMenuSeparator />
                    <DropdownMenuItem
                      disabled={pending}
                      onClick={() =>
                        onClearVerdict(
                          pick.tmdb_id,
                          pick.media_type,
                          judgment.value,
                        )
                      }
                    >
                      <RotateCcw />
                      Clear rating
                    </DropdownMenuItem>
                  </>
                )}
              </DropdownMenuContent>
            </DropdownMenu>
          </CardAction>
        </CardHeader>
        <CardContent className="flex flex-1 flex-col gap-2">
          <TitleFacts pick={pick} className="text-xs" />
          {cast.length > 0 && (
            <p className="truncate text-xs text-muted-foreground">
              {cast.join(", ")}
            </p>
          )}
          {pick.overview && (
            <div>
              <p
                ref={overviewRef}
                className="line-clamp-3 text-sm text-muted-foreground"
              >
                {pick.overview}
              </p>
              {clamped && (
                <DrawerTrigger
                  render={
                    <Button
                      variant="link"
                      size="sm"
                      className="h-11 px-0 sm:h-8"
                      aria-label={`More about ${pick.title}`}
                    />
                  }
                >
                  More
                </DrawerTrigger>
              )}
            </div>
          )}
          {error && <ErrorMessage className="text-xs">{error}</ErrorMessage>}
          <div className="mt-auto pt-1">
            <CardWhereToWatch pick={pick} />
          </div>
        </CardContent>
      </Card>
      <TitleWindowContent ref={popupRef}>
        <BrowseDialogLayout
          title={pick.title}
          tint={pick.poster_url}
          bodyRef={windowBodyRef}
        >
          <TitleWindow {...props} bodyRef={windowBodyRef} />
        </BrowseDialogLayout>
      </TitleWindowContent>
    </Drawer>
  )
}

// What a list of TitleCards takes from use-verdicts.ts, so every
// card showing a title reads the same verdict and status.
export type VerdictProps = Pick<
  React.ComponentProps<typeof TitleCard>,
  "onSetVerdict" | "onClearVerdict"
> & {
  verdicts: Record<string, Verdict>
  verdictStatus: Record<string, RowStatus>
}
