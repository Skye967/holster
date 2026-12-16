"use client"

import { useAuth } from "@clerk/nextjs"
import { ChevronLeft, ChevronRight } from "lucide-react"
import { useEffect, useId, useRef, useState } from "react"

import { PosterCard, PosterCardSkeleton } from "@/components/browse/poster-card"
import { SeeAllDialog } from "@/components/browse/see-all-dialog"
import type { VerdictProps } from "@/components/chat/title-card"
import { Button } from "@/components/ui/button"
import { gatewayErrorText } from "@/lib/gateway"
import {
  MIN_ROW_CARDS,
  ROW_SIZE,
  ROWS_FAILED_TEXT,
  fetchRowCards,
  retryRateLimited,
  type RowCards,
  type RowEntry,
} from "@/lib/rows"
import { cn } from "@/lib/utils"
import { verdictKey } from "@/lib/verdicts"

// Shared by the cards and their placeholders, so one replaces the other in
// place. The negative margin and equal padding run the row to the page's
// edges (browse/page.tsx's p-6); scroll-px-6 keeps snapping inside them. The
// same trick up and down leaves room for a card's focus ring, which the
// scrolling list would otherwise cut off.
const TRACK_CLASS = "-mx-6 -my-1 flex gap-3 px-6 py-1"
const ITEM_CLASS = "w-35 shrink-0"

export function RowPlaceholder() {
  return (
    <div aria-hidden className={`${TRACK_CLASS} overflow-hidden`}>
      {Array.from({ length: 12 }).map((_, i) => (
        <div key={i} className={ITEM_CLASS}>
          <PosterCardSkeleton />
        </div>
      ))}
    </div>
  )
}

// One row. It asks for its cards when it first comes near the screen, and
// reports itself through onHide when it has nothing to show: with null for too
// few titles, with a message for a failure.
export function BrowseRow({
  row,
  eager,
  guestProviders,
  onHide,
  ...verdictProps
}: {
  row: RowEntry
  // Load the posters at once rather than as they scroll into view.
  eager: boolean
  guestProviders: number[] | null
  // Must keep its identity between renders: a new one restarts the effect
  // below, which fetches the row again.
  onHide: (rowId: string, error: string | null) => void
} & VerdictProps) {
  const { getToken } = useAuth()
  const [data, setData] = useState<RowCards | null>(null)
  // Whether a mouse is over the row, which shows the arrows. Not CSS hover: a
  // tap sets that too, before the browser picks what was tapped, so on a
  // laptop with a touch screen the arrow would take a tap meant for the card
  // under it.
  //
  // Read from pointerover, not pointerenter: events from a dialog opened in the
  // row bubble here through React's tree, though the dialog is elsewhere in the
  // DOM, and one that closes under the mouse sends no leave. So the target is
  // checked against the DOM.
  const [mouseOver, setMouseOver] = useState(false)
  const sectionRef = useRef<HTMLElement>(null)
  const trackRef = useRef<HTMLUListElement>(null)
  const headingId = useId()

  useEffect(() => {
    const section = sectionRef.current
    if (!section) return
    const controller = new AbortController()
    const { signal } = controller
    const observer = new IntersectionObserver(
      (entries) => {
        if (!entries.some((e) => e.isIntersecting)) return
        observer.disconnect()
        retryRateLimited(
          () => fetchRowCards(row.id, guestProviders, getToken),
          signal,
        )
          .then((res) => {
            if (signal.aborted) return
            if (res.cards.length < MIN_ROW_CARDS) onHide(row.id, null)
            else setData(res)
          })
          .catch((err) => {
            if (signal.aborted) return
            onHide(row.id, gatewayErrorText(err, ROWS_FAILED_TEXT))
          })
      },
      // Under one row's height, so a row starts loading just before it shows.
      { rootMargin: "200px 0px" },
    )
    observer.observe(section)
    return () => {
      observer.disconnect()
      controller.abort()
    }
  }, [row.id, guestProviders, getToken, onHide])

  // Less than a full width, so some cards stay in view to keep your place.
  const scroll = (direction: 1 | -1) => {
    const track = trackRef.current
    track?.scrollBy({ left: direction * track.clientWidth * 0.8 })
  }

  // "Today's pick" learns which row it is only with its cards.
  const heading = data?.heading ?? row.heading

  return (
    <section
      ref={sectionRef}
      onPointerOver={(e) =>
        setMouseOver(
          e.pointerType === "mouse" &&
            e.currentTarget.contains(e.target as Node),
        )
      }
      onPointerLeave={() => setMouseOver(false)}
    >
      <h2 id={headingId} className="mb-3 text-base font-semibold">
        {heading}
      </h2>
      {data ? (
        <div className="relative">
          {/* role="list" is restated because Safari drops a list's semantics
              when it has no bullets. no-scrollbar because a scrollbar that
              takes up space would make the row taller than its placeholder. */}
          <ul
            ref={trackRef}
            role="list"
            aria-labelledby={headingId}
            className={`${TRACK_CLASS} no-scrollbar snap-x scroll-px-6 overflow-x-auto motion-safe:scroll-smooth`}
          >
            {data.cards.map((card) => (
              <li
                key={verdictKey(card.tmdb_id, card.media_type)}
                className={`${ITEM_CLASS} snap-start`}
              >
                <PosterCard
                  card={card}
                  eager={eager}
                  guestProviders={guestProviders}
                  {...verdictProps}
                />
              </li>
            ))}
            {data.total_results > ROW_SIZE && (
              <li className={`${ITEM_CLASS} snap-start`}>
                <SeeAllDialog
                  rowId={data.id}
                  heading={heading}
                  guestProviders={guestProviders}
                  {...verdictProps}
                />
              </li>
            )}
          </ul>
          <ScrollButton
            label={`Scroll ${heading} left`}
            className="left-0"
            shown={mouseOver}
            onClick={() => scroll(-1)}
          >
            <ChevronLeft />
          </ScrollButton>
          <ScrollButton
            label={`Scroll ${heading} right`}
            className="right-0"
            shown={mouseOver}
            onClick={() => scroll(1)}
          >
            <ChevronRight />
          </ScrollButton>
        </div>
      ) : (
        <RowPlaceholder />
      )}
    </section>
  )
}

// Only where the main pointer is a mouse or trackpad; a touch screen swipes.
// Hidden by opacity so Tab still reaches it. Centred with margins, not a
// transform, because Button's pressed state sets its own translate.
function ScrollButton({
  label,
  className,
  shown,
  onClick,
  children,
}: {
  label: string
  className: string
  shown: boolean
  onClick: () => void
  children: React.ReactNode
}) {
  return (
    <Button
      variant="outline"
      size="icon-lg"
      aria-label={label}
      onClick={onClick}
      className={cn(
        "absolute inset-y-0 my-auto hidden rounded-full shadow-md dark:bg-background dark:hover:bg-muted pointer-fine:inline-flex",
        !shown && "pointer-events-none opacity-0 focus-visible:opacity-100",
        className,
      )}
    >
      {children}
    </Button>
  )
}
