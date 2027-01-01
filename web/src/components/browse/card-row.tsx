"use client"

import { ChevronLeft, ChevronRight } from "lucide-react"
import { useEffect, useId, useRef, useState } from "react"

import { PosterCardSkeleton } from "@/components/browse/poster-card"
import { Button } from "@/components/ui/button"
import { cn } from "@/lib/utils"

// Shared by the cards and their placeholders, so one replaces the other in
// place. The negative margin and equal padding run the row to the page's
// edges (the p-6 of browse/page.tsx and watchlist/page.tsx); scroll-px-6 keeps
// snapping inside them. The same trick up and down leaves room for a poster
// pointed at, which grows and gets an outline (poster-card.tsx), and which
// the scrolling list would otherwise cut off.
const TRACK_CLASS = "-mx-6 -my-3 flex gap-3 px-6 py-3 sm:gap-4"
const ITEM_CLASS = "w-37.5 shrink-0 sm:w-45"

// The poster grid of the watchlist and of a See-all window. Three columns on a
// phone; from sm, as many as fit at a row card's width (ITEM_CLASS's sm:w-45).
export const POSTER_GRID_CLASS =
  "grid grid-cols-3 gap-3 sm:grid-cols-[repeat(auto-fill,11.25rem)] sm:justify-between"

// card is a placeholder as tall as the cards that will replace it.
export function RowPlaceholder({
  card = <PosterCardSkeleton />,
}: {
  card?: React.ReactNode
}) {
  return (
    <div aria-hidden className={`${TRACK_CLASS} overflow-hidden`}>
      {Array.from({ length: 12 }).map((_, i) => (
        <div key={i} className={ITEM_CLASS}>
          {card}
        </div>
      ))}
    </div>
  )
}

// One card's place in a CardRow.
export function RowItem({ children }: { children: React.ReactNode }) {
  return <li className={`${ITEM_CLASS} snap-start`}>{children}</li>
}

// A heading over a row of cards that scrolls sideways, with arrows for a
// mouse when the cards don't fit. children are RowItems; placeholder is shown
// in their place, while they load or when they couldn't. aside sits at the
// heading's end.
//
// With slideIn, the cards slide in from the right the first time the row
// comes into view, and never again while it is mounted. The heading is there
// from the start. (app)/layout.tsx clips the page sideways, so cards waiting
// to slide in don't make it scroll; the translate leaves the track's
// scrollWidth, and so the arrows, as they are.
export function CardRow({
  heading,
  aside,
  sectionRef,
  placeholder,
  slideIn = false,
  children,
}: {
  heading: string
  aside?: React.ReactNode
  sectionRef?: React.Ref<HTMLElement>
  placeholder?: React.ReactNode
  slideIn?: boolean
  children?: React.ReactNode
}) {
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
  const trackRef = useRef<HTMLUListElement>(null)
  const headingId = useId()
  const waiting = Boolean(placeholder)

  // Whether the cards are wider than the row, so the arrows have somewhere to
  // go; a row that fits has none, which also keeps them out of the Tab order.
  // The ResizeObserver catches the row's width changing (it fires once on
  // observe, too); the MutationObserver catches cards coming and going, which
  // leaves the track's own box as it was. Every card is the same width, so
  // their contents changing can't change the answer.
  const [overflows, setOverflows] = useState(false)
  useEffect(() => {
    const track = trackRef.current
    if (!track) return
    const measure = () => setOverflows(track.scrollWidth > track.clientWidth)
    const resize = new ResizeObserver(measure)
    resize.observe(track)
    const cards = new MutationObserver(measure)
    cards.observe(track, { childList: true })
    return () => {
      resize.disconnect()
      cards.disconnect()
    }
  }, [waiting])

  // The track exists only once the row has loaded, so a row reached while
  // loading slides in when its cards arrive.
  const [revealed, setRevealed] = useState(!slideIn)
  useEffect(() => {
    const track = trackRef.current
    if (!track || revealed) return
    const observer = new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting)) setRevealed(true)
    })
    observer.observe(track)
    return () => observer.disconnect()
  }, [waiting, revealed])

  // Less than a full width, so some cards stay in view to keep your place.
  const scroll = (direction: 1 | -1) => {
    const track = trackRef.current
    track?.scrollBy({ left: direction * track.clientWidth * 0.8 })
  }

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
      <div className="mb-3 flex items-center justify-between gap-3">
        <h2 id={headingId} className="text-xl text-primary">
          {heading}
        </h2>
        {aside}
      </div>
      {waiting ? (
        placeholder
      ) : (
        <div className="relative">
          {/* role="list" is restated because Safari drops a list's semantics
              when it has no bullets. no-scrollbar because a scrollbar that
              takes up space would make the row taller than its placeholder. */}
          <ul
            ref={trackRef}
            role="list"
            aria-labelledby={headingId}
            className={cn(
              TRACK_CLASS,
              "no-scrollbar snap-x scroll-px-6 overflow-x-auto motion-safe:scroll-smooth motion-safe:transition-[translate,opacity] motion-safe:duration-350 motion-safe:ease-out",
              !revealed && "motion-safe:translate-x-12 motion-safe:opacity-0",
            )}
          >
            {children}
          </ul>
          {overflows && (
            <>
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
            </>
          )}
        </div>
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
