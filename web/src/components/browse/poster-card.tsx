import { Bookmark, Check, Star } from "lucide-react"
import Image from "next/image"
import { useRef } from "react"

import { TitleWindowContent } from "@/components/browse/browse-dialog"
import {
  TitleDetails,
  type TitleDetailsProps,
} from "@/components/browse/title-details"
import { Drawer, DrawerTrigger } from "@/components/ui/drawer"
import { Skeleton } from "@/components/ui/skeleton"
import { usePosterFlight } from "@/hooks/use-poster-flight"
import type { AgentPick } from "@/lib/chat-socket"
import { isRated } from "@/lib/title-facts"
import { cn } from "@/lib/utils"
import { verdictKey, type Verdict } from "@/lib/verdicts"

// not_interested gets no mark, though verdicts.ts's JUDGMENTS lists it with
// the ratings: a tick would read as "watched" on a title the user turned down.
function Mark({ verdict }: { verdict?: Verdict }) {
  if (verdict === undefined || verdict === "not_interested") return null
  const saved = verdict === "want_to_watch"
  return (
    <span className="absolute top-2 right-2 grid size-7.5 place-items-center rounded-full bg-primary text-primary-foreground">
      {saved ? (
        <Bookmark className="size-4 fill-current" aria-hidden />
      ) : (
        <Check className="size-4" aria-hidden />
      )}
      <span className="sr-only">{saved ? "Saved" : "Rated"}</span>
    </span>
  )
}

// A browse card: what a row's one search returned, with none of the
// per-title details a TitleCard needs; the whole card is a button that opens
// the details window, which fetches those. As wide as its container, which
// should be about the 150px or 180px given to `sizes`. It holds its own window so that,
// inside "See all", base-ui nests the two: Esc closes one at a time, and focus
// comes back to the card.
export function PosterCard({
  eager = false,
  ...details
}: TitleDetailsProps & {
  eager?: boolean
}) {
  const { card, verdicts } = details
  const popupRef = useRef<HTMLDivElement>(null)
  const { posterRef, onOpenChange: flyPoster } = usePosterFlight(popupRef)
  return (
    <Drawer onOpenChange={flyPoster}>
      <PosterCardTrigger
        title={card}
        eager={eager}
        posterRef={posterRef}
        badge={
          <Mark verdict={verdicts[verdictKey(card.tmdb_id, card.media_type)]} />
        }
      />
      <TitleWindowContent ref={popupRef}>
        <TitleDetails {...details} />
      </TitleWindowContent>
    </Drawer>
  )
}

// Fades a poster in once it has loaded, or failed, so a broken one still
// shows its grey box. A data attribute rather than state, since React
// doesn't manage it and a render can't clear it; next/image still calls
// onLoad for an image that loaded before hydration.
export const POSTER_FADE_CLASS =
  "motion-safe:opacity-0 motion-safe:transition-opacity motion-safe:duration-300 motion-safe:data-loaded:opacity-100"

export function markLoaded(e: React.SyntheticEvent<HTMLImageElement>) {
  e.currentTarget.dataset.loaded = ""
}

// A poster card's face, shared with the watchlist's cards: poster, name, then
// year and rating, the whole of it the trigger of the Drawer around it. The
// poster grows a little with an orange outline when pointed at (hover only
// applies where the device can hover) and shrinks a little when pressed;
// its track in card-row.tsx leaves room for both. badge sits on the poster
// and grows with it; children follow the rating, inside the button, so both
// must be inline content. A title with no poster is a grey card with its
// name. posterRef is the poster's box, which the details window grows from.
// Keyboard focus takes the app's near-white focus ring rather than the
// orange outline, so a focused card can be told from one pointed at.
export function PosterCardTrigger({
  title,
  eager = false,
  badge,
  posterRef,
  children,
}: {
  title: Pick<AgentPick, "title" | "year" | "vote_average" | "poster_url">
  eager?: boolean
  badge?: React.ReactNode
  posterRef?: React.Ref<HTMLSpanElement>
  children?: React.ReactNode
}) {
  return (
    <DrawerTrigger className="group relative block w-full cursor-pointer text-left outline-none">
      <span
        ref={posterRef}
        className="relative block aspect-2/3 w-full rounded-lg bg-muted transition-[scale,box-shadow] duration-180 ease-out group-hover:ring-3 group-hover:ring-primary group-focus-visible:ring-3 group-focus-visible:ring-ring/50 data-poster-flight:bg-transparent data-poster-flight:*:invisible motion-safe:group-hover:scale-105 motion-safe:group-active:scale-97"
      >
        {title.poster_url ? (
          <Image
            src={title.poster_url}
            alt=""
            width={180}
            height={270}
            sizes="(min-width: 640px) 180px, 150px"
            loading={eager ? "eager" : "lazy"}
            onLoad={markLoaded}
            onError={markLoaded}
            className={cn(
              "size-full rounded-[inherit] object-cover",
              POSTER_FADE_CLASS,
            )}
          />
        ) : (
          <span
            aria-hidden
            className="flex size-full items-center justify-center p-2 text-center text-sm text-muted-foreground"
          >
            {title.title}
          </span>
        )}
        {badge}
      </span>
      <span className="mt-2.5 block truncate text-sm font-medium">
        {title.title}
      </span>
      {/* The height is fixed so a card with neither part is as tall as its
          placeholder. */}
      <span className="flex h-4 items-center gap-1 text-xs text-muted-foreground">
        {title.year !== null && <span>{title.year}</span>}
        {isRated(title) && (
          <>
            {title.year !== null && <span aria-hidden>·</span>}
            <span className="flex items-center gap-0.5">
              <Star className="size-3 fill-current text-primary" aria-hidden />
              {title.vote_average.toFixed(1)}
            </span>
          </>
        )}
      </span>
      {children}
    </DrawerTrigger>
  )
}

// The same height as a PosterCard, line for line, so a row doesn't move when
// its cards arrive.
export function PosterCardSkeleton() {
  return (
    <div>
      <Skeleton className="aspect-2/3 w-full rounded-lg" />
      <Skeleton className="mt-2.5 h-5 w-4/5" />
      <Skeleton className="h-4 w-1/2" />
    </div>
  )
}
