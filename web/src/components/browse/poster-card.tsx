import { Bookmark, Check, Star } from "lucide-react"
import Image from "next/image"

import { TitleWindowContent } from "@/components/browse/browse-dialog"
import {
  TitleDetails,
  type TitleDetailsProps,
} from "@/components/browse/title-details"
import { Drawer, DrawerTrigger } from "@/components/ui/drawer"
import { Skeleton } from "@/components/ui/skeleton"
import type { AgentPick } from "@/lib/chat-socket"
import { isRated } from "@/lib/title-facts"
import { verdictKey, type Verdict } from "@/lib/verdicts"

// not_interested gets no mark, though verdicts.ts's JUDGMENTS lists it with
// the ratings: a tick would read as "watched" on a title the user turned down.
function Mark({ verdict }: { verdict?: Verdict }) {
  if (verdict === undefined || verdict === "not_interested") return null
  const saved = verdict === "want_to_watch"
  return (
    <span className="absolute top-1.5 right-1.5 rounded-full bg-background/90 p-1 text-foreground">
      {saved ? (
        <Bookmark className="size-3.5 fill-current" aria-hidden />
      ) : (
        <Check className="size-3.5" aria-hidden />
      )}
      <span className="sr-only">{saved ? "Saved" : "Rated"}</span>
    </span>
  )
}

// A browse card: what a row's one search returned, with none of the
// per-title details a TitleCard needs; the whole card is a button that opens
// the details window, which fetches those. As wide as its container, which
// should be about the 140px given to `sizes`. It holds its own window so that,
// inside "See all", base-ui nests the two: Esc closes one at a time, and focus
// comes back to the card.
export function PosterCard({
  eager = false,
  ...details
}: TitleDetailsProps & {
  eager?: boolean
}) {
  const { card, verdicts } = details
  return (
    <Drawer>
      <PosterCardTrigger title={card} eager={eager}>
        <Mark verdict={verdicts[verdictKey(card.tmdb_id, card.media_type)]} />
      </PosterCardTrigger>
      <TitleWindowContent>
        <TitleDetails {...details} />
      </TitleWindowContent>
    </Drawer>
  )
}

// A poster card's face, shared with the watchlist's cards: poster, name, then
// year and rating, the whole of it the trigger of the Drawer around it.
// children follow, inside the button, so they must be inline content. A
// title with no poster is a grey card with its name.
export function PosterCardTrigger({
  title,
  eager = false,
  children,
}: {
  title: Pick<AgentPick, "title" | "year" | "vote_average" | "poster_url">
  eager?: boolean
  children?: React.ReactNode
}) {
  const poster =
    "aspect-2/3 w-full rounded-md bg-muted group-focus-visible:ring-3 group-focus-visible:ring-ring/50"
  return (
    <DrawerTrigger className="group relative block w-full cursor-pointer text-left outline-none">
      {title.poster_url ? (
        <Image
          src={title.poster_url}
          alt=""
          width={140}
          height={210}
          sizes="140px"
          loading={eager ? "eager" : "lazy"}
          className={`${poster} object-cover`}
        />
      ) : (
        <span
          aria-hidden
          className={`${poster} flex items-center justify-center p-2 text-center text-sm text-muted-foreground`}
        >
          {title.title}
        </span>
      )}
      <span className="mt-2 block truncate text-sm font-medium">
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
              <Star className="size-3 fill-current" aria-hidden />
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
      <Skeleton className="aspect-2/3 w-full" />
      <Skeleton className="mt-2 h-5 w-4/5" />
      <Skeleton className="h-4 w-1/2" />
    </div>
  )
}
