import { Bookmark, Check, Star } from "lucide-react"
import Image from "next/image"

import { BrowseDialogContent } from "@/components/browse/browse-dialog"
import {
  TitleDetails,
  type TitleDetailsProps,
} from "@/components/browse/title-details"
import { Dialog, DialogTrigger } from "@/components/ui/dialog"
import { Skeleton } from "@/components/ui/skeleton"
import { verdictKey, type Verdict } from "@/lib/verdicts"

// not_interested gets no mark, though title-card.tsx's JUDGMENTS lists it with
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
// those. As wide as its container, which should be about the 140px given to
// `sizes`. It holds its own dialog so that, inside "See all", base-ui nests the
// two: Esc closes one at a time, and focus comes back to the card.
export function PosterCard({
  eager = false,
  ...details
}: TitleDetailsProps & {
  eager?: boolean
}) {
  const { card, verdicts } = details
  return (
    <Dialog>
      <DialogTrigger className="group relative block w-full cursor-pointer text-left outline-none">
        <Image
          src={card.poster_url}
          alt=""
          width={140}
          height={210}
          sizes="140px"
          loading={eager ? "eager" : "lazy"}
          className="aspect-2/3 w-full rounded-md bg-muted object-cover group-focus-visible:ring-3 group-focus-visible:ring-ring/50"
        />
        <span className="mt-2 block truncate text-sm font-medium">
          {card.title}
        </span>
        {/* The height is fixed so a card with neither part is as tall as its
            placeholder. */}
        <span className="flex h-4 items-center gap-1 text-xs text-muted-foreground">
          {card.year !== null && <span>{card.year}</span>}
          {/* TMDB gives an unrated title a 0.0 average, which would read as the
              worst score rather than none. */}
          {card.vote_average > 0 && (
            <>
              {card.year !== null && <span aria-hidden>·</span>}
              <span className="flex items-center gap-0.5">
                <Star className="size-3 fill-current" aria-hidden />
                {card.vote_average.toFixed(1)}
              </span>
            </>
          )}
        </span>
        <Mark verdict={verdicts[verdictKey(card.tmdb_id, card.media_type)]} />
      </DialogTrigger>
      <BrowseDialogContent className="sm:h-[min(46rem,90vh)]">
        <TitleDetails {...details} />
      </BrowseDialogContent>
    </Dialog>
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
