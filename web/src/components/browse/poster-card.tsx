import { Bookmark, Check, Star } from "lucide-react"
import Image from "next/image"

import { Skeleton } from "@/components/ui/skeleton"
import type { RowCard } from "@/lib/rows"
import type { Verdict } from "@/lib/verdicts"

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

// A browse row's card: what the row's one search returned, with none of the
// per-title details a TitleCard needs. As wide as its container, which must
// match the 140px given to `sizes`.
export function PosterCard({
  card,
  verdict,
  eager,
}: {
  card: RowCard
  verdict?: Verdict
  eager: boolean
}) {
  return (
    <div className="relative">
      <Image
        src={card.poster_url}
        alt=""
        width={140}
        height={210}
        sizes="140px"
        loading={eager ? "eager" : "lazy"}
        className="aspect-2/3 w-full rounded-md bg-muted object-cover"
      />
      <p className="mt-2 truncate text-sm font-medium">{card.title}</p>
      {/* The height is fixed so a card with neither part is as tall as its
          placeholder. */}
      <p className="flex h-4 items-center gap-1 text-xs text-muted-foreground">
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
      </p>
      <Mark verdict={verdict} />
    </div>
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
