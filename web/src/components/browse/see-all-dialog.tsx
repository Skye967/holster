"use client"

import { useAuth } from "@clerk/nextjs"
import { ArrowRight } from "lucide-react"
import { useCallback, useEffect, useRef, useState } from "react"

import {
  BrowseDialogContent,
  BrowseDialogLayout,
} from "@/components/browse/browse-dialog"
import { LoadError } from "@/components/browse/load-error"
import { PosterCard, PosterCardSkeleton } from "@/components/browse/poster-card"
import type { VerdictProps } from "@/components/chat/title-card"
import { Button } from "@/components/ui/button"
import { Dialog, DialogTrigger } from "@/components/ui/dialog"
import { gatewayErrorText } from "@/lib/gateway"
import {
  ROW_SIZE,
  RowsRateLimitedError,
  fetchRowPage,
  type RowPage,
} from "@/lib/rows"
import { verdictKey } from "@/lib/verdicts"

interface SeeAllProps extends VerdictProps {
  // A real row's id: for "Today's pick", the one its cards came with.
  rowId: string
  heading: string
  guestProviders: number[] | null
}

// Three columns on a phone; from sm, as many as fit at a row card's width.
const GRID_CLASS =
  "grid grid-cols-3 gap-3 sm:grid-cols-[repeat(auto-fill,8.75rem)] sm:justify-between"

// The grid keys cards by title, and nothing guarantees a page holds no
// repeated title.
function dedupe(page: RowPage): RowPage {
  const byKey = new Map(
    page.cards.map((card) => [verdictKey(card.tmdb_id, card.media_type), card]),
  )
  return { ...page, cards: [...byKey.values()] }
}

// The tile at a row's end, and the dialog it opens: everything the row
// matches, in the row's own order, a page at a time.
export function SeeAllDialog(props: SeeAllProps) {
  return (
    <Dialog>
      <DialogTrigger
        aria-label={`See all ${props.heading}`}
        className="flex aspect-2/3 w-full flex-col items-center justify-center gap-2 rounded-md border text-sm font-medium outline-none hover:bg-muted focus-visible:ring-3 focus-visible:ring-ring/50"
      >
        <ArrowRight className="size-5" aria-hidden />
        See all
      </DialogTrigger>
      <BrowseDialogContent className="sm:h-[85vh] sm:max-w-[min(64rem,calc(100%-2rem))]">
        <RowBrowser {...props} />
      </BrowseDialogContent>
    </Dialog>
  )
}

function RowBrowser({
  rowId,
  heading,
  guestProviders,
  ...verdictProps
}: SeeAllProps) {
  const { getToken } = useAuth()
  const [page, setPage] = useState(1)
  // Every page fetched while open, so going back spends no rate-limit token.
  const [pages, setPages] = useState<Map<number, RowPage>>(() => new Map())
  const [failed, setFailed] = useState<{ page: number; text: string } | null>(
    null,
  )
  // Pages asked for and not failed. A ref, so Strict Mode's second effect run
  // and a return to a page still loading don't send it again: the gateway's
  // row limiter counts these with the rows behind the dialog.
  const requested = useRef(new Set<number>())
  const bodyRef = useRef<HTMLDivElement>(null)

  // A page that lands after the user has moved on is still kept, under its
  // own number.
  const load = useCallback(
    (n: number) => {
      if (requested.current.has(n)) return
      requested.current.add(n)
      fetchRowPage(rowId, n, guestProviders, getToken)
        .then((data) => setPages((prev) => new Map(prev).set(n, dedupe(data))))
        .catch((err) => {
          requested.current.delete(n)
          setFailed({
            page: n,
            text:
              err instanceof RowsRateLimitedError
                ? "One moment — try again in a second."
                : gatewayErrorText(err, "Couldn't load this page"),
          })
        })
    },
    [rowId, guestProviders, getToken],
  )

  useEffect(() => {
    load(page)
  }, [load, page])

  const goTo = (next: number) => {
    setFailed(null)
    setPage(next)
    bodyRef.current?.scrollTo({ top: 0 })
  }

  const retry = () => {
    bodyRef.current?.focus()
    setFailed(null)
    load(page)
  }

  const current = pages.get(page)
  const totals = current ?? pages.get(1)
  const error = failed?.page === page ? failed : null

  // Next waits for the current page, so a fast double press can't spend the
  // limiter's burst on pages the user skips past. focusableWhenDisabled
  // because pressing Next disables it until the page lands, and a natively
  // disabled button would drop focus.
  const pager = (
    <>
      <Button
        variant="outline"
        className="ml-auto h-11 aria-disabled:opacity-50 sm:h-8"
        disabled={page === 1}
        focusableWhenDisabled
        onClick={() => goTo(page - 1)}
      >
        <span aria-hidden>‹</span> Prev
      </Button>
      {/* No count of titles: total_results includes those without a poster,
          which the grid leaves out. */}
      <p
        aria-live="polite"
        className="text-center text-sm text-muted-foreground"
      >
        Page {page}
        {totals && ` of ${Math.max(totals.total_pages, page)}`}
      </p>
      <Button
        variant="outline"
        className="h-11 aria-disabled:opacity-50 sm:h-8"
        disabled={!current || page >= current.total_pages}
        focusableWhenDisabled
        onClick={() => goTo(page + 1)}
      >
        Next <span aria-hidden>›</span>
      </Button>
    </>
  )

  return (
    <BrowseDialogLayout title={heading} bodyRef={bodyRef} footer={pager}>
      {current ? (
        current.cards.length === 0 ? (
          <p className="text-sm text-muted-foreground">Nothing on this page.</p>
        ) : (
          <div className={GRID_CLASS}>
            {current.cards.map((card) => (
              <PosterCard
                key={verdictKey(card.tmdb_id, card.media_type)}
                card={card}
                guestProviders={guestProviders}
                {...verdictProps}
              />
            ))}
          </div>
        )
      ) : error ? (
        <LoadError text={error.text} onRetry={retry} />
      ) : (
        <div aria-hidden className={GRID_CLASS}>
          {Array.from({ length: ROW_SIZE }).map((_, i) => (
            <PosterCardSkeleton key={i} />
          ))}
        </div>
      )}
    </BrowseDialogLayout>
  )
}
