"use client"

import { useAuth } from "@clerk/nextjs"
import { XIcon } from "lucide-react"
import { useCallback, useEffect, useRef, useState } from "react"

import { useChatSession } from "@/components/chat/chat-session-provider"
import { TitleCard, type VerdictProps } from "@/components/chat/title-card"
import { Button } from "@/components/ui/button"
import {
  Dialog,
  DialogClose,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog"
import { Skeleton } from "@/components/ui/skeleton"
import { gatewayErrorText } from "@/lib/gateway"
import {
  ResultsRateLimitedError,
  ResultsRejectedError,
  fetchResultsPage,
  type ResultsPage,
} from "@/lib/results"
import { verdictKey } from "@/lib/verdicts"

// TMDB's discover page size.
const PAGE_SIZE = 20

interface SearchProps {
  // The user's message, as the dialog's title.
  title: string
  search: unknown
  relaxed?: string[]
  note?: string
}

// total_pages is capped at TMDB's last page and total_results is not, so more
// results than those pages hold means some can't be reached: "10,000+".
function countText({ total_pages, total_results }: ResultsPage): string {
  const reachable = total_pages * PAGE_SIZE
  if (total_results > reachable) return `${reachable.toLocaleString()}+ results`
  return total_results === 1
    ? "1 result"
    : `${total_results.toLocaleString()} results`
}

// The grid keys cards by title, and nothing guarantees a page holds no
// repeated title.
function dedupe(page: ResultsPage): ResultsPage {
  const seen = new Set<string>()
  return {
    ...page,
    picks: page.picks.filter((pick) => {
      const key = verdictKey(pick.tmdb_id, pick.media_type)
      if (seen.has(key)) return false
      seen.add(key)
      return true
    }),
  }
}

// Everything the search matched, in TMDB's order, a page at a time. The
// chat's verdict state is passed through, so a title saved or rated here
// shows the same on its card in the chat and the other way round.
export function AllResultsDialog(props: SearchProps & VerdictProps) {
  return (
    <Dialog>
      <DialogTrigger
        render={
          <Button
            variant="ghost"
            className="-ml-2 h-11 px-2 text-xs text-muted-foreground hover:text-foreground"
          >
            View all results <span aria-hidden>→</span>
          </Button>
        }
      />
      {/* Full-screen below sm. A fixed height, not a max, so the dialog
          doesn't jump when a page's skeletons turn into cards. Its own close
          button, in the header, because the built-in one is too small to be
          a phone's only way out. */}
      <DialogContent
        showCloseButton={false}
        className="flex h-dvh max-w-none flex-col gap-0 rounded-none p-0 sm:h-[85vh] sm:max-w-[min(64rem,calc(100%-2rem))] sm:rounded-xl"
      >
        <ResultsBrowser {...props} />
      </DialogContent>
    </Dialog>
  )
}

// Mounted only while the dialog is open (base-ui unmounts a closed popup), so
// the pages kept here last exactly that long, and reopening starts again at
// page 1.
function ResultsBrowser({
  title,
  search,
  relaxed,
  note,
  verdicts,
  verdictStatus,
  onSetVerdict,
  onClearVerdict,
}: SearchProps & VerdictProps) {
  const { getToken } = useAuth()
  const { guestProviders } = useChatSession()
  const [page, setPage] = useState(1)
  // Every page fetched while open, so going back costs no TMDB calls and no
  // rate-limit token.
  const [pages, setPages] = useState<Map<number, ResultsPage>>(() => new Map())
  const [failed, setFailed] = useState<{ page: number; text: string } | null>(
    null,
  )
  // Set by a 400. Every cause of one is in the request as a whole, not the
  // page, so no page of this search can load.
  const [rejected, setRejected] = useState(false)
  // Pages asked for and not failed (a rejected one stays: it would fail
  // again). A ref, so Strict Mode's second effect run
  // and a return to a page still loading don't send it again — each send
  // spends a token from the gateway's page limiter.
  const requested = useRef(new Set<number>())
  const bodyRef = useRef<HTMLDivElement>(null)

  // A page that lands after the user has moved on is still kept, under its
  // own number; one that lands after the dialog closes sets state on an
  // unmounted component, which React ignores.
  const load = useCallback(
    (n: number) => {
      if (requested.current.has(n)) return
      requested.current.add(n)
      fetchResultsPage(search, relaxed, n, guestProviders, getToken)
        .then((data) => setPages((prev) => new Map(prev).set(n, dedupe(data))))
        .catch((err) => {
          if (err instanceof ResultsRejectedError) {
            setRejected(true)
            return
          }
          requested.current.delete(n)
          setFailed({
            page: n,
            text:
              err instanceof ResultsRateLimitedError
                ? "One moment — try again in a second."
                : gatewayErrorText(
                    err,
                    "Couldn't load these results — try again",
                  ),
          })
        })
    },
    [search, relaxed, guestProviders, getToken],
  )

  useEffect(() => {
    load(page)
  }, [load, page])

  const goTo = (next: number) => {
    setFailed(null)
    setPage(next)
    bodyRef.current?.scrollTo({ top: 0 })
  }

  // Focus moves to the body first: the Retry button is about to unmount, and
  // not every browser hands focus back to the popup when that happens.
  const retry = () => {
    bodyRef.current?.focus()
    setFailed(null)
    load(page)
  }

  const current = pages.get(page)
  const totals = current ?? pages.get(1)
  const error = failed?.page === page ? failed : null

  return (
    <>
      <div className="flex items-start gap-2 border-b p-4">
        <DialogHeader className="min-w-0 flex-1">
          <DialogTitle className="line-clamp-2 leading-snug">
            {title}
          </DialogTitle>
          {(totals || note) && (
            <DialogDescription>
              {totals && countText(totals)}
              {note && (
                <>
                  {" "}
                  <span className="block text-xs">{note}</span>
                </>
              )}
            </DialogDescription>
          )}
        </DialogHeader>
        <DialogClose
          render={
            <Button
              variant="ghost"
              size="icon"
              className="size-11 sm:size-8"
              aria-label="Close"
            />
          }
        >
          <XIcon />
        </DialogClose>
      </div>
      <div
        ref={bodyRef}
        tabIndex={-1}
        className="min-h-0 flex-1 overflow-y-auto p-4 outline-none focus-visible:ring-3 focus-visible:ring-ring/50"
      >
        {current ? (
          current.picks.length === 0 ? (
            <p className="text-sm text-muted-foreground">
              Nothing on this page.
            </p>
          ) : (
            <div className="grid grid-cols-[repeat(auto-fill,minmax(16rem,1fr))] gap-4">
              {current.picks.map((pick) => {
                const key = verdictKey(pick.tmdb_id, pick.media_type)
                return (
                  <TitleCard
                    key={key}
                    pick={pick}
                    verdict={verdicts[key]}
                    pending={verdictStatus[key]?.pending}
                    error={verdictStatus[key]?.error}
                    onSetVerdict={onSetVerdict}
                    onClearVerdict={onClearVerdict}
                  />
                )
              })}
            </div>
          )
        ) : rejected ? (
          <p role="alert" className="text-sm text-destructive">
            Can&apos;t page through this search — try asking again in chat.
          </p>
        ) : error ? (
          <div className="flex items-center gap-2">
            <p role="alert" className="text-sm text-destructive">
              {error.text}
            </p>
            <Button
              variant="outline"
              size="sm"
              className="h-11 sm:h-7"
              onClick={retry}
            >
              Retry
            </Button>
          </div>
        ) : (
          <div className="grid grid-cols-[repeat(auto-fill,minmax(16rem,1fr))] gap-4">
            {Array.from({ length: PAGE_SIZE }).map((_, i) => (
              <Skeleton key={i} className="aspect-2/3 w-64" />
            ))}
          </div>
        )}
      </div>
      {/* Next waits for the current page, so a fast double press can't spend
          the page limiter's burst on pages the user skips past. Prev doesn't:
          a page left while loading is still kept. focusableWhenDisabled, as
          chat-panel.tsx's Retry: pressing Next disables it until the page
          lands, and a natively disabled button would drop focus. */}
      <div className="flex items-center justify-between gap-2 border-t p-4">
        <Button
          variant="outline"
          className="h-11 aria-disabled:opacity-50 sm:h-8"
          disabled={page === 1}
          focusableWhenDisabled
          onClick={() => goTo(page - 1)}
        >
          <span aria-hidden>‹</span> Prev
        </Button>
        <p aria-live="polite" className="text-sm text-muted-foreground">
          Page {page}
          {totals &&
            ` of ${Math.max(totals.total_pages, page).toLocaleString()}`}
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
      </div>
    </>
  )
}
