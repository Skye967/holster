"use client"

import { useAuth } from "@clerk/nextjs"
import Link from "next/link"
import { useSearchParams } from "next/navigation"
import {
  memo,
  useCallback,
  useEffect,
  useRef,
  useState,
  useSyncExternalStore,
} from "react"

import { BrowseRow } from "@/components/browse/browse-row"
import { RowPlaceholder } from "@/components/browse/card-row"
import { LoadError } from "@/components/browse/load-error"
import { WatchlistRow } from "@/components/browse/watchlist-row"
import type { VerdictProps } from "@/components/chat/title-card"
import { SideSwitch } from "@/components/side-switch"
import { Skeleton } from "@/components/ui/skeleton"
import { useVerdicts } from "@/hooks/use-verdicts"
import { gatewayErrorText } from "@/lib/gateway"
import {
  ROWS_FAILED_TEXT,
  SIDES,
  SIDE_COOKIE,
  SIDE_PARAM,
  browseHref,
  fetchRowCards,
  fetchRows,
  parseSide,
  retryRateLimited,
  type RowCards,
  type RowEntry,
  type Side,
} from "@/lib/rows"

// A year. Safari keeps a cookie written by script for 7 days at most, so there
// a side not tapped for a week is forgotten.
const SIDE_COOKIE_MAX_AGE = 60 * 60 * 24 * 365

// What an empty side says there aren't enough of.
const SIDE_TITLES: Record<Side, string> = {
  mix: "titles",
  movies: "movies",
  shows: "TV shows",
}

function readSideCookie(): Side {
  const match = document.cookie.match(
    new RegExp(`(?:^|; )${SIDE_COOKIE}=([^;]*)`),
  )
  return parseSide(match?.[1]) ?? "mix"
}

const noSubscription = () => () => {}

// The side last tapped on this device. Read from the cookie when this mounts
// in the browser, because Back can mount it from a page the server sent before
// the last tap. useSyncExternalStore is what makes that safe: the first render
// of a page the server drew uses the server's answer. Held in state after
// that, so a tap in another tab doesn't switch this one.
function useRememberedSide(fromServer: Side) {
  const atMount = useSyncExternalStore(
    noSubscription,
    readSideCookie,
    () => fromServer,
  )
  const [side, setSide] = useState(atMount)
  const remember = (next: Side) => {
    document.cookie = `${SIDE_COOKIE}=${next}; path=/; max-age=${SIDE_COOKIE_MAX_AGE}`
    setSide(next)
  }
  return [side, remember] as const
}

// The switch and the side it is on. guestProviders is null for an account; a
// guest's ticked services otherwise. The cookie that holds them is httpOnly,
// so they reach the browser's code only as this prop.
export function BrowseView({
  guestProviders,
  rememberedSide,
}: {
  guestProviders: number[] | null
  rememberedSide: Side
}) {
  // The first array, kept: a server re-render sends the same services as a new
  // one, which would refetch every row. browse/page.tsx's key remounts this
  // when they really change.
  const [providers] = useState(guestProviders)
  const [remembered, remember] = useRememberedSide(rememberedSide)
  // The link wins, and opening one doesn't change what is remembered.
  const side = parseSide(useSearchParams().get(SIDE_PARAM)) ?? remembered

  // Sides opened since the page mounted. Each stays mounted, hidden while
  // another shows, so going back to it loads nothing again. One left while
  // loading finishes the rows it has asked for; the rest wait, because a
  // hidden row never comes near the screen.
  const [opened, setOpened] = useState<Side[]>([side])
  if (!opened.includes(side)) setOpened([...opened, side])

  // Here rather than in each side, so a title saved on one is saved on all.
  const [retries, setRetries] = useState(0)
  const { verdictProps, stored, changes, recordVerdict } = useVerdicts(
    providers !== null,
    retries,
  )
  const countRetry = useCallback(() => setRetries((n) => n + 1), [])

  // A row's cards are the same on every side it is on, and one side can spend
  // most of the gateway's rows burst, so each row is asked for once. One that
  // fails is forgotten, so the next try, from any side, asks again.
  const { getToken } = useAuth()
  const cardsByRow = useRef(new Map<string, Promise<RowCards>>())
  const loadCards = useCallback(
    (rowId: string) => {
      const kept = cardsByRow.current.get(rowId)
      if (kept) return kept
      const cards = fetchRowCards(rowId, providers, getToken)
      cardsByRow.current.set(rowId, cards)
      cards.catch(() => cardsByRow.current.delete(rowId))
      return cards
    },
    [providers, getToken],
  )

  // The native replaceState, which Next's router picks up without asking the
  // server for the page. Replaced, not pushed, so Back leaves Browse.
  const select = (next: Side) => {
    remember(next)
    window.history.replaceState(null, "", browseHref(next))
  }

  return (
    <>
      <div className="mb-6">
        <SideSwitch
          label="What to browse"
          options={SIDES}
          value={side}
          onChange={select}
        />
      </div>
      {/* Above the sides rather than in them: a side with no rows shows a
          message in place of all of its own. */}
      {providers === null && (
        <WatchlistRow
          side={side}
          stored={stored}
          changes={changes}
          recordVerdict={recordVerdict}
          onRetry={countRetry}
        />
      )}
      {opened.map((value) => (
        <div key={value} hidden={value !== side}>
          <BrowseSide
            side={value}
            guestProviders={providers}
            loadCards={loadCards}
            onRetry={countRetry}
            {...verdictProps}
          />
        </div>
      ))}
    </>
  )
}

interface BrowseSideProps extends VerdictProps {
  side: Side
  guestProviders: number[] | null
  loadCards: (rowId: string) => Promise<RowCards>
  onRetry: () => void
}

// Memoized so that a tap on the switch doesn't redraw every card on the sides
// already open. Each prop has to keep its identity for that to work.
const BrowseSide = memo(function BrowseSide({
  onRetry,
  ...props
}: BrowseSideProps) {
  // "Try again" starts over by mounting a new BrowseRows.
  const [attempt, setAttempt] = useState(0)
  const wrapperRef = useRef<HTMLDivElement>(null)

  // Focus moves to the wrapper first: the button is about to unmount, which
  // would drop focus to the page.
  const retry = () => {
    wrapperRef.current?.focus()
    setAttempt((n) => n + 1)
    onRetry()
  }

  return (
    <div
      ref={wrapperRef}
      tabIndex={-1}
      className="outline-none focus-visible:ring-3 focus-visible:ring-ring/50"
    >
      <BrowseRows key={attempt} onRetry={retry} {...props} />
    </div>
  )
})

function BrowseRows({
  side,
  guestProviders,
  loadCards,
  onRetry,
  ...verdictProps
}: BrowseSideProps) {
  const { getToken, isLoaded } = useAuth()
  const guest = guestProviders !== null
  // A guest needs nothing from Clerk, so its list doesn't wait. Derived rather
  // than tested in the effect: isLoaded still turns true under a guest, and as
  // a dependency it would fetch the list a second time.
  const ready = guest || isLoaded
  const [rows, setRows] = useState<RowEntry[] | null>(null)
  const [listError, setListError] = useState<string | null>(null)
  // Rows taken off the page, by the list's id: a message for one that failed,
  // null for one with too few titles.
  const [hidden, setHidden] = useState<Map<string, string | null>>(
    () => new Map(),
  )

  const hide = useCallback((rowId: string, error: string | null) => {
    setHidden((prev) => new Map(prev).set(rowId, error))
  }, [])

  useEffect(() => {
    if (!ready) return
    const controller = new AbortController()
    const { signal } = controller
    retryRateLimited(() => fetchRows(side, guestProviders, getToken), signal)
      .then((data) => {
        if (!signal.aborted) setRows(data)
      })
      .catch((err) => {
        if (!signal.aborted) {
          setListError(gatewayErrorText(err, ROWS_FAILED_TEXT))
        }
      })
    return () => controller.abort()
  }, [ready, side, guestProviders, getToken])

  // A row that fails is dropped without a word while others show. With none
  // left, any failure makes it "something broke"; only when every row was
  // short of titles is it "nothing matched" (ARCHITECTURE.md's Failure rules:
  // the two must never look alike).
  const visible = rows?.filter((row) => !hidden.has(row.id))
  const allHidden = visible?.length === 0
  const error =
    listError ??
    (allHidden ? [...hidden.values()].find((text) => text !== null) : null)

  if (error) {
    return <LoadError text={error} onRetry={onRetry} />
  }

  if (allHidden) {
    return (
      <p className="text-sm text-muted-foreground">
        There aren&apos;t enough {SIDE_TITLES[side]} on your services to fill a
        row —{" "}
        <Link
          href="/services"
          className="text-primary underline underline-offset-4"
        >
          add more in Services
        </Link>
        .
      </p>
    )
  }

  if (!visible) {
    return (
      <div className="space-y-6">
        {Array.from({ length: 3 }).map((_, i) => (
          <div key={i}>
            <Skeleton className="mb-3 h-7 w-48" />
            <RowPlaceholder />
          </div>
        ))}
      </div>
    )
  }

  return (
    <div className="space-y-6">
      {visible.map((row, i) => (
        <BrowseRow
          key={row.id}
          row={row}
          eager={i === 0}
          guestProviders={guestProviders}
          loadCards={loadCards}
          onHide={hide}
          {...verdictProps}
        />
      ))}
    </div>
  )
}
