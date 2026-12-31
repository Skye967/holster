"use client"

import { useAuth } from "@clerk/nextjs"
import Link from "next/link"
import { useCallback, useEffect, useRef, useState } from "react"

import { BrowseRow } from "@/components/browse/browse-row"
import { RowPlaceholder } from "@/components/browse/card-row"
import { LoadError } from "@/components/browse/load-error"
import { Skeleton } from "@/components/ui/skeleton"
import { useVerdicts } from "@/hooks/use-verdicts"
import { gatewayErrorText } from "@/lib/gateway"
import {
  ROWS_FAILED_TEXT,
  fetchRows,
  retryRateLimited,
  type RowEntry,
} from "@/lib/rows"

// guestProviders is null for an account; a guest's ticked services otherwise.
// The cookie that holds them is httpOnly, so they reach the browser's code
// only as this prop.
export function BrowseView({
  guestProviders,
}: {
  guestProviders: number[] | null
}) {
  // The first array, kept: a server re-render sends the same services as a new
  // one, which would refetch every row. browse/page.tsx's key remounts this
  // when they really change.
  const [providers] = useState(guestProviders)
  // "Try again" starts over by mounting a new BrowseRows.
  const [attempt, setAttempt] = useState(0)
  const wrapperRef = useRef<HTMLDivElement>(null)

  // Focus moves to the wrapper first: the button is about to unmount, which
  // would drop focus to the page.
  const retry = () => {
    wrapperRef.current?.focus()
    setAttempt((n) => n + 1)
  }

  return (
    <div
      ref={wrapperRef}
      tabIndex={-1}
      className="outline-none focus-visible:ring-3 focus-visible:ring-ring/50"
    >
      <BrowseRows key={attempt} guestProviders={providers} onRetry={retry} />
    </div>
  )
}

function BrowseRows({
  guestProviders,
  onRetry,
}: {
  guestProviders: number[] | null
  onRetry: () => void
}) {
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
  const verdictProps = useVerdicts(guest)

  const hide = useCallback((rowId: string, error: string | null) => {
    setHidden((prev) => new Map(prev).set(rowId, error))
  }, [])

  useEffect(() => {
    if (!ready) return
    const controller = new AbortController()
    const { signal } = controller
    retryRateLimited(() => fetchRows(guestProviders, getToken), signal)
      .then((data) => {
        if (!signal.aborted) setRows(data)
      })
      .catch((err) => {
        if (!signal.aborted) {
          setListError(gatewayErrorText(err, ROWS_FAILED_TEXT))
        }
      })
    return () => controller.abort()
  }, [ready, guestProviders, getToken])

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
        There aren&apos;t enough titles on your services to fill a row —{" "}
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
            <Skeleton className="mb-3 h-6 w-48" />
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
          onHide={hide}
          {...verdictProps}
        />
      ))}
    </div>
  )
}
