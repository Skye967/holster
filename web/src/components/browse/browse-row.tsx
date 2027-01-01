"use client"

import { useAuth } from "@clerk/nextjs"
import { useEffect, useRef, useState } from "react"

import { CardRow, RowItem } from "@/components/browse/card-row"
import { PosterCard } from "@/components/browse/poster-card"
import { SeeAllDialog } from "@/components/browse/see-all-dialog"
import type { VerdictProps } from "@/components/chat/title-card"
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
import { verdictKey } from "@/lib/verdicts"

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
  const sectionRef = useRef<HTMLElement>(null)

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

  // "Today's pick" learns which row it is only with its cards.
  const heading = data?.heading ?? row.heading

  return (
    <CardRow
      heading={heading}
      sectionRef={sectionRef}
      loading={!data}
      slideIn={!eager}
    >
      {data && (
        <>
          {data.cards.map((card) => (
            <RowItem key={verdictKey(card.tmdb_id, card.media_type)}>
              <PosterCard
                card={card}
                eager={eager}
                guestProviders={guestProviders}
                {...verdictProps}
              />
            </RowItem>
          ))}
          {data.total_results > ROW_SIZE && (
            <RowItem>
              <SeeAllDialog
                rowId={data.id}
                heading={heading}
                guestProviders={guestProviders}
                {...verdictProps}
              />
            </RowItem>
          )}
        </>
      )}
    </CardRow>
  )
}
