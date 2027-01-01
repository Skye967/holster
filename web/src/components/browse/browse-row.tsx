"use client"

import { useEffect, useRef, useState } from "react"

import { CardRow, RowItem, RowPlaceholder } from "@/components/browse/card-row"
import { PosterCard } from "@/components/browse/poster-card"
import { SeeAllDialog } from "@/components/browse/see-all-dialog"
import type { VerdictProps } from "@/components/chat/title-card"
import { gatewayErrorText } from "@/lib/gateway"
import {
  MIN_ROW_CARDS,
  ROW_SIZE,
  ROWS_FAILED_TEXT,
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
  loadCards,
  onHide,
  ...verdictProps
}: {
  row: RowEntry
  // Load the posters at once rather than as they scroll into view.
  eager: boolean
  guestProviders: number[] | null
  // Both must keep their identity between renders: a new one restarts the
  // effect below.
  loadCards: (rowId: string) => Promise<RowCards>
  onHide: (rowId: string, error: string | null) => void
} & VerdictProps) {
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
        retryRateLimited(() => loadCards(row.id), signal)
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
  }, [row.id, loadCards, onHide])

  // The list's heading suits the side; the one with the cards is the same on
  // every side, so it is longer. Cards with another row's id are "Today's
  // pick", and only their heading names the row picked.
  const heading = data && data.id !== row.id ? data.heading : row.heading

  return (
    <CardRow
      heading={heading}
      sectionRef={sectionRef}
      placeholder={!data && <RowPlaceholder />}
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
