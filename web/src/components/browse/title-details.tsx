"use client"

import { useAuth } from "@clerk/nextjs"
import { useEffect, useRef, useState } from "react"

import { BrowseDialogLayout } from "@/components/browse/browse-dialog"
import { LoadError } from "@/components/browse/load-error"
import type { VerdictProps } from "@/components/chat/title-card"
import { TitleWindow, TitleWindowFrame } from "@/components/chat/title-window"
import { Skeleton } from "@/components/ui/skeleton"
import type { AgentPick } from "@/lib/chat-socket"
import { RATE_LIMITED_TEXT, gatewayErrorText } from "@/lib/gateway"
import {
  fetchTitleDetails,
  RowsRateLimitedError,
  type RowCard,
} from "@/lib/rows"
import { verdictKey } from "@/lib/verdicts"

export interface TitleDetailsProps extends VerdictProps {
  card: RowCard
  guestProviders: number[] | null
}

// What a poster card's details window holds: the window chat's cards open,
// for a title fetched each time it opens, since a row's search carries none
// of its details.
export function TitleDetails({
  card,
  guestProviders,
  verdicts,
  verdictStatus,
  onSetVerdict,
  onClearVerdict,
}: TitleDetailsProps) {
  const { getToken } = useAuth()
  const [pick, setPick] = useState<AgentPick | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [attempt, setAttempt] = useState(0)
  const bodyRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    let cancelled = false
    fetchTitleDetails(card, guestProviders, getToken)
      .then((data) => {
        if (!cancelled) setPick(data)
      })
      .catch((err) => {
        if (cancelled) return
        setError(
          err instanceof RowsRateLimitedError
            ? RATE_LIMITED_TEXT
            : gatewayErrorText(err, "Couldn't load details"),
        )
      })
    return () => {
      cancelled = true
    }
  }, [card, guestProviders, getToken, attempt])

  const retry = () => {
    bodyRef.current?.focus()
    setError(null)
    setAttempt((n) => n + 1)
  }

  const key = verdictKey(card.tmdb_id, card.media_type)
  return (
    <BrowseDialogLayout
      title={card.title}
      tint={card.poster_url}
      bodyRef={bodyRef}
    >
      {pick ? (
        <TitleWindow
          pick={pick}
          verdict={verdicts[key]}
          pending={verdictStatus[key]?.pending}
          error={verdictStatus[key]?.error}
          onSetVerdict={onSetVerdict}
          onClearVerdict={onClearVerdict}
          bodyRef={bodyRef}
        />
      ) : (
        <TitleWindowFrame posterUrl={card.poster_url}>
          {error ? (
            <LoadError text={error} onRetry={retry} />
          ) : (
            <>
              <Skeleton className="h-5 w-3/4" />
              <Skeleton className="h-8 w-full" />
              <Skeleton className="h-24 w-full" />
            </>
          )}
        </TitleWindowFrame>
      )}
    </BrowseDialogLayout>
  )
}
