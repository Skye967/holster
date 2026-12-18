"use client"

import { useAuth } from "@clerk/nextjs"
import Image from "next/image"
import { useEffect, useRef, useState } from "react"

import { BrowseDialogLayout } from "@/components/browse/browse-dialog"
import { LoadError } from "@/components/browse/load-error"
import { TitleCard, type VerdictProps } from "@/components/chat/title-card"
import { Card, CardContent } from "@/components/ui/card"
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

// What a poster card's dialog holds: chat's TitleCard for the same title,
// fetched each time the dialog opens.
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
    <BrowseDialogLayout title={card.title} bodyRef={bodyRef}>
      <div className="flex justify-center">
        {pick ? (
          <TitleCard
            pick={pick}
            verdict={verdicts[key]}
            pending={verdictStatus[key]?.pending}
            error={verdictStatus[key]?.error}
            onSetVerdict={onSetVerdict}
            onClearVerdict={onClearVerdict}
          />
        ) : (
          // TitleCard's width and poster, so the poster stays put when it
          // replaces this.
          <Card className="w-64 shrink-0">
            <Image
              src={card.poster_url}
              alt=""
              width={256}
              height={384}
              className="aspect-2/3 w-full object-cover"
            />
            <CardContent className="space-y-2">
              {error ? (
                <LoadError text={error} onRetry={retry} />
              ) : (
                <>
                  <Skeleton className="h-7 w-full" />
                  <Skeleton className="h-4 w-3/4" />
                  <Skeleton className="h-16 w-full" />
                </>
              )}
            </CardContent>
          </Card>
        )}
      </div>
    </BrowseDialogLayout>
  )
}
