import { useAuth } from "@clerk/nextjs"
import { usePathname, useRouter } from "next/navigation"
import { useCallback, useEffect, useMemo, useState } from "react"

import type { VerdictProps } from "@/components/chat/title-card"
import { useRowStatus } from "@/hooks/use-row-status"
import { signInHref } from "@/lib/guest"
import {
  deleteVerdict,
  fetchVerdicts,
  putVerdict,
  SAVE_FAILED_TEXT,
  verdictErrorText,
  verdictKey,
  type Verdict,
  type VerdictEntry,
} from "@/lib/verdicts"

// The caller's saves and ratings, and the writes that change them, shared by
// chat and the browse page. guest is the server's own auth() result, passed
// down. use-watchlist-writes.ts makes the same writes for watchlist cards, but
// not optimistically; recordVerdict is how one of those reaches the marks
// here. A new attempt reads the saved ones again, for a page whose "Try again"
// follows an outage that may have failed this read too.
export function useVerdicts(guest: boolean, attempt = 0) {
  const { getToken, isLoaded } = useAuth()
  const router = useRouter()
  const pathname = usePathname()

  // Every verdict the caller had set when this loaded, so a title's
  // saved/judged state is right before it's touched here — e.g. a title rated
  // in an earlier conversation. One GET, not one request per card. null until
  // the GET answers.
  const [stored, setStored] = useState<VerdictEntry[] | "failed" | null>(null)
  // What this page has written since it mounted, in flight or saved, by
  // verdictKey; null is a clear. Apart from stored, and winning over it, so
  // that a GET answering with what was there before a write can't undo it.
  const [changes, setChanges] = useState<Record<string, Verdict | null>>({})
  const verdicts = useMemo(() => {
    const merged: Record<string, Verdict> = {}
    if (Array.isArray(stored)) {
      for (const e of stored) {
        merged[verdictKey(e.tmdb_id, e.media_type)] = e.verdict
      }
    }
    for (const [key, verdict] of Object.entries(changes)) {
      if (verdict === null) delete merged[key]
      else merged[key] = verdict
    }
    return merged
  }, [stored, changes])
  // One entry per title, not per control: the bookmark button and the
  // judgment menu both write the same title_verdicts row, so both must
  // disable on the same pending flag or a double-click across the two
  // controls could race.
  const {
    status: verdictStatus,
    setPending: setVerdictPending,
    setSuccess: setVerdictSuccess,
    setFailure: setVerdictFailure,
    clear: clearVerdictStatus,
  } = useRowStatus()

  // Skips a guest: it has no verdicts, and the fetch would just 401 at the
  // gateway.
  useEffect(() => {
    if (!isLoaded || guest) return
    let cancelled = false
    fetchVerdicts(getToken)
      .then((entries) => {
        if (!cancelled) setStored(entries)
      })
      .catch(() => {
        // Best-effort: cards just render unmarked if this fails, same as any
        // other title with no verdict yet. An earlier answer is kept.
        if (!cancelled) setStored((prev) => prev ?? "failed")
      })
    return () => {
      cancelled = true
    }
  }, [isLoaded, getToken, guest, attempt])

  // Notes a verdict already saved by another writer, and forgets the error of
  // any earlier try here.
  const recordVerdict = useCallback(
    (tmdbId: number, mediaType: "movie" | "tv", verdict: Verdict | null) => {
      const key = verdictKey(tmdbId, mediaType)
      setChanges((prev) => ({ ...prev, [key]: verdict }))
      clearVerdictStatus(key)
    },
    [clearVerdictStatus],
  )

  // Shared by setVerdict/clearVerdict: optimistic update, then the write,
  // reverting on failure. Optimistic UI needs a rollback path (ARCHITECTURE.md's
  // Failure rules). verdict is the title's value once send has saved it, null
  // for a clear.
  const writeVerdict = useCallback(
    async (
      tmdbId: number,
      mediaType: "movie" | "tv",
      verdict: Verdict | null,
      send: () => Promise<void>,
    ) => {
      // The card's save/rate icons stay visible for a guest — they're the
      // reason to sign in — and a tap goes to sign-in and back here, rather
      // than a disabled control with a tooltip nobody can hover on a phone.
      if (guest) {
        // The query too: it holds the side of Browse a link opened.
        router.push(signInHref(pathname + window.location.search))
        return
      }
      const key = verdictKey(tmdbId, mediaType)
      // Captured inside the functional updater rather than read from the
      // `changes` closure, so this callback doesn't need `changes` in its
      // dependency array — its identity (and everything downstream that
      // takes it as a prop) would otherwise be rebuilt on every verdict
      // change. undefined when this is the page's first write to the title.
      let previous: Verdict | null | undefined

      setVerdictPending(key)
      setChanges((prev) => {
        previous = prev[key]
        return { ...prev, [key]: verdict }
      })

      try {
        await send()
        setVerdictSuccess(key)
      } catch (err) {
        // Back to the last write that was saved. With none, the change is
        // forgotten rather than set to what stored said at the time, so a GET
        // still in flight can answer for this title. A different verdict
        // recorded meanwhile (recordVerdict) is newer, and is kept.
        setChanges((prev) => {
          if (prev[key] !== verdict) return prev
          const next = { ...prev }
          if (previous === undefined) delete next[key]
          else next[key] = previous
          return next
        })
        setVerdictFailure(key, verdictErrorText(err, SAVE_FAILED_TEXT))
      }
    },
    [
      guest,
      router,
      pathname,
      setVerdictPending,
      setVerdictSuccess,
      setVerdictFailure,
    ],
  )

  const onSetVerdict = useCallback(
    (tmdbId: number, mediaType: "movie" | "tv", verdict: Verdict) =>
      writeVerdict(tmdbId, mediaType, verdict, () =>
        putVerdict(tmdbId, mediaType, verdict, getToken),
      ),
    [writeVerdict, getToken],
  )
  const onClearVerdict = useCallback(
    (tmdbId: number, mediaType: "movie" | "tv", expectedVerdict: Verdict) =>
      writeVerdict(tmdbId, mediaType, null, () =>
        deleteVerdict(tmdbId, mediaType, expectedVerdict, getToken),
      ),
    [writeVerdict, getToken],
  )

  // verdictProps apart from the rest: callers spread it into every card.
  const verdictProps: VerdictProps = {
    verdicts,
    verdictStatus,
    onSetVerdict,
    onClearVerdict,
  }
  return { verdictProps, stored, changes, recordVerdict }
}
