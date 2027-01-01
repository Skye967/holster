import { useAuth } from "@clerk/nextjs"
import { usePathname, useRouter } from "next/navigation"
import { useCallback, useEffect, useRef, useState } from "react"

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
} from "@/lib/verdicts"

// The caller's saves and ratings, and the writes that change them, shared by
// chat and the browse page. guest is the server's own auth() result, passed
// down. watchlist-view.tsx makes the same writes through putVerdict and deleteVerdict, but not
// optimistically. A new attempt reads the saved ones again, for a page whose
// "Try again" follows an outage that may have failed this read too.
export function useVerdicts(guest: boolean, attempt = 0): VerdictProps {
  const { getToken, isLoaded } = useAuth()
  const router = useRouter()
  const pathname = usePathname()

  // Every verdict the caller has set, hydrated on mount so a title's saved/judged
  // state is correct on first render rather than only after it's touched
  // here — e.g. a title rated in an earlier conversation. One GET, not one
  // request per card.
  const [verdicts, setVerdicts] = useState<Record<string, Verdict>>({})
  // One entry per title, not per control: the bookmark button and the
  // judgment menu both write the same title_verdicts row, so both must
  // disable on the same pending flag or a double-click across the two
  // controls could race.
  const {
    status: verdictStatus,
    setPending: setVerdictPending,
    setSuccess: setVerdictSuccess,
    setFailure: setVerdictFailure,
  } = useRowStatus()

  // Keys writeVerdict has ever touched this session (set or cleared) — the
  // hydration GET below must never let its (possibly stale-by-the-time-it-
  // resolves) snapshot re-introduce a value the user already changed, in
  // either direction. A plain merge can't express "actively cleared," only
  // "not yet touched," so this tracks touches explicitly.
  const touchedVerdictsRef = useRef<Set<string>>(new Set())

  // Skips a guest: it has no verdicts, and the fetch would just 401 at the
  // gateway.
  useEffect(() => {
    if (!isLoaded || guest) return
    let cancelled = false
    fetchVerdicts(getToken)
      .then((entries) => {
        if (cancelled) return
        setVerdicts((prev) => {
          const next = { ...prev }
          for (const e of entries) {
            const key = verdictKey(e.tmdb_id, e.media_type)
            if (!touchedVerdictsRef.current.has(key)) next[key] = e.verdict
          }
          return next
        })
      })
      .catch(() => {
        // Best-effort hydration: cards just render unmarked if this fails,
        // same as any other title with no verdict yet.
      })
    return () => {
      cancelled = true
    }
  }, [isLoaded, getToken, guest, attempt])

  // Shared by setVerdict/clearVerdict: optimistic update, then the write,
  // reverting on failure. Optimistic UI needs a rollback path (ARCHITECTURE.md's
  // Failure rules). verdict is the title's value once send has saved it,
  // undefined for a clear.
  const writeVerdict = useCallback(
    async (
      tmdbId: number,
      mediaType: "movie" | "tv",
      verdict: Verdict | undefined,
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
      touchedVerdictsRef.current.add(key)
      // Captured inside the functional updater rather than read from the
      // `verdicts` closure, so this callback doesn't need `verdicts` in its
      // dependency array — its identity (and everything downstream that
      // takes it as a prop) would otherwise be rebuilt on every verdict
      // change.
      let previous: Verdict | undefined

      setVerdictPending(key)
      setVerdicts((prev) => {
        previous = prev[key]
        const next = { ...prev }
        if (verdict === undefined) delete next[key]
        else next[key] = verdict
        return next
      })

      try {
        await send()
        setVerdictSuccess(key)
      } catch (err) {
        // Abandon the touch on failure, not just the optimistic value: if a
        // hydration GET is still in flight, its (correct) answer
        // for this key must still be allowed to land once it resolves,
        // rather than being permanently skipped for the rest of the session.
        touchedVerdictsRef.current.delete(key)
        setVerdicts((prev) => {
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
      writeVerdict(tmdbId, mediaType, undefined, () =>
        deleteVerdict(tmdbId, mediaType, expectedVerdict, getToken),
      ),
    [writeVerdict, getToken],
  )

  return { verdicts, verdictStatus, onSetVerdict, onClearVerdict }
}
