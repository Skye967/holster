import { useAuth } from "@clerk/nextjs"
import { usePathname, useRouter } from "next/navigation"
import { useCallback, useEffect, useRef, useState } from "react"

import type { VerdictProps } from "@/components/chat/title-card"
import { useRowStatus } from "@/hooks/use-row-status"
import {
  GATEWAY_CALL_TIMEOUT_MS,
  gatewayErrorText,
  gatewayFetch,
  withTimeout,
} from "@/lib/gateway"
import { signInHref } from "@/lib/guest"
import {
  VERDICT_LOCKED_TEXT,
  VERDICT_STALE_TEXT,
  VerdictLockedError,
  VerdictStaleError,
  fetchVerdicts,
  verdictKey,
  verdictUrl,
  type Verdict,
} from "@/lib/verdicts"

// The caller's saves and ratings, and the writes that change them, shared by
// chat and the browse page. guest is the server's own auth() result, passed
// down. watchlist-view.tsx keeps its own writes, which are not optimistic.
export function useVerdicts(guest: boolean): VerdictProps {
  const { getToken, isLoaded } = useAuth()
  const router = useRouter()
  const pathname = usePathname()

  // Every verdict the caller has set, hydrated once so a title's saved/judged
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
  } = useRowStatus<string>()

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
  }, [isLoaded, getToken, guest])

  // Shared by setVerdict/clearVerdict: optimistic update, then the write,
  // reverting on failure — streaming-picker.tsx's toggle() pattern. Optimistic
  // UI needs a rollback path (ARCHITECTURE.md's Failure rules).
  //
  // expectedVerdict only matters when verdict is undefined (a DELETE): it's
  // the verdict this card is currently showing, sent as ?expect=<verdict> so
  // the gateway only clears the row when it still matches — a
  // compare-and-delete, the same idiom the PUT path's own conditional upsert
  // already uses. See verdicts.go's saveVerdict for why: a stale client (a
  // second tab that hasn't seen a write made elsewhere) then gets a safe
  // no-op instead of erasing whatever's actually there now.
  const writeVerdict = useCallback(
    async (
      tmdbId: number,
      mediaType: "movie" | "tv",
      verdict: Verdict | undefined,
      expectedVerdict?: Verdict,
    ) => {
      // expectedVerdict is only meaningless for a PUT (verdict set); a DELETE
      // (verdict undefined) always needs it — the gateway's ?expect is
      // required, and building the URL below with it missing would silently
      // send the literal string "undefined" instead of failing loudly here.
      if (verdict === undefined && expectedVerdict === undefined) {
        throw new Error(
          "writeVerdict: expectedVerdict is required to clear a verdict",
        )
      }
      // The card's save/rate icons stay visible for a guest — they're the
      // reason to sign in — and a tap goes to sign-in and back here, rather
      // than a disabled control with a tooltip nobody can hover on a phone.
      if (guest) {
        router.push(signInHref(pathname))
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
        const signal = AbortSignal.timeout(GATEWAY_CALL_TIMEOUT_MS)
        const res = await withTimeout(
          gatewayFetch(
            verdictUrl(
              mediaType,
              tmdbId,
              verdict === undefined ? expectedVerdict : undefined,
            ),
            verdict === undefined
              ? { method: "DELETE", signal }
              : {
                  method: "PUT",
                  headers: { "Content-Type": "application/json" },
                  body: JSON.stringify({ verdict }),
                  signal,
                },
            getToken,
          ),
          GATEWAY_CALL_TIMEOUT_MS,
        )
        // 409 means the gateway rejected the write — a distinct case from a
        // transient failure, since retrying can never succeed as-is. Two
        // different causes share this status: a PUT hitting the judgment
        // lock (verdicts.go's errVerdictLocked, code "verdict_locked") or a
        // DELETE whose ?expect no longer matches (errVerdictStale, code
        // "verdict_stale"). Read from the body's stable code, not inferred
        // from which request this was — inferring from the HTTP method
        // would silently misattribute the moment either path grows a second
        // 409 cause.
        if (res.status === 409) {
          const body: { code?: string } = await res.json().catch(() => ({}))
          if (body.code === "verdict_stale") throw new VerdictStaleError()
          if (body.code === "verdict_locked") throw new VerdictLockedError()
          throw new Error(`status 409, unrecognized code ${body.code}`)
        }
        if (!res.ok) throw new Error(`status ${res.status}`)
        setVerdictSuccess(key)
      } catch (err) {
        // Abandon the touch on failure, not just the optimistic value: if the
        // mount-time hydration GET is still in flight, its (correct) answer
        // for this key must still be allowed to land once it resolves,
        // rather than being permanently skipped for the rest of the session.
        touchedVerdictsRef.current.delete(key)
        setVerdicts((prev) => {
          const next = { ...prev }
          if (previous === undefined) delete next[key]
          else next[key] = previous
          return next
        })
        setVerdictFailure(
          key,
          gatewayErrorText(
            err,
            err instanceof VerdictLockedError
              ? VERDICT_LOCKED_TEXT
              : err instanceof VerdictStaleError
                ? VERDICT_STALE_TEXT
                : "Couldn't save that — try again",
          ),
        )
      }
    },
    [
      getToken,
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
      writeVerdict(tmdbId, mediaType, verdict),
    [writeVerdict],
  )
  const onClearVerdict = useCallback(
    (tmdbId: number, mediaType: "movie" | "tv", expectedVerdict: Verdict) =>
      writeVerdict(tmdbId, mediaType, undefined, expectedVerdict),
    [writeVerdict],
  )

  return { verdicts, verdictStatus, onSetVerdict, onClearVerdict }
}
