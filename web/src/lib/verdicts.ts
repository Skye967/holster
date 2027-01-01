import { Ban, Eye, ThumbsDown, ThumbsUp } from "lucide-react"

import {
  GATEWAY_CALL_TIMEOUT_MS,
  gatewayErrorText,
  gatewayFetch,
  withTimeout,
  type GetToken,
} from "@/lib/gateway"

// Mirrors gateway/verdicts.go's Verdict — field names must match its
// JSON tags exactly.
export type Verdict =
  "liked" | "disliked" | "seen" | "not_interested" | "want_to_watch"

// The four judgments, set from title-card.tsx's judgment control and
// title-window.tsx's buttons, and pictured on the landing page — want_to_watch
// is deliberately not one of these, since it has its own always-visible
// bookmark control. Order matches title_verdicts' check constraint
// (supabase/migrations/20260903002450_verdicts.sql). Here rather than in
// title-card.tsx so the landing page can show them without loading the card.
export const JUDGMENTS: {
  value: Verdict
  label: string
  icon: typeof ThumbsUp
}[] = [
  { value: "liked", label: "Liked", icon: ThumbsUp },
  { value: "disliked", label: "Disliked", icon: ThumbsDown },
  { value: "seen", label: "Seen", icon: Eye },
  { value: "not_interested", label: "Not interested", icon: Ban },
]

// What a card or the details window shows for a title's verdict. locked: a
// rated title can't be saved or rated differently until its rating is
// cleared, and nothing can be pressed while a write is in flight — the
// gateway's upsert guard rejects a judgment written over another anyway
// (ARCHITECTURE.md). Clearing stays open while locked; only pending stops it.
export function verdictState(
  verdict: Verdict | undefined,
  pending: boolean | undefined,
) {
  const judgment = JUDGMENTS.find((j) => j.value === verdict)
  return {
    saved: verdict === "want_to_watch",
    judgment,
    locked: Boolean(pending) || judgment != null,
  }
}

// The save control's one rule, on a card's bookmark and the details window's
// button alike: a second press unsaves.
export function toggleSave(
  pick: { tmdb_id: number; media_type: "movie" | "tv" },
  verdict: Verdict | undefined,
  onSetVerdict: (
    tmdbId: number,
    mediaType: "movie" | "tv",
    verdict: Verdict,
  ) => void,
  onClearVerdict: (
    tmdbId: number,
    mediaType: "movie" | "tv",
    expectedVerdict: Verdict,
  ) => void,
) {
  if (verdict === "want_to_watch") {
    onClearVerdict(pick.tmdb_id, pick.media_type, "want_to_watch")
  } else {
    onSetVerdict(pick.tmdb_id, pick.media_type, "want_to_watch")
  }
}

export interface VerdictEntry {
  tmdb_id: number
  media_type: "movie" | "tv"
  verdict: Verdict
}

// One verdict map entry per title, not per media type + id pair as two
// separate keys — matches title_verdicts' composite primary key, and lets a
// title repeated across turns (e.g. "show me more" re-showing a result), or
// shown on several pages (chat, the watchlist, browse), share the same entry.
export function verdictKey(tmdbId: number, mediaType: "movie" | "tv"): string {
  return `${mediaType}:${tmdbId}`
}

// The single builder for PUT/DELETE /api/verdicts/{mediaType}/{tmdbId} — a
// DELETE's ?expect is the gateway's required compare-and-delete guard
// (verdicts.go's saveVerdict); omit it for a PUT.
function verdictUrl(
  mediaType: "movie" | "tv",
  tmdbId: number,
  expect?: Verdict,
): string {
  return `/api/verdicts/${mediaType}/${tmdbId}${expect ? `?expect=${expect}` : ""}`
}

// Thrown when the gateway 409s a verdict write (verdicts.go's errVerdictLocked
// path) — the judgment was already locked by a prior write, so retrying will
// never succeed and the caller must say so, not invite a retry.
class VerdictLockedError extends Error {}

const VERDICT_LOCKED_TEXT =
  "That title's already been rated — clear it first to change your answer"

// Thrown when the gateway 409s a DELETE (verdicts.go's errVerdictStale path)
// — the row is still there, but no longer holds the verdict this card's
// ?expect claimed, so the clear didn't happen. Distinct from
// VerdictLockedError (a PUT rejected by the lock): here the caller's local
// state was simply stale, not blocked by a rule, so the message and the
// recovery are different — reload, don't "clear it first" (they just tried).
class VerdictStaleError extends Error {}

const VERDICT_STALE_TEXT =
  "That title's rating changed since you last saw it — reload and try again"

// A save's failure text when no error above words it better; shared so it
// can't drift between use-verdicts.ts and use-watchlist-writes.ts.
export const SAVE_FAILED_TEXT = "Couldn't save that — try again"

// Saves verdict for a title. Resolves once the gateway has; throws
// otherwise, for verdictErrorText to word. use-verdicts.ts and
// use-watchlist-writes.ts each keep their own state around it (optimistic in
// the first, not in the second).
export function putVerdict(
  tmdbId: number,
  mediaType: "movie" | "tv",
  verdict: Verdict,
  getToken: GetToken,
): Promise<void> {
  return sendVerdictRequest(
    verdictUrl(mediaType, tmdbId),
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ verdict }),
    },
    getToken,
  )
}

// Clears a title's verdict, but only if it still holds expect: the verdict
// the caller is showing, sent as ?expect=, so a stale client (a second tab
// that hasn't seen a write made elsewhere) gets a safe no-op instead of
// erasing whatever is actually there now (verdicts.go's saveVerdict).
// Resolves and throws as putVerdict does.
export function deleteVerdict(
  tmdbId: number,
  mediaType: "movie" | "tv",
  expect: Verdict,
  getToken: GetToken,
): Promise<void> {
  return sendVerdictRequest(
    verdictUrl(mediaType, tmdbId, expect),
    { method: "DELETE" },
    getToken,
  )
}

async function sendVerdictRequest(
  url: string,
  init: RequestInit,
  getToken: GetToken,
): Promise<void> {
  const signal = AbortSignal.timeout(GATEWAY_CALL_TIMEOUT_MS)
  const res = await withTimeout(
    gatewayFetch(url, { ...init, signal }, getToken),
    GATEWAY_CALL_TIMEOUT_MS,
  )
  // 409 means the gateway rejected the write — a distinct case from a
  // transient failure, since retrying can never succeed as-is. Two
  // different causes share this status: a PUT hitting the judgment lock
  // (verdicts.go's errVerdictLocked, code "verdict_locked") or a DELETE
  // whose ?expect no longer matches (errVerdictStale, code "verdict_stale").
  // Read from the body's stable code, not inferred from which request this
  // was — inferring from the HTTP method would silently misattribute the
  // moment either path grows a second 409 cause.
  if (res.status === 409) {
    const body: { code?: string } = await res.json().catch(() => ({}))
    if (body.code === "verdict_stale") throw new VerdictStaleError()
    if (body.code === "verdict_locked") throw new VerdictLockedError()
    throw new Error(`status 409, unrecognized code ${body.code}`)
  }
  if (!res.ok) throw new Error(`status ${res.status}`)
}

// What a failed putVerdict or deleteVerdict says: its own message for a 409, or the caller's
// fallback for anything that a retry might fix.
export function verdictErrorText(err: unknown, fallback: string): string {
  return gatewayErrorText(
    err,
    err instanceof VerdictLockedError
      ? VERDICT_LOCKED_TEXT
      : err instanceof VerdictStaleError
        ? VERDICT_STALE_TEXT
        : fallback,
  )
}

// One round trip for the caller's whole verdict set, so a page can mark every
// title card as saved or judged without a request per card.
export async function fetchVerdicts(
  getToken: GetToken,
): Promise<VerdictEntry[]> {
  const res = await withTimeout(
    gatewayFetch(
      "/api/verdicts",
      { signal: AbortSignal.timeout(GATEWAY_CALL_TIMEOUT_MS) },
      getToken,
    ),
    GATEWAY_CALL_TIMEOUT_MS,
  )
  if (!res.ok) throw new Error(`status ${res.status}`)
  return res.json()
}
