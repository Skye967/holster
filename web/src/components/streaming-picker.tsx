"use client"

import { useAuth } from "@clerk/nextjs"
import { Search } from "lucide-react"
import Image from "next/image"
import Link from "next/link"
import { useRouter, useSearchParams } from "next/navigation"
import { useEffect, useRef, useState } from "react"

import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Skeleton } from "@/components/ui/skeleton"
import { Switch } from "@/components/ui/switch"
import {
  GATEWAY_CALL_TIMEOUT_MS,
  GatewayTimeoutError,
  gatewayErrorText,
  gatewayFetch,
  withTimeout,
} from "@/lib/gateway"
import {
  MAX_GUEST_PROVIDERS,
  SERVICES_PARAM,
  carriedChanges,
  parseGuestProviders,
} from "@/lib/guest"
import { setGuestProvider } from "@/lib/guest-actions"
import { setSubscription } from "@/lib/subscriptions"
import { cn } from "@/lib/utils"

const GUEST_CAP_TEXT = "That's the most services you can add as a guest"

const SAVE_FAILED_TEXT = "Couldn't save that — try again"

// How long the button says the save worked.
const SAVED_MESSAGE_MS = 3000

// The catalog load's own bound, longer than GATEWAY_CALL_TIMEOUT_MS: when the
// streaming_providers row is missing or stale, the gateway waits up to
// providersRefreshTimeout (gateway/providers.go, 15s) on the agent, then
// answers anyway, with the stale list or none. This covers that wait plus the
// database calls around it when they are healthy.
const CATALOG_LOAD_TIMEOUT_MS = 20_000

// Always-visible providers, picked by hand rather than TMDB's display_priority
// — that ranking surfaces channel add-ons and split paid tiers (Paramount+ and
// Peacock each list as separate "Essential"/"Premium" entries with no plain
// "Paramount Plus" or "Peacock" of their own). Everything else is reachable
// only through search — the common providers surfaced, the long tail behind
// search.
const DEFAULT_PROVIDER_IDS = [
  8, // Netflix
  15, // Hulu
  9, // Amazon Prime Video
  350, // Apple TV
  2616, // Paramount Plus Essential
  1899, // HBO Max
  337, // Disney Plus
  386, // Peacock Premium
]

interface ProviderEntry {
  provider_id: number
  provider_name: string
  logo_url: string | null
  display_priority: number
  // What is saved. A row's switch shows this unless the row is in `changed`.
  subscribed: boolean
}

// Hand-picked defaults in DEFAULT_PROVIDER_IDS order, plus anything else the
// user has subscribed to or changed via search — otherwise a service found
// through search vanishes the moment the search box is cleared, taking a change
// about to be saved out of sight. Split out of the component body so the
// ternary that calls it only pays for this when there's no search term.
function defaultProviders(
  providers: ProviderEntry[],
  sorted: ProviderEntry[],
  changed: ReadonlySet<number>,
): ProviderEntry[] {
  const byId = new Map(providers.map((p) => [p.provider_id, p]))
  const defaults = DEFAULT_PROVIDER_IDS.map((id) => byId.get(id)).filter(
    (p): p is ProviderEntry => p !== undefined,
  )
  const extras = sorted.filter(
    (p) =>
      (p.subscribed || changed.has(p.provider_id)) &&
      !DEFAULT_PROVIDER_IDS.includes(p.provider_id),
  )
  return [...defaults, ...extras]
}

// guestProviders is null for an account (picks live in
// streaming_subscriptions) and the cookie's ids for a guest (lib/guest.ts),
// as the server read them — the same shape ChatSessionProvider takes.
//
// With `onboarding`, the services the landing page picked arrive in the link's
// SERVICES_PARAM. Each one the catalog lists and that isn't already saved
// starts as an unsaved change, so nothing is saved until the button is
// pressed. Read here from the address, not passed down by the page: a page
// that Back restores from Next's client cache would still carry the picks in
// its props after leave() has taken them out of the link.
//
// A switch only marks a change; a button saves them all. That is "Apply" beside
// the search box, or with `onboarding`, the "Continue" under the list that also
// moves on to /browse.
//
// Callers key this on guest or account: unsaved changes are stored as
// differences from what is saved, so carried from one to the other they would
// mean the opposite.
export function StreamingPicker({
  guestProviders,
  onboarding = false,
}: {
  guestProviders: number[] | null
  onboarding?: boolean
}) {
  const { getToken, isLoaded } = useAuth()
  const router = useRouter()
  const param = useSearchParams().get(SERVICES_PARAM)
  const carried = onboarding ? parseGuestProviders(param ?? undefined) : []
  const guest = guestProviders !== null
  // Read once, when the catalog lands, to seed each row's switch. A ref rather
  // than the prop directly because setGuestProvider revalidates this layout on
  // every write: as a dependency of the load effect below, the fresh prop
  // would refetch the catalog and rebuild the list in the middle of a save.
  // Never written — the cookie is the source of truth for a guest's picks, and
  // it is maintained server-side.
  const initialGuestIds = useRef(guestProviders)
  // Applied to the first catalog that lands, then emptied, so a later run of
  // the load effect keeps the visitor's edits instead of resetting them to the
  // link's picks. A ref rather than `carried` for the same reason as
  // initialGuestIds: as a dependency of the load effect it would refetch the
  // catalog.
  const carriedIds = useRef(carried)
  const [providers, setProviders] = useState<ProviderEntry[] | null>(null)
  const [loadError, setLoadError] = useState(false)
  const [search, setSearch] = useState("")
  // The services whose switch differs from what is saved, by provider_id.
  const [changed, setChanged] = useState<ReadonlySet<number>>(new Set())
  const [errors, setErrors] = useState<Record<number, string>>({})
  const [phase, setPhase] = useState<"idle" | "saving" | "saved">("idle")
  const saving = phase === "saving"
  const applyRef = useRef<HTMLButtonElement>(null)
  const mounted = useRef(false)

  // A guest needs nothing from Clerk, so a guest's `ready` doesn't wait on
  // isLoaded; a signed-in user's does, since the load needs a token. Derived
  // rather than tested inside the load: isLoaded still flips false->true
  // underneath a guest, and as a dependency that re-runs the load, refetching
  // the catalog and rebuilding the list out from under unsaved changes.
  // chat-socket.ts derives its own `ready` the same way, for the same reason.
  const ready = guest || isLoaded

  const isTicked = (p: ProviderEntry) =>
    p.subscribed !== changed.has(p.provider_id)
  // Counted from the rendered rows, so it misses a saved service the catalog
  // no longer lists. Close enough for the cap message and the onboarding
  // button: setGuestProvider enforces the cap against the cookie itself.
  // Before the catalog loads, a guest's count is the cookie's, as the server
  // read it; an account's is unknown until then.
  const tickedCount = providers
    ? providers.filter(isTicked).length
    : (guestProviders?.length ?? 0)

  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
    }
  }, [])

  useEffect(() => {
    if (phase !== "saved") return
    const timer = setTimeout(() => setPhase("idle"), SAVED_MESSAGE_MS)
    return () => clearTimeout(timer)
  }, [phase])

  useEffect(() => {
    if (!ready) return
    let cancelled = false

    async function load() {
      try {
        // /guest/providers carries no subscribed flag — the browser is the
        // only thing that knows a guest's picks, so it merges them here.
        // Bounded, so a hung gateway ends in loadError, which shows the way
        // out below, rather than in skeletons and a disabled button.
        const signal = AbortSignal.timeout(CATALOG_LOAD_TIMEOUT_MS)
        const res = await withTimeout(
          guest
            ? gatewayFetch("/guest/providers", { signal }, null)
            : gatewayFetch("/api/providers", { signal }, getToken),
          CATALOG_LOAD_TIMEOUT_MS,
        )
        if (!res.ok) throw new Error(`status ${res.status}`)
        const data: ProviderEntry[] = await res.json()
        if (cancelled) return
        const loaded = guest
          ? data.map((p) => ({
              ...p,
              subscribed: (initialGuestIds.current ?? []).includes(
                p.provider_id,
              ),
            }))
          : data
        setProviders(loaded)
        if (carriedIds.current.length > 0) {
          setChanged(carriedChanges(loaded, carriedIds.current))
          carriedIds.current = []
        }
      } catch {
        if (!cancelled) setLoadError(true)
      }
    }

    load()
    return () => {
      cancelled = true
    }
  }, [ready, getToken, guest])

  function toggle(p: ProviderEntry) {
    const providerId = p.provider_id
    if (guest && !isTicked(p) && tickedCount >= MAX_GUEST_PROVIDERS) {
      setErrors((prev) => ({ ...prev, [providerId]: GUEST_CAP_TEXT }))
      return
    }
    setChanged((prev) => {
      const next = new Set(prev)
      if (!next.delete(providerId)) next.add(providerId)
      return next
    })
    // Any flip can make room under the cap, so every row's cap message goes.
    setErrors((prev) =>
      Object.fromEntries(
        Object.entries(prev).filter(
          ([id, text]) => Number(id) !== providerId && text !== GUEST_CAP_TEXT,
        ),
      ),
    )
    setPhase("idle")
  }

  // Run on each way on from onboarding to /browse. The carried picks leave the
  // link first, so Back to this page doesn't tick again a service the visitor
  // unticked; the link keeps them until then, so a reload before Continue
  // doesn't lose them. Next's router picks up the native replaceState.
  function stripCarried() {
    if (carried.length > 0) {
      window.history.replaceState(null, "", window.location.pathname)
    }
  }

  function leave() {
    stripCarried()
    router.push("/browse")
  }

  function discard() {
    // This button unmounts once nothing is changed, which would drop keyboard
    // focus to the top of the page.
    applyRef.current?.focus()
    setChanged(new Set())
    setErrors({})
  }

  async function save() {
    setPhase("saving")
    setErrors({})

    // Removals first: a guest at the cap who swaps one service for another
    // would otherwise have the new one refused.
    const writes = (providers ?? [])
      .filter((p) => changed.has(p.provider_id))
      .map((p) => ({ id: p.provider_id, subscribed: !p.subscribed }))
      .sort((a, b) => Number(a.subscribed) - Number(b.subscribed))
    const failures = new Map<number, string>()
    if (guest) {
      // One at a time: each call reads and rewrites the same cookie, so two at
      // once could drop a pick (guest-actions.ts).
      let stalled = false
      for (const { id, subscribed } of writes) {
        // Next holds later actions behind a stalled one, so sending more would
        // only time out too, and could still save after the row says it failed.
        if (stalled) {
          failures.set(id, SAVE_FAILED_TEXT)
          continue
        }
        try {
          const result = await withTimeout(
            setGuestProvider(id, subscribed),
            GATEWAY_CALL_TIMEOUT_MS,
          )
          if (!result.ok) {
            failures.set(
              id,
              result.reason === "cap" ? GUEST_CAP_TEXT : SAVE_FAILED_TEXT,
            )
          }
        } catch (err) {
          failures.set(id, SAVE_FAILED_TEXT)
          stalled = err instanceof GatewayTimeoutError
        }
      }
    } else {
      await Promise.all(
        writes.map(async ({ id, subscribed }) => {
          try {
            await setSubscription(getToken, id, subscribed)
          } catch (err) {
            failures.set(id, gatewayErrorText(err, SAVE_FAILED_TEXT))
          }
        }),
      )
      // Drops the pages Next kept for the Back button, which were rendered
      // with the old services; without it, Back can still say none are
      // picked. A guest's action does this with revalidatePath.
      if (failures.size < writes.length) router.refresh()
    }

    if (onboarding && failures.size === 0) {
      // The phase stays "saving", so everything is locked until /browse
      // replaces this page. Someone who already left by the menu stays there,
      // but a menu page still loading is overridden: this one is mounted until
      // it arrives.
      if (mounted.current) leave()
      return
    }

    setProviders(
      (prev) =>
        prev?.map((p) =>
          changed.has(p.provider_id) && !failures.has(p.provider_id)
            ? { ...p, subscribed: !p.subscribed }
            : p,
        ) ?? prev,
    )
    setChanged(new Set(failures.keys()))
    setErrors(Object.fromEntries(failures))
    // A search could be hiding the rows that failed, and their messages.
    if (failures.size > 0) setSearch("")
    setPhase(failures.size > 0 ? "idle" : "saved")
  }

  // Shown while loading and after a load error too: skipping must never depend
  // on the catalog. The one wait is for services the link carried, which
  // become changes only once the catalog lands: until then "Continue" stands
  // in for them, disabled, so "Skip for now" can't drop them.
  const awaitingCarried = carried.length > 0 && !providers && !loadError
  const next = onboarding ? (
    tickedCount > 0 || changed.size > 0 || awaitingCarried ? (
      <Button
        onClick={() => (changed.size > 0 ? save() : leave())}
        disabled={saving || awaitingCarried}
        focusableWhenDisabled
        size="lg"
        className="mt-4 h-11 aria-disabled:opacity-50 sm:h-9"
      >
        {saving ? "Saving…" : "Continue"}
      </Button>
    ) : (
      <Button
        render={<Link href="/browse" onNavigate={stripCarried} />}
        nativeButton={false}
        variant="link"
        className="mt-4 h-11 px-0 sm:h-9"
      >
        Skip for now
      </Button>
    )
  ) : null

  if (loadError) {
    return (
      <>
        <p className="text-sm text-muted-foreground">
          Can&apos;t reach your streaming services right now — try reloading.
        </p>
        {next}
      </>
    )
  }

  if (!providers) {
    return (
      <>
        <div className="space-y-2">
          {Array.from({ length: 6 }).map((_, i) => (
            <Skeleton key={i} className="h-12 w-full" />
          ))}
        </div>
        {next}
      </>
    )
  }

  const term = search.trim().toLowerCase()
  const sorted = [...providers].sort(
    (a, b) => a.display_priority - b.display_priority,
  )
  const visible = term
    ? sorted.filter((p) => p.provider_name.toLowerCase().includes(term))
    : defaultProviders(providers, sorted, changed)

  const applyLabel = saving
    ? "Applying…"
    : phase === "saved"
      ? "✓ Services updated"
      : changed.size === 0
        ? "Apply changes"
        : `Apply ${changed.size} ${changed.size === 1 ? "change" : "changes"}`

  return (
    <>
      <div className="space-y-4">
        <div className="flex gap-2">
          <div className="relative min-w-0 flex-1">
            <Search className="absolute top-1/2 left-2.5 size-4 -translate-y-1/2 text-muted-foreground" />
            <Input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search for a streaming service…"
              className="h-11 pl-8 sm:h-9"
            />
          </div>
          {onboarding ? null : (
            <>
              {changed.size > 0 ? (
                <Button
                  variant="ghost"
                  size="lg"
                  className="h-11 sm:h-9"
                  onClick={discard}
                  disabled={saving}
                >
                  Discard
                </Button>
              ) : null}
              <Button
                ref={applyRef}
                size="lg"
                onClick={save}
                disabled={saving || changed.size === 0}
                focusableWhenDisabled
                className={cn(
                  "h-11 sm:h-9",
                  phase !== "saved" && "aria-disabled:opacity-50",
                )}
              >
                {applyLabel}
              </Button>
              {/* A new label on the focused button isn't reliably read out. */}
              <p aria-live="polite" className="sr-only">
                {phase === "saved" ? "Services updated" : ""}
              </p>
            </>
          )}
        </div>

        {visible.length === 0 ? (
          term ? (
            <p className="text-sm text-muted-foreground">No matches.</p>
          ) : providers.length === 0 ? (
            // Nothing was searched and the catalog itself is empty — the
            // region has no cached catalog and the agent couldn't fetch one.
            // Gated on providers.length, not visible.length, so it can't fire
            // just because none of the 8 defaults matched a loaded catalog
            // ("nothing matched" and "something broke" must never look alike —
            // ARCHITECTURE.md's Failure rules).
            <p className="text-sm text-muted-foreground">
              Can&apos;t reach your streaming services right now — try
              reloading.
            </p>
          ) : null
        ) : (
          <ul className="divide-y divide-border">
            {visible.map((p) => (
              <li key={p.provider_id} className="flex items-center gap-3 py-3">
                {p.logo_url ? (
                  <Image
                    src={p.logo_url}
                    alt=""
                    width={32}
                    height={32}
                    className="size-8 shrink-0 rounded-md object-cover"
                  />
                ) : (
                  <div className="size-8 shrink-0 rounded-md bg-muted" />
                )}
                <div className="min-w-0 flex-1">
                  <span className="block truncate text-sm">
                    {p.provider_name}
                  </span>
                  {errors[p.provider_id] ? (
                    <span
                      role="alert"
                      className="block text-xs text-destructive"
                    >
                      {errors[p.provider_id]}
                    </span>
                  ) : null}
                </div>
                <Switch
                  checked={isTicked(p)}
                  disabled={saving}
                  onCheckedChange={() => toggle(p)}
                  aria-label={`Subscribed to ${p.provider_name}`}
                />
              </li>
            ))}
          </ul>
        )}
      </div>
      {next}
    </>
  )
}
