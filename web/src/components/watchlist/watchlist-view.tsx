"use client"

import { useAuth } from "@clerk/nextjs"
import {
  useCallback,
  useEffect,
  useEffectEvent,
  useMemo,
  useRef,
  useState,
} from "react"

import { BrowseDialogLayout } from "@/components/browse/browse-dialog"
import {
  CardRow,
  POSTER_GRID_CLASS,
  RowItem,
} from "@/components/browse/card-row"
import { SeeAllContent, SeeAllTile } from "@/components/browse/see-all-dialog"
import { Button } from "@/components/ui/button"
import {
  createDialogHandle,
  Dialog,
  DialogTrigger,
} from "@/components/ui/dialog"
import {
  UnavailableCard,
  WatchlistCard,
  WatchlistCardSkeleton,
  type FallbackFocus,
} from "@/components/watchlist/watchlist-card"
import { useRowStatus } from "@/hooks/use-row-status"
import type { AgentPick } from "@/lib/chat-socket"
import {
  deleteVerdict,
  putVerdict,
  SAVE_FAILED_TEXT,
  verdictErrorText,
  verdictKey,
  type Verdict,
} from "@/lib/verdicts"
import {
  WATCHLIST_ROW_SIZE,
  fetchWatchlist,
  groupByRow,
  planWatchlist,
  splitByType,
  type WatchlistLayout,
  type WatchlistRow,
} from "@/lib/watchlist"

// What the page shows of the layout held for the visit: the grid, or the
// rows of the list (or of the side picked on the switch, in a split one)
// with their titles as the list now stands.
type ListView =
  | { kind: "grid" }
  | {
      kind: "rows"
      rows: WatchlistRow[]
      byRow: Map<string, AgentPick[]>
      split: {
        shown: "movie" | "tv"
        movieCount: number
        showCount: number
      } | null
    }

type RenderCard = (
  pick: AgentPick,
  options?: { fallbackFocus?: FallbackFocus; eager?: boolean },
) => React.ReactNode

// Keyed by the last signed-in user, so signing in as someone else while the
// page is open starts a new visit: their list, loaded and laid out afresh.
// A userId that goes null (signed out in another tab, or a pending session)
// keeps the list on screen, and its writes fail with the session-expired
// text. The key changes once on first load, from "" to the user, in the
// same render pass and before any load starts.
export function WatchlistView() {
  const { userId } = useAuth()
  const [owner, setOwner] = useState(userId)
  if (userId && userId !== owner) setOwner(userId)
  return <WatchlistList key={owner ?? ""} />
}

function WatchlistList() {
  const { getToken, isLoaded } = useAuth()
  const [items, setItems] = useState<AgentPick[] | null>(null)
  // Chosen from the list as it loads and held for the visit, so removing a
  // title only takes its cards away: rows keep their order, and a list that
  // drops to watchlist.ts's GRID_LIMIT keeps its rows until the next visit.
  const [layout, setLayout] = useState<WatchlistLayout | null>(null)
  // The side of the switch picked during the visit; null until one is, which
  // shows the layout's opening side.
  const [side, setSide] = useState<"movie" | "tv" | null>(null)
  const [loadError, setLoadError] = useState(false)
  const { status: rowStatus, setPending, setFailure, clear } = useRowStatus()
  const listRef = useRef<HTMLElement>(null)

  // Loads once a visit, per signed-in user (WatchlistView's key): the layout
  // is planned from the list as it arrives, and a second load would plan it
  // again mid-visit. So unlike browse-view.tsx's and chat-socket.ts's
  // effects, a new getToken doesn't load again; the latest one is still the
  // one used.
  const load = useEffectEvent(() => fetchWatchlist(getToken))
  useEffect(() => {
    if (!isLoaded) return
    let cancelled = false
    load()
      .then((data) => {
        if (cancelled) return
        setItems(data)
        setLayout(planWatchlist(data))
      })
      .catch(() => {
        if (!cancelled) setLoadError(true)
      })
    return () => {
      cancelled = true
    }
  }, [isLoaded])

  // Runs one of the writes below. Success leaves the title pending on
  // purpose: WatchlistCard relies on it so that no copy of the title opens
  // while it leaves, and dropItem ends it.
  const write = useCallback(
    async (
      tmdbId: number,
      mediaType: "movie" | "tv",
      send: () => Promise<void>,
      fallback: string,
    ) => {
      const key = verdictKey(tmdbId, mediaType)
      setPending(key)
      try {
        await send()
        return true
      } catch (err) {
        setFailure(key, verdictErrorText(err, fallback))
        return false
      }
    },
    [setPending, setFailure],
  )

  // Clears a title_verdicts row: the details window's "Save to watchlist",
  // pressed again, and an UnavailableCard's "Remove". Deliberately
  // non-optimistic, unlike use-verdicts.ts's writeVerdict: the title leaves
  // every row and its window closes, which would need putting back in place
  // just to show a failure. So the window's buttons are disabled while in
  // flight, and this resolves true once the gateway confirms; the card then
  // closes its window and calls dropItem. A failure resolves false and shows
  // in the window, which stays open.
  // Every title here is want_to_watch, so the gateway's required ?expect= is
  // fixed rather than passed in: the window offers "Clear rating" only on a
  // judgment, which no title here has.
  const removeItem = useCallback(
    (tmdbId: number, mediaType: "movie" | "tv") =>
      write(
        tmdbId,
        mediaType,
        () => deleteVerdict(tmdbId, mediaType, "want_to_watch", getToken),
        "Couldn't remove that — try again",
      ),
    [write, getToken],
  )

  // Rates a title from its details window, the same write use-verdicts.ts
  // makes, resolving as removeItem does. want_to_watch never arrives here:
  // "Save to watchlist" on a saved title clears instead (verdicts.ts's
  // toggleSave). A judgment (e.g. "seen") replaces want_to_watch
  // server-side — a verdict is one row, one value — so the title leaves the
  // watchlist the same way a removal does.
  const setJudgment = useCallback(
    (tmdbId: number, mediaType: "movie" | "tv", verdict: Verdict) =>
      write(
        tmdbId,
        mediaType,
        () => putVerdict(tmdbId, mediaType, verdict, getToken),
        SAVE_FAILED_TEXT,
      ),
    [write, getToken],
  )

  // Ends a successful write's pending too (see WatchlistCard): every copy of
  // the title leaves in this same update.
  const dropItem = useCallback(
    (tmdbId: number, mediaType: "movie" | "tv") => {
      const key = verdictKey(tmdbId, mediaType)
      setItems(
        (prev) =>
          prev?.filter((p) => verdictKey(p.tmdb_id, p.media_type) !== key) ??
          prev,
      )
      clear(key)
    },
    [clear],
  )

  // Grouped again only when the list or the side changes, and only the side
  // shown; the switch's counts need both.
  const view = useMemo((): ListView | null => {
    if (!items || !layout) return null
    if (layout.kind === "grid") return { kind: "grid" }
    if (layout.kind === "rows") {
      return {
        kind: "rows",
        rows: layout.rows,
        byRow: groupByRow(items),
        split: null,
      }
    }
    const shown = side ?? layout.opening
    const { movies, shows } = splitByType(items)
    return {
      kind: "rows",
      rows: shown === "movie" ? layout.movies : layout.shows,
      byRow: groupByRow(shown === "movie" ? movies : shows),
      split: { shown, movieCount: movies.length, showCount: shows.length },
    }
  }, [items, layout, side])

  if (loadError) {
    return (
      <p className="text-sm text-muted-foreground">
        Can&apos;t reach your watchlist right now — try reloading.
      </p>
    )
  }

  if (!items || !view) {
    // The layout isn't known until the list arrives, so posters in a grid.
    return (
      <div aria-hidden className={POSTER_GRID_CLASS}>
        {Array.from({ length: 12 }).map((_, i) => (
          <WatchlistCardSkeleton key={i} />
        ))}
      </div>
    )
  }

  // fallbackFocus defaults to the page's list; a "See all" window passes its
  // own body. eager loads the poster at once, for the cards in view when the
  // page opens: all of a grid and the first row, as browse-view.tsx does for
  // its first row. Every prop but the title's status is the same from render to
  // render, so the memoized cards redraw only when their own status changes.
  const renderCard: RenderCard = (
    pick,
    { fallbackFocus = listRef, eager = false } = {},
  ) => {
    const status = rowStatus[verdictKey(pick.tmdb_id, pick.media_type)]
    return pick.unavailable ? (
      <UnavailableCard
        pick={pick}
        pending={status?.pending ?? false}
        error={status?.error}
        onRemove={removeItem}
        onDrop={dropItem}
        fallbackFocus={fallbackFocus}
      />
    ) : (
      <WatchlistCard
        pick={pick}
        pending={status?.pending ?? false}
        error={status?.error}
        onSetVerdict={setJudgment}
        onClearVerdict={removeItem}
        onDrop={dropItem}
        onClearStatus={clear}
        fallbackFocus={fallbackFocus}
        eager={eager}
      />
    )
  }

  const split = view.kind === "rows" ? view.split : null

  // tabIndex -1: where focus goes when the card it was in leaves the page,
  // so the empty message sits inside it too, for the last one. Named, so a
  // screen reader says where focus has landed.
  //
  // GenreRows stays mounted when the list or a side empties, with the
  // message beside it rather than in its place: each emptied row still holds
  // its "See all" Dialog, which closes itself if open and then focuses this
  // list (GenreRow).
  return (
    <section
      ref={listRef}
      tabIndex={-1}
      aria-label="Watchlist"
      className="outline-none"
    >
      {items.length === 0 && (
        <p className="text-sm text-muted-foreground">
          Nothing saved yet — bookmark a title to see it here.
        </p>
      )}
      {view.kind === "grid" ? (
        items.length > 0 && (
          <div className={POSTER_GRID_CLASS}>
            {items.map((pick) => (
              <div key={verdictKey(pick.tmdb_id, pick.media_type)}>
                {renderCard(pick, { eager: true })}
              </div>
            ))}
          </div>
        )
      ) : (
        <>
          {split && items.length > 0 && (
            <>
              <div
                role="group"
                aria-label="Movies or shows"
                // No glow under the side that's on: it would spill past the
                // switch's border.
                className="mb-6 inline-flex gap-1 rounded-lg border p-1"
              >
                <Button
                  variant={split.shown === "movie" ? "default" : "ghost"}
                  className="h-11 shadow-none sm:h-8"
                  aria-pressed={split.shown === "movie"}
                  onClick={() => setSide("movie")}
                >
                  Movies {split.movieCount}
                </Button>
                <Button
                  variant={split.shown === "tv" ? "default" : "ghost"}
                  className="h-11 shadow-none sm:h-8"
                  aria-pressed={split.shown === "tv"}
                  onClick={() => setSide("tv")}
                >
                  Shows {split.showCount}
                </Button>
              </div>
              {(split.shown === "movie"
                ? split.movieCount
                : split.showCount) === 0 && (
                <p className="text-sm text-muted-foreground">
                  {split.shown === "movie"
                    ? "No movies saved."
                    : "No shows saved."}
                </p>
              )}
            </>
          )}
          {/* Remounts the rows when the side changes: both sides use the same
              row ids, so a kept row would keep the other side's sideways
              scroll. */}
          <GenreRows
            key={split?.shown}
            rows={view.rows}
            byRow={view.byRow}
            renderCard={renderCard}
            listRef={listRef}
          />
        </>
      )}
    </section>
  )
}

// The rows in the order chosen at load. One emptied during the visit is
// hidden by GenreRow itself, which stays mounted so a "See all" window open
// over it can close properly.
function GenreRows({
  rows,
  byRow,
  renderCard,
  listRef,
}: {
  rows: WatchlistRow[]
  byRow: Map<string, AgentPick[]>
  renderCard: RenderCard
  listRef: FallbackFocus
}) {
  return (
    <div className="space-y-6">
      {rows.map((row, i) => (
        <GenreRow
          key={row.id}
          row={row}
          eager={i === 0}
          titles={byRow.get(row.id) ?? []}
          renderCard={renderCard}
          listRef={listRef}
        />
      ))}
    </div>
  )
}

// A row's newest WATCHLIST_ROW_SIZE titles. With "See all", a tile at its end
// and a link by its heading open every title in it as a grid, from what the
// page holds; base-ui returns focus to whichever of the two opened it. The
// Dialog sits beside the row, joined to its triggers by a handle, not around
// it: a Drawer inside a Dialog's root counts as nested, open or not, and a
// nested one draws no backdrop. A card opened inside the grid is nested, so
// closing it comes back to the grid.
//
// A row emptied during the visit renders nothing but keeps its Dialog: if
// its "See all" window was open, the effect closes it, and with its triggers
// gone, finalFocus focuses the page's list itself and returns false: given
// the list, base-ui would move focus on to its first card, since a
// tabIndex -1 container isn't tabbable.
function GenreRow({
  row,
  eager,
  titles,
  renderCard,
  listRef,
}: {
  row: WatchlistRow
  eager: boolean
  titles: AgentPick[]
  renderCard: RenderCard
  listRef: FallbackFocus
}) {
  const [handle] = useState(createDialogHandle)
  const bodyRef = useRef<HTMLDivElement>(null)
  const key = (pick: AgentPick) => verdictKey(pick.tmdb_id, pick.media_type)
  const empty = titles.length === 0
  useEffect(() => {
    if (empty && handle.isOpen) handle.close()
  }, [empty, handle])
  return (
    <>
      {!empty && (
        <CardRow
          heading={row.heading}
          slideIn={!eager}
          aside={
            row.seeAll && (
              <DialogTrigger
                handle={handle}
                aria-label={`See all (${titles.length}) ${row.heading}`}
                render={
                  // Padded and pulled back by the same amount, so the tap
                  // target grows without making this heading taller than the
                  // others.
                  <Button
                    variant="link"
                    size="sm"
                    className="-my-2.5 h-11 px-0 sm:-my-1 sm:h-8"
                  />
                }
              >
                See all ({titles.length})
              </DialogTrigger>
            )
          }
        >
          {titles.slice(0, WATCHLIST_ROW_SIZE).map((pick) => (
            <RowItem key={key(pick)}>{renderCard(pick, { eager })}</RowItem>
          ))}
          {row.seeAll && (
            <RowItem>
              <SeeAllTile heading={row.heading} handle={handle} />
            </RowItem>
          )}
        </CardRow>
      )}
      {row.seeAll && (
        <Dialog handle={handle}>
          <SeeAllContent
            finalFocus={
              empty
                ? () => {
                    listRef.current?.focus({ preventScroll: true })
                    return false
                  }
                : true
            }
          >
            <BrowseDialogLayout title={row.heading} bodyRef={bodyRef}>
              <div className={POSTER_GRID_CLASS}>
                {titles.map((pick) => (
                  <div key={key(pick)}>
                    {renderCard(pick, { fallbackFocus: bodyRef })}
                  </div>
                ))}
              </div>
            </BrowseDialogLayout>
          </SeeAllContent>
        </Dialog>
      )}
    </>
  )
}
