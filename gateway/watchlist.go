package main

import (
	"context"
	"log/slog"
	"net/http"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"
)

// watchlistTimeout bounds the gateway's call to the agent's POST /titles —
// same reasoning as providersRefreshTimeout (providers.go), but higher: the
// agent makes one TMDB call per title it has not kept, a list's paced at
// about 25 a second (holster_catalog's WATCHLIST_CALLS_PER_SECOND), so about
// 500 new titles outlast it. The agent goes on fetching after the gateway
// gives up and keeps each answer, so a retry finds them. servePage (results.go)
// uses it too, though a page runs three stages in turn (name lookups,
// discover, enrichment), each with its own retry wait, so a slow TMDB can
// 503 a page the agent then finishes anyway. The browse rows (rows.go) and
// one title's details (details.go) use it as well. "Today's pick" can read
// three rows in turn and pass it on a slow TMDB; the agent keeps going after
// the gateway gives up and caches each row it finishes, so a retry does not
// fetch those again.
var watchlistTimeout = 20 * time.Second

// watchlistItem is one title_verdicts row scoped to want_to_watch — the DB
// half of "saved": want_to_watch is an intention with a lifecycle, and this
// is the read over it (20260903002450_verdicts.sql).
type watchlistItem struct {
	TMDBID    int
	MediaType string
}

// loadWatchlistItems mirrors loadVerdicts' shape (verdicts.go): every
// want_to_watch row for the caller, newest first.
//
// Ordered by created_at, which is only ever set on insert: a row can only
// become want_to_watch by being inserted, and a cleared-then-rebookmarked one
// is a fresh insert with a fresh timestamp, so "newest" stays honest.
func loadWatchlistItems(db *pgxpool.Pool) func(ctx context.Context, userID string) ([]watchlistItem, error) {
	return func(ctx context.Context, userID string) ([]watchlistItem, error) {
		var items []watchlistItem
		err := withUser(ctx, db, userID, func(tx pgx.Tx) error {
			rows, err := tx.Query(ctx,
				`select tmdb_id, media_type from title_verdicts
				 where user_id = $1 and verdict = 'want_to_watch'
				 order by created_at desc`,
				userID)
			if err != nil {
				return err
			}
			defer rows.Close()
			for rows.Next() {
				var it watchlistItem
				if err := rows.Scan(&it.TMDBID, &it.MediaType); err != nil {
					return err
				}
				items = append(items, it)
			}
			return rows.Err()
		})
		return items, err
	}
}

// agentTitleRef/agentTitlesRequest mirror holster_catalog/catalog_tool.py's
// TitleRef/TitlesRequest — the POST /titles request body.
type agentTitleRef struct {
	TMDBID    int    `json:"tmdb_id"`
	MediaType string `json:"media_type"`
}
type agentTitlesRequest struct {
	WatchRegion    string          `json:"watch_region"`
	WatchProviders []int           `json:"watch_providers,omitempty"`
	Items          []agentTitleRef `json:"items"`
}

// agentTitlesCaller fetches enriched rows for a known set of ids from the
// agent's POST /titles — see newAgentTitlesCaller.
type agentTitlesCaller func(ctx context.Context, req agentTitlesRequest) ([]agentPick, error)

// newAgentTitlesCaller is callAgentJSON (results.go) for POST /titles, decoded
// straight into []agentPick: /titles' response is the same enriched-pick shape
// /chat's "results" event already carries, with each row possibly degraded
// (agentPick.Unavailable).
func newAgentTitlesCaller(client *http.Client, baseURL string) agentTitlesCaller {
	return func(ctx context.Context, req agentTitlesRequest) ([]agentPick, error) {
		return callAgentJSON[[]agentPick](ctx, client, http.MethodPost, baseURL+"/titles", req)
	}
}

// watchlist is GET /api/watchlist: every want_to_watch title, enriched by
// the agent. title_verdicts holds only tmdb_id/media_type/verdict, so the
// saved list and the caller's services are read here on every call, and the
// agent supplies the rest: TMDB's answer for each title, kept up to 6 hours
// (holster_catalog's TitleCache), so where a title streams can be that old.
func (h *Handler) watchlist(w http.ResponseWriter, r *http.Request) {
	userID, _ := r.Context().Value(ctxUserID).(string)

	items, err := h.loadWatchlistItems(r.Context(), userID)
	if err != nil {
		slog.ErrorContext(r.Context(), "watchlist load failed", "error", dbError(err))
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "temporarily unavailable"})
		return
	}
	if len(items) == 0 {
		writeJSON(w, http.StatusOK, []agentPick{})
		return
	}

	cc, err := h.loadChatCtx(r.Context(), userID)
	if err != nil {
		slog.ErrorContext(r.Context(), "watchlist context load failed", "error", dbError(err))
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "temporarily unavailable"})
		return
	}

	refs := make([]agentTitleRef, len(items))
	for i, it := range items {
		refs[i] = agentTitleRef{TMDBID: it.TMDBID, MediaType: it.MediaType}
	}

	ctx, cancel := context.WithTimeout(r.Context(), watchlistTimeout)
	defer cancel()
	picks, err := h.callAgentTitles(ctx, agentTitlesRequest{
		WatchRegion: cc.Region, WatchProviders: cc.Providers, Items: refs,
	})
	if err != nil {
		slog.ErrorContext(r.Context(), "watchlist enrichment failed", "error", err.Error())
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "temporarily unavailable"})
		return
	}
	if picks == nil {
		picks = []agentPick{}
	}
	writeJSON(w, http.StatusOK, picks)
}
