package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"mime"
	"net/http"
	"time"

	"golang.org/x/time/rate"
)

// One page per 2s, burst 2, per caller. Sized on cost, not on the model
// quota the guest socket's limiter protects: a page is no model call but
// one discover, twenty uncached watch_providers and up to twenty
// title_details — about 41 TMDB calls — plus a search for each of up to 40
// names the agent hasn't seen, so up to about 81, on the one TMDB client
// every chat turn shares. This caps one caller near 40 TMDB calls a second; it
// stops a flood but does not stop one fast pager slowing everyone's turns. A
// page does not count toward guestTurnCap.
var defaultPageRateLimit = rate.Every(2 * time.Second)

const defaultPageRateBurst = 2

// Far above a real search, whose names are short: a few KB. The largest
// search the agent keeps (six name lists of MAX_NAMES names, each up to
// MAX_NAME_LENGTH characters, in catalog_tool.py) fits as plain JSON, but
// written entirely as \u escapes it runs past this and gets a 400.
const maxResultsPageBodyBytes = 32 << 10

// Mirrors holster_catalog/tmdb.py's LAST_PAGE: TMDB serves no page past it.
const lastResultsPage = 500

// resultsPageBody is what the browser sends: a results frame's "search" and
// "relaxed" (chat.go's outboundEvent), the page wanted and, on the guest
// route only, the guest's ticked services. The account route reads its own
// rows and rejects Providers, as an authenticated socket does.
type resultsPageBody struct {
	Search    json.RawMessage `json:"search"`
	Relaxed   []string        `json:"relaxed"`
	Page      int             `json:"page"`
	Providers []int           `json:"providers"`
}

// agentResultsPageRequest/agentResultsPage mirror holster_catalog's
// ResultsPageRequest (catalog_tool.py) and the dict results_page() returns.
type agentResultsPageRequest struct {
	Intent         json.RawMessage `json:"intent"`
	Relaxed        []string        `json:"relaxed,omitempty"`
	Page           int             `json:"page"`
	WatchRegion    string          `json:"watch_region"`
	WatchProviders []int           `json:"watch_providers,omitempty"`
}
type agentResultsPage struct {
	Picks        []agentPick `json:"picks"`
	Page         int         `json:"page"`
	TotalPages   int         `json:"total_pages"`
	TotalResults int         `json:"total_results"`
}

// errAgentRejected is the agent refusing the request body (422). The body is
// the browser's, so that is the browser's fault; any other non-200 is ours.
var errAgentRejected = errors.New("agent rejected the request")

// agentResultsPageCaller fetches one page of a search from the agent's
// POST /results/page — see newAgentResultsPageCaller.
type agentResultsPageCaller func(ctx context.Context, req agentResultsPageRequest) (agentResultsPage, error)

// newAgentResultsPageCaller is newAgentTitlesCaller (watchlist.go) for
// POST /results/page, except that a 422 wraps errAgentRejected.
func newAgentResultsPageCaller(client *http.Client, baseURL string) agentResultsPageCaller {
	return func(ctx context.Context, req agentResultsPageRequest) (agentResultsPage, error) {
		var page agentResultsPage
		body, err := json.Marshal(req)
		if err != nil {
			return page, err
		}
		httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, baseURL+"/results/page", bytes.NewReader(body))
		if err != nil {
			return page, err
		}
		httpReq.Header.Set("Content-Type", "application/json")

		resp, err := client.Do(httpReq)
		if err != nil {
			return page, err
		}
		defer resp.Body.Close()
		if resp.StatusCode == http.StatusUnprocessableEntity {
			return page, errAgentRejected
		}
		if resp.StatusCode != http.StatusOK {
			return page, fmt.Errorf("agent: unexpected status %d", resp.StatusCode)
		}

		if err := json.NewDecoder(resp.Body).Decode(&page); err != nil {
			return page, err
		}
		return page, nil
	}
}

// decodeResultsPageBody reads the browser's body and checks the page bound,
// writing a 400 itself when either fails. Search is not inspected: the agent
// validates it, and its 422 becomes the same 400 (servePage).
func decodeResultsPageBody(w http.ResponseWriter, r *http.Request) (resultsPageBody, bool) {
	var body resultsPageBody
	err := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxResultsPageBodyBytes)).Decode(&body)
	if err != nil || body.Page < 1 || body.Page > lastResultsPage {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid request"})
		return body, false
	}
	return body, true
}

// servePage is the core both routes share once the caller's region and
// providers are known: one agent call, bounded like the watchlist's. A page
// the gateway gives up on runs on in the agent, which a disconnect doesn't
// stop. The page limiter bounds how many one caller can leave running, though
// not to a few: each runs on for as long as its TMDB retries take.
func (h *Handler) servePage(w http.ResponseWriter, r *http.Request, region string, providers []int, body resultsPageBody) {
	ctx, cancel := context.WithTimeout(r.Context(), watchlistTimeout)
	defer cancel()
	page, err := h.callAgentResultsPage(ctx, agentResultsPageRequest{
		Intent: body.Search, Relaxed: body.Relaxed, Page: body.Page,
		WatchRegion: region, WatchProviders: providers,
	})
	if errors.Is(err, errAgentRejected) {
		slog.WarnContext(r.Context(), "results page rejected by agent", "error", err.Error())
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid request"})
		return
	}
	// The browser dropped the request (the tab closed or reloaded): nobody
	// to answer or alert.
	if errors.Is(err, context.Canceled) {
		return
	}
	if err != nil {
		slog.ErrorContext(r.Context(), "results page failed", "error", err.Error())
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "temporarily unavailable"})
		return
	}
	if page.Picks == nil {
		page.Picks = []agentPick{}
	}
	writeJSON(w, http.StatusOK, page)
}

// resultsPage is POST /api/results/page: one page of a search the account
// ran, in its own region and services.
func (h *Handler) resultsPage(w http.ResponseWriter, r *http.Request) {
	userID, _ := r.Context().Value(ctxUserID).(string)
	body, ok := decodeResultsPageBody(w, r)
	if !ok {
		return
	}
	if len(body.Providers) > 0 {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid request"})
		return
	}
	if !h.pageLimiters.allow(userID) {
		writeJSON(w, http.StatusTooManyRequests, map[string]string{"error": "too many requests"})
		return
	}
	cc, err := h.loadChatCtx(r.Context(), userID)
	if errors.Is(err, context.Canceled) {
		return
	}
	if err != nil {
		slog.ErrorContext(r.Context(), "results page context load failed", "error", dbError(err))
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "temporarily unavailable"})
		return
	}
	h.servePage(w, r, cc.Region, cc.Providers, body)
}

// guestResultsPage is POST /guest/results/page: the same page for a browser
// with no session (chat.go's "Guests"), with the services it sends checked
// as a guest message's are. It reads no table.
//
// It requires a JSON Content-Type because nothing else here makes a
// cross-site browser request preflight: the account route's Bearer header
// does that for it. application/json is not a CORS-safelisted type, so
// another site's page must preflight first, and corsMiddleware answers a
// foreign origin's preflight with no Allow-Origin, so the POST is never
// sent. Without it, any site could spend this route's TMDB budget from its
// visitors' browsers, each visitor with a fresh limiter bucket.
func (h *Handler) guestResultsPage(w http.ResponseWriter, r *http.Request) {
	if mediaType, _, _ := mime.ParseMediaType(r.Header.Get("Content-Type")); mediaType != "application/json" {
		writeJSON(w, http.StatusUnsupportedMediaType, map[string]string{"error": "unsupported media type"})
		return
	}
	body, ok := decodeResultsPageBody(w, r)
	if !ok {
		return
	}
	if !validGuestProviders(body.Providers) {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid request"})
		return
	}
	if !h.pageLimiters.allow(guestIP(r)) {
		writeJSON(w, http.StatusTooManyRequests, map[string]string{"error": "too many requests"})
		return
	}
	h.servePage(w, r, guestRegion, body.Providers, body)
}
