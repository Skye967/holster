package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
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
// original_languages and origin_countries have no count cap there, so this
// limit is their only bound: every listed code of both once is under 1 KB, about
// 2 KB even as \u escapes, and repeats are dropped before TMDB.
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

// errAgentRejected is the agent refusing a request as invalid (422).
// writeAgentError answers it with a 400: the routes that can get one forward
// values the browser chose. The watchlist and loadProviders, which build the
// whole request themselves, treat it as any other failure.
var errAgentRejected = errors.New("agent rejected the request (422)")

// agentResultsPageCaller fetches one page of a search from the agent's
// POST /results/page — see newAgentResultsPageCaller.
type agentResultsPageCaller func(ctx context.Context, req agentResultsPageRequest) (agentResultsPage, error)

// newAgentResultsPageCaller is callAgentJSON for POST /results/page.
func newAgentResultsPageCaller(client *http.Client, baseURL string) agentResultsPageCaller {
	return func(ctx context.Context, req agentResultsPageRequest) (agentResultsPage, error) {
		return callAgentJSON[agentResultsPage](ctx, client, http.MethodPost, baseURL+"/results/page", req)
	}
}

// callAgentJSON is one plain JSON call to the agent: not newAgentCaller's
// stream (chat.go). A nil body sends none, which is what a GET wants. A 422
// is errAgentRejected; any other non-200 is an unexpected-status error.
func callAgentJSON[T any](ctx context.Context, client *http.Client, method, url string, body any) (T, error) {
	var out T
	var reader io.Reader
	if body != nil {
		encoded, err := json.Marshal(body)
		if err != nil {
			return out, err
		}
		reader = bytes.NewReader(encoded)
	}
	req, err := http.NewRequestWithContext(ctx, method, url, reader)
	if err != nil {
		return out, err
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}

	resp, err := client.Do(req)
	if err != nil {
		return out, err
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusUnprocessableEntity {
		return out, errAgentRejected
	}
	if resp.StatusCode != http.StatusOK {
		return out, fmt.Errorf("agent: unexpected status %d", resp.StatusCode)
	}
	err = json.NewDecoder(resp.Body).Decode(&out)
	return out, err
}

// writeAgentError answers a failed agent call: errAgentRejected is a 400,
// anything else a 503. what names the request in the log.
func writeAgentError(w http.ResponseWriter, r *http.Request, what string, err error) {
	if errors.Is(err, errAgentRejected) {
		slog.WarnContext(r.Context(), what+" rejected by agent", "error", err.Error())
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid request"})
		return
	}
	// The browser dropped the request (the tab closed or reloaded): nobody
	// to answer or alert.
	if errors.Is(err, context.Canceled) {
		return
	}
	slog.ErrorContext(r.Context(), what+" failed", "error", err.Error())
	writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "temporarily unavailable"})
}

// allowRequest takes one of key's tokens, writing a 429 itself when there is
// none.
func allowRequest(w http.ResponseWriter, limiters *rateLimiters, key string) bool {
	if !limiters.allow(key) {
		writeJSON(w, http.StatusTooManyRequests, map[string]string{"error": "too many requests"})
		return false
	}
	return true
}

// accountScope is the region and services an account's catalog request runs
// on: its own rows. loadChatCtx also looks up the providers' names, which this
// drops. sent is the body's providers, which only a guest may send. It spends
// a token from limiters, so call it once the rest of the body has been
// checked: a rejected body costs none. what names the request in the log. When
// ok is false the response is already written, or the browser gone.
func (h *Handler) accountScope(w http.ResponseWriter, r *http.Request, what string, limiters *rateLimiters, sent []int) (region string, providers []int, ok bool) {
	userID, _ := r.Context().Value(ctxUserID).(string)
	if len(sent) > 0 {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid request"})
		return "", nil, false
	}
	if !allowRequest(w, limiters, userID) {
		return "", nil, false
	}
	// r.Context() has no deadline, and nothing else bounds the wait for a pool
	// connection.
	ctx, cancel := context.WithTimeout(r.Context(), provisionTimeout)
	cc, err := h.loadChatCtx(ctx, userID)
	cancel()
	if errors.Is(err, context.Canceled) {
		return "", nil, false
	}
	if err != nil {
		slog.ErrorContext(r.Context(), what+" context load failed", "error", dbError(err))
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"error": "temporarily unavailable"})
		return "", nil, false
	}
	return cc.Region, cc.Providers, true
}

// guestScope is accountScope for a browser with no session (chat.go's
// "Guests"): guestRegion, and the services it sent, checked as a guest
// message's are. It reads no table.
func guestScope(w http.ResponseWriter, r *http.Request, limiters *rateLimiters, sent []int) (region string, providers []int, ok bool) {
	if !validGuestProviders(sent) {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid request"})
		return "", nil, false
	}
	if !allowRequest(w, limiters, guestIP(r)) {
		return "", nil, false
	}
	return guestRegion, sent, true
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
	if err != nil {
		writeAgentError(w, r, "results page", err)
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
	body, ok := decodeResultsPageBody(w, r)
	if !ok {
		return
	}
	region, providers, ok := h.accountScope(w, r, "results page", h.pageLimiters, body.Providers)
	if !ok {
		return
	}
	h.servePage(w, r, region, providers, body)
}

// guestResultsPage is POST /guest/results/page: the same page for a guest.
func (h *Handler) guestResultsPage(w http.ResponseWriter, r *http.Request) {
	body, ok := decodeResultsPageBody(w, r)
	if !ok {
		return
	}
	region, providers, ok := guestScope(w, r, h.pageLimiters, body.Providers)
	if !ok {
		return
	}
	h.servePage(w, r, region, providers, body)
}
