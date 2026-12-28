package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"time"

	"golang.org/x/time/rate"
)

// Ten at once, then one a second, per caller. Sized on cost: a title is one
// TMDB call, none when the agent has kept its answer, on the one TMDB client
// every chat turn shares, where TMDB allows about 40 a second. It does not
// count toward guestTurnCap.
var defaultDetailsRateLimit = rate.Every(time.Second)

const defaultDetailsRateBurst = 10

// detailsBody is what the browser sends: one title and, on the guest route
// only, the guest's ticked services.
type detailsBody struct {
	agentTitleRef
	Providers []int `json:"providers"`
}

// decodeDetailsBody reads the browser's body and checks the title it names,
// writing a 400 itself when either fails.
func decodeDetailsBody(w http.ResponseWriter, r *http.Request) (detailsBody, bool) {
	var body detailsBody
	err := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxBrowseBodyBytes)).Decode(&body)
	if err != nil || body.TMDBID <= 0 || !mediaTypeValues[body.MediaType] {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid request"})
		return body, false
	}
	return body, true
}

// serveDetails is the core both routes share: the watchlist's agent call for
// one title. That call does not fail when TMDB does, or when the id resolves
// to nothing: both are a 200 whose pick has Unavailable set, so a browser has
// to read that as well as the status. When only the availability lookup fails
// Unavailable is false and AvailableOn null, which means "could not check"; an
// empty list means "on none of the caller's services".
func (h *Handler) serveDetails(w http.ResponseWriter, r *http.Request, region string, providers []int, title agentTitleRef) {
	ctx, cancel := context.WithTimeout(r.Context(), watchlistTimeout)
	defer cancel()
	picks, err := h.callAgentTitles(ctx, agentTitlesRequest{
		WatchRegion: region, WatchProviders: providers, Items: []agentTitleRef{title},
	})
	if err == nil && len(picks) != 1 {
		err = fmt.Errorf("agent: %d picks for one title", len(picks))
	}
	if err != nil {
		writeAgentError(w, r, "title details", err)
		return
	}
	writeJSON(w, http.StatusOK, picks[0])
}

// titleDetails is POST /api/titles/details: one title's full card, in the
// account's own region and services.
func (h *Handler) titleDetails(w http.ResponseWriter, r *http.Request) {
	body, ok := decodeDetailsBody(w, r)
	if !ok {
		return
	}
	region, providers, ok := h.accountScope(w, r, "title details", h.detailsLimiters, body.Providers)
	if !ok {
		return
	}
	h.serveDetails(w, r, region, providers, body.agentTitleRef)
}

// guestTitleDetails is POST /guest/titles/details: the same card for a guest.
func (h *Handler) guestTitleDetails(w http.ResponseWriter, r *http.Request) {
	body, ok := decodeDetailsBody(w, r)
	if !ok {
		return
	}
	region, providers, ok := guestScope(w, r, h.detailsLimiters, body.Providers)
	if !ok {
		return
	}
	h.serveDetails(w, r, region, providers, body.agentTitleRef)
}
