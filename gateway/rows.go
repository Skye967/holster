package main

import (
	"context"
	"encoding/json"
	"net/http"
	"regexp"
	"time"

	"golang.org/x/time/rate"
)

// Twenty at once, then one a second, per caller, shared by the row list, cards
// and pages. The burst is one side of the page: its list, then its 16 or 17
// rows. Sized on cost: a shuffled row the agent has not cached is 5 TMDB calls,
// and "Today's pick" up to 15, on the one TMDB client every chat turn shares,
// where TMDB allows about 40 a second. The agent's cache takes most of that,
// but is keyed on the caller's services, which a guest chooses: one caller
// changing them every time can hold about 5 calls a second, 15 on the pick.
// None of this counts toward guestTurnCap.
var defaultRowRateLimit = rate.Every(time.Second)

const defaultRowRateBurst = 20

// Enough for a row or details body carrying maxGuestProviders services.
const maxBrowseBodyBytes = 4 << 10

// What a row id looks like. Which ids exist is the agent's to say: it answers
// 422 for one it does not have, and for "todays-pick" on the page route.
var rowIDPattern = regexp.MustCompile(`^[a-z0-9-]{1,64}$`)

// rowBody is what the browser sends: a row's id, the page wanted on the page
// route, and, on the guest routes only, the guest's ticked services.
type rowBody struct {
	RowID     string `json:"row_id"`
	Page      int    `json:"page"`
	Providers []int  `json:"providers"`
}

// agentRowRequest mirrors holster_catalog/rows.py's RowCardsRequest and, with
// Page set, its RowPageRequest. Both refuse a field they do not declare, so
// Page is left out of a cards request.
type agentRowRequest struct {
	RowID          string `json:"row_id"`
	Page           int    `json:"page,omitempty"`
	WatchRegion    string `json:"watch_region"`
	WatchProviders []int  `json:"watch_providers,omitempty"`
}

// agentRowEntry, agentRowCard, agentRowCards and agentRowPage mirror rows.py's
// RowEntry, RowCard, RowCards and RowPage.
type agentRowEntry struct {
	ID      string `json:"id"`
	Heading string `json:"heading"`
}
type agentRowCard struct {
	TMDBID      int     `json:"tmdb_id"`
	MediaType   string  `json:"media_type"`
	Title       string  `json:"title"`
	Year        *int    `json:"year"`
	PosterURL   string  `json:"poster_url"`
	VoteAverage float64 `json:"vote_average"`
}
type agentRowCards struct {
	// For "Today's pick", the row it chose, whose id is what the page route
	// takes. A pick with no cards keeps "todays-pick", which that route refuses.
	ID           string         `json:"id"`
	Heading      string         `json:"heading"`
	Cards        []agentRowCard `json:"cards"`
	TotalResults int            `json:"total_results"`
}
type agentRowPage struct {
	Cards        []agentRowCard `json:"cards"`
	Page         int            `json:"page"`
	TotalPages   int            `json:"total_pages"`
	TotalResults int            `json:"total_results"`
}

// agentRowsCallers is the agent's GET /rows, POST /rows/cards and POST
// /rows/page. One struct, so the three are one newHandler argument.
type agentRowsCallers struct {
	list  func(ctx context.Context, side string) ([]agentRowEntry, error)
	cards func(ctx context.Context, req agentRowRequest) (agentRowCards, error)
	page  func(ctx context.Context, req agentRowRequest) (agentRowPage, error)
}

func newAgentRowsCallers(client *http.Client, baseURL string) agentRowsCallers {
	return agentRowsCallers{
		list: func(ctx context.Context, side string) ([]agentRowEntry, error) {
			return callAgentJSON[[]agentRowEntry](ctx, client, http.MethodGet, baseURL+"/rows?side="+side, nil)
		},
		cards: func(ctx context.Context, req agentRowRequest) (agentRowCards, error) {
			return callAgentJSON[agentRowCards](ctx, client, http.MethodPost, baseURL+"/rows/cards", req)
		},
		page: func(ctx context.Context, req agentRowRequest) (agentRowPage, error) {
			return callAgentJSON[agentRowPage](ctx, client, http.MethodPost, baseURL+"/rows/page", req)
		},
	}
}

// rowSide is the side of the page the row list asks for, writing a 400 itself
// for one that is not a side. No side is Mix. Unlike a row id the value is
// checked in full, since there are three and they are fixed: it mirrors
// holster_catalog/rows.py's BrowseSide, and is put in the agent's URL as is.
func rowSide(w http.ResponseWriter, r *http.Request) (string, bool) {
	switch side := r.URL.Query().Get("side"); side {
	case "":
		return "mix", true
	case "mix", "movies", "shows":
		return side, true
	default:
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid request"})
		return "", false
	}
}

// decodeRowBody reads the browser's body and checks the row id's shape,
// writing a 400 itself when either fails.
func decodeRowBody(w http.ResponseWriter, r *http.Request) (rowBody, bool) {
	var body rowBody
	err := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxBrowseBodyBytes)).Decode(&body)
	if err != nil || !rowIDPattern.MatchString(body.RowID) {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid request"})
		return body, false
	}
	return body, true
}

// decodeRowPageBody is decodeRowBody plus the page bound.
func decodeRowPageBody(w http.ResponseWriter, r *http.Request) (rowBody, bool) {
	body, ok := decodeRowBody(w, r)
	if ok && (body.Page < 1 || body.Page > lastResultsPage) {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid request"})
		return body, false
	}
	return body, ok
}

// serveRows answers one side's row list for today. It depends on neither
// region nor services, so it reads no table for an account either.
func (h *Handler) serveRows(w http.ResponseWriter, r *http.Request, side string) {
	ctx, cancel := context.WithTimeout(r.Context(), watchlistTimeout)
	defer cancel()
	rows, err := h.agentRows.list(ctx, side)
	if err != nil {
		writeAgentError(w, r, "row list", err)
		return
	}
	if rows == nil {
		rows = []agentRowEntry{}
	}
	writeJSON(w, http.StatusOK, rows)
}

func (h *Handler) serveRowCards(w http.ResponseWriter, r *http.Request, region string, providers []int, body rowBody) {
	ctx, cancel := context.WithTimeout(r.Context(), watchlistTimeout)
	defer cancel()
	row, err := h.agentRows.cards(ctx, agentRowRequest{
		RowID: body.RowID, WatchRegion: region, WatchProviders: providers,
	})
	if err != nil {
		writeAgentError(w, r, "row cards", err)
		return
	}
	if row.Cards == nil {
		row.Cards = []agentRowCard{}
	}
	writeJSON(w, http.StatusOK, row)
}

func (h *Handler) serveRowPage(w http.ResponseWriter, r *http.Request, region string, providers []int, body rowBody) {
	ctx, cancel := context.WithTimeout(r.Context(), watchlistTimeout)
	defer cancel()
	page, err := h.agentRows.page(ctx, agentRowRequest{
		RowID: body.RowID, Page: body.Page, WatchRegion: region, WatchProviders: providers,
	})
	if err != nil {
		writeAgentError(w, r, "row page", err)
		return
	}
	if page.Cards == nil {
		page.Cards = []agentRowCard{}
	}
	writeJSON(w, http.StatusOK, page)
}

// rows is GET /api/rows: one side of the browse page's rows for today, in
// page order, the side named by ?side=.
func (h *Handler) rows(w http.ResponseWriter, r *http.Request) {
	side, ok := rowSide(w, r)
	if !ok {
		return
	}
	userID, _ := r.Context().Value(ctxUserID).(string)
	if !allowRequest(w, h.rowLimiters, userID) {
		return
	}
	h.serveRows(w, r, side)
}

// guestRows is GET /guest/rows: the same list for a guest.
func (h *Handler) guestRows(w http.ResponseWriter, r *http.Request) {
	side, ok := rowSide(w, r)
	if !ok {
		return
	}
	if !allowRequest(w, h.rowLimiters, guestIP(r)) {
		return
	}
	h.serveRows(w, r, side)
}

// rowCards is POST /api/rows/cards: one row's cards for today, in the
// account's own region and services.
func (h *Handler) rowCards(w http.ResponseWriter, r *http.Request) {
	body, ok := decodeRowBody(w, r)
	if !ok {
		return
	}
	region, providers, ok := h.accountScope(w, r, "row cards", h.rowLimiters, body.Providers)
	if !ok {
		return
	}
	h.serveRowCards(w, r, region, providers, body)
}

// guestRowCards is POST /guest/rows/cards: the same cards for a guest.
func (h *Handler) guestRowCards(w http.ResponseWriter, r *http.Request) {
	body, ok := decodeRowBody(w, r)
	if !ok {
		return
	}
	region, providers, ok := guestScope(w, r, h.rowLimiters, body.Providers)
	if !ok {
		return
	}
	h.serveRowCards(w, r, region, providers, body)
}

// rowPage is POST /api/rows/page: one page of a row's whole list, in the
// account's own region and services.
func (h *Handler) rowPage(w http.ResponseWriter, r *http.Request) {
	body, ok := decodeRowPageBody(w, r)
	if !ok {
		return
	}
	region, providers, ok := h.accountScope(w, r, "row page", h.rowLimiters, body.Providers)
	if !ok {
		return
	}
	h.serveRowPage(w, r, region, providers, body)
}

// guestRowPage is POST /guest/rows/page: the same page for a guest.
func (h *Handler) guestRowPage(w http.ResponseWriter, r *http.Request) {
	body, ok := decodeRowPageBody(w, r)
	if !ok {
		return
	}
	region, providers, ok := guestScope(w, r, h.rowLimiters, body.Providers)
	if !ok {
		return
	}
	h.serveRowPage(w, r, region, providers, body)
}
