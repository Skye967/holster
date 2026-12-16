package main

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/rsa"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/MicahParks/keyfunc/v3"
	"golang.org/x/time/rate"
)

const testSearch = `{"media_type":"movie","genres":["Crime"]}`

// newResultsTestServer wires a full Handler (real routing/auth) with fake
// loadChatCtx/callAgentResultsPage, mirroring newWatchlistTestServer. The page,
// row and details limiters are unlimited unless an opt replaces them, as
// newGuestTestServer does for the guest socket's: otherwise every request here
// shares one IP and one user, and soon trips the production burst.
func newResultsTestServer(t *testing.T,
	loadChatCtx func(context.Context, string) (chatContext, error),
	callAgentResultsPage agentResultsPageCaller,
	opts ...func(*Handler),
) (*httptest.Server, string) {
	t.Helper()
	key, _ := rsa.GenerateKey(rand.Reader, 2048)
	jwksSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write(jwksJSON("kid_A", key))
	}))
	t.Cleanup(jwksSrv.Close)

	jwks, err := keyfunc.NewDefaultCtx(t.Context(), []string{jwksSrv.URL})
	if err != nil {
		t.Fatal(err)
	}

	h, err := newHandler(jwks.Keyfunc, testIssuer, testAudience, map[string]struct{}{testOrigin: {}},
		func(context.Context, string, string) error { return nil },
		loadChatCtx, noopLoadGuestChatCtx, noopAgentCaller, t.Context(),
		noopLoadProviders, noopSaveSubscription,
		noopLoadVerdicts, noopSaveVerdict,
		noopLoadWatchlistItems, noopCallAgentTitles, callAgentResultsPage, noopAgentRows,
		noopLoadConversation, noopLoadConversationTurns, noopSaveMessages,
		noopLoadConversationSummaries, noopDeleteConversation,
		testWebhookSecretBytes, noopDeleteUser, noopUpdateUserEmail,
	)
	if err != nil {
		t.Fatal(err)
	}
	h.pageLimiters = newRateLimiters(t.Context(), rate.Inf, 1000, time.Hour, time.Hour)
	h.rowLimiters = newRateLimiters(t.Context(), rate.Inf, 1000, time.Hour, time.Hour)
	h.detailsLimiters = newRateLimiters(t.Context(), rate.Inf, 1000, time.Hour, time.Hour)
	for _, opt := range opts {
		opt(h)
	}

	srv := httptest.NewServer(h.routes())
	t.Cleanup(srv.Close)
	return srv, mint(t, "kid_A", key, validClaims())
}

// oneShotPageLimiter allows exactly one page per key ever (rate 0 never
// refills) — no real wait needed.
func oneShotPageLimiter(t *testing.T) func(*Handler) {
	return func(h *Handler) {
		h.pageLimiters = newRateLimiters(t.Context(), 0, 1, time.Hour, time.Hour)
	}
}

func pageBody(page int, providers string) string {
	b := `{"search":` + testSearch + `,"relaxed":["keywords"],"page":` + strconv.Itoa(page)
	if providers != "" {
		b += `,"providers":` + providers
	}
	return b + `}`
}

func gbChatCtx(context.Context, string) (chatContext, error) {
	return chatContext{Region: "GB", Providers: []int{8, 9}}, nil
}

func TestResultsPageAccountUsesItsOwnRegionAndServices(t *testing.T) {
	var got agentResultsPageRequest
	callPage := func(_ context.Context, req agentResultsPageRequest) (agentResultsPage, error) {
		got = req
		return agentResultsPage{
			Picks: []agentPick{{TMDBID: 550, MediaType: "movie", Title: "Fight Club"}},
			Page:  2, TotalPages: 62, TotalResults: 1240,
		}, nil
	}
	srv, token := newResultsTestServer(t, gbChatCtx, callPage)

	resp := doJSONBody(t, srv, token, http.MethodPost, "/api/results/page", pageBody(2, ""))
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	var page agentResultsPage
	if err := json.NewDecoder(resp.Body).Decode(&page); err != nil {
		t.Fatal(err)
	}
	if len(page.Picks) != 1 || page.Picks[0].Title != "Fight Club" || page.Page != 2 || page.TotalPages != 62 || page.TotalResults != 1240 {
		t.Errorf("page = %+v", page)
	}

	if got.WatchRegion != "GB" || !slices.Equal(got.WatchProviders, []int{8, 9}) {
		t.Errorf("agent request region/providers = %q/%v, want the account's GB/[8 9]", got.WatchRegion, got.WatchProviders)
	}
	if string(got.Intent) != testSearch || !slices.Equal(got.Relaxed, []string{"keywords"}) || got.Page != 2 {
		t.Errorf("agent request = %+v, want the body's search, relaxed and page", got)
	}
}

// A guest's page reads no table: newGuestTestServer fails the test on the
// user-scoped loaders it forbids, and the guest chat loader is forbidden here
// too.
func TestGuestResultsPageTouchesNoTable(t *testing.T) {
	var got agentResultsPageRequest
	callPage := func(_ context.Context, req agentResultsPageRequest) (agentResultsPage, error) {
		got = req
		return agentResultsPage{Page: 1}, nil
	}
	loadGuest := func(context.Context, []int) (chatContext, error) {
		t.Error("loadGuestChatCtx called on the guest results route")
		return chatContext{}, nil
	}
	srv := newGuestTestServer(t, noopAgentCaller, loadGuest, func(h *Handler) { h.callAgentResultsPage = callPage })

	resp := doJSONBody(t, srv, "", http.MethodPost, "/guest/results/page", pageBody(1, "[8,337]"))
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	if got.WatchRegion != guestRegion || !slices.Equal(got.WatchProviders, []int{8, 337}) {
		t.Errorf("agent request region/providers = %q/%v, want %q and the body's", got.WatchRegion, got.WatchProviders, guestRegion)
	}
	// Nil picks from the agent still reach the browser as an array.
	var raw map[string]json.RawMessage
	if err := json.NewDecoder(resp.Body).Decode(&raw); err != nil {
		t.Fatal(err)
	}
	if string(raw["picks"]) != "[]" {
		t.Errorf("picks = %s, want []", raw["picks"])
	}
}

func TestResultsPageRejectsBadBodies(t *testing.T) {
	oversize := `{"search":{"cast":["` + strings.Repeat("a", maxResultsPageBodyBytes) + `"]},"page":1}`
	cases := []struct {
		name, path, body string
	}{
		{"page 0", "/api/results/page", pageBody(0, "")},
		{"page past the last", "/api/results/page", pageBody(lastResultsPage+1, "")},
		{"no page", "/api/results/page", `{"search":` + testSearch + `}`},
		{"not json", "/api/results/page", `search=1`},
		{"oversize", "/api/results/page", oversize},
		{"account sends providers", "/api/results/page", pageBody(1, "[8]")},
		{"guest page 0", "/guest/results/page", pageBody(0, "[8]")},
		{"guest oversize", "/guest/results/page", oversize},
		{"guest duplicate provider", "/guest/results/page", pageBody(1, "[8,8]")},
		{"guest negative provider", "/guest/results/page", pageBody(1, "[-1]")},
	}
	callPage := func(context.Context, agentResultsPageRequest) (agentResultsPage, error) {
		t.Error("agent called for a rejected body")
		return agentResultsPage{}, nil
	}
	srv, token := newResultsTestServer(t, gbChatCtx, callPage)
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			resp := doJSONBody(t, srv, token, http.MethodPost, tc.path, tc.body)
			if resp.StatusCode != http.StatusBadRequest {
				t.Errorf("status = %d, want 400", resp.StatusCode)
			}
		})
	}
}

// Drives the real newAgentResultsPageCaller against a stand-in agent, so the
// status mapping is proven end to end: the agent refusing the browser's body
// is a 400; anything else that goes wrong on the agent's side is a 503.
func TestResultsPageMapsAgentStatus(t *testing.T) {
	cases := []struct {
		agentStatus, want int
	}{
		{http.StatusUnprocessableEntity, http.StatusBadRequest},
		{http.StatusInternalServerError, http.StatusServiceUnavailable},
		{http.StatusNotFound, http.StatusServiceUnavailable},
		{http.StatusOK, http.StatusOK},
	}
	for _, tc := range cases {
		t.Run(http.StatusText(tc.agentStatus), func(t *testing.T) {
			agent := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path != "/results/page" {
					t.Errorf("agent path = %q", r.URL.Path)
				}
				var req agentResultsPageRequest
				if err := json.NewDecoder(r.Body).Decode(&req); err != nil || !bytes.Equal(req.Intent, []byte(testSearch)) {
					t.Errorf("agent got intent %s (%v), want the search verbatim", req.Intent, err)
				}
				w.WriteHeader(tc.agentStatus)
				w.Write([]byte(`{"picks":[],"page":1,"total_pages":1,"total_results":0}`))
			}))
			t.Cleanup(agent.Close)
			srv, token := newResultsTestServer(t, gbChatCtx, newAgentResultsPageCaller(agent.Client(), agent.URL))

			if resp := doJSONBody(t, srv, token, http.MethodPost, "/api/results/page", pageBody(1, "")); resp.StatusCode != tc.want {
				t.Errorf("account status = %d, want %d", resp.StatusCode, tc.want)
			}
			if resp := doJSONBody(t, srv, "", http.MethodPost, "/guest/results/page", pageBody(1, "[8]")); resp.StatusCode != tc.want {
				t.Errorf("guest status = %d, want %d", resp.StatusCode, tc.want)
			}
		})
	}
}

// A rejected body costs no token: validation runs before the limiter.
func TestResultsPageRateLimits(t *testing.T) {
	for _, tc := range []struct{ name, path, providers string }{
		{"account", "/api/results/page", ""},
		{"guest", "/guest/results/page", "[8]"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv, token := newResultsTestServer(t, gbChatCtx, noopCallAgentResultsPage, oneShotPageLimiter(t))
			if resp := doJSONBody(t, srv, token, http.MethodPost, tc.path, pageBody(0, tc.providers)); resp.StatusCode != http.StatusBadRequest {
				t.Fatalf("bad body status = %d, want 400", resp.StatusCode)
			}
			if resp := doJSONBody(t, srv, token, http.MethodPost, tc.path, pageBody(1, tc.providers)); resp.StatusCode != http.StatusOK {
				t.Fatalf("first page status = %d, want 200", resp.StatusCode)
			}
			if resp := doJSONBody(t, srv, token, http.MethodPost, tc.path, pageBody(2, tc.providers)); resp.StatusCode != http.StatusTooManyRequests {
				t.Errorf("second page status = %d, want 429", resp.StatusCode)
			}
		})
	}
}

// A body a cross-site page could send without a preflight never runs.
func TestGuestResultsPageRequiresJSON(t *testing.T) {
	callPage := func(context.Context, agentResultsPageRequest) (agentResultsPage, error) {
		t.Error("agent called for a non-JSON body")
		return agentResultsPage{}, nil
	}
	srv, _ := newResultsTestServer(t, gbChatCtx, callPage)

	req, err := http.NewRequest(http.MethodPost, srv.URL+"/guest/results/page", strings.NewReader(pageBody(1, "[8]")))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "text/plain")
	resp, err := srv.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusUnsupportedMediaType {
		t.Errorf("status = %d, want 415", resp.StatusCode)
	}
}

func TestResultsPageRouteRequiresAuth(t *testing.T) {
	srv, _ := newResultsTestServer(t, gbChatCtx, noopCallAgentResultsPage)
	if resp := doJSONBody(t, srv, "", http.MethodPost, "/api/results/page", pageBody(1, "")); resp.StatusCode != http.StatusUnauthorized {
		t.Errorf("status = %d, want 401", resp.StatusCode)
	}
}
