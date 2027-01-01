package main

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
	"time"
)

// newBrowseTestServer is newResultsTestServer for the rows and details routes,
// against the real agent callers pointed at a stand-in agent.
func newBrowseTestServer(t *testing.T, agent http.HandlerFunc, opts ...func(*Handler)) (*httptest.Server, string) {
	t.Helper()
	agentSrv := httptest.NewServer(agent)
	t.Cleanup(agentSrv.Close)
	real := func(h *Handler) {
		h.agentRows = newAgentRowsCallers(agentSrv.Client(), agentSrv.URL)
		h.callAgentTitles = newAgentTitlesCaller(agentSrv.Client(), agentSrv.URL)
	}
	return newResultsTestServer(t, gbChatCtx, noopCallAgentResultsPage, append([]func(*Handler){real}, opts...)...)
}

// browseAgent answers every agent route this file's gateway routes call with
// a minimal valid body.
func browseAgent(w http.ResponseWriter, r *http.Request) {
	switch r.URL.Path {
	case "/titles":
		io.WriteString(w, `[{"tmdb_id":550,"media_type":"movie"}]`)
	case "/rows":
		io.WriteString(w, `[]`)
	default:
		io.WriteString(w, `{}`)
	}
}

// What reaches the agent, byte for byte: its request models refuse a field
// they do not declare, so a page sent to the cards route must not be forwarded.
func TestBrowseRoutesCallTheAgent(t *testing.T) {
	const card = `{"tmdb_id":1,"media_type":"movie","title":"T","year":null,"poster_url":"p","vote_average":7.8}`
	const cards = `{"id":"war-movies","heading":"Today's pick: War movies","cards":[` + card + `],"total_results":90}`
	const page = `{"cards":[` + card + `],"page":3,"total_pages":62,"total_results":1240}`
	const list = `[{"id":"comedy-movies","heading":"Comedy movies"}]`
	const shortList = `[{"id":"comedy-movies","heading":"Comedy"}]`
	cases := []struct {
		name, method, path, body           string
		wantMethod, wantPath, wantBody     string
		agentReply, wantReply, contentType string
	}{
		{"account list", "GET", "/api/rows", "",
			"GET", "/rows?side=mix", "", list, list, ""},
		{"guest list", "GET", "/guest/rows", "",
			"GET", "/rows?side=mix", "", list, list, ""},
		{"empty side", "GET", "/guest/rows?side=", "",
			"GET", "/rows?side=mix", "", list, list, ""},
		{"account movies", "GET", "/api/rows?side=movies", "",
			"GET", "/rows?side=movies", "", shortList, shortList, ""},
		{"guest shows", "GET", "/guest/rows?side=shows", "",
			"GET", "/rows?side=shows", "", shortList, shortList, ""},
		{"account mix", "GET", "/api/rows?side=mix", "",
			"GET", "/rows?side=mix", "", list, list, ""},
		{"null list", "GET", "/api/rows", "",
			"GET", "/rows?side=mix", "", `null`, `[]`, ""},
		{"account cards", "POST", "/api/rows/cards", `{"row_id":"todays-pick","page":2}`,
			"POST", "/rows/cards", `{"row_id":"todays-pick","watch_region":"GB","watch_providers":[8,9]}`, cards, cards, "application/json"},
		{"guest cards", "POST", "/guest/rows/cards", `{"row_id":"90s-throwback-movies","providers":[337]}`,
			"POST", "/rows/cards", `{"row_id":"90s-throwback-movies","watch_region":"US","watch_providers":[337]}`, cards, cards, "application/json"},
		{"guest without services", "POST", "/guest/rows/cards", `{"row_id":"comedy-movies"}`,
			"POST", "/rows/cards", `{"row_id":"comedy-movies","watch_region":"US"}`,
			`{"id":"comedy-movies","heading":"Comedy movies","cards":null,"total_results":0}`,
			`{"id":"comedy-movies","heading":"Comedy movies","cards":[],"total_results":0}`, "application/json"},
		{"account page", "POST", "/api/rows/page", `{"row_id":"war-movies","page":3}`,
			"POST", "/rows/page", `{"row_id":"war-movies","page":3,"watch_region":"GB","watch_providers":[8,9]}`, page, page, "application/json"},
		{"guest last page", "POST", "/guest/rows/page", `{"row_id":"war-movies","page":500,"providers":[8]}`,
			"POST", "/rows/page", `{"row_id":"war-movies","page":500,"watch_region":"US","watch_providers":[8]}`,
			`{"cards":null,"page":500,"total_pages":500,"total_results":10000}`,
			`{"cards":[],"page":500,"total_pages":500,"total_results":10000}`, "application/json"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			srv, token := newBrowseTestServer(t, func(w http.ResponseWriter, r *http.Request) {
				body, _ := io.ReadAll(r.Body)
				if r.Method != tc.wantMethod || r.URL.RequestURI() != tc.wantPath || string(body) != tc.wantBody {
					t.Errorf("agent got %s %s %s, want %s %s %s", r.Method, r.URL.RequestURI(), body, tc.wantMethod, tc.wantPath, tc.wantBody)
				}
				if got := r.Header.Get("Content-Type"); got != tc.contentType {
					t.Errorf("agent got Content-Type %q, want %q", got, tc.contentType)
				}
				io.WriteString(w, tc.agentReply)
			})
			resp := doJSONBody(t, srv, token, tc.method, tc.path, tc.body)
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("status = %d, want 200", resp.StatusCode)
			}
			reply, err := io.ReadAll(resp.Body)
			if err != nil {
				t.Fatal(err)
			}
			if got := strings.TrimSpace(string(reply)); got != tc.wantReply {
				t.Errorf("reply = %s\nwant    %s", got, tc.wantReply)
			}
		})
	}
}

func TestTitleDetailsReturnsOnePick(t *testing.T) {
	cases := []struct {
		name, path, body, wantAgent, agentReply string
		wantStatus                              int
		wantUnavailable                         bool
	}{
		{"account", "/api/titles/details", `{"media_type":"movie","tmdb_id":550}`,
			`{"watch_region":"GB","watch_providers":[8,9],"items":[{"tmdb_id":550,"media_type":"movie"}]}`,
			`[{"tmdb_id":550,"media_type":"movie","title":"Fight Club","available_on":[]}]`, 200, false},
		{"guest", "/guest/titles/details", `{"media_type":"tv","tmdb_id":550,"providers":[337]}`,
			`{"watch_region":"US","watch_providers":[337],"items":[{"tmdb_id":550,"media_type":"tv"}]}`,
			`[{"tmdb_id":550,"media_type":"tv"}]`, 200, false},
		// A TMDB failure is the agent's degraded pick, not an error status.
		{"unavailable", "/api/titles/details", `{"media_type":"movie","tmdb_id":550}`,
			`{"watch_region":"GB","watch_providers":[8,9],"items":[{"tmdb_id":550,"media_type":"movie"}]}`,
			`[{"tmdb_id":550,"media_type":"movie","unavailable":true}]`, 200, true},
		{"no pick", "/api/titles/details", `{"media_type":"movie","tmdb_id":550}`,
			`{"watch_region":"GB","watch_providers":[8,9],"items":[{"tmdb_id":550,"media_type":"movie"}]}`,
			`[]`, 503, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			srv, token := newBrowseTestServer(t, func(w http.ResponseWriter, r *http.Request) {
				body, _ := io.ReadAll(r.Body)
				if r.URL.Path != "/titles" || string(body) != tc.wantAgent {
					t.Errorf("agent got %s %s, want /titles %s", r.URL.Path, body, tc.wantAgent)
				}
				io.WriteString(w, tc.agentReply)
			})
			resp := doJSONBody(t, srv, token, http.MethodPost, tc.path, tc.body)
			if resp.StatusCode != tc.wantStatus {
				t.Fatalf("status = %d, want %d", resp.StatusCode, tc.wantStatus)
			}
			if tc.wantStatus != http.StatusOK {
				return
			}
			var pick agentPick
			if err := json.NewDecoder(resp.Body).Decode(&pick); err != nil {
				t.Fatal(err)
			}
			if pick.TMDBID != 550 || pick.Unavailable != tc.wantUnavailable {
				t.Errorf("pick = %+v", pick)
			}
		})
	}
}

func TestBrowseRoutesRejectBadBodies(t *testing.T) {
	pad := strings.Repeat(" ", maxBrowseBodyBytes)
	// Distinct ids, so only the length can be what is refused.
	ids := make([]int, maxGuestProviders+1)
	for i := range ids {
		ids[i] = i + 1
	}
	tooMany, err := json.Marshal(ids)
	if err != nil {
		t.Fatal(err)
	}
	// Each route, with a body it accepts but for the one thing a case changes.
	type bad struct{ name, path, body string }
	var cases []bad
	for _, prefix := range []string{"/api", "/guest"} {
		for _, route := range []string{"/rows/cards", "/rows/page"} {
			path := prefix + route
			cases = append(cases,
				bad{"uppercase id", path, `{"row_id":"Comedy","page":1}`},
				bad{"path in id", path, `{"row_id":"../titles","page":1}`},
				bad{"trailing newline", path, `{"row_id":"comedy-movies\n","page":1}`},
				bad{"long id", path, `{"row_id":"` + strings.Repeat("a", 65) + `","page":1}`},
				bad{"no id", path, `{"page":1}`},
				bad{"not json", path, `row_id=1`},
				bad{"oversize", path, `{"row_id":` + pad + `"comedy-movies","page":1}`},
			)
		}
		cases = append(cases,
			bad{"no page", prefix + "/rows/page", `{"row_id":"comedy-movies"}`},
			bad{"page 0", prefix + "/rows/page", `{"row_id":"comedy-movies","page":0}`},
			bad{"page past the last", prefix + "/rows/page", `{"row_id":"comedy-movies","page":501}`},
			bad{"person", prefix + "/titles/details", `{"media_type":"person","tmdb_id":550}`},
			bad{"no media type", prefix + "/titles/details", `{"tmdb_id":550}`},
			bad{"tmdb_id 0", prefix + "/titles/details", `{"media_type":"movie","tmdb_id":0}`},
			bad{"tmdb_id as text", prefix + "/titles/details", `{"media_type":"movie","tmdb_id":"550"}`},
			bad{"oversize", prefix + "/titles/details", `{"media_type":` + pad + `"movie","tmdb_id":550}`},
		)
	}
	// An account may send no providers at all, a guest only valid ones.
	for _, p := range []struct{ name, prefix, providers string }{
		{"account sends providers", "/api", "[8]"},
		{"duplicate provider", "/guest", "[8,8]"},
		{"negative provider", "/guest", "[-1]"},
		{"too many providers", "/guest", string(tooMany)},
	} {
		cases = append(cases,
			bad{p.name, p.prefix + "/rows/cards", `{"row_id":"comedy-movies","providers":` + p.providers + `}`},
			bad{p.name, p.prefix + "/rows/page", `{"row_id":"comedy-movies","page":1,"providers":` + p.providers + `}`},
			bad{p.name, p.prefix + "/titles/details", `{"media_type":"movie","tmdb_id":550,"providers":` + p.providers + `}`},
		)
	}
	srv, token := newBrowseTestServer(t, func(_ http.ResponseWriter, r *http.Request) {
		t.Errorf("agent called at %s for a rejected body", r.URL.Path)
	})
	for _, tc := range cases {
		t.Run(tc.path+" "+tc.name, func(t *testing.T) {
			if resp := doJSONBody(t, srv, token, http.MethodPost, tc.path, tc.body); resp.StatusCode != http.StatusBadRequest {
				t.Errorf("status = %d, want 400", resp.StatusCode)
			}
		})
	}
}

// Only the three sides pass, spelled exactly. One token and no refill: a
// side checked after the rate limiter would turn every refusal after the
// first into a 429.
func TestRowListRejectsAnUnknownSide(t *testing.T) {
	srv, token := newBrowseTestServer(t, func(_ http.ResponseWriter, r *http.Request) {
		t.Errorf("agent called at %s for a rejected side", r.URL.RequestURI())
	}, func(h *Handler) { h.rowLimiters = newRateLimiters(t.Context(), 0, 1, time.Hour, time.Hour) })
	for _, path := range []string{"/api/rows", "/guest/rows"} {
		for _, side := range []string{"tv", "Mix", "mix%20", "shows%0A", "todays-pick"} {
			t.Run(path+" "+side, func(t *testing.T) {
				if resp := doJSONBody(t, srv, token, http.MethodGet, path+"?side="+side, ""); resp.StatusCode != http.StatusBadRequest {
					t.Errorf("status = %d, want 400", resp.StatusCode)
				}
			})
		}
	}
}

type browseRequest struct{ method, path, body string }

// browseRequests is one valid request per route.
var browseRequests = []browseRequest{
	{"GET", "/api/rows", ""},
	{"GET", "/guest/rows", ""},
	{"POST", "/api/rows/cards", `{"row_id":"comedy-movies"}`},
	{"POST", "/guest/rows/cards", `{"row_id":"comedy-movies","providers":[8]}`},
	{"POST", "/api/rows/page", `{"row_id":"comedy-movies","page":1}`},
	{"POST", "/guest/rows/page", `{"row_id":"comedy-movies","page":1,"providers":[8]}`},
	{"POST", "/api/titles/details", `{"media_type":"movie","tmdb_id":550}`},
	{"POST", "/guest/titles/details", `{"media_type":"movie","tmdb_id":550,"providers":[8]}`},
}

func TestBrowseRoutesMapAgentStatus(t *testing.T) {
	for agentStatus, want := range map[int]int{
		http.StatusUnprocessableEntity: http.StatusBadRequest,
		http.StatusInternalServerError: http.StatusServiceUnavailable,
		http.StatusNotFound:            http.StatusServiceUnavailable,
	} {
		srv, token := newBrowseTestServer(t, func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(agentStatus) })
		for _, req := range browseRequests {
			if resp := doJSONBody(t, srv, token, req.method, req.path, req.body); resp.StatusCode != want {
				t.Errorf("%s: agent %d gave %d, want %d", req.path, agentStatus, resp.StatusCode, want)
			}
		}
	}
}

func TestBrowseAccountRoutesRequireAuth(t *testing.T) {
	srv, _ := newBrowseTestServer(t, browseAgent)
	for _, req := range browseRequests {
		if !strings.HasPrefix(req.path, "/api/") {
			continue
		}
		if resp := doJSONBody(t, srv, "", req.method, req.path, req.body); resp.StatusCode != http.StatusUnauthorized {
			t.Errorf("%s status = %d, want 401", req.path, resp.StatusCode)
		}
	}
}

// A database that never answers is a 503 within provisionTimeout, not a request
// held open until the browser leaves.
func TestAccountScopeBoundsItsDatabaseRead(t *testing.T) {
	// Set before the server is built: cleanups run last in, first out, so the
	// server closes before this is restored and no handler is left reading it.
	old := provisionTimeout
	provisionTimeout = 50 * time.Millisecond
	t.Cleanup(func() { provisionTimeout = old })

	stalled := func(ctx context.Context, _ string) (chatContext, error) {
		select {
		case <-ctx.Done():
			return chatContext{}, ctx.Err()
		case <-time.After(5 * time.Second):
			return chatContext{}, errors.New("no deadline on the database read")
		}
	}
	srv, token := newResultsTestServer(t, stalled, noopCallAgentResultsPage)
	requests := append(slices.Clone(browseRequests), browseRequest{"POST", "/api/results/page", pageBody(1, "")})
	for _, req := range requests {
		if req.method != http.MethodPost || !strings.HasPrefix(req.path, "/api/") {
			continue
		}
		start := time.Now()
		resp := doJSONBody(t, srv, token, req.method, req.path, req.body)
		if took := time.Since(start); resp.StatusCode != http.StatusServiceUnavailable || took > 2*time.Second {
			t.Errorf("%s = %d after %v, want a prompt 503", req.path, resp.StatusCode, took)
		}
	}
}

// A body a cross-site page could send without a preflight never runs.
func TestGuestBrowsePostsRequireJSON(t *testing.T) {
	srv, _ := newBrowseTestServer(t, func(_ http.ResponseWriter, r *http.Request) {
		t.Errorf("agent called at %s for a non-JSON body", r.URL.Path)
	})
	// A path with no route shows the check covers the whole prefix, so a new
	// guest POST cannot be registered without it.
	requests := append(slices.Clone(browseRequests), browseRequest{"POST", "/guest/no-such-route", `{}`})
	for _, req := range requests {
		if req.method != http.MethodPost || !strings.HasPrefix(req.path, "/guest/") {
			continue
		}
		resp, err := srv.Client().Post(srv.URL+req.path, "text/plain", strings.NewReader(req.body))
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if resp.StatusCode != http.StatusUnsupportedMediaType {
			t.Errorf("%s status = %d, want 415", req.path, resp.StatusCode)
		}
	}
}

// newGuestTestServer fails the test on the user-scoped loaders it forbids;
// the guest chat loader is forbidden here too.
func TestGuestBrowseRoutesTouchNoTable(t *testing.T) {
	loadGuest := func(context.Context, []int) (chatContext, error) {
		t.Error("loadGuestChatCtx called on a guest browse route")
		return chatContext{}, nil
	}
	srv := newGuestTestServer(t, noopAgentCaller, loadGuest, func(h *Handler) {
		h.callAgentTitles = func(context.Context, agentTitlesRequest) ([]agentPick, error) {
			return []agentPick{{TMDBID: 550}}, nil
		}
	})
	for _, req := range browseRequests {
		if !strings.HasPrefix(req.path, "/guest/") {
			continue
		}
		if resp := doJSONBody(t, srv, "", req.method, req.path, req.body); resp.StatusCode != http.StatusOK {
			t.Errorf("%s status = %d, want 200", req.path, resp.StatusCode)
		}
	}
}

// Rows, details and the results page each have their own bucket per caller,
// and the three rows routes share one. A rejected body spends no token.
func TestBrowseRateLimits(t *testing.T) {
	for _, tc := range []struct{ name, prefix, providers string }{
		{"account", "/api", ""},
		{"guest", "/guest", `,"providers":[8]`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			post := func(path, body string) browseRequest {
				return browseRequest{"POST", tc.prefix + path, body + tc.providers + `}`}
			}
			buckets := [][]browseRequest{
				{
					{"GET", tc.prefix + "/rows", ""},
					post("/rows/cards", `{"row_id":"comedy-movies"`),
					post("/rows/page", `{"row_id":"comedy-movies","page":1`),
				},
				{post("/titles/details", `{"media_type":"movie","tmdb_id":550`)},
				{post("/results/page", `{"search":`+testSearch+`,"page":1`)},
			}

			// Whichever route spends its bucket's one token, every route of
			// that bucket is then refused and the other buckets still answer.
			for spent, bucket := range buckets {
				for _, spend := range bucket {
					srv, token := newBrowseTestServer(t, browseAgent, func(h *Handler) {
						h.rowLimiters = newRateLimiters(t.Context(), 0, 1, time.Hour, time.Hour)
						h.detailsLimiters = newRateLimiters(t.Context(), 0, 1, time.Hour, time.Hour)
						h.pageLimiters = newRateLimiters(t.Context(), 0, 1, time.Hour, time.Hour)
					})
					expect := func(req browseRequest, want int) {
						t.Helper()
						if got := doJSONBody(t, srv, token, req.method, req.path, req.body).StatusCode; got != want {
							t.Errorf("%s after %s = %d, want %d", req.path, spend.path, got, want)
						}
					}
					if spend.method == "POST" {
						expect(browseRequest{"POST", spend.path, `{}`}, http.StatusBadRequest)
					}
					expect(spend, http.StatusOK)
					for i, other := range buckets {
						if i != spent {
							expect(other[0], http.StatusOK)
							continue
						}
						for _, again := range other {
							expect(again, http.StatusTooManyRequests)
						}
					}
				}
			}
		})
	}
}
