# agent

Python. FastAPI, LangGraph and LangChain. Turns a message into TMDB catalog queries and
an answer.

## Responsibility

Receive a message plus the context the gateway assembled — the user's streaming
subscriptions, country, every verdict — decide which catalog operations to run,
execute them against TMDB, and return text. There is no service picker in the UI;
choosing what to reach for is this service's job.

The agent is a pure function: history and context in, answer out. It retains nothing
between turns and holds no conversation state — see `../ARCHITECTURE.md`'s
"One socket per session".

## Endpoints

| Method | Path | Does |
|---|---|---|
| `GET` | `/health` | liveness |
| `POST` | `/chat` | run the turn, stream the answer back to the gateway as NDJSON |

## Trust

This is the least trusted component in the system: it runs model-directed control flow
over text anyone can edit — film overviews, reviews, user messages. The design assumes
it will eventually be manipulated and makes that survivable rather than trying to
prevent it. See `../CLAUDE.md` for the invariants; the ones that bind this service:

- **It never writes.** Every mutation goes through the gateway. Its database role
  (`agent_ro`) has no `insert`, `update` or `delete` grant anywhere.
- **It is never reachable from the internet.** Only the gateway is exposed. Under
  compose it has no published port; in production it sits on an internal network with
  no ingress. `--host 0.0.0.0` in the container binds it for other compose services,
  not the world.
- **Its tools are a fixed, declared list.** No tool takes a URL, an endpoint, or a raw
  query from the model.
- **It holds only app-level secrets** — the TMDB key, the LLM provider key, and the
  optional LangSmith key — none of which opens any user's account.
- **Its database reads are scoped** to the catalog and conversation tables, nothing
  user-scoped beyond what the gateway hands it.

## Running locally

Config comes from the environment only — there is no `.env` loading in the service.
Under `docker compose up` the variables come from the repo-root `.env`.

```sh
uv sync
uv run uvicorn main:asgi_app --port 8000 --reload   # or: uv run python main.py
curl -s localhost:8000/health                        # {"status": "ok"}
```

uv 0.13.7 is the version `Dockerfile`, CI and the catalog release workflow pin. `uv sync`
installs the service's dependencies and the catalog library.

The container runs `python main.py`, which configures logging and serves; the uvicorn
CLI above is the same thing with reload for local work.

| Variable | Required | Default | Notes |
|---|---|---|---|
| `TMDB_API_KEY` | yes | — | The v4 Read Access Token, sent as `Authorization: Bearer`. Read when the TMDB client is constructed. |
| `GOOGLE_API_KEY` | yes | — | Read when the catalog tool's model is constructed. |
| `GOOGLE_MODEL` | no | `gemini-3.5-flash-lite` | Powers all three catalog_tool steps — interpret, rank, and the outcome sentence. |
| `LOG_LEVEL` | no | `info` | `debug` \| `info` \| `warn` \| `error` |
| `LANGSMITH_TRACING` | no | off | Exactly `true` sends each turn's trace to LangSmith. |
| `LANGSMITH_API_KEY` | only with tracing | — | Read by the `langsmith` library, not by this service's code. |
| `LANGSMITH_PROJECT` | no | `default` | The LangSmith project traces land in. |

All three keys are app-level: none opens any user's account, so losing one costs a
rotation, not a user. See `CLAUDE.md`.

Tracing is opt-in because traces carry the turn's prompts and outputs: when it is on,
the user's message and recent history, their services and liked titles, and the TMDB
overviews the rank call reads all leave for LangSmith, a third-party service. A turn
that reaches the agent is traced as `chat_turn`; if it ends with nothing to show, the
outcome composer's call is a run inside that trace. Every run carries the request's
correlation id in its metadata — the id on this service's log lines for that request.

Logs are structured JSON to stdout, nothing else — routing and retention belong to
whatever runs the container. Lines logged while handling a request carry its
correlation id — adopted from an inbound `X-Correlation-ID` when one arrives, minted
here otherwise.

## Library

`agent/` is a uv workspace with one lockfile and one `.venv`. The service is `main.py`
and `chat.py` at its root, run and never built; the catalog core is the
[`holster-catalog`](packages/holster-catalog/README.md) library under `packages/`, which
`uv sync` installs as an editable dependency and the image installs as a package. This
file's `tmdb.py`, `catalog_tool.py`, `graph.py`, `turn.py` and `rows.py` are in its
`src/holster_catalog/`.

The library imports no model provider: `main.py` builds two chat models with
`init_chat_model`, which loads the Google provider package from the service's
dependencies. `build_turn` gets the first as it is, for the interpret and rank calls, and
the second wrapped in the library's `google_composer`, for the compose call.

[`holster-catalog`'s *Versioning*](packages/holster-catalog/README.md#versioning) says
which changes are a release.

## TMDB client

`tmdb.py` wraps the catalog API: title search, `discover` (filter by streaming
service, region, runtime, year, genre, original language, origin country, cast, crew,
keywords), and per-title streaming availability. Callers pass names — "Tilda
Swinton", "heist" — and the client resolves them to TMDB IDs and caches the
mapping; a browse row (`rows.py`) passes its keyword as an ID written in code.
Results are ordered by `vote_count` — most watched — by default, by rating when the user asks for the best,
or newest first when they ask for the newest (`newest`, which `discover` translates to
the release date for a movie and the premiere date for a show);
TMDB's own `popularity` is deliberately not offered, being a rolling trend metric that
ranked a 4.0-rated title above The Dark Knight. `discover`'s `vote_count` floor follows
the sort, and only a browse row (`rows.py`) sets its own floor, a vote ceiling or a
rating minimum. The default sort carries none: it already orders by vote count, so a
low-vote title reaches the tail rather than the top. The rating sort
carries `MIN_VOTE_COUNT_TOP_RATED` (50 votes for a movie, 100 for a show), without which
a handful of perfect scores would lead it, and `newest` carries `MIN_VOTE_COUNT_NEWEST` (10), which keeps last
week's releases and drops titles with almost no votes. Multiple cast or
crew names mean *all* of them; multiple keywords mean *any*, because TMDB's tag
data is far too sparse to survive an AND. Several original languages or origin
countries mean *any* too.
Subscription queries ask for `flatrate` only,
which TMDB does not hold a rental store's id to (see the comment in `discover_page()`); a
caller wanting rentals asks for them by name (`monetization="rent"`), which filters on
`rent|buy` and carries no provider list — passing one raises. No
results is an empty list; TMDB being unreachable, 429/5xx, a body that is not a JSON object,
or a `discover` answer without a `results` key raises `TMDBUnavailable`. It takes no URL, endpoint, or raw query from its caller —
every path is built here from a validated media type or a literal — and reads no
environment — the token is passed to `TMDBClient(...)`.

## Catalog tool

`catalog_tool.py` puts a model in front of `tmdb.py`, and `graph.py` runs the turn: a
LangGraph `StateGraph` with no cycle, whose edges allow two model calls at most.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__(<p>__start__</p>)
	interpret(interpret)
	search(search)
	lookup(lookup)
	answer(answer)
	rank(rank)
	finish(finish)
	__error_handler__compose(__error_handler__compose)
	compose(compose)
	__end__(<p>__end__</p>)
	__start__ --> interpret;
	interpret -.-> answer;
	interpret -.-> lookup;
	interpret -.-> search;
	lookup -.-> __end__;
	lookup -.-> compose;
	rank --> finish;
	search -.-> compose;
	search -.-> rank;
	answer --> __end__;
	compose --> __end__;
	finish --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

Dashed edges are conditional. `finish` turns the rank call's answer into the picks the turn
shows (`finish_search()`); `compose` writes the sentence for a turn with nothing to show and
is entered only from `search` and `lookup`. `__error_handler__compose` is the node LangGraph
adds for compose's error handler, `compose_fallback`, and is drawn without edges. Run from
`agent/`, this regenerates the diagram:

```sh
uv run python -c 'from holster_catalog import build_turn; from holster_catalog.testing import ok_compose, scripted; print(build_turn(scripted(), ok_compose).get_graph().draw_mermaid(), end="")'
```

The first call — the interpret call — is offered three declared tools and must pick
exactly one: `search_catalog`, `look_up_title`, or `answer`, for a capability,
clarifying, chat or off-topic reply. Nothing executes a tool: the model fills that
tool's schema and the graph routes on which one it filled; past the question cap,
code swaps a clarifying answer for a search (see below). A search that found
candidates then gets the second call — the rank call — with no tools and `RankResult` as
its only answer. A lookup or an answer makes no rank call. A lookup answers with every
title carrying that name — the film itself, and anything carrying it on, so "Star Wars"
reaches the sequels too. The interpret call's system prompt carries today's date, the
server's, so "this year" and "last year" resolve against it rather than against the year
the model believes it is. "New" and "recent" are not read against it: the model sets
`recent`, and the search measures its window from the same server date.
`search_catalog`'s arguments (`SearchArgs`) are `tmdb.discover()`'s creative parameters
plus `recent` and `popular`, with no `watch_region`/`watch_providers` field, so which services results
come from is never the model's choice. What it can choose is whether the turn asks about
subscriptions or about rentals (`monetization`). The search node runs
`find_candidates()`, which calls `discover()` with those parameters plus the caller's
real region, and the caller's real providers unless the turn asks about rentals — a rent
turn has no provider list to filter on, and what a card claims about streaming is cut to
the caller's subscriptions either way, when availability is merged in. The rank call has
the model pick and explain the *real* candidates that came back — its output schema
carries no title metadata, only a selected id and a blurb, so a manipulated overview can
win a bad blurb at worst, never assert a fake title. The rank call says nothing about
how many picks a turn shows; `finish_search()` owns the whole size band. A
recommendation list aims for `RESULT_FLOOR`..`RESULT_CEILING` titles. Paging reads
toward the ceiling until TMDB has no next page — a thin page usually means exclusion ate
it, and the answer to that is more of what the user asked for, never a looser question.
Depth therefore scales with what is being excluded rather than sitting at a constant,
which is what lets a long conversation keep asking for more. Pages after the first go
out `DISCOVER_BATCH_PAGES` at a time, so a deep read costs a few round trips rather than
a dozen; `MAX_DISCOVER_PAGES` is a runaway ceiling on that, not a policy. When paging
cannot fill the floor — TMDB out of rows, the page ceiling, or the paging budget spent —
`find_candidates()` retries with soft constraints dropped in `RelaxedConstraint`'s
order, recording what it dropped in `Candidates.relaxed` for the chat layer to explain.
It widens what is usually the model's guess: the keywords the interpret call mostly
infers from tone, then a `recent` search's window. Never the user's services, region, or
exclusions, and never genres, an original language, an origin country, a year, a
runtime, cast or crew — they say what the request is about, so padding two genuine
matches with three that miss buys a count and loses the answer. A stated search that finds fewer than the floor shows
what it found. A keyword the user did type widens like an inferred one, since nothing
tells the two apart. The keywords rung fires only for a keyword TMDB carries: one it
doesn't never filtered anything, so dropping it would re-send an identical query and
claim a drop that never happened. No rung lowers the rating sort's floor: a rating query
too narrow to fill at its floor widens its keywords or window, or comes back short,
never the bar.

A `recent` search reads a release-date window rather than a year, and after the keywords
rung it widens that window a step at a time — the last 3 months, then 6, then 12, then
none — rather than dropping it in one go, so the answer stays as recent as the catalog
allows. A named year wins over `recent`, and the `newest` sort ignores it.
`_window_start()` holds those rules, and `SearchArgs` clears `recent` beside either, so
the interpreting line doesn't say "new" for them. Each step is a rung, recorded in
`relaxed` as soon as its page 1 is in, and then pages toward the ceiling the way the
query as asked does, under the same paging budget, so "show me more" reads down one
window before the next. On the default sort a window carries the `newest` sort's 10-vote
floor, and the floor goes with it: the last step orders by votes alone. On the rating
sort the window keeps that sort's own floor at every step. The note says how far back
the rest go — "Only the first 3 are from the last 3 months — the rest go back 6 months"
— rather than that they miss the request, since "new" named no bound.

Rungs **accumulate**: a wider query's rows are appended to the narrower query's, never
substituted for them, so the titles that matched exactly survive being widened past.
Surviving is not the same as being picked, though: the rank call's candidate list carries
no rung marker, so it can name only widened titles. `finish_search()` therefore guarantees every
exact match a place itself, tops the picks up to the floor, stable-sorts by the rung
they came from — on a search in an order the user asked for, by rung and then
candidate position, since the rank call orders by fit and TMDB's order is the one asked
for; the rank call is also told the list's order, because no reordering brings back a
title it passed over — and only then cuts to the limit — in that order, because cutting in
the model's own fit order could discard every exact match a widened query found. Both
the guarantee and the floor carry no blurb, being properties of this code rather than
requests made of the model, for the same reason `finish_search()` validates ids rather
than asking for valid ones.

The widening is bounded by `LADDER_BUDGET_SECONDS`, not run to exhaustion: paging plus
rungs is many sequential rounds of `discover()` calls at its ceiling, under the
gateway's 30s turn deadline. When a rung can fire, paging may spend only
`PAGING_BUDGET_SECONDS` of that, so depth cannot leave the rungs without a clock on a
slow TMDB; a search with no rung to fire pages under the whole budget. A spent paging
budget falls through to the rungs, where a TMDB fault ends the ladder, a fault being the
same call a rung is about to make. It is a deadline around the whole widening, so a call
already in flight is cancelled rather than left to finish its own retries; page 1 sits
outside it, being the answer rather than the widening. What accumulated is then the
reply — which makes it a real answer rather than a truncated one. That deterministic
part — paging, the rungs, exclusion and the taste hint — is `find_candidates()`, which
the search node runs and which takes no model.

The caller's region, services, verdicts and shown titles reach the nodes through the
run's context (`TurnContext`), which is in no schema the model is sent — so no argument
lets the model choose them. A `limit` past its schema bound is clamped to it, so "show
me 25" asks for 20, and a runtime ceiling under a minute reads as no ceiling. An
argument the clamp cannot fix ends the turn rather than going back to the model, which
would be another call. Each node writes what it found onto the graph's state
(`TurnState`), and `outcome_of` reads the turn's one outcome from that state.

Of this file's library modules, LangChain lives in `graph.py`, in `turn.py`'s
`RunnableConfig`, and at the bottom of `catalog_tool.py`, which holds the prompts and the
composer's model binding. The rest of that file is plain TMDB and Python.

## Chat pipeline

The library owns the turn and the service owns the wire. `stream_turn` in
`holster_catalog/turn.py` runs the graph and yields typed events, `Opener` and `Intent`,
then one outcome, `Results` or `Message`; a failed turn raises instead. `chat.py`'s
`stream_chat()` keeps the request's bounds, the no-providers early return, the correlation
id and the closed set of error reasons, and maps what `stream_turn` yields to NDJSON for
`POST /chat`: a plain chunked HTTP response (`application/x-ndjson`), not a second
WebSocket — the browser's socket belongs to the gateway alone (`../ARCHITECTURE.md`). Each
line is one event: `reply` (the model's one-line opener, ahead of `intent` on a turn that
searches or looks up), `intent` (as soon as the interpret call answers — well before the
full turn finishes, written by the interpret node through LangGraph's stream writer),
`results` or `message` (candidates, or a plain reply when there are none — no
subscriptions, nothing survived the relaxation ladder, or everything found was already
rated), `error` (one of a fixed, closed set of reason codes — never raw exception text),
and `done`. `error` is terminal on its own; a turn ends with exactly one of `done` or
`error`, never both.

This is the agent-internal protocol, not the browser-facing one — the gateway owns the
public event vocabulary (`reply`/`interpreting`/`results`/`token`/`done`/`error`) and
templates it from these. Cancellation is plain `asyncio` cancellation: the gateway
aborting its HTTP call cancels the task running `stream_chat()`, which ends the response
and starts no further step. A graph step already in flight is not cancelled; it runs
until it finishes or hits its own timeout, and its result goes nowhere (`chat.py`'s
module docstring has why). Nothing bespoke on this side.

`history` in the request body is the last few exchanges only, windowed by the gateway
from a `messages` table that persists the full conversation — this
agent still never reads that table itself, only the windowed slice handed to it per
call. Each stored turn becomes its own message ahead of the current one, and both
model calls are sent that history.

`shown` in the request body is what the gateway has already put on screen for this
conversation — read back from `messages.title_refs` for an account, kept on the
connection for a guest, who has no rows. It joins the same exclusion set as verdicts — but
unconditionally, including `want_to_watch` titles that verdicts alone deliberately keep
— so "show me 10 more" means ten *different* titles. It never reaches `all_judged`:
a query run dry by re-asking is not one whose every result the user rated, and that
case is `all_shown` instead. Like verdicts, it does not filter a named-title lookup —
and, symmetrically, a lookup turn does not *feed* the set either, nor does a turn whose
cards the gateway dropped as cancelled — for a guest. An account's set is read back from
`messages.title_refs`, which records neither distinction, so there a looked-up title is
barred from every later recommendation in that conversation, however long it runs.
Accepted, and the clean fix is a column rather than a heuristic on the stored text.

The gateway sends the whole set rather than a window of it — a title re-offered is a
visible bug, so nothing in it ages out — and paging above is what keeps that
affordable: the deeper the exclusion, the deeper the read. `MAX_SHOWN` here bounds
nothing upstream; it is there so that if a set ever does arrive oversized, the turn
says so rather than silently excluding less than the gateway believes it does.

`all_shown` therefore means this search found nothing new, never that TMDB ran out: the
read can stop at `MAX_DISCOVER_PAGES` or at the paging budget, and the rating and
`newest` sorts, and a recent search's window, are filtered by a vote floor the user never
stated. The copy says exactly that.

## Voice

Every sentence the user reads is written by the model, bar the ones that cannot be.
`_TONE` in `catalog_tool.py` is prepended to all three system prompts, so the opener, a
blurb, a clarifying question and an outcome sentence come from one assistant rather than
three. It says who is talking — a friendly film and TV buff with opinions, who makes a
case rather than overselling — and how: plain words, one or two sentences. It forbids
nothing the rank call's job needs: that call is asked for a list of per-title blurbs, so a
tone rule forbidding lists or counts would contradict the job on the same call. It
repeats two guardrails in the character's voice: an opener, written before anything is
checked, never names a film from memory, and nothing it writes says from memory where a
title streams.

A blurb's hook may come from what the model knows about the title — a performance, the
director, the ending — not only the overview the rank call is sent. A wrong clause there
sits beside a card whose title, year, rating, genres, runtime, cast and availability are
TMDB's either way, so the cost of a slip is one clause, not a wrong card. The blurb is told to say
only what it is sure of and never to assert where a title streams, awards, or ratings.
If blurbs assert false things, the fix is tightening that clause or sending the call more
real data, not confining hooks to the overview.

`_ANSWER_RULES` carries what a whole answer owes — name no film the user did not, give no
count, never say the catalog has run out, always say what to try next — and goes only to
the outcome prompt and to the interpret prompt, where it frames every `answer` kind.
Those two produce the text the gateway stores as the turn's assistant text, which is read
back into the next turn's interpret call, where a named film reads as a title request and
a number as a limit. A blurb is exempt: only its title reaches history, in the gateway's
"Suggested: …" or "Suggested to rent or buy: …" line.

`answer` has four kinds — `capability`, `clarifying`, `chat` for film and TV talk that
wants no search ("is Heat any good?"), and `off_topic` for a decline. Short of the cap
below, every one ends the turn as the same `Message` outcome. A clarifying one also carries the type of question it
asked, which code picked before the call (`pick_question` in `catalog_tool.py`); the
gateway stores it and sends it back in history, where it counts toward the cap of three
in a row. Past the cap, the interpret node turns a clarifying answer into a movie search
with no other fields, on the default sort.

**A turn makes at most two model calls.** The graph's edges hold that for the calls inside
it: no path passes through more than two of `MODEL_NODES`, whose comment says why two and
what raising it takes, and `test_graph.py` walks `get_graph()` to assert it. The opener
rides on the interpret call as the tool's `reply` argument, so it is free; a turn with
results spends the interpret call and the rank call. A turn that ends with nothing to show
spends the interpret call and one `Composer` call instead, the rank call never having been
made — `MODEL_NODES`' comment states why that spare call is always there. Calls are not
requests: the graph's model is built with one retry (`main.py`), so a results turn can
cost three of the free tier's fifteen requests a minute. The composer is built with none —
its answer already exists in the template beside it.

The composer is fed the cause (`nothing_matched`, `all_shown`, `all_judged`,
`title_not_found`), never asked to infer it: each owes the user a different sentence, and
telling someone they rated titles they were only shown is false. `_empty_cause()` decides
the cause from the facts the ladder recorded, and the sentence and the duty are chosen
from that one cause, so they cannot disagree. A composer call that fails or outlives
`COMPOSE_TIMEOUT_SECONDS` falls back to the template beside it rather than costing a turn
the answer it already has.

What stays hand-written: `chat.py`'s `NO_PROVIDERS_MESSAGE`, because that turn reaches
no model at all and its advice is always the same; `gateway/chat.go`'s
error copy, guest cap and rate-limit line, because if the model is what failed it cannot
write its own apology; and `_relaxed_note`, whose count is computed after `finish_search()` has cut
the picks, so no call is in flight to write it.

`verdicts` in the request body is the caller's whole `title_verdicts` set, loaded by the
gateway with the message. The gateway only reads the rows; what each verdict *means* for
a recommendation is decided here, in `find_candidates()`:

- **Every verdict but `want_to_watch` removes that title from the candidates the rank
  call sees** (on the discover path; a named-title lookup makes no rank call and applies no
  verdict filter, because a factual question about a title is not a recommendation) —
  the four judgments are settled opinions, `want_to_watch` is an open
  intention. A set filter applied once, after paging and the relaxation ladder, never
  a prompt instruction, so it holds whatever the model does. An unrecognised verdict
  excludes too, which is the safe direction.
- **`liked` titles of the search's own media type become a hint prepended to the rank
  call's message**, and are never given to the interpret call — that step sets hard TMDB filters,
  and a past like is a preference, not a constraint the user asked for. The hint is the
  first `MAX_TASTE_TITLES` likes, resolved to names via TMDB since the table stores only
  ids. Its effect is bounded: it reorders and re-selects within the one page
  `discover()` returned, it does not change what is in that page.

That second one is order-sensitive. The gateway sends verdicts newest-first and the
agent keeps the first few likes it sees, so the ordering is a contract rather than a
detail — `TitleVerdict` carries no timestamp, so the agent cannot re-sort, or even
notice if the order is lost. `gateway/verdicts.go` explains where that
ordering is itself only a proxy.

**Cold start:** a brand-new account has `verdicts == []` and `history == []`. Both are
no-ops at that length — `_with_taste` returns the message unchanged and the agent's
input is the current message alone — so neither model call gets taste or history. There
is no special-cased "new user" code path; the cold-start answer comes entirely from
how well the interpret prompt extracts mood signal from a short, colloquial first
message, which is why `SearchArgs.keywords`'s field description in
`catalog_tool.py` explicitly tells the model to infer a mood-driven value rather than
leaving it empty on a vague-sounding request. It's the one field `_INTERPRET_SYSTEM_PROMPT`
names as an exception to its own "leave empty when unmentioned" rule — deliberately
keywords only, not genres: an unresolved keyword is dropped harmlessly, but `genres`
never relaxes, so a wrong genre guess can zero out the first results entirely. The
`genres` field's own description carries a stricter "only when unambiguous" caveat
instead.

## Tests

```sh
uv run pytest                                                       # both packages
uv run ruff check . && uv run ruff format --check .
uv run mypy main.py chat.py tests packages/holster-catalog/evals/run.py
(cd packages/holster-catalog && uv run mypy src tests)
uv run python packages/holster-catalog/evals/run.py --check         # the eval's cases
uv export --no-dev --format requirements-txt --no-emit-workspace | uvx pip-audit@2.10.1 -r /dev/stdin --strict --disable-pip
```

Mypy runs once per package, because each has a `conftest.py` and one strict run cannot
own two modules of that name. `evals/run.py` is in the service's run, not the library's,
because it imports `langchain`, which the library does not depend on. `uv run` leaves
extra packages installed and the workspace shares one `.venv`, so a local run does not
prove the library stands alone. CI's `catalog` job does, from a `uv sync --package
holster-catalog` of its own. Run locally, that command leaves the library and its
dependencies in `.venv` and removes the service's; a `uv sync` at this root restores
them.

The suite runs offline. The library's tests are in `packages/holster-catalog/tests/`:
`test_tmdb.py` against a mock transport, `test_catalog_tool.py` against that plus plain
async functions in place of the two model calls, `test_agent_tools.py` on the declared
schemas and the fake model, `test_graph.py` on the graph's edges, what its bindings
carried and each node alone, and `test_turn.py` on whole turns through `stream_turn`. The
service's are in `tests/`: `test_chat.py`, on the NDJSON the gateway reads, and
`test_main.py`, against the real graph. The graph is driven by
`holster_catalog.testing.ScriptedChatModel`, a chat model that answers each call with
the next scripted message and records what each call was sent. Nothing here calls TMDB
or the model — prompt behaviour is otherwise checked by running the app, not by
asserting on a model's output.

One part of it, the interpret call's routing, is measured instead.
`packages/holster-catalog/evals/cases.json` holds messages, each with the tool the
interpret call should pick and the arguments it should fill. `evals/run.py` sends each
to that one node against the live model, pacing them under the free tier, and prints
which agree and their share of the cases that got a reply. It asserts nothing and exits
0 whatever the score. It needs `GOOGLE_API_KEY`, reads `GOOGLE_MODEL` like the service,
and costs one model call a case, two when that call is retried, and no TMDB request:

```sh
uv run python packages/holster-catalog/evals/run.py
```

Only `--check`, which validates the cases against the tool schemas, runs in CI.

The audit needs the network. It turns red when a new advisory names a locked runtime
dependency, with no change here: bump the package with `uv lock --upgrade-package
<name>` rather than wait out Dependabot's cooldown, or, when no fixed version exists
yet, add `--ignore-vuln <ID>` with a comment saying why, both here and in `ci.yml`'s
step.
