# Architecture

## System

```mermaid
flowchart TD
    B([Browser]) -->|pages| W["web<br/>Next.js"]
    B -->|"REST + WebSocket"| G["gateway<br/>Go"]
    B -->|sign-in| C([Clerk])
    W -->|sessions| C
    W -->|REST| G
    G <-->|"public keys, webhooks"| C
    G -->|"read + write"| DB[("PostgreSQL<br/>Supabase")]
    G -->|"HTTP, chat replies streamed"| A
    subgraph private ["Private network, no public address"]
        A["agent<br/>Python, LangGraph"]
    end
    A -->|"film and TV data"| T([TMDB])
    A -->|"model calls"| M([Gemini])
```

Each service builds and deploys independently.

## What Holster does

Search and recommendation across the streaming services a user actually subscribes to.
Every service recommends from its own catalog; Holster recommends across all of them.
A chat answers a typed question, and the home page is a browse page of fixed rows for
when the user has none.

## Components

| Service | Language | Owns |
|---|---|---|
| `web` | TypeScript | UI, Clerk session |
| `gateway` | Go | Holster's only public API. Verifies session, owns all writes |
| `agent` | Python | LangGraph turn, TMDB catalog tools, browse rows |

Three services and a database. There is no OAuth anywhere in the system: the streaming
services publish none, so there is nothing to connect to, and adding a provider that did
would mean reintroducing user tokens, refresh, encryption at rest and revocation.

## The thing this architecture is actually about

The agent executes **model-directed control flow over untrusted text**. Film overviews
and titles come from a public catalog anyone can edit, and user messages are
untrusted by definition. Any of it can carry instructions aimed at the model.

So the design assumes the agent will eventually be manipulated, and makes that
survivable rather than trying to prevent it:

- **The agent cannot write anything.** Every mutation — subscriptions, ratings,
  messages — goes through the gateway. The model has no path to a write.
- **The agent is not reachable from the internet.** Only the gateway calls it.
- **The agent holds only app-level secrets** — the TMDB key, the LLM provider key,
  the optional LangSmith tracing key — none of which opens any user's account. Losing
  one costs a key rotation, not a user.
- **Tools are a fixed menu, not an open door.** The agent picks from a declared list of
  catalog operations. It cannot compose an arbitrary request or reach an endpoint that
  is not on the list.

That last point is the load-bearing one. An open-ended "fetch this URL for me" tool
would be less code and would undo everything above.

A *search term* is the one free-text value that reaches TMDB: the name of a person, a
keyword or a title. The model picks it, or a user does: a search the browser sends back to
page through (`POST /api/results/page`, `/guest/results/page`) can carry any name. It is
only ever a `query` value in a path the agent's code builds. It chooses what to look for,
never where, and what comes back is a real TMDB row.

**Within a turn**, nothing read after the user's message can pick an action. The turn is a
LangGraph graph with no cycle and at most two model calls, and only the first is offered
tools. A manipulated overview can sway the ranking or make the turn fail,
but a card's title, year and availability always come from TMDB.

**Across turns**, history (earlier messages, replies and titles shown) reaches the
interpret and rank calls, and the interpret call can act on it. What a model reads of it
is text only, never tool results, so old overviews do not come back. An assistant turn
that asked a clarifying question also carries the question's type, one of a fixed list;
code reads it to count the questions asked in a row (at most three, each a different
type), and no model is sent it. The fixed menu is the bound: history can choose which
declared tool runs, its arguments and the reply text, never where a request goes.

**Where this is held:**

- Text-only history: `Turn` in `holster_catalog/turn.py` and `historyTurn` in
  `gateway/chat.go`; `_history_messages` in `holster_catalog/graph.py` sends a model
  each turn's text alone.
- Two calls: the edges `build_turn` wires in `holster_catalog/graph.py`. `MODEL_NODES`
  names the nodes that count. The composer runs only when no rank call did.
- Tools on the first call only: those edges, plus `rank_node` and `google_composer`,
  which offer none.
- Tests: the library's `tests/test_graph.py` walks `get_graph()` for the edges and reads
  the tools the interpret, rank and compose calls were bound with.
  `agent/tests/test_main.py` checks that the compose model `main.py`'s `lifespan` builds
  is bound once, with no tools.

`agent/README.md` *Catalog tool* walks each call.

## Trust boundaries

Boundaries follow blast radius, not code size.

**`gateway` is Holster's only public API.** It resolves the Clerk user ID
once, at the edge, and passes it inward. It owns every write to the database.

**`agent` is least trusted**, so it gets the narrowest surface: no
internet exposure, no write path, and only app-level keys.

**The agent has no database connection.** The gateway sends it what it needs. If that
changes, the role kept for it, `agent_ro`, has no `insert`, `update` or `delete` grant, so
a write would hit a permission error.

**Sign-in is optional, and what it costs is stated honestly.** A guest reaches the
product without an account; everything user-scoped is a sign-in prompt rather than a
wall. Signing out lands on the landing page, signed out, not on onboarding. No services
are ticked for a guest at that point, so the page offers to continue as a guest or sign up.
The services picked on it travel to `/onboarding` in the link and are saved only there.

A guest's chat history dies with the socket and a reload starts over. Signing in carries
the provider picks and **not** the guest thread, which is why the prompt says "save
future chats" and must never promise to keep the current one.

**One socket per session.** A chat session holds a single WebSocket, shared across
conversation switches and reconnects, carrying messages up and curated events down. One
turn is *current* at a time, which is why the composer won't send while streaming and why
turn ids — not connections — are what a reply is matched against; a superseded turn's
goroutine keeps running until it reports, so more than one can be outstanding.

An open socket is also what makes cancel unambiguous: a `cancel` frame naming a turn
arrives on the same line the turn was dispatched on, and aborting the agent's HTTP call
*is* the cancel — the agent needs no cancel protocol of its own. That only works because
the agent keeps no conversation state between turns and has **no checkpointer**: a
cancelled turn leaves nothing saved for the next message to resume into.

What the gateway persists is a curated view — clean text and the title ids shown — never
the agent's internals.

**A guest — a browser with no session — reaches only the catalog cache and the agent.**
`GET /guest/providers`, `/ws/chat?guest=1`, `POST /guest/results/page`, the browse rows
(`GET /guest/rows`, `POST /guest/rows/cards`, `POST /guest/rows/page`) and
`POST /guest/titles/details` are the whole browser-facing guest surface; a socket with
neither a ticket nor that flag is refused.
(`GET /health` and the Svix-signed `POST /webhooks/clerk` are also unauthenticated, but
neither is something a guest's browser calls.) A guest turn takes its streaming services
from the message, keeps history in memory for the life of the socket, and persists
nothing: there is no `users` row, so no user-scoped table is ever read or written for
it. A guest's results page, row cards, row pages and title details take its services from
the request body the same way, and read no table at all.

## Two classes of tool

**Catalog tools** — TMDB. One app-level key, no user connection, no per-user secret.
They work for every user on first load.

There is no second class. Connected tools requiring per-user OAuth were considered at
length and cut — the credential architecture they need is the thing this design exists
without.

## Flow: choosing streaming services

There is no OAuth for Netflix or Hulu — none is published. The user tells us what they
subscribe to, so this is a preference, not an authorization.

```
web     → gateway     ticked provider IDs
gateway → db          upsert streaming_subscriptions
```

Rows hold TMDB provider IDs and nothing secret. The list is self-reported and will
drift when someone cancels without un-ticking. The failure mode is recommending
something unwatchable, which is acceptable.

The list of available providers is cached in `streaming_providers`, refreshed lazily
on read when older than 24 hours, and served stale if TMDB is unreachable.

## Flow: asking a question

```
web         → gateway   message
gateway     → db        load subscriptions, country, every verdict
gateway     → agent     message + that context
agent       → tmdb      discover, filtered by region, and by subscriptions
                        unless the turn asked to rent
agent       → gateway   answer
gateway     → db        persist the exchange
gateway     → web       answer
```

The gateway assembles the context and performs the writes. The agent receives what it
needs and returns text.

Verdicts and the already-shown set are the two pieces not windowed the way history is:
the agent needs every verdict to answer "has this user judged this title", and every
shown title to keep from re-offering one, so a cap on either quietly expires that
guarantee — for the heaviest users, and for the longest conversations.

## Flow: browsing

```
web     → gateway   a side for the row list, row id, a page for "See all", a guest's ticked services
gateway → db        load country and subscriptions (account; not for the row list)
gateway → agent     a side for the row list, row id + region + services
agent   → tmdb      discover, unless the row is cached
agent   → gateway   slim cards
gateway → web       slim cards
```

**A row is a search written in code.** `holster_catalog/rows.py` holds the table: `ROWS`,
every row once with its long heading ("Comedy movies"); `SIDES`, the page's three sides,
Mix, Movies and TV shows, each a list of row ids in page order with the heading the row
has there ("Comedy" on Movies); and `PICK_POOL`, the rows "Today's pick" chooses from,
which is every row not on Mix. The pick is on Mix only. A row one side shares with another
is one search and one cache entry, and its cards always carry the long heading. The
browser names a row by id and never sends a search, so a row's vote minimum and how many
TMDB requests it costs are not a caller's to set, and a row may use filters the chat model
cannot, such as a vote ceiling. No row reaches a model, and a row adds no free text to
what reaches TMDB: even a keyword is an id in the table. The table is the same kind of
bound as the agent's fixed menu of tools, with the browser choosing from it rather than
the model. A row can have a season, and `row_list()` leaves it off the page outside it.

A row's cards are slim: poster, title, year and rating, all from the discover call, with
no per-title lookup. A title with no poster is left out. Opening a card fetches its
details then, through the agent's `POST /titles`, the call the watchlist makes.

**The browse day.** `browse_day()` turns over at 10:00 UTC (`BROWSE_DAY_OFFSET`), not at
midnight, which is early evening in New York. Every date the rows use comes from it: the
shuffle, the pick, a season, and the release window of "Popular new".

**The pool and the daily shuffle.** A shuffled row reads its pool, up to `POOL_PAGES`
pages in its own order, orders them by a hash of the browse day, the row id and each
title's id, and shows the first `PAGE_SIZE`. Callers with the same region and services on
the same browse day get the same cards, until the row is fetched again. A row whose
heading promises an order ("Popular new", "Critically acclaimed", "Newest") is not
shuffled and reads page 1. "See all" (`row_page()`) pages a
row's whole list in its own order, never shuffled. `row_cards()` answers `PICK_ID` with
the first of `PICK_TRIES` pool rows, chosen by the browse day and the same for everyone,
that has `MIN_ROW_CARDS` cards on the caller's services. The page hides a row with fewer;
a row is never widened to fill.

**The row cache.** `RowCache` keeps what a row fetched, not what it showed, for
`ROW_TTL`, keyed on row id, region and the sorted service list, plus the browse day for a
row with a release window, since the day is part of its search. The shuffle runs after
the cache, so a new browse day reorders a row without fetching it again. An expired row
is fetched again, not served stale. A "See all" page inside a cached pool is read from
it; any other page is fetched and not kept. The cache lives in the agent's process,
which runs one worker (`agent/main.py`'s `uvicorn.run`); a second worker would keep a
cache of its own.

**The title cache.** `POST /titles`, which the watchlist and a title's details both
call, asks TMDB once per title (`TMDBClient.full_title()`: details, cast and where it
streams in one call). `TitleCache` keeps that answer for `TITLE_TTL`, 6 hours, keyed on
media type, id and region, and shared by every caller. The caller's services are applied
after the cache, so ticking one shows at once; where a title streams, and its rating,
can be up to 6 hours old. A failed call, or an answer whose runtime, cast or streaming
part could not be read, is not kept, so the next visit asks again. Until then a failed
title shows as one that could not be loaded and an unreadable streaming part as
"availability unknown"; neither reads as on none of the caller's services. A list's new
titles wait in one queue for every caller, sent at `WATCHLIST_CALLS_PER_SECOND` (about
25 a second). Every list's first new title goes before any list's second, so a short
list is not held behind a long one, even when it shares a title the long one is still
waiting on. Chat and Browse's own rows do not wait in it, and neither does Browse's
request for one title when a card's details window opens; a chat card's window makes no
request. A chat pick, and each title on a page of "View all results", makes the same one
call, outside the cache and the queue. Queued fetches run on after the gateway gives up
at `watchlistTimeout`, and a visit that repeats one joins it. Like the row cache it
lives in the one worker's process; a second worker would keep its own and run a second
queue.

**Routes at each layer.**

| Web function (`web/src/lib/rows.ts`) | Gateway, account | Gateway, guest | Agent |
|---|---|---|---|
| `fetchRows` | `GET /api/rows?side=` | `GET /guest/rows?side=` | `GET /rows?side=` |
| `fetchRowCards` | `POST /api/rows/cards` | `POST /guest/rows/cards` | `POST /rows/cards` |
| `fetchRowPage` | `POST /api/rows/page` | `POST /guest/rows/page` | `POST /rows/page` |
| `fetchTitleDetails` | `POST /api/titles/details` | `POST /guest/titles/details` | `POST /titles` |

The row list depends on neither region nor services, so no route for it reads a table.
The account routes for cards, pages and details read region and services from the
database and refuse a body that sends services. The guest routes take services from the
body and use `guestRegion`. The gateway checks a row id's shape; which ids exist is the
agent's to say. A side is checked in full, since there are three: `mix`, `movies` or
`shows`, and no side is Mix. `fetchRows` always sends one.

**Two limiters.** `gateway/rows.go`'s rows limiter (`defaultRowRateBurst`, then
`defaultRowRateLimit`), which the list, cards and pages share, and `gateway/details.go`'s
(`defaultDetailsRateBurst`, then `defaultDetailsRateLimit`). Each is per caller, keyed on
the Clerk user id or `guestIP`, separate from each other and from the results page's, and
neither counts toward a guest's turn cap. They are sized on TMDB cost: a shuffled row the
agent has not cached is up to 5 calls, "Today's pick" up to 15 and a title's details one,
on one TMDB client every chat turn shares, where TMDB allows about 40 a second for all of
Holster. The rows burst is one side of the page, its list and its rows. The refill of one
a second is the bound that matters: the row cache is keyed on services, which a guest
chooses, so a caller changing them on every request misses the cache every time, and the
refill holds it to about 5 TMDB calls a second, 15 on the pick. The browser retries a 429
on the row list and a row's cards once a second, up to `MAX_RETRIES` times
(`retryRateLimited` in `web/src/lib/rows.ts`); See all and details do not retry.

**Why the browser fetches the rows itself.** The rows are a client component
(`web/src/components/browse/`) that requests each row when it comes near the screen.
Built on the web server, every guest's rows would reach the gateway from the web server's
one address, and `guestIP` would put all guests in one rows bucket. Guests behind one
network still share a bucket. The landing page's posters are the one server-side caller
(`web/src/lib/landing.ts`), shown there and beside the sign-in and sign-up forms from the
same saved data: the web server reaches the gateway on the internal network
(`GATEWAY_SERVICE_URL`), so its calls have a bucket of their own (under `bun run dev` on
the host they share localhost's with the browser), and it makes one fetch at a time,
saved for a day for every visitor, with a pause after a failure.

**The sides.** A switch above the rows picks the mix, movies or TV shows, and each side is
its own list from `GET /rows?side=`. The link's `?side=` decides which one opens, then the
`browse_side` cookie, then the mix. Only a tap writes the cookie, so opening someone's link
doesn't change what is remembered. The web server reads it, so the page is drawn on the
right side from the start. A side loads when it is first opened and then stays mounted,
hidden while another shows, so going back to it doesn't load again what it already has. A
row on two sides is asked for once. Saves and ratings are held above the sides, since a
title can be on more than one.

**Your watchlist on Browse.** An account's Browse opens with a row of its saved titles
that are on its services, if any are, above the sides (`watchlist-row.tsx`). It is not
one of the agent's rows: the browser asks for the watchlist page's `GET /api/watchlist`
once a visit, and `browseWatchlist` in `web/src/lib/watchlist.ts` picks the open side's
from it, so switching sides asks for nothing. The stored verdicts, a much faster read,
say whether to hold the row's place while the list loads. A title removed or rated in any
row leaves this one without a reload; one newly saved joins it on the next visit. A guest
has no such row.

## Where taste comes from

Holster has no external taste signal — no listening history, no cross-service viewing
data. It builds its own instead:

- **What you subscribe to** narrows the catalog to what you can actually watch.
- **What you say** carries mood, runtime, tone: *"something funny, under two hours,
  nothing bleak."*
- **What you tell us about titles** — liked, disliked, already seen, not interested —
  accumulates into a profile.

The third is the durable one, and it is a better predictor than the music history
originally planned, because film verdicts predict film taste and music does not.

## Regions

Streaming availability is country-specific — a title on Netflix in the US may be on a
different service in the UK. `users.country` defaults to `US`, and every catalog query carries
`watch_region`, with one named exception: `/search/multi`, which accepts no region
parameter. The availability check that enriches each of its results uses the user's country,
so what a card claims about streaming is still country-scoped.

## Data model

```
users                     id (Clerk), email, country, created_at

streaming_providers       country, providers (jsonb), fetched_at
                          primary key (country) — a cache, not reference data

streaming_subscriptions   user_id, tmdb_provider_id, created_at
                          primary key (user_id, tmdb_provider_id)

title_verdicts            user_id, tmdb_id, media_type,
                          verdict ('liked' | 'disliked' | 'seen' | 'not_interested'
                                   | 'want_to_watch'),
                          created_at, verdict_set_at
                          primary key (user_id, tmdb_id, media_type)

conversations             user_id, title, created_at

messages                  conversation_id, role, content, title_refs,
                          question, created_at, seq
                          title_refs is the tmdb_id/media_type pairs shown in
                          an assistant turn's picks, null otherwise, and is
                          what an account's already-shown set is read back
                          from on every message. question is the type of
                          clarifying question an assistant turn asked, null
                          otherwise. seq (an identity column) is
                          read order — a turn's user and assistant row share
                          one created_at
```

`users` rows are created on first authenticated request, not by Clerk, so an account
that never calls the gateway leaves no row. Everything user-scoped has a foreign key
to it.

**A locked judgment can be cleared, never overwritten in one step.** `want_to_watch`
is an intention with a lifecycle and stays mutable; the four judgments do not. Changing
one means clearing it and setting the new value — two steps, so a stale client cannot
silently replace a rating the user meant to keep.

No table holds a secret. Row-level security on every user-scoped table, keyed on the
Clerk user ID. `on delete cascade` throughout.

## Failure rules

Every surface follows these. They are invariants, not guidelines — a comment states
the rule it depends on and then cites this section, never the citation alone.

- **"Nothing matched" and "something broke" must never look alike.** Both produce an
  empty screen and they mean opposite things: one says *change your question*, the
  other *not your fault, try later*.
- **Never show a status code.** Each message says whether waiting will help: *"Can't
  reach the film database right now — give it a minute and try again"*, *"I'm having
  trouble thinking"*, *"Couldn't save that — try again"*.
- **Optimistic UI needs a rollback path.** Bookmarks and ratings in the chat
  and on the browse page show success before the server confirms, except on a watchlist
  card, which waits. If a save fails and nothing reverts, the interface is lying.
- **A dropped stream keeps what arrived**, marks it incomplete, and offers a retry. It
  never stops mid-sentence looking finished.
- **A turn always ends in a terminal frame.** Whatever happens to a chat turn —
  success, supersede, deadline, a persist the user must know failed — the browser is
  told. Nothing is left silently unresolved.
- **Degrade rather than fail wherever there is stored data.** The provider cache keeps
  the picker working while TMDB is down. The chat is the exception: it cannot degrade,
  so if the model is unreachable, say so. The browse page degrades row by row: a row
  past `ROW_TTL` is fetched again, not served stale, and one that can't load is left off
  while the others show; only a side with no rows left says which it was. The watchlist
  row is the exception: it says when it can't load, since a missing one could look like
  the saved titles are gone.

## Security properties

- No password reaches Holster.
- Holster holds no credential belonging to any other service, for any user.
- A database dump yields viewing preferences and chat logs — no account access
  anywhere, because there is none to leak.
- The agent cannot write to the database, be reached from the internet, or call an
  endpoint outside its declared tool list.

## Attribution

TMDB requires attribution and the free tier is non-commercial. The UI must carry the
TMDB logo and the notice *"This product uses the TMDb API but is not endorsed or
certified by TMDb"* in an About or Credits section. Watch-provider availability is
supplied by JustWatch and must be credited as their data.
