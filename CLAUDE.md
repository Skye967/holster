# CLAUDE.md

Holster is search and recommendation across the streaming services a user
subscribes to. [README.md](README.md) says how to run it, and
[ARCHITECTURE.md](ARCHITECTURE.md) how it works and why.

Planning and process live **outside** the repo, in the parent directory:

| File | What |
|---|---|
| `../DEVOPS.md` | The work process, end to end. **Follow it for every task.** |
| `../TASKS.md` | Build plan: task order and branch names |
| `../DECISIONS.md` | Why the project is built this way |

## Stack and commands

`docker compose up --build` runs everything. Run each block below from the directory it
names; `.github/workflows/ci.yml` runs the same checks and a few more.

`web/`: Next.js, TypeScript, Tailwind, shadcn/ui, Clerk

```bash
bun run dev
bun run lint && bun run format:check && bun test && bun run build
```

`gateway/`: Go. The database tests skip unless `TEST_DATABASE_URL` is set, and need
`docker compose up -d postgres`.

```bash
gofmt -l .        # must print nothing
go vet ./...
TEST_DATABASE_URL=postgresql://postgres:password@localhost:5432/holster go test ./...
```

`agent/`: Python, FastAPI, LangGraph, LangChain

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run mypy main.py chat.py tests packages/holster-catalog/evals/run.py
(cd packages/holster-catalog && uv run mypy src tests)
```

- `agent/packages/holster-catalog/` is the agent's catalog library. A `holster_catalog/`
  path means its `src/holster_catalog/`. A change to its code needs a version bump and a
  changelog entry; its README's *Versioning* has the rules.
- **`bun` only in `web/`.** Never `npm`, `pnpm` or `yarn`: they add a second lockfile.
- Next.js 16 differs from older versions. Read the guide `web/AGENTS.md` points at before
  writing app code.
- Icons are `lucide-react`. Do not add a second icon library.
- The database is Supabase (PostgreSQL). Migrations are in `supabase/migrations/`; never
  edit an applied one (`db/README.md`).

## Invariants

These are the point of the project. Do not break them for convenience. The agent runs
model-directed control flow over text anyone can edit, such as film overviews and user
messages. Assume it will be manipulated, and keep that survivable.

- **The agent never writes.** Every mutation goes through the gateway. The agent's
  database role, `agent_ro`, unused today, has no `insert`, `update` or `delete` grant;
  never add one.
- **The agent is never reachable from the internet.** Only the gateway calls it.
- **Agent tools are a fixed, declared list.** Never add a tool that takes a URL, an
  endpoint, or a raw query from the model. Parameters may be filled in from a declared
  set; the destination may not. The one exception is narrow: a *search term*, the name of
  a person, keyword or title, sent to TMDB as a `query` value in a path built in code.
- **Nothing read within a turn after the user's message picks an action.** A turn is a
  graph with no cycle and at most two model calls; only the first is offered tools.
  History also reaches that call, as text (replies and titles shown, never overviews);
  there the declared list is the bound. `ARCHITECTURE.md` names the code.
- **The agent holds no credential belonging to a user or a third-party account.** App-level
  keys (TMDB, the LLM provider) are fine.
- **No table holds a credential.** That is why there is no encryption layer. Do not
  reintroduce one without reintroducing the thing it protects.
- **Row-level security on every user-scoped table**, keyed on the Clerk user ID.
- **Every catalog query carries `watch_region`, except `/search/multi`.** Availability is
  country-specific, and that endpoint accepts no region, so the availability step after
  it uses the user's. Named exception, not a judgement call: any other query whose answer
  depends on country needs a region.
- **`proxy.ts` is not an authorization boundary.** Every page, route handler and server
  action that touches user-scoped data calls `await auth.protect()` itself, or branches on
  `auth()` and touches none of it for a guest. Do not reintroduce `createRouteMatcher`: it
  is deprecated, and its paths can diverge from how Next routes requests.
- **A guest is a browser with no session, and the gateway is what keeps it honest.** The
  gateway's `/guest/` prefix and guest socket never touch a user-scoped table, and nothing
  a guest does is persisted there. Everything user-scoped is a sign-in prompt.

## Scope

Three features: picking streaming services, one chat, and a browse page of fixed rows.
Resist additions.

- **A browse row is a search written in code.** The browser sends a row id and a page
  number, never a search.
- **No service picker in the chat.** Choosing what to reach for is the agent's job.
- **Streaming services are a preference, not a connection.** Users tick what they
  subscribe to; those rows hold no secret.
- **No OAuth to third-party services.** One provider brings back the whole credential
  architecture: tokens, refresh, encryption, revocation.
- **Taste comes from inside the app**: subscriptions, messages, and verdicts on titles.
  Not from an external history feed.

## Code style

Match surrounding code. Don't introduce a second way to do something that already has one.

### Comments

**A comment is what the code cannot say.** Length is an output of this filter, not a
budget: don't cut mechanism to make a comment short.

**Keep**, answered in the comment itself:

1. **Why this shape?** The constraint that rules out the obvious simpler version.
2. **How does it work?** The mechanism, when it spans more than the reader can see at once.
3. **What is true but not visible?** A live limitation, an invariant, an accepted cost.
4. **What else must change with it?** A coupling nothing enforces. Name a real symbol.

**Cut** history (what the code used to be, which bug prompted it), provenance (task ids,
PR numbers), restatement of the code, and reassurance ("obviously", "this is safe"). CI
rejects task ids in code and docs.

**Reference only** a symbol, the source of a fact you already stated
(`SQLSTATE 42501, "insufficient_privilege"`), or an invariant in a doc that ships with
the code. State the invariant, then name the doc. A contributor cannot open
`../TASKS.md` or `../DECISIONS.md`, so an invariant there is moved in, not cited.

**Two tests:**

- *Cover and reread.* Cover every reference except the couplings. If the comment no longer
  explains the code, it is broken.
- *Check, don't recall.* Verify every claim about anything outside this file as you write
  it: open the file and find the sentence, or check the library or API. Weaken any absolute (only, never, every) you have not checked
  exhaustively. Schema is cumulative: read the latest migration that touches an object.

**Name the coupling; don't describe the guard.** *"Mirrors `chat.go`'s
`maxHistoryExchanges`"* can be checked. *"TestX catches an edit here"* drifts. If you do
name a guard, run it and watch it fail first.

## Attribution

A shipping requirement: the credits page carries the TMDB logo and *"This product uses the
TMDb API but is not endorsed or certified by TMDb"*, and credits JustWatch for
watch-provider data. TMDB's free tier is non-commercial.

## Secrets

Never commit a filled-in `.env`; `.env.example` lists every variable and holds no real
secrets. Never print a real key into a commit, comment, or PR body.
