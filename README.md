# Holster

Search and recommendation across the streaming services you actually subscribe to.

Every streaming service recommends only from its own catalog. Netflix won't tell you
that the film you'd love is on Hulu, so you pay for four services and still scroll for
twenty minutes. Holster puts one conversation in front of all of them: tick the services
you have, say what you're in the mood for, and get titles you can watch tonight. With
nothing in mind, the home page is rows of titles across those services, the way a
streaming app shows its own.

**Try it:** <https://holster.up.railway.app>. No account needed.

## How it works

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

The gateway checks who is asking, loads their context and owns every database write. The
agent turns the message into TMDB queries and ranks what comes back. It keeps no
conversation state between turns. It also serves the browse rows, each a search written
in code, with no model call. [ARCHITECTURE.md](ARCHITECTURE.md) covers request flows,
trust boundaries and the data model.

## Quick start

You need Docker, a [Clerk](https://dashboard.clerk.com) application, a
[TMDB](https://www.themoviedb.org/settings/api) read access token and a
[Google AI](https://aistudio.google.com/apikey) key. Ports 3000, 8080 and 5432 must be
free.

```bash
git clone https://github.com/Skye967/holster.git
cd holster
cp .env.example .env       # then fill it in, as below
docker compose up --build
```

Then open <http://localhost:3000>.

**Fill in `.env` first.** Replace the Clerk, TMDB and Google placeholders;
[`.env.example`](.env.example) says where each value comes from. Two steps are easy to
miss:

- **Clerk token claims.** In the dashboard of each Clerk instance you use, set these
  claims in two places: a JWT template named `gateway`, for the browser's requests, and
  the session token, for the web server's:
  `{"aud": "holster-gateway", "email": "{{user.primary_email_address}}"}`.
- **Webhook secret.** The gateway won't start on the placeholder. Clerk can't reach
  localhost, so any well-formed value works there: run
  `echo "whsec_$(openssl rand -base64 32)"`.

Keep `--build` when you restart: `NEXT_PUBLIC_*` values are compiled into the frontend.

## Development

Outside Docker you need bun, Go 1.25+ and uv.

To work on the frontend with hot reload, run it on your machine and the rest in Docker:

```bash
docker compose stop web                # frees port 3000
docker compose up --build -d gateway   # also starts the agent and Postgres
cd web
bun install
bun run dev
```

`bun run dev` doesn't read the root `.env`. Create `web/.env.local` with your `.env`
values for `NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY`, `CLERK_SECRET_KEY` and the two
`NEXT_PUBLIC_CLERK_SIGN_*_URL`s, plus `NEXT_PUBLIC_GATEWAY_URL=http://localhost:8080`.

| Service | Test it, from its directory | More |
|---|---|---|
| `web/` | `bun test` | [web/README.md](web/README.md) |
| `gateway/` | `go test ./...` | [gateway/README.md](gateway/README.md) |
| `agent/` | `uv run pytest` | [agent/README.md](agent/README.md) |

The gateway's database tests skip unless `TEST_DATABASE_URL` is set; its README says how.
Database migrations are covered in [db/README.md](db/README.md).

## Design decisions

### Assume the model gets manipulated

The agent reads text that anyone can edit: film overviews and user messages. Any of it
can carry instructions aimed at the model, so the design limits what a manipulated model
can do:

- **It cannot write.** The gateway owns every write, and the agent has no database
  connection.
- **It cannot be reached from the internet.** Only the gateway calls it.
- **It cannot choose where a request goes.** Its tools are a fixed list that takes search
  terms and filters, never a URL or a raw query.
- **It holds no user's credentials.** Its keys are app-level, so a leak costs a key
  rotation.

### Considered and declined

- **Connecting every app a user has.** OAuth needs each provider registered in advance,
  and most publish no user-data API. Browser automation would hand the agent a logged-in
  session with no limits. *Revisit:* only as a narrow fallback for one provider.
- **Spotify and YouTube as taste signals.** Built, then cut: a whole credential system to
  protect a weak signal, since music taste says little about film taste. Ratings inside
  the app replaced it. *Revisit:* if those prove too sparse for new users.
- **A sign-in wall.** Picking services, browsing and chatting need no identity, so guests
  get all three.
  *Revisit:* if guests are mostly abuse, or accounts gain a country setting (guests
  are fixed to the US).

## Credits

Film and TV data comes from [TMDB](https://www.themoviedb.org/), and streaming
availability from [JustWatch](https://www.justwatch.com/). This product uses the TMDb API
but is not endorsed or certified by TMDb.

## License

[MIT](LICENSE)
