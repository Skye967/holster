# web

Next.js frontend. TypeScript, Tailwind, shadcn/ui, Clerk for auth.

## Routes

| Route                       | Purpose                                                                                                                                                              |
| --------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `/`                         | The landing page when signed out with nothing ticked; otherwise redirects to `/onboarding` or `/browse`                                                              |
| `/sign-in`, `/sign-up`      | Clerk's form beside the landing page's poster wall                                                                                                                   |
| `/chat`, `/chat/[id]`       | One conversation per id; bare `/chat` starts a new one                                                                                                               |
| `/browse`                   | Home: rows of titles on your services, an account's saved ones first, switched between a mix, movies and TV shows. `?side=` opens one; otherwise the one last tapped |
| `/services`                 | Tick the streaming services you subscribe to                                                                                                                         |
| `/connections`              | Redirects to `/services`                                                                                                                                             |
| `/onboarding`               | The same picker: "Continue as guest", or an account with nothing ticked or a failed carry-over. `?services=` ticks the landing page's picks, unsaved                 |
| `/watchlist`                | Titles you saved: a grid up to 20, then genre rows, split into movies and shows from 15 of each; a sign-in prompt for a guest                                        |
| `/credits`                  | TMDB and JustWatch attribution                                                                                                                                       |
| `/signed-in`, `/signed-out` | Clerk's landings; carry a guest's picks in, clear the cookie                                                                                                         |

## Notes

- **One look, always dark.** The colors are `globals.css`'s `:root` settings, with no
  light version: a warm near-black with an orange glow at the top, and the orange as
  `--primary`, for main buttons, links, icons, stars and row headings. Text on orange is
  near-black. An error has a warning icon (`ErrorMessage`), and anything turned on has a
  fill or a bar as well as orange, since orange is everywhere. The landing page keeps its
  own neutral blacks, `.landing-colors`, and the same orange. Headings (`h1`, `h2`) are
  Archivo, everything else Geist. Posters grow when pointed at, rows slide in, and a
  poster grows into its details window (`use-poster-flight.ts`); "reduce motion" stops
  all of it.
- **Icons are `lucide-react`** — the same set the Figma design uses, so the two match
  exactly. Don't introduce a second icon library.
- **Streaming services are a preference, not a connection.** Users tick what they
  subscribe to; those picks hold no secret, and there is no OAuth to any provider
  (`../CLAUDE.md`).
- **No service picker in chat.** The agent decides what to reach for. If you find
  yourself adding a dropdown to choose a service, that's scope creep.

## Design reference

Figma: https://www.figma.com/design/j8EQVXshnq7J6HYGUmUKt6

The Figma file is a rough reference, not a spec — it has known layout defects. Prefer
shadcn defaults over reproducing it pixel for pixel.
