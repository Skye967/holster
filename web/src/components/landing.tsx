import Image from "next/image"
import Link from "next/link"
import { Suspense } from "react"

import { Button } from "@/components/ui/button"
import { Card } from "@/components/ui/card"
import { HEADLINE, PITCH, type LandingPoster } from "@/lib/landing"
import { verdictKey } from "@/lib/verdicts"

const SAMPLE_REQUESTS = [
  "Something funny, under 90 minutes",
  "A cozy mystery for a rainy night",
  "The best sci-fi shows of the last few years",
  "A movie I can watch with my parents",
]

// Shown twice, under the headline and at the bottom. /sign-up and /sign-in
// both land on /signed-in, which sends an account on through /.
function CallToAction() {
  return (
    <div className="flex flex-col gap-3 sm:flex-row">
      <Button
        render={<Link href="/onboarding" />}
        nativeButton={false}
        size="lg"
        className="h-11 w-full px-5 text-base sm:w-auto"
      >
        Continue as guest
      </Button>
      <Button
        render={<Link href="/sign-up" />}
        nativeButton={false}
        variant="outline"
        size="lg"
        className="h-11 w-full px-5 text-base sm:w-auto"
      >
        Sign up
      </Button>
    </div>
  )
}

// PosterCard's shape without its dialog: nothing here opens. The logo says
// which service the title is on.
function Poster({ poster }: { poster: LandingPoster }) {
  return (
    <li className="w-[140px] shrink-0 snap-start">
      <div className="relative">
        <Image
          src={poster.poster_url}
          alt=""
          width={140}
          height={210}
          sizes="140px"
          className="aspect-2/3 w-full rounded-md bg-muted object-cover"
        />
        <Image
          src={poster.logo_url}
          alt={poster.service}
          title={poster.service}
          width={28}
          height={28}
          className="absolute top-1.5 right-1.5 size-7 rounded-md ring-1 ring-border"
        />
      </div>
      <span className="mt-2 block truncate text-sm font-medium">
        {poster.title}
      </span>
    </li>
  )
}

// Renders nothing when there are no posters, so the page reads the same
// without them. Both rows are given the same promise, so they wait on one
// lookup.
async function PosterRow({
  posters,
  limit,
}: {
  posters: Promise<LandingPoster[]>
  limit?: number
}) {
  const shown = (await posters).slice(0, limit)
  if (shown.length === 0) return null
  return (
    <ul className="-mx-4 flex snap-x scroll-px-4 gap-3 overflow-x-auto px-4 pb-2">
      {shown.map((p) => (
        <Poster key={verdictKey(p.tmdb_id, p.media_type)} poster={p} />
      ))}
    </ul>
  )
}

function Section({
  title,
  children,
}: {
  title: string
  children: React.ReactNode
}) {
  return (
    <section className="space-y-3">
      <h2 className="text-xl font-semibold tracking-tight">{title}</h2>
      {children}
    </section>
  )
}

// Dark on purpose, through globals.css's .dark colors, with scheme-dark so the
// browser's own parts inside it, like the poster rows' scrollbars, match. The
// page around it, and the app, stay light: overscroll shows the light body.
export function Landing({ posters }: { posters: Promise<LandingPoster[]> }) {
  return (
    <div className="dark flex flex-1 flex-col bg-background text-foreground scheme-dark">
      <header className="mx-auto flex h-14 w-full max-w-3xl items-center justify-between px-4">
        <span className="text-lg font-semibold tracking-tight">Holster</span>
        <Button
          render={<Link href="/sign-in" />}
          nativeButton={false}
          variant="ghost"
          className="h-11 sm:h-8"
        >
          Log in
        </Button>
      </header>

      <main className="mx-auto w-full max-w-3xl flex-1 space-y-14 px-4 pt-8 pb-16">
        <div className="space-y-5">
          <h1 className="text-3xl font-semibold tracking-tight text-balance sm:text-5xl">
            {HEADLINE}
          </h1>
          <p className="max-w-xl text-base text-muted-foreground sm:text-lg">
            {PITCH}
          </p>
          <CallToAction />
        </div>

        <Card className="gap-3 px-4">
          <span className="text-xs font-medium tracking-wide text-muted-foreground uppercase">
            Example
          </span>
          <p className="ml-auto w-fit max-w-[85%] rounded-2xl bg-muted px-3 py-2 text-sm">
            What&apos;s new and popular on my services?
          </p>
          <p className="text-sm">
            Here are some popular new picks across your services.
          </p>
          <Suspense fallback={null}>
            <PosterRow posters={posters} limit={6} />
          </Suspense>
        </Card>

        <Section title="Ask">
          <p className="text-muted-foreground">
            Say what you&apos;re in the mood for, the way you&apos;d ask a
            friend. Holster only suggests what&apos;s on your services.
          </p>
          <ul className="flex flex-wrap gap-2">
            {SAMPLE_REQUESTS.map((r) => (
              <li key={r} className="rounded-2xl bg-muted px-3 py-2 text-sm">
                {r}
              </li>
            ))}
          </ul>
        </Section>

        <Section title="Browse">
          <p className="text-muted-foreground">
            Rows of what&apos;s new, popular and worth a look, from all your
            services together.
          </p>
          <Suspense fallback={null}>
            <PosterRow posters={posters} />
          </Suspense>
        </Section>

        <Section title="Save">
          <p className="text-muted-foreground">
            Keep a watchlist and rate what you&apos;ve seen, with a free
            account.
          </p>
        </Section>

        <CallToAction />
      </main>

      <footer className="px-4 py-6 text-center text-sm text-muted-foreground">
        US only for now ·{" "}
        <Link
          href="/credits"
          className="inline-flex h-11 items-center underline-offset-4 hover:underline sm:h-8"
        >
          Credits
        </Link>
      </footer>
    </div>
  )
}
