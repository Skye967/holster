"use client"

import { User } from "lucide-react"
import { Archivo } from "next/font/google"
import Image from "next/image"
import Link from "next/link"
import { Suspense, use, useState } from "react"

import { Button } from "@/components/ui/button"
import { onboardingHref, signUpHref } from "@/lib/guest"
import {
  BROWSE_NAMES,
  HEADLINE,
  PITCH,
  answerCards,
  isLit,
  shownService,
  type LandingData,
  type LandingPoster,
  type LandingService,
} from "@/lib/landing-content"
import type { RowCard } from "@/lib/rows"
import { cn } from "@/lib/utils"
import { JUDGMENTS, verdictKey } from "@/lib/verdicts"

// The headings' face, on this page only.
const archivo = Archivo({
  subsets: ["latin"],
  axes: ["wdth"],
  variable: "--font-archivo",
})

// The size goes first: tailwind-merge drops a leading-* that comes before a
// text-* size.
function display(size: string, ...rest: string[]) {
  return cn(
    size,
    "font-(family-name:--font-archivo) leading-[1.04] font-extrabold font-stretch-expanded tracking-tight text-balance",
    ...rest,
  )
}

const QUESTIONS: {
  ask: string
  answer: string
  kind: RowCard["media_type"] | null
}[] = [
  {
    ask: "What's new and popular on my services?",
    answer: "Here are some popular new picks across your services.",
    kind: null,
  },
  {
    ask: "Any new movies?",
    answer: "Here are some new movies on your services.",
    kind: "movie",
  },
  {
    ask: "A new show to start tonight?",
    answer: "Here are some new shows on your services.",
    kind: "tv",
  },
]

// One sizes for the wall and the answer cards, which share their first
// posters, so a title shown in both is one download.
const POSTER_SIZES = "(min-width: 1024px) 200px, 40vw"

const WALL_SIZE = 12

const WIDTH = "mx-auto w-full max-w-330 px-5 sm:px-10 lg:px-16"
const SECTION = "py-18 sm:py-24 lg:py-32"
const H2 = display("text-[clamp(32px,4vw,56px)]")
const MUTED_COPY = "max-w-[34em] text-muted-foreground"
// The visitor's side of a chat, and a poster's title under it.
const BUBBLE =
  "mb-5 ml-auto w-fit max-w-[85%] rounded-[18px_18px_4px_18px] bg-muted px-4 py-2.5"
const CAPTION = "mt-2.5 block truncate text-[15px] leading-tight font-medium"
// Not for a Button: its outline-none would hide this, so "Log in" at the top
// colors its focus ring instead.
const FOCUS =
  "focus-visible:outline-3 focus-visible:outline-offset-3 focus-visible:outline-white"

// Shown twice, under the headline and at the bottom. With services picked,
// both buttons open /onboarding with them ticked; a new account gets there
// through /signed-in, which signUpHref names. Without, they are the plain
// links: /sign-up then comes back through /signed-in to /, where page.tsx
// sends an account to /onboarding while it has no services and to /browse
// once it has. "Log in" never carries the picks.
function CallToAction({ picks }: { picks: number[] }) {
  return (
    <div className="flex flex-col gap-3 sm:flex-row">
      <Button
        render={<Link href={onboardingHref(picks)} />}
        nativeButton={false}
        size="lg"
        className="h-13 w-full bg-landing px-6 text-base font-semibold text-landing-foreground hover:bg-landing-hover sm:w-auto"
      >
        Continue as guest
      </Button>
      <Button
        render={
          <Link
            href={
              picks.length > 0 ? signUpHref(onboardingHref(picks)) : "/sign-up"
            }
          />
        }
        nativeButton={false}
        variant="outline"
        size="lg"
        className="h-13 w-full px-6 text-base font-semibold sm:w-auto"
      >
        Sign up
      </Button>
    </div>
  )
}

// The question over the switches is inside the same boundary, so with no
// posters neither shows.
function ServiceSwitches({
  data,
  picks,
  onToggle,
}: {
  data: Promise<LandingData>
  picks: number[]
  onToggle: (id: number) => void
}) {
  const { services, posters } = use(data)
  if (posters.length === 0) return null
  return (
    <div>
      <p id="landing-services" className="text-muted-foreground">
        Which ones do you have?
      </p>
      <div
        role="group"
        aria-labelledby="landing-services"
        className="mt-4 flex flex-wrap gap-3 pl-1 sm:gap-4"
      >
        {services.map((s) => {
          const on = picks.includes(s.provider_id)
          return (
            <button
              key={s.provider_id}
              type="button"
              aria-pressed={on}
              onClick={() => onToggle(s.provider_id)}
              className={cn(
                "size-11 cursor-pointer rounded-xl outline-2 outline-offset-2 transition-opacity motion-reduce:transition-none sm:size-14 sm:rounded-[14px]",
                FOCUS,
                on
                  ? "outline-landing"
                  : "ring-1 ring-white/30 outline-transparent",
                picks.length > 0 && !on && "opacity-45",
              )}
            >
              <Image
                src={s.logo_url}
                alt={s.provider_name}
                width={56}
                height={56}
                className="size-full rounded-[inherit]"
              />
            </button>
          )
        })}
      </div>
    </div>
  )
}

// Decorative, so hidden from screen readers and from taps: it is posters
// alone, and the answers below name titles and their services. Below lg it
// sits under the switches and its 400px box shows fewer rows, so the rows it
// can't show are left out (a hidden lazy image isn't fetched), and every column
// drifts down, away from the switches.
function PosterWall({
  data,
  picks,
}: {
  data: Promise<LandingData>
  picks: number[]
}) {
  const shown = use(data).posters.slice(0, WALL_SIZE)
  if (shown.length === 0) return null
  const columns = [0, 1, 2].map((c) => shown.filter((_, i) => i % 3 === c))
  return (
    <div
      aria-hidden="true"
      className="pointer-events-none mt-7 -ml-[6%] grid h-100 w-[112%] rotate-[5deg] grid-cols-3 items-start gap-2.5 lg:-my-25 lg:ml-0 lg:h-250 lg:w-auto lg:grid-cols-[repeat(3,200px)] lg:gap-4"
    >
      {columns.map((column, c) => (
        <div
          key={c}
          className={cn(
            "landing-wall-column grid gap-2.5 lg:gap-4",
            // Each column's offset and how far it drifts on scroll.
            [
              "[--landing-drift:30px] lg:-mt-15 lg:[--landing-drift:-130px]",
              "mt-9 [--landing-drift:60px] lg:-mt-52 lg:[--landing-drift:90px]",
              "mt-2.5 [--landing-drift:45px] lg:-mt-28 lg:[--landing-drift:-70px]",
            ][c],
          )}
        >
          {column.map((p, row) => (
            <Image
              key={verdictKey(p.tmdb_id, p.media_type)}
              src={p.poster_url}
              alt=""
              width={200}
              height={300}
              sizes={POSTER_SIZES}
              className={cn(
                "aspect-2/3 w-full rounded-[10px] bg-muted object-cover transition-[opacity,filter] duration-400 motion-reduce:transition-none",
                !isLit(p, picks) && "opacity-15 grayscale",
                row >= 3 ? "max-lg:hidden" : row >= 2 && "sm:max-lg:hidden",
              )}
            />
          ))}
        </div>
      ))}
    </div>
  )
}

// The logo is of a picked service the title is on, so the card says where
// the visitor would watch it.
function AnswerCard({
  poster,
  picks,
  services,
}: {
  poster: LandingPoster
  picks: number[]
  services: LandingService[]
}) {
  const service = shownService(poster, picks, services)
  return (
    <li>
      <div className="relative">
        <Image
          src={poster.poster_url}
          alt=""
          width={200}
          height={300}
          sizes={POSTER_SIZES}
          className="aspect-2/3 w-full rounded-[10px] bg-muted object-cover"
        />
        {service ? (
          <Image
            src={service.logo_url}
            alt={service.provider_name}
            title={service.provider_name}
            width={56}
            height={56}
            className="absolute top-2 right-2 size-6.5 rounded-lg sm:size-8"
          />
        ) : null}
      </div>
      <span className={CAPTION}>{poster.title}</span>
    </li>
  )
}

// The sample questions. With no posters there is nothing to answer them with.
function AskQuestions({
  data,
  asked,
  onAsk,
}: {
  data: Promise<LandingData>
  asked: number
  onAsk: (i: number) => void
}) {
  if (use(data).posters.length === 0) return null
  return (
    <div className="mt-3 grid">
      {QUESTIONS.map((q, i) => (
        <button
          key={q.ask}
          type="button"
          aria-pressed={asked === i}
          onClick={() => onAsk(i)}
          className={cn(
            "min-h-16 cursor-pointer border-t py-3.5 text-left text-xl leading-snug font-medium hover:text-foreground",
            FOCUS,
            asked === i
              ? "border-landing text-foreground"
              : "text-muted-foreground",
          )}
        >
          {q.ask}
        </button>
      ))}
    </div>
  )
}

// The answer to the question chosen. No model call: it is fixed words over
// the posters the page already has.
function AskAnswer({
  data,
  picks,
  asked,
}: {
  data: Promise<LandingData>
  picks: number[]
  asked: number
}) {
  const { posters, services } = use(data)
  if (posters.length === 0) return null
  const { ask, answer, kind } = QUESTIONS[asked]
  const cards = answerCards(posters, picks, kind)
  return (
    <div className="rounded-[20px] bg-card p-5 sm:p-7 lg:min-h-102">
      <p className={BUBBLE}>{ask}</p>
      {/* Only the reply line is announced: the cards also change on every
          service switch, far from where focus is. */}
      <p
        aria-live="polite"
        className={cards.length === 0 ? "text-muted-foreground" : "mb-4.5"}
      >
        {cards.length === 0
          ? "Nothing new there right now. Try adding another service."
          : answer}
      </p>
      {cards.length === 0 ? null : (
        <ul className="grid grid-cols-2 gap-x-3.5 gap-y-4 sm:grid-cols-4">
          {cards.map((p) => (
            <AnswerCard
              key={verdictKey(p.tmdb_id, p.media_type)}
              poster={p}
              picks={picks}
              services={services}
            />
          ))}
        </ul>
      )}
    </div>
  )
}

function BrowsePoster({
  data,
  rowId,
}: {
  data: Promise<LandingData>
  rowId: string
}) {
  const src = use(data).browse[rowId]
  if (!src) return null
  return (
    <Image
      src={src}
      alt=""
      width={56}
      height={78}
      className="h-13.5 w-9.5 flex-none rounded-lg object-cover sm:h-19.5 sm:w-14"
    />
  )
}

// A picture of the watchlist and of rating, not working controls, with Liked
// shown as chosen. It shows the same titles whatever is picked: a saved list
// is not a search. It takes the last posters, so it rarely repeats the wall
// or the answers.
function SaveDemo({ data }: { data: Promise<LandingData> }) {
  const { posters, services } = use(data)
  const shown = posters.slice(-7)
  if (shown.length === 0) return null
  const saved = shown.slice(0, 6)
  const rated = shown[6]
  const serviceName = (p: LandingPoster) =>
    shownService(p, [], services)?.provider_name
  return (
    <div className="grid gap-5">
      <ul className="grid grid-cols-3 gap-3.5 sm:grid-cols-6">
        {saved.map((p) => (
          <li key={verdictKey(p.tmdb_id, p.media_type)}>
            <Image
              src={p.poster_url}
              alt=""
              width={120}
              height={180}
              sizes="(min-width: 640px) 120px, 30vw"
              className="aspect-2/3 w-full rounded-[10px] bg-muted object-cover"
            />
            <span className={CAPTION}>{p.title}</span>
            <span className="block truncate text-sm text-muted-foreground">
              {serviceName(p)}
            </span>
          </li>
        ))}
      </ul>
      {rated ? (
        <div className="flex items-start gap-3.5 rounded-[20px] bg-card p-4 sm:items-center sm:gap-5 sm:p-5">
          <Image
            src={rated.poster_url}
            alt=""
            width={84}
            height={126}
            className="h-24 w-16 rounded-lg object-cover sm:h-31.5 sm:w-21"
          />
          <div>
            <span className="block text-lg font-medium">{rated.title}</span>
            <span className="block text-sm text-muted-foreground">
              {serviceName(rated)}
            </span>
            <ul className="mt-3.5 flex flex-wrap gap-2">
              {JUDGMENTS.map(({ value, label, icon: Icon }) => (
                <li
                  key={value}
                  className={cn(
                    "flex items-center gap-2 rounded-full border px-3.5 py-2 text-[15px]",
                    value === "liked"
                      ? "border-landing bg-landing font-medium text-landing-foreground"
                      : "border-white/30",
                  )}
                >
                  <Icon className="size-5" aria-hidden="true" />
                  {label}
                </li>
              ))}
            </ul>
          </div>
        </div>
      ) : null}
    </div>
  )
}

// Dark on purpose, through globals.css's .dark colors, with scheme-dark so the
// browser's own parts inside it match. The page around it, and the app, stay
// light: overscroll shows the light body. Everything that needs a poster
// waits on `data` in its own boundary and renders nothing without posters, so
// the words and buttons never wait on the gateway.
export function Landing({ data }: { data: Promise<LandingData> }) {
  const [picks, setPicks] = useState<number[]>([])
  const [asked, setAsked] = useState(0)
  const toggle = (id: number) =>
    setPicks((prev) =>
      prev.includes(id) ? prev.filter((p) => p !== id) : [...prev, id],
    )

  return (
    <div
      className={cn(
        archivo.variable,
        "dark relative flex flex-1 flex-col bg-background text-[17px] leading-relaxed text-foreground scheme-dark",
      )}
    >
      {/* Over the hero rather than above it, so the poster wall can run up to
          the top of the page, and outside <main>. */}
      <header
        className={cn(
          WIDTH,
          "absolute inset-x-0 top-0 z-10 flex h-19 items-center justify-between",
        )}
      >
        <span className={display("text-[22px]")}>Holster</span>
        <Button
          render={<Link href="/sign-in" />}
          nativeButton={false}
          className="h-11 gap-2 border-white/28 bg-white/14 px-4.5 text-base font-semibold text-foreground hover:bg-white hover:text-background focus-visible:ring-white"
        >
          <User className="size-5" aria-hidden="true" />
          Log in
        </Button>
      </header>

      <main className="flex-1">
        <div className="overflow-hidden border-b pt-19">
          <section
            className={cn(
              WIDTH,
              "grid items-center gap-10 pt-6 lg:min-h-200 lg:grid-cols-[minmax(0,1.12fr)_minmax(0,1fr)] lg:gap-16 lg:pt-0",
            )}
          >
            <div className="z-1 flex flex-col gap-7">
              <h1 className={display("text-[clamp(36px,4.5vw,64px)]")}>
                {HEADLINE}
              </h1>
              <p className={MUTED_COPY}>{PITCH}</p>
              <CallToAction picks={picks} />
              <Suspense fallback={null}>
                <ServiceSwitches data={data} picks={picks} onToggle={toggle} />
              </Suspense>
            </div>
            <Suspense fallback={null}>
              <PosterWall data={data} picks={picks} />
            </Suspense>
          </section>
          {/* Keeps the header on plain black where the wall runs behind it.
              The text column's z-1 keeps the headline above this. Below lg the
              wall is under the switches, so there is nothing to fade. */}
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-x-0 top-0 hidden h-52.5 bg-linear-to-b from-background from-38% to-transparent lg:block"
          />
        </div>
        <section className={cn(WIDTH, SECTION)}>
          <div className="grid items-center gap-10 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)] lg:gap-16">
            <div className="flex flex-col gap-5">
              <h2 className={H2}>Ask like you&apos;d ask a friend.</h2>
              <p className={MUTED_COPY}>
                Holster only suggests what&apos;s on your services, and shows
                you which one it&apos;s on.
              </p>
              <Suspense fallback={null}>
                <AskQuestions data={data} asked={asked} onAsk={setAsked} />
              </Suspense>
            </div>
            <Suspense fallback={null}>
              <AskAnswer data={data} picks={picks} asked={asked} />
            </Suspense>
          </div>

          <div className="mt-16 grid items-center gap-10 lg:mt-24 lg:grid-cols-[minmax(0,7fr)_minmax(0,5fr)] lg:gap-16">
            <div className="rounded-[20px] bg-card p-5 sm:p-7">
              <p className={BUBBLE}>hey, I&apos;m bored</p>
              <p>
                Are you in the mood for something funny, tense or feel-good?
              </p>
            </div>
            <div>
              <h3 className={display("text-[clamp(24px,2.4vw,34px)]", "mb-3")}>
                No idea what you want?
              </h3>
              <p className={MUTED_COPY}>
                Say so. Holster asks a quick question or two, then finds
                something.
              </p>
            </div>
          </div>
        </section>

        <section className="bg-landing text-landing-foreground">
          <div className={cn(WIDTH, SECTION)}>
            <h2 className={H2}>Or just browse.</h2>
            <p className="mt-4.5 max-w-[34em]">
              One page of rows, drawn from all your services together.
            </p>
            <ul
              className={display(
                "text-[clamp(25px,3.7vw,52px)]",
                "mt-11 flex flex-wrap items-center gap-x-5 gap-y-0.5 sm:gap-x-8.5 sm:gap-y-2",
              )}
            >
              {BROWSE_NAMES.map(({ heading, rowId }) => (
                <li
                  key={heading}
                  className="inline-flex min-h-13.5 items-center gap-2.5 sm:min-h-19.5 sm:gap-5.5"
                >
                  {heading}
                  {rowId ? (
                    <Suspense fallback={null}>
                      <BrowsePoster data={data} rowId={rowId} />
                    </Suspense>
                  ) : null}
                </li>
              ))}
            </ul>
          </div>
        </section>

        <section
          className={cn(
            WIDTH,
            SECTION,
            "grid items-center gap-10 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)] lg:gap-16",
          )}
        >
          <div className="flex flex-col gap-5">
            <h2 className={H2}>Keep track of it all.</h2>
            <p className={MUTED_COPY}>
              Save titles to a watchlist and rate what you&apos;ve seen, with a
              free account.
            </p>
          </div>
          <Suspense fallback={null}>
            <SaveDemo data={data} />
          </Suspense>
        </section>

        <section className="border-t">
          <div
            className={cn(
              WIDTH,
              SECTION,
              "flex flex-wrap items-center justify-between gap-8",
            )}
          >
            <h2 className={H2}>Find something for tonight.</h2>
            <div className="flex flex-col items-start gap-3">
              <CallToAction picks={picks} />
              <p className="text-muted-foreground">
                Already have an account?{" "}
                <Link
                  href="/sign-in"
                  className={cn(
                    "inline-flex h-11 items-center text-foreground underline underline-offset-4",
                    FOCUS,
                  )}
                >
                  Log in
                </Link>
              </p>
            </div>
          </div>
        </section>
      </main>

      <footer className="px-5 pt-3 pb-7 text-center text-[15px] text-muted-foreground">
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
