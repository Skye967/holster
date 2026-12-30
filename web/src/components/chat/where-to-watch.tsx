import Image from "next/image"

import type { AgentPick, AgentProvider } from "@/lib/chat-socket"
import { CARD_LOGO_LIMIT, whereToWatch } from "@/lib/title-facts"
import { cn } from "@/lib/utils"

const UNKNOWN_TEXT = "Availability unknown right now"
const NONE_TEXT = "Not on your services"
const UNNAMED_TEXT = "Streaming service"

// A service's logo, a 24px rounded square, in both the card and the details
// window, so a logo the card already loaded costs the window no request.
// Alone, the name is the logo's alt text, for screen readers, and its title,
// shown on hover; a service with no logo shows its name instead, shortened
// to fit the card with the whole name on hover. `named` puts the name beside
// the logo, which then reads as decoration. The agent keeps a streaming
// service TMDB gave no name, rather than read as on none of the user's
// services, so a blank name falls back to UNNAMED_TEXT.
function ProviderLogo({
  provider,
  named = false,
}: {
  provider: AgentProvider
  named?: boolean
}) {
  const name = provider.provider_name.trim() || UNNAMED_TEXT
  const logo = provider.logo_url ? (
    <Image
      src={provider.logo_url}
      alt={named ? "" : name}
      title={named ? undefined : name}
      width={24}
      height={24}
      className="size-6 shrink-0 rounded-md object-cover"
    />
  ) : null
  if (named) {
    return (
      <span className="flex items-center gap-2">
        {logo}
        <span className="text-sm">{name}</span>
      </span>
    )
  }
  return (
    logo ?? (
      <span
        title={name}
        className="block h-6 min-w-0 truncate rounded-md bg-muted px-1.5 text-xs leading-6"
      >
        {name}
      </span>
    )
  )
}

// No price anywhere: TMDB's watch-provider data says where a title can be
// rented, never for how much. One link for the words and every store, all to
// the same watch page, so it is one stop for a screen reader and one target
// for a thumb rather than a row of 24px ones. Plain when TMDB gave no usable
// page.
function RentLink({
  watchLink,
  className,
  children,
}: {
  watchLink: string | null
  className: string
  children: React.ReactNode
}) {
  if (!watchLink) return <div className={className}>{children}</div>
  return (
    <a
      href={watchLink}
      target="_blank"
      rel="noopener noreferrer"
      className={cn(
        className,
        "rounded-md underline-offset-4 outline-none hover:underline focus-visible:ring-3 focus-visible:ring-ring/50",
      )}
    >
      {children}
    </a>
  )
}

// A chat card's bottom row: logos alone, up to CARD_LOGO_LIMIT, then "+2".
// At least the logos' height, so a row of cards lines up whichever line each
// one shows, and on one line: a logo-less name chip shrinks rather than
// pushing the rest past the card's edge.
export function CardWhereToWatch({ pick }: { pick: AgentPick }) {
  const where = whereToWatch(pick, CARD_LOGO_LIMIT)
  const text = "flex min-h-6 items-center text-xs text-muted-foreground"
  switch (where.kind) {
    case "unknown":
      return <p className={text}>{UNKNOWN_TEXT}</p>
    case "none":
      return <p className={text}>{NONE_TEXT}</p>
    case "rent":
      return (
        <RentLink
          watchLink={pick.watch_link}
          className={cn(text, "-my-2.5 w-fit max-w-full gap-1.5 py-2.5")}
        >
          <span className="shrink-0">Rent or buy</span>
          {where.stores.map((p, i) => (
            <ProviderLogo key={`${p.provider_id}-${i}`} provider={p} />
          ))}
        </RentLink>
      )
    case "streaming":
      return (
        <ul
          aria-label="On your services"
          className="flex h-6 items-center gap-1.5"
        >
          {/* Keys carry the position: nothing dedupes the streaming list,
              and TMDB doesn't promise a service appears once. */}
          {where.shown.map((p, i) => (
            <li key={`${p.provider_id}-${i}`} className="min-w-0">
              <ProviderLogo provider={p} />
            </li>
          ))}
          {where.more > 0 && (
            <li className="shrink-0 text-xs text-muted-foreground">
              <span aria-hidden>+{where.more}</span>
              <span className="sr-only">and {where.more} more</span>
            </li>
          )}
        </ul>
      )
  }
}

function NamedProviders({ providers }: { providers: AgentProvider[] }) {
  return (
    <ul className="flex flex-wrap gap-x-4 gap-y-2">
      {providers.map((p, i) => (
        <li key={`${p.provider_id}-${i}`}>
          <ProviderLogo provider={p} named />
        </li>
      ))}
    </ul>
  )
}

// The details window's version: every service, each logo with its name.
export function WindowWhereToWatch({ pick }: { pick: AgentPick }) {
  const where = whereToWatch(pick)
  const text = "text-sm text-muted-foreground"
  switch (where.kind) {
    case "unknown":
      return <p className={text}>{UNKNOWN_TEXT}</p>
    case "none":
      return <p className={text}>{NONE_TEXT}</p>
    case "rent":
      return (
        <RentLink
          watchLink={pick.watch_link}
          className="-m-1 block space-y-2 p-1"
        >
          <span className={cn(text, "block")}>Rent or buy</span>
          <NamedProviders providers={where.stores} />
        </RentLink>
      )
    case "streaming":
      return (
        <div className="space-y-2">
          <p className={text}>On your services</p>
          <NamedProviders providers={where.shown} />
        </div>
      )
  }
}
