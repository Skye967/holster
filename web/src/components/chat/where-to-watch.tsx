import { ArrowUpRight } from "lucide-react"
import Image from "next/image"

import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuLinkItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu"

import type { AgentPick, AgentProvider } from "@/lib/chat-socket"
import { serviceLinks } from "@/lib/service-links"
import {
  CARD_LOGO_LIMIT,
  POSTER_LOGO_LIMIT,
  whereToWatch,
} from "@/lib/title-facts"
import { cn } from "@/lib/utils"

const UNKNOWN_TEXT = "Availability unknown right now"
const NONE_TEXT = "Not on your services"
const UNNAMED_TEXT = "Streaming service"

// A service's logo, a 24px rounded square, in both the card and the details
// window, so a logo the card already loaded costs the window no request.
// `small` draws it at 20px for the watchlist's cards, from the same 24px
// image for the same reason.
// Alone, the name is the logo's alt text, for screen readers, and its title,
// shown on hover; a service with no logo shows its name instead, shortened
// to fit the card with the whole name on hover. `named` puts the name beside
// the logo, which then reads as decoration. The agent keeps a streaming
// service TMDB gave no name, rather than read as on none of the user's
// services, so a blank name falls back to UNNAMED_TEXT.
function ProviderLogo({
  provider,
  named = false,
  small = false,
}: {
  provider: AgentProvider
  named?: boolean
  small?: boolean
}) {
  const name = provider.provider_name.trim() || UNNAMED_TEXT
  const logo = provider.logo_url ? (
    <Image
      src={provider.logo_url}
      alt={named ? "" : name}
      title={named ? undefined : name}
      width={24}
      height={24}
      className={cn(
        "shrink-0 object-cover",
        small ? "size-5 rounded-sm" : "size-6 rounded-md",
      )}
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
        className={cn(
          "block min-w-0 truncate bg-muted text-xs",
          small
            ? "h-5 rounded-sm px-1 leading-5"
            : "h-6 rounded-md px-1.5 leading-6",
        )}
      >
        {name}
      </span>
    )
  )
}

// The logos of the services a title streams on, then "+2" for the rest: a
// chat card's list items, or a watchlist card's spans, since that card is a
// button, which holds only inline content.
function StreamingLogos({
  shown,
  more,
  small = false,
  item: Item,
}: {
  shown: AgentProvider[]
  more: number
  small?: boolean
  item: "li" | "span"
}) {
  return (
    <>
      {/* Keys carry the position: nothing dedupes the streaming list, and
          TMDB doesn't promise a service appears once. */}
      {shown.map((p, i) => (
        <Item key={`${p.provider_id}-${i}`} className="min-w-0">
          <ProviderLogo provider={p} small={small} />
        </Item>
      ))}
      {more > 0 && (
        <Item className="shrink-0 text-xs text-muted-foreground">
          <span aria-hidden>+{more}</span>
          <span className="sr-only">and {more} more</span>
        </Item>
      )}
    </>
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
        <div className={cn(text, "gap-1.5")}>
          <span className="shrink-0">Rent or buy</span>
          {where.stores.map((p, i) => (
            <ProviderLogo key={`${p.provider_id}-${i}`} provider={p} />
          ))}
        </div>
      )
    case "streaming":
      return (
        <ul
          aria-label="On your services"
          className="flex h-6 items-center gap-1.5"
        >
          <StreamingLogos shown={where.shown} more={where.more} item="li" />
        </ul>
      )
  }
}

// The space PosterWhereToWatch takes, which WatchlistCardSkeleton keeps blank
// so a placeholder is as tall as a card.
export const POSTER_LOGO_ROW_CLASS = "mt-1.5 h-5"

// A watchlist card's bottom row, inside the card's button: logos of the
// user's services the title streams on, up to POSTER_LOGO_LIMIT, then "+2".
// Spans, not a list, since a button holds only inline content. Blank for any
// other answer, which the details window spells out, but always the logos'
// height, so the cards in a row stay one height. The logos are read as part of the card button's
// name, so a hidden "On your services:" says what they are.
export function PosterWhereToWatch({ pick }: { pick: AgentPick }) {
  const where = whereToWatch(pick, POSTER_LOGO_LIMIT)
  return (
    <span
      className={cn(
        POSTER_LOGO_ROW_CLASS,
        "flex min-w-0 items-center gap-1 overflow-hidden",
      )}
    >
      {where.kind === "streaming" && (
        <>
          <span className="sr-only">On your services:</span>
          <StreamingLogos
            shown={where.shown}
            more={where.more}
            small
            item="span"
          />
        </>
      )}
    </span>
  )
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

// A details window heading that opens the listed services, in a new tab:
// a bubble with a link per service, so a tap on the heading only offers to
// leave, and the logos below it are only pictures. Plain text when none of
// the services are on SERVICES. The bubble is wider than the heading, so it
// sizes to its lines, and base-ui flips it above the heading when there is
// no room below. Each line is a real link the user taps, not a script that
// opens one, which a phone may keep in the browser rather than hand to the
// service's app.
function OpenServices({
  label,
  plainLabel,
  providers,
}: {
  label: string
  plainLabel: string
  providers: AgentProvider[]
}) {
  const links = serviceLinks(providers)
  const text = "text-sm text-muted-foreground"
  if (links.length === 0) return <p className={text}>{plainLabel}</p>
  return (
    <DropdownMenu>
      <DropdownMenuTrigger
        className={cn(
          text,
          "-my-3 flex w-fit items-center gap-1 rounded-md py-3 underline underline-offset-4 outline-none hover:text-foreground focus-visible:ring-3 focus-visible:ring-ring/50 data-popup-open:text-foreground sm:-my-1 sm:py-1",
        )}
      >
        {label}
        <ArrowUpRight className="size-3.5" aria-hidden />
      </DropdownMenuTrigger>
      <DropdownMenuContent className="w-auto">
        {links.map((link) => (
          <DropdownMenuLinkItem
            key={link.url}
            href={link.url}
            target="_blank"
            rel="noopener noreferrer"
            closeOnClick
            className="min-h-11 cursor-pointer px-2.5 sm:min-h-8"
          >
            Open {link.name}
            <ArrowUpRight className="size-3.5" aria-hidden />
          </DropdownMenuLinkItem>
        ))}
      </DropdownMenuContent>
    </DropdownMenu>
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
        <div className="space-y-2">
          <OpenServices
            label="Rent or buy"
            plainLabel="Rent or buy"
            providers={where.stores}
          />
          <NamedProviders providers={where.stores} />
        </div>
      )
    case "streaming":
      return (
        <div className="space-y-2">
          <OpenServices
            label="Open in your services"
            plainLabel="On your services"
            providers={where.shown}
          />
          <NamedProviders providers={where.shown} />
        </div>
      )
  }
}
