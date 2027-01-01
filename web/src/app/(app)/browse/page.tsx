import { cookies } from "next/headers"

import { BrowseView } from "@/components/browse/browse-view"
import { MissingServicesNotice } from "@/components/chat/missing-services-notice"
import { SIDE_COOKIE, SIDE_PARAM, browseHref, parseSide } from "@/lib/rows"
import { getSession } from "@/lib/session"
import { needsOnboarding } from "@/lib/subscriptions"

export default async function BrowsePage({
  searchParams,
}: PageProps<"/browse">) {
  const session = await getSession()
  // Guests too, unlike chat/layout.tsx: chat can answer a guest with no
  // services, but here every row would come back empty.
  if (await needsOnboarding(session)) {
    const linkedSide = parseSide((await searchParams)[SIDE_PARAM])
    const returnTo = linkedSide ? browseHref(linkedSide) : "/browse"
    return (
      <MissingServicesNotice
        title="Browse"
        guestReturnTo={session.userId ? undefined : returnTo}
      />
    )
  }

  // Read here so the page is drawn on the right side from the start.
  const rememberedSide = parseSide((await cookies()).get(SIDE_COOKIE)?.value)

  return (
    <div className="p-6">
      <h1>Browse</h1>
      <p className="mt-1 text-sm text-muted-foreground">
        Movies and shows on your streaming services.
      </p>
      <div className="mt-6">
        {/* Keyed by caller, so signing in or out, or a guest's new services,
            starts the rows over. */}
        <BrowseView
          key={session.userId ?? session.guestProviders?.join()}
          guestProviders={session.guestProviders}
          rememberedSide={rememberedSide ?? "mix"}
        />
      </div>
    </div>
  )
}
