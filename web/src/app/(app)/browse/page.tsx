import { BrowseView } from "@/components/browse/browse-view"
import { MissingServicesNotice } from "@/components/chat/missing-services-notice"
import { getSession } from "@/lib/session"
import { needsOnboarding } from "@/lib/subscriptions"

export default async function BrowsePage() {
  const session = await getSession()
  // Guests too, unlike chat/layout.tsx: chat can answer a guest with no
  // services, but here every row would come back empty.
  if (await needsOnboarding(session)) {
    return (
      <MissingServicesNotice
        title="Browse"
        guestReturnTo={session.userId ? undefined : "/browse"}
      />
    )
  }

  return (
    <div className="p-6">
      <h1 className="text-lg font-semibold tracking-tight">Browse</h1>
      <p className="mt-1 text-sm text-muted-foreground">
        Movies and shows on your streaming services.
      </p>
      <div className="mt-6">
        {/* Keyed by caller, so signing in or out, or a guest's new services,
            starts the rows over. */}
        <BrowseView
          key={session.userId ?? session.guestProviders?.join()}
          guestProviders={session.guestProviders}
        />
      </div>
    </div>
  )
}
