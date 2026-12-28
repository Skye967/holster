import type { Metadata } from "next"
import { redirect } from "next/navigation"

import { Landing } from "@/components/landing"
import { getLandingData } from "@/lib/landing"
import { PITCH } from "@/lib/landing-content"
import { getSession } from "@/lib/session"
import { needsOnboarding } from "@/lib/subscriptions"

export const metadata: Metadata = { description: PITCH }

// The landing page is for someone signed out with no services picked. Anyone
// else goes on into the app: a guest with picks, or an account, to /browse, or
// to /onboarding while it has no services.
export default async function Home() {
  const session = await getSession()
  const { guestProviders } = session
  if (guestProviders === null || guestProviders.length > 0) {
    redirect((await needsOnboarding(session)) ? "/onboarding" : "/browse")
  }

  // Not awaited: the words and buttons stream at once, and only the posters
  // wait on a slow or stopped gateway.
  return <Landing data={getLandingData()} />
}
