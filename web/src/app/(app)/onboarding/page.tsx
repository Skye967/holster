import { StreamingPicker } from "@/components/streaming-picker"
import { getSession } from "@/lib/session"

export default async function OnboardingPage() {
  // No needsOnboarding() check here on purpose. A guest arrives from the
  // landing page's "Continue as guest", and a new account from its "Sign up"
  // by way of signed-in/route.ts when services were picked there; either way
  // those picks are in the link, which StreamingPicker reads. An account also
  // arrives from page.tsx, which already resolved this to redirect here, or
  // from signed-in/route.ts when some of a guest's picks failed to carry
  // over. Re-checking would both redo that gateway call (a redundant round
  // trip) and, on any transient error, evict a genuinely-new user via
  // needsOnboarding's fail-open false — worse than letting someone who already
  // subscribed and lands here directly (bookmark, back button) just see the
  // picker again. That includes an existing account that took the landing
  // page's "Sign up" and switched to signing in on Clerk's form, which keeps
  // the link: its picks show as unsaved additions, and nothing it already has
  // is removed.
  const { guestProviders } = await getSession()

  return (
    <div className="p-6">
      <h1 className="text-lg font-semibold tracking-tight">
        What do you subscribe to?
      </h1>
      <p className="mt-1 text-sm text-muted-foreground">
        Pick your streaming services so recommendations only show what you can
        actually watch.
      </p>
      <div className="mt-6">
        <StreamingPicker
          key={guestProviders === null ? "account" : "guest"}
          guestProviders={guestProviders}
          onboarding
        />
      </div>
    </div>
  )
}
