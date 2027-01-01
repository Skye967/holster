import { SignUp } from "@clerk/nextjs"

// See sign-in/page.tsx — same landing, same reason.
export default function SignUpPage() {
  return <SignUp fallbackRedirectUrl="/signed-in" />
}
