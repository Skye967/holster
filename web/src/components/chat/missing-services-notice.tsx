import Link from "next/link"

import { signInHref } from "@/lib/guest"

const LINK_CLASS = "text-primary underline underline-offset-4"

// Shown in place of a page that needs streaming services when the caller has
// none. In chat that is accounts only (chat/layout.tsx says why); on the browse
// page it is guests too. title is the page's own heading.
//
// guestReturnTo is set for a guest: the page that signing in comes back to. A
// guest may have services on an account it is signed out of, or have cleared
// its own picks, so that text doesn't claim none were ever picked.
export function MissingServicesNotice({
  title,
  guestReturnTo,
}: {
  title: string
  guestReturnTo?: string
}) {
  return (
    <div className="p-6">
      <h1 className="text-lg font-semibold tracking-tight">{title}</h1>
      <p className="mt-1 text-sm text-muted-foreground">
        {guestReturnTo ? (
          <>
            <Link href="/services" className={LINK_CLASS}>
              Pick your services
            </Link>
            , or{" "}
            <Link href={signInHref(guestReturnTo)} className={LINK_CLASS}>
              sign in
            </Link>
            .
          </>
        ) : (
          <>
            You haven&apos;t picked any streaming services yet —{" "}
            <Link href="/services" className={LINK_CLASS}>
              add some in Services
            </Link>{" "}
            to get useful recommendations here.
          </>
        )}
      </p>
    </div>
  )
}
