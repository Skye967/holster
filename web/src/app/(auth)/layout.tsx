import Link from "next/link"
import { connection } from "next/server"
import { Suspense } from "react"

import { PosterWall } from "@/components/landing"
import { getLandingData } from "@/lib/landing"

// Sign-in and sign-up: the Holster name and Clerk's form, beside the landing
// page's poster wall from lg and under a strip of it below. The form never
// waits: the wall waits on getLandingData in its own boundary, and that never
// rejects; with no posters the wall renders nothing and the glow on <body>
// shows. The strip keeps its height either way, so the form doesn't move
// when the posters arrive.
//
// connection() because a page prerendered at build would fetch the posters
// then.
export default async function AuthLayout({ children }: LayoutProps<"/">) {
  await connection()
  return (
    <div className="grid flex-1 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.1fr)]">
      <div className="h-68 overflow-hidden mask-b-from-40% lg:sticky lg:top-0 lg:order-2 lg:flex lg:h-dvh lg:justify-center lg:mask-none">
        <Suspense fallback={null}>
          <PosterWall data={getLandingData()} picks={[]} />
        </Suspense>
      </div>
      <main className="flex flex-col items-center gap-7 px-5 pb-10 lg:justify-center lg:py-10">
        <Link
          href="/"
          className="flex min-h-11 items-center font-heading text-3xl font-extrabold tracking-tight font-stretch-expanded"
        >
          Holster
        </Link>
        {children}
      </main>
    </div>
  )
}
