import Link from "next/link"

import { Button } from "@/components/ui/button"

// Next's own 404 page follows the system's light or dark setting, not the
// app's, so it would be white for someone in light mode.
export default function NotFound() {
  return (
    <main className="flex flex-1 flex-col items-center justify-center gap-5 p-6 text-center">
      <h1>Page not found</h1>
      <p className="text-muted-foreground">
        There&apos;s nothing at this address.
      </p>
      <Button
        render={<Link href="/" />}
        nativeButton={false}
        className="h-11 px-5"
      >
        Go to Holster
      </Button>
    </main>
  )
}
