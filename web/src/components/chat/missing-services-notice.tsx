import Link from "next/link"

// Shown in place of a page that needs streaming services when the caller has
// none. In chat that is accounts only (chat/layout.tsx says why); on the browse
// page it is guests too. title is the page's own heading.
export function MissingServicesNotice({ title }: { title: string }) {
  return (
    <div className="p-6">
      <h1 className="text-lg font-semibold tracking-tight">{title}</h1>
      <p className="mt-1 text-sm text-muted-foreground">
        You haven&apos;t picked any streaming services yet —{" "}
        <Link
          href="/connections"
          className="text-primary underline underline-offset-4"
        >
          add some in Connections
        </Link>{" "}
        to get useful recommendations here.
      </p>
    </div>
  )
}
