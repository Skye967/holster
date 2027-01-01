import { TriangleAlert } from "lucide-react"

import { cn } from "@/lib/utils"

// An error line: --destructive's red with a warning icon, since orange links
// look much like red text alone. The size comes from className; the icon
// follows it.
export function ErrorMessage({
  className,
  children,
  ...props
}: React.ComponentProps<"p">) {
  return (
    <p
      className={cn(
        "flex items-start gap-1.5 font-medium text-destructive",
        className,
      )}
      {...props}
    >
      <TriangleAlert
        aria-hidden
        className="mt-[0.15em] size-[1.15em] shrink-0"
      />
      <span>{children}</span>
    </p>
  )
}
