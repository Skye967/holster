"use client"

import { Search } from "lucide-react"
import Link from "next/link"
import { usePathname } from "next/navigation"

import { buttonVariants } from "@/components/ui/button"
import { cn } from "@/lib/utils"

// Not shown in chat, which is where it leads, or during setup, before there
// are services to search. It leaves the menu as it was, so unlike the menu's
// own links it does not call useCloseSidebar.
export function SearchLink() {
  const pathname = usePathname()
  if (pathname.startsWith("/chat") || pathname === "/onboarding") return null

  return (
    <Link
      href="/chat"
      className={cn(
        buttonVariants({ variant: "ghost", size: "lg" }),
        "ml-auto h-11 sm:h-9",
      )}
    >
      <Search />
      Search
    </Link>
  )
}
