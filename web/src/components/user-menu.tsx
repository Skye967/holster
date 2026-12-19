"use client"

import { useClerk, useUser } from "@clerk/nextjs"
import { ChevronsUpDown, Info, LogOut } from "lucide-react"
import Link from "next/link"

import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuGroup,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu"
import {
  SidebarMenu,
  SidebarMenuButton,
  SidebarMenuItem,
} from "@/components/ui/sidebar"
import { Skeleton } from "@/components/ui/skeleton"
import { useCloseSidebar } from "@/hooks/use-close-sidebar"

export function UserMenu() {
  const { isLoaded, user } = useUser()
  const { signOut } = useClerk()
  const closeSidebar = useCloseSidebar()

  if (!isLoaded || !user) {
    return (
      <SidebarMenu>
        <SidebarMenuItem>
          {/* SidebarMenuSkeleton randomises its width, which breaks hydration. */}
          <Skeleton className="h-12 w-full" />
        </SidebarMenuItem>
      </SidebarMenu>
    )
  }

  const email = user.primaryEmailAddress?.emailAddress
  // Clerk allows an account with no name set — fall back to the email.
  const name = user.fullName ?? email ?? "Account"

  return (
    <SidebarMenu>
      <SidebarMenuItem>
        <DropdownMenu>
          <DropdownMenuTrigger
            render={
              <SidebarMenuButton size="lg">
                <span className="truncate">{name}</span>
                <ChevronsUpDown className="ml-auto" />
              </SidebarMenuButton>
            }
          />
          <DropdownMenuContent side="top" align="start" className="min-w-56">
            <DropdownMenuGroup>
              <DropdownMenuLabel className="text-foreground">
                <span className="block truncate">{name}</span>
                {email ? (
                  <span className="block truncate font-normal text-muted-foreground">
                    {email}
                  </span>
                ) : null}
              </DropdownMenuLabel>
              <DropdownMenuSeparator />
              <DropdownMenuItem
                render={<Link href="/credits" onNavigate={closeSidebar} />}
              >
                <Info />
                Credits
              </DropdownMenuItem>
              {/* /signed-out, not "/": the guest cookie is httpOnly, so only a
                  route handler can clear it on the way out. */}
              <DropdownMenuItem
                onClick={() => signOut({ redirectUrl: "/signed-out" })}
              >
                <LogOut />
                Sign out
              </DropdownMenuItem>
            </DropdownMenuGroup>
          </DropdownMenuContent>
        </DropdownMenu>
      </SidebarMenuItem>
    </SidebarMenu>
  )
}
