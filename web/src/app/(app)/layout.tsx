import { cookies } from "next/headers"

import { AppSidebar } from "@/components/app-sidebar"
import { SearchLink } from "@/components/search-link"
import {
  SidebarInset,
  SidebarProvider,
  SidebarTrigger,
} from "@/components/ui/sidebar"
import { getSession } from "@/lib/session"

// Guest-visible by default, on purpose: the shell touches no user data, and
// each page that reads user-scoped data decides for itself. The gateway is the
// boundary. Why: ARCHITECTURE.md's "Sign-in is optional".
export default async function AppLayout({ children }: LayoutProps<"/">) {
  const { userId } = await getSession()

  // SidebarProvider writes this cookie on toggle — read it back so a collapsed
  // sidebar survives a reload.
  const cookieStore = await cookies()
  const defaultOpen = cookieStore.get("sidebar_state")?.value !== "false"

  // shrink-0: where the browser lacks scrollbar-gutter and shows scrollbars,
  // Base UI's scroll lock makes <body>, a flex column, one screen tall while a
  // window is open. This would shrink to match, and the sticky bar would
  // scroll away with it.
  return (
    <SidebarProvider defaultOpen={defaultOpen} className="shrink-0">
      <AppSidebar guest={!userId} />
      {/* min-w-0: beside the desktop sidebar, a row of cards wider than the
          space left (the browse page's) would otherwise hold this flex item
          at the full width of the window, and the whole page would scroll
          sideways by the sidebar's width. */}
      {/* bg-transparent lets globals.css's glow on <body> show through. */}
      <SidebarInset className="min-w-0 bg-transparent">
        {/* z-5: above the page's own content, below the desktop menu (z-10)
            and every window (z-50). Mostly opaque: the orange icons keep
            their contrast with a bright poster scrolled under the bar. */}
        <header className="sticky top-0 z-5 flex h-(--app-bar-height) shrink-0 items-center gap-2 border-b bg-background/85 px-4 backdrop-blur-md">
          <SidebarTrigger />
          <SearchLink />
        </header>
        {/* overflow-x-clip: a row's cards waiting to slide in (card-row.tsx)
            sit past its right edge. clip, not hidden, makes no scroll
            container, so nothing sticky inside is affected. */}
        <div className="flex-1 overflow-x-clip">{children}</div>
      </SidebarInset>
    </SidebarProvider>
  )
}
