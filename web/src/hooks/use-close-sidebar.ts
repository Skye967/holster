import { useSidebar } from "@/components/ui/sidebar"

// On desktop this goes through setOpen, which writes the sidebar_state cookie
// (app)/layout.tsx reads back, so the closed menu survives a reload.
//
// Every Link in AppSidebar and UserMenu passes this as onNavigate, and the
// "New chat" button calls it before router.push. A link added without it
// leaves the menu open over the new page.
export function useCloseSidebar() {
  const { isMobile, setOpen, setOpenMobile } = useSidebar()
  return () => (isMobile ? setOpenMobile(false) : setOpen(false))
}
