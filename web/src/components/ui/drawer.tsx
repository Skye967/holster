"use client"

import { Drawer as DrawerPrimitive } from "@base-ui/react/drawer"

import { cn } from "@/lib/utils"

// base-ui's Drawer: a Dialog that can also be swiped away. Its Close and Title
// are Dialog's own, so DialogClose and DialogTitle work inside it.

function Drawer({ ...props }: DrawerPrimitive.Root.Props) {
  return <DrawerPrimitive.Root data-slot="drawer" {...props} />
}

function DrawerTrigger({ ...props }: DrawerPrimitive.Trigger.Props) {
  return <DrawerPrimitive.Trigger data-slot="drawer-trigger" {...props} />
}

// A swipe moves the popup only inside a Viewport, and writes an inline
// transform on it while it does, so the popup must be placed by the
// Viewport's flex layout rather than by a translate of its own. Content lets
// a mouse drag select text instead of swiping.
function DrawerContent({
  className,
  viewportClassName,
  children,
  ref,
}: {
  className?: string
  viewportClassName?: string
  children: React.ReactNode
  // The window itself, the element that holds focus while it is open.
  ref?: React.Ref<HTMLDivElement>
}) {
  return (
    <DrawerPrimitive.Portal>
      {/* The same dim as BrowseDialogContent's after: layer, which stands in
          for this backdrop when the window opens from "See all" or "View
          all results" (base-ui draws none for a nested one), so the window
          looks the same from every page. */}
      <DrawerPrimitive.Backdrop
        data-slot="drawer-overlay"
        className="fixed inset-0 z-50 bg-black/40 transition-opacity duration-300 data-ending-style:opacity-0 data-starting-style:opacity-0"
      />
      <DrawerPrimitive.Viewport
        data-slot="drawer-viewport"
        className={cn("fixed inset-0 z-50 flex", viewportClassName)}
      >
        <DrawerPrimitive.Popup
          ref={ref}
          data-slot="drawer-content"
          className={cn(
            "bg-popover text-sm text-popover-foreground outline-none",
            className,
          )}
        >
          <DrawerPrimitive.Content className="flex min-h-0 flex-1 flex-col">
            {children}
          </DrawerPrimitive.Content>
        </DrawerPrimitive.Popup>
      </DrawerPrimitive.Viewport>
    </DrawerPrimitive.Portal>
  )
}

export { Drawer, DrawerContent, DrawerTrigger }
