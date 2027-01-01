import Image from "next/image"

import { Button } from "@/components/ui/button"
import {
  DialogClose,
  DialogContent,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog"
import { DrawerContent } from "@/components/ui/drawer"
import { cn } from "@/lib/utils"

// A window's title, shared with all-results-dialog.tsx's own header.
export const WINDOW_TITLE_CLASS =
  "line-clamp-2 text-2xl leading-tight sm:text-[28px]"

// The popup "See all" and "View all results" share, full-screen below sm.
// className must give a height from sm up: a fixed one, not a max, so the
// dialog doesn't jump when skeletons turn into content.
//
// Apart from BrowseDialogLayout so that the component between the two, which
// holds the dialog's state, is mounted only while it is open (base-ui unmounts
// a closed popup's contents). finalFocus is base-ui's: where focus goes on
// close, the trigger by default.
export function BrowseDialogContent({
  className,
  finalFocus,
  children,
}: {
  className: string
  finalFocus?: React.ComponentProps<typeof DialogContent>["finalFocus"]
  children: React.ReactNode
}) {
  return (
    // The after: layer dims this popup while a dialog opened from inside it is
    // up, since base-ui draws no backdrop for a nested one.
    <DialogContent
      showCloseButton={false}
      finalFocus={finalFocus}
      className={cn(
        "flex h-dvh max-w-none flex-col gap-0 overflow-hidden rounded-none p-0 after:pointer-events-none after:absolute after:inset-0 after:bg-black/40 after:opacity-0 after:transition-opacity data-nested-dialog-open:after:opacity-100 sm:rounded-xl",
        className,
      )}
    >
      {children}
    </DialogContent>
  )
}

// A title's details window, the same from every card that opens one, inside a
// Drawer root. Below sm a sheet over 90% of the screen that a swipe down
// closes; from sm up a centered window with a fixed height, for the same
// reason as BrowseDialogContent's. A swipe works there too, on a touch
// screen, so the window's closing style starts from where the swipe left it
// (--drawer-swipe-movement-y, 0 when nothing was swiped) rather than jumping
// back to the center. Opened on top of "See all" or "View all
// results", base-ui draws no backdrop for it, and that popup's after: layer
// dims instead.
export function TitleWindowContent({
  children,
  ref,
}: {
  children: React.ReactNode
  ref?: React.Ref<HTMLDivElement>
}) {
  return (
    <DrawerContent
      ref={ref}
      viewportClassName="items-end justify-center sm:items-center sm:p-4"
      className="flex h-[90dvh] w-full [transform:translateY(var(--drawer-swipe-movement-y))] flex-col overflow-hidden rounded-t-xl ring-1 ring-foreground/10 transition-[transform,opacity] duration-300 ease-[cubic-bezier(0.32,0.72,0,1)] data-ending-style:[transform:translateY(100%)] data-starting-style:[transform:translateY(100%)] data-swiping:duration-0 data-swiping:select-none sm:h-[min(40rem,90vh)] sm:max-w-3xl sm:rounded-xl sm:data-ending-style:[transform:translateY(var(--drawer-swipe-movement-y))_scale(0.95)] sm:data-ending-style:opacity-0 sm:data-starting-style:[transform:scale(0.95)] sm:data-starting-style:opacity-0"
    >
      {children}
    </DrawerContent>
  )
}

// A title, a body that scrolls, and a footer. Close is in the footer because
// the top of a phone's screen is out of a thumb's reach, and first there so
// that in "See all", whose body is skeletons when it opens, it and not a pager
// button gets the focus when a mouse or keyboard opens the dialog; on touch
// base-ui focuses the popup itself. The details window is a Drawer, which
// focuses its popup on every input, so its first Tab reaches the window's
// first button.
//
// tint, a title's poster, colors the header: a blurred copy of it, asked for
// at TitleWindowFrame's size so it is the same file. Only the header, and at
// 35%: over a white poster the white title keeps about 5.4:1, where the gray
// text in the body would fall below 4.5:1.
export function BrowseDialogLayout({
  title,
  tint,
  bodyRef,
  footer,
  children,
}: {
  title: string
  tint?: string | null
  // Lets the caller scroll the body, and move focus to it before a focused
  // button inside it unmounts, which could otherwise drop focus to the page.
  bodyRef: React.Ref<HTMLDivElement>
  footer?: React.ReactNode
  children: React.ReactNode
}) {
  return (
    <>
      <DialogHeader className="relative isolate overflow-hidden border-b p-4">
        {tint && (
          <Image
            src={tint}
            alt=""
            aria-hidden
            width={256}
            height={384}
            className="absolute inset-0 -z-10 size-full scale-120 object-cover opacity-35 blur-[44px] saturate-140"
          />
        )}
        <DialogTitle className={WINDOW_TITLE_CLASS}>{title}</DialogTitle>
      </DialogHeader>
      <div
        ref={bodyRef}
        tabIndex={-1}
        className="min-h-0 flex-1 overflow-y-auto p-4 outline-none focus-visible:ring-3 focus-visible:ring-ring/50 focus-visible:ring-inset"
      >
        {children}
      </div>
      <div className="flex items-center justify-between gap-2 border-t p-4">
        <DialogClose
          render={<Button variant="outline" className="h-11 sm:h-8" />}
        >
          Close
        </DialogClose>
        {footer}
      </div>
    </>
  )
}
