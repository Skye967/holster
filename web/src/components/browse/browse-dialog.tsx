import { Button } from "@/components/ui/button"
import {
  DialogClose,
  DialogContent,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog"
import { cn } from "@/lib/utils"

// The popup both browse dialogs share, full-screen below sm. className must
// give a height from sm up: a fixed one, not a max, so the dialog doesn't jump
// when skeletons turn into content.
//
// Apart from BrowseDialogLayout so that the component between the two, which
// holds the dialog's state, is mounted only while it is open (base-ui unmounts
// a closed popup's contents).
export function BrowseDialogContent({
  className,
  children,
}: {
  className: string
  children: React.ReactNode
}) {
  return (
    // The after: layer dims this popup while a dialog opened from inside it is
    // up, since base-ui draws no backdrop for a nested one.
    <DialogContent
      showCloseButton={false}
      className={cn(
        "flex h-dvh max-w-none flex-col gap-0 overflow-hidden rounded-none p-0 after:pointer-events-none after:absolute after:inset-0 after:bg-black/40 after:opacity-0 after:transition-opacity data-nested-dialog-open:after:opacity-100 sm:rounded-xl",
        className,
      )}
    >
      {children}
    </DialogContent>
  )
}

// A title, a body that scrolls, and a footer. Close is in the footer because
// the top of a phone's screen is out of a thumb's reach, and first there so
// that it, and not a pager button, gets the focus when a mouse or keyboard opens
// the dialog; on touch base-ui focuses the popup itself.
export function BrowseDialogLayout({
  title,
  bodyRef,
  footer,
  children,
}: {
  title: string
  // Lets the caller scroll the body, and move focus to it before a focused
  // button inside it unmounts, which could otherwise drop focus to the page.
  bodyRef: React.Ref<HTMLDivElement>
  footer?: React.ReactNode
  children: React.ReactNode
}) {
  return (
    <>
      <DialogHeader className="border-b p-4">
        <DialogTitle className="line-clamp-2 leading-snug">{title}</DialogTitle>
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
