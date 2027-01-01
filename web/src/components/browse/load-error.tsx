import { ErrorMessage } from "@/components/error-message"
import { Button } from "@/components/ui/button"

// onRetry should move focus somewhere that stays first: pressing the button
// takes this off the page, which could drop focus with it.
export function LoadError({
  text,
  onRetry,
}: {
  text: string
  onRetry: () => void
}) {
  return (
    <div className="flex flex-wrap items-center gap-2">
      <ErrorMessage role="alert" className="text-sm">
        {text}
      </ErrorMessage>
      <Button
        variant="outline"
        size="sm"
        className="h-11 sm:h-7"
        onClick={onRetry}
      >
        Try again
      </Button>
    </div>
  )
}
