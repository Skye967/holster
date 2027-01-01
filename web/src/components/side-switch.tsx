import { Button } from "@/components/ui/button"

// Switches a page between its sides, one of which is always on.
export function SideSwitch<T extends string>({
  label,
  options,
  value,
  onChange,
}: {
  // What a screen reader calls the group.
  label: string
  options: readonly { value: T; label: string }[]
  value: T
  onChange: (value: T) => void
}) {
  return (
    <div
      role="group"
      aria-label={label}
      className="inline-flex gap-1 rounded-lg border p-1"
    >
      {options.map((option) => (
        <Button
          key={option.value}
          variant={option.value === value ? "default" : "ghost"}
          // No glow under the side that's on: it would spill past the
          // switch's border.
          className="h-11 shadow-none sm:h-8"
          aria-pressed={option.value === value}
          onClick={() => onChange(option.value)}
        >
          {option.label}
        </Button>
      ))}
    </div>
  )
}
