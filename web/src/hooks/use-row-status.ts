import { useCallback, useState } from "react"

export interface RowStatus {
  pending: boolean
  error?: string
}

// The per-row {pending, error?} status map shared by app-sidebar.tsx's delete,
// use-watchlist-writes.ts's remove/judge and use-verdicts.ts's verdict write.
export function useRowStatus() {
  const [status, setStatus] = useState<Record<string, RowStatus>>({})

  const setPending = useCallback((key: string) => {
    setStatus((prev) => ({ ...prev, [key]: { pending: true } }))
  }, [])

  const setSuccess = useCallback((key: string) => {
    setStatus((prev) => ({ ...prev, [key]: { pending: false } }))
  }, [])

  const setFailure = useCallback((key: string, error: string) => {
    setStatus((prev) => ({ ...prev, [key]: { pending: false, error } }))
  }, [])

  // Forgets a row's status, as if nothing had been tried.
  const clear = useCallback((key: string) => {
    setStatus((prev) => {
      if (!(key in prev)) return prev
      const next = { ...prev }
      delete next[key]
      return next
    })
  }, [])

  return { status, setPending, setSuccess, setFailure, clear }
}
