"use client"

import { useAuth } from "@clerk/nextjs"
import { LoaderCircle, Send } from "lucide-react"
import Link from "next/link"
import { usePathname } from "next/navigation"
import { useCallback, useEffect, useId, useRef, useState } from "react"

import { AllResultsDialog } from "@/components/chat/all-results-dialog"
import { useChatSession } from "@/components/chat/chat-session-provider"
import { TitleCard, type VerdictProps } from "@/components/chat/title-card"
import { ErrorMessage } from "@/components/error-message"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { useVerdicts } from "@/hooks/use-verdicts"
import { fetchChatHistory } from "@/lib/chat-history"
import {
  MAX_MESSAGE_LENGTH,
  exceedsCodePointLength,
  type AgentPick,
  type ChatEvent,
} from "@/lib/chat-socket"
import { signInHref } from "@/lib/guest"
import { verdictKey } from "@/lib/verdicts"

interface Turn {
  id: string
  userText: string
  // The agent's one-line opener, above the interpreting line. Never
  // rehydrated on reload — the gateway does not store it.
  reply?: string
  interpreting?: string
  picks?: AgentPick[]
  // Why the search was widened, when it was — see the agent's _relaxed_note.
  note?: string
  // A search's results frame only, sent back to page through everything it
  // matched (all-results-dialog.tsx). Never rehydrated on reload, so a turn
  // from history has no "View all results".
  search?: unknown
  relaxed?: string[]
  tokenText?: string
  error?: string
}

function applyEvent(turn: Turn, ev: ChatEvent): Turn {
  switch (ev.type) {
    case "reply":
      return { ...turn, reply: ev.text }
    case "interpreting":
      return { ...turn, interpreting: ev.text }
    case "results":
      return {
        ...turn,
        picks: ev.picks,
        note: ev.note,
        search: ev.search,
        relaxed: ev.relaxed,
      }
    case "token":
      return { ...turn, tokenText: ev.text }
    case "error":
      return { ...turn, error: ev.text }
    case "done":
      return turn
    case "conversation_created":
      // Fully handled upstream in chat-session-provider.tsx — this case
      // exists only so the exhaustiveness check below keeps compiling.
      return turn
    default:
      // gateway and frontend deploy independently (ARCHITECTURE.md) — a
      // new event type shipped on one side before the other lands here.
      // `satisfies never` re-creates the compile-time exhaustiveness check
      // a plain `default: return turn` would otherwise silently drop.
      console.warn("unrecognized chat event type", ev satisfies never)
      return turn
  }
}

function ChatInput({
  value,
  onChange,
  onSubmit,
  busy,
  turnOnScreen,
}: {
  value: string
  onChange: (value: string) => void
  onSubmit: () => void
  busy: boolean
  turnOnScreen: boolean
}) {
  const inputRef = useRef<HTMLInputElement>(null)
  const hintId = useId()
  // Trimmed because that's what submit sends. Checked as you type so an
  // over-long message never becomes a turn whose Retry could only fail
  // again; send() keeps its own check as the backstop.
  const tooLong = exceedsCodePointLength(value.trim(), MAX_MESSAGE_LENGTH)

  return (
    <>
      {/* preventDefault on mousedown keeps a click or tap anywhere in the
          form but the input from moving focus out of it; on a phone that
          would close the keyboard, and the focus() below would open it
          again. On the form, not the Send button: while Send is disabled
          base-ui skips its onMouseDown and `disabled:pointer-events-none`
          passes the press through to the form. */}
      <form
        onMouseDown={(e) => {
          if (e.target !== inputRef.current) e.preventDefault()
        }}
        onSubmit={(e) => {
          e.preventDefault()
          // Only when focus is already in the form: sending from the Send
          // button by keyboard leaves focus on it, and it's disabled a render
          // later. A tap on Send after the phone keyboard was dismissed
          // leaves focus outside, and pulling it back would reopen the
          // keyboard.
          const inForm = e.currentTarget.contains(document.activeElement)
          onSubmit()
          if (inForm) inputRef.current?.focus()
        }}
        className="flex gap-2"
      >
        {/* Never disabled, even while busy: a browser drops focus from a
            disabled control and doesn't give it back when it's re-enabled. */}
        <Input
          ref={inputRef}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          placeholder="Ask for something to watch"
          aria-describedby={hintId}
          aria-invalid={tooLong}
          autoFocus
        />
        {/* The spinner is the visible busy cue: it sits where a user looks
            before sending, takes no layout space, and shows even when the
            running turn isn't on this screen (another conversation's, or
            this one's before it's saved). Under reduced motion it stops
            spinning but still isn't the Send arrow. */}
        <Button
          type="submit"
          size="icon"
          disabled={busy || !value.trim() || tooLong}
          aria-label="Send"
        >
          {busy ? (
            <LoaderCircle className="animate-spin motion-reduce:animate-none" />
          ) : (
            <Send />
          )}
        </Button>
      </form>
      {/* Rendered empty rather than mounted on demand: a live region that
          appears already holding text is often not announced, and the
          input's aria-describedby reads it on focus for that case. The busy
          hint is for screen readers only: a disabled Send leaves the tab
          order, so this tells them why it does nothing.
          The too-long error is shown, and grows the composer once, when the
          text goes over. */}
      <div
        id={hintId}
        aria-live="polite"
        className={tooLong ? "mt-2" : "sr-only"}
      >
        {tooLong ? (
          <ErrorMessage className="text-xs">
            That message is too long — try something shorter.
          </ErrorMessage>
        ) : (
          busy &&
          (!turnOnScreen || value.trim()) &&
          "Still answering — you can send when I'm done."
        )}
      </div>
    </>
  )
}

function TurnView({
  ref,
  turn,
  onRetry,
  busy,
  verdicts,
  verdictStatus,
  onSetVerdict,
  onClearVerdict,
}: {
  ref?: React.Ref<HTMLDivElement>
  turn: Turn
  onRetry: () => void
  busy: boolean
} & VerdictProps) {
  // No field has arrived yet — "Thinking…" rather than a blank screen. `note`,
  // `search` and `relaxed` are left out because they only ever arrive with
  // `picks`; a Turn field that can arrive alone belongs here, added alongside
  // applyEvent.
  const pending =
    !turn.reply &&
    !turn.interpreting &&
    !turn.picks &&
    turn.tokenText === undefined &&
    !turn.error

  return (
    <div ref={ref} className="space-y-3">
      <p className="ml-auto w-fit max-w-[85%] rounded-2xl bg-muted px-3 py-2 text-sm">
        {turn.userText}
      </p>
      {turn.reply && <p className="text-sm">{turn.reply}</p>}
      {turn.interpreting && (
        <p className="text-xs text-muted-foreground italic">
          {turn.interpreting}
        </p>
      )}
      {pending && <p className="text-xs text-muted-foreground">Thinking…</p>}
      {turn.note && (
        <p className="text-xs text-muted-foreground">{turn.note}</p>
      )}
      {turn.picks && turn.picks.length > 0 && (
        <>
          <div className="-mx-4 flex snap-x gap-3 overflow-x-auto px-4 pb-2">
            {turn.picks.map((pick) => {
              const key = verdictKey(pick.tmdb_id, pick.media_type)
              return (
                <TitleCard
                  key={key}
                  pick={pick}
                  verdict={verdicts[key]}
                  pending={verdictStatus[key]?.pending}
                  error={verdictStatus[key]?.error}
                  onSetVerdict={onSetVerdict}
                  onClearVerdict={onClearVerdict}
                />
              )
            })}
          </div>
          {turn.search !== undefined && (
            <AllResultsDialog
              title={turn.userText}
              search={turn.search}
              relaxed={turn.relaxed}
              note={turn.note}
              verdicts={verdicts}
              verdictStatus={verdictStatus}
              onSetVerdict={onSetVerdict}
              onClearVerdict={onClearVerdict}
            />
          )}
        </>
      )}
      {turn.tokenText && <p className="text-sm">{turn.tokenText}</p>}
      {turn.error && (
        <div className="flex items-center gap-2">
          <ErrorMessage className="text-sm">{turn.error}</ErrorMessage>
          {/* Disabled, not hidden, while busy: submit refuses mid-turn, and
              hiding it would shift the thread. focusableWhenDisabled because
              pressing Retry starts the turn that disables it, and a natively
              disabled button would drop focus to the page; that swaps the
              native `disabled` for aria-disabled, so the dimming is restated
              for it. */}
          <Button
            variant="outline"
            size="sm"
            onClick={onRetry}
            disabled={busy}
            focusableWhenDisabled
            className="aria-disabled:opacity-50"
          >
            Retry
          </Button>
        </div>
      )}
    </div>
  )
}

export function ChatPanel({ conversationId }: { conversationId: string }) {
  const { getToken, isLoaded } = useAuth()
  const {
    send,
    setListener,
    clearListener,
    guest,
    guestContextLost,
    activeTurn,
  } = useChatSession()
  const pathname = usePathname()
  const [turns, setTurns] = useState<Turn[]>([])
  const [inputValue, setInputValue] = useState("")
  const listRef = useRef<HTMLDivElement>(null)
  // Whether new content scrolls the thread down. Off once the reader scrolls
  // up, on again at the bottom or when they send.
  const followRef = useRef(true)
  const lastTopRef = useRef(0)
  const newestTurnRef = useRef<HTMLDivElement>(null)

  const { verdictProps } = useVerdicts(guest)

  // Rehydrates conversationId's last exchanges on mount, so a page reload
  // keeps the conversation. A switch to a different
  // conversation is a fresh mount, not a change this
  // effect reacts to — [id]/page.tsx keys ChatPanel by conversationId, so
  // `turns` genuinely starts empty here, which is what the
  // "sent a message before the GET resolves" race below relies on. No
  // picks/interpreting on a rehydrated turn — only text is persisted, so
  // it renders as chat-panel.tsx's plain tokenText case. A guest has nothing
  // persisted to reload, and the fetch would just 401 at the gateway.
  useEffect(() => {
    if (!isLoaded || guest) return
    let cancelled = false
    fetchChatHistory(getToken, conversationId)
      .then((history) => {
        if (cancelled) return
        setTurns((prev) =>
          prev.length === 0
            ? history.map((t) => ({
                id: crypto.randomUUID(),
                userText: t.user_text,
                tokenText: t.assistant_text,
              }))
            : prev,
        )
      })
      .catch(() => {
        // Best-effort hydration: an empty thread on failure is the same
        // experience a brand-new conversation already has.
      })
    return () => {
      cancelled = true
    }
  }, [isLoaded, getToken, conversationId, guest])

  // Only renders the event into the turn it belongs to; tracking which turn
  // is active is chat-session-provider.tsx's job. A superseded turn's
  // terminal event still lands here and still renders — it just doesn't
  // unblock sending.
  const handleEvent = useCallback((ev: ChatEvent) => {
    setTurns((prev) =>
      prev.map((t) => (t.id === ev.turn ? applyEvent(t, ev) : t)),
    )
  }, [])

  // Registers this mounted panel as the shared socket's current listener —
  // ChatSessionProvider forwards every event to whichever ChatPanel last
  // called this, always the one on screen. No onDisconnect: a disconnect
  // mid-turn reaches this panel as an ordinary "error" event on its turn,
  // synthesized by chat-session-provider.tsx, which is what knows which turn
  // was active.
  useEffect(() => {
    setListener({ onEvent: handleEvent })
    return () => clearListener()
  }, [setListener, clearListener, handleEvent])

  // The only send path — typing a new message and retrying a failed turn
  // both call this with the text to (re)send. A retry is nothing more than
  // sending the same text as a new turn; the gateway already guarantees
  // whatever the failed turn already rendered (e.g. results before a
  // mid-stream drop) stays on screen underneath it.
  const submit = useCallback(
    (text: string) => {
      const trimmed = text.trim()
      if (!trimmed || activeTurn) return false
      followRef.current = true
      const turnId = send(trimmed, conversationId)
      setTurns((prev) => [...prev, { id: turnId, userText: trimmed }])
      return true
    },
    [activeTurn, send, conversationId],
  )

  const handleSubmit = useCallback(() => {
    if (submit(inputValue)) setInputValue("")
  }, [submit, inputValue])

  useEffect(() => {
    const list = listRef.current
    const turn = newestTurnRef.current
    if (!followRef.current || !list || !turn) return
    // The start of the newest turn, less the list's p-4: an answer can be
    // taller than the thread, and its end would hide the opener and posters.
    // A failed turn goes to its end instead, where the error and Retry are.
    // One that fits stops at the bottom, as far as the list scrolls. Never
    // upward, which would pull back a reader who has moved down the answer.
    const top = turns.at(-1)?.error ? list.scrollHeight : turn.offsetTop - 16
    if (top > list.scrollTop) list.scrollTo({ top })
  }, [turns])

  // Only an upward move stops following: "not at the bottom" is also true
  // partway through our own smooth scroll, and beside a tall answer. The bottom
  // is checked first because the browser itself moves the list up to stay in
  // range when the list gets taller. 1px allows for rounding.
  const handleScroll = (e: React.UIEvent<HTMLDivElement>) => {
    const { scrollTop, scrollHeight, clientHeight } = e.currentTarget
    if (scrollHeight - scrollTop - clientHeight <= 1) followRef.current = true
    else if (scrollTop < lastTopRef.current) followRef.current = false
    lastTopRef.current = scrollTop
  }

  const empty = turns.length === 0
  const busy = activeTurn !== null

  // One line, not a banner or a modal: the only thing a guest gives up in
  // chat is persistence, and this says so where the input is.
  //
  // After a drop it says the sharper version of the same thing. The turns
  // above are still on screen but nothing holds them any more, so a follow-up
  // like "more like the second one" would be answered blind — better to say
  // so than to let the model appear to have forgotten.
  const guestNotice = guest && (
    <p className="mt-2 text-xs text-muted-foreground">
      {guestContextLost ? (
        <>
          Disconnected — I&apos;ve lost track of this chat so far.{" "}
          <Link
            href={signInHref(pathname)}
            className="text-primary underline underline-offset-4"
          >
            Sign in
          </Link>{" "}
          to save future chats.
        </>
      ) : (
        <>
          Chats aren&apos;t saved until you{" "}
          <Link
            href={signInHref(pathname)}
            className="text-primary underline underline-offset-4"
          >
            sign in
          </Link>
          .
        </>
      )}
    </p>
  )

  // The height is set here because nothing between here and <html> has a fixed
  // one: with h-full a long chat would grow the page and push the input off
  // screen. Below min-h-60 the page scrolls instead, so a very short or
  // zoomed-in window keeps room for messages.
  return (
    <div className="flex h-[calc(100dvh-var(--app-bar-height))] min-h-60 flex-col">
      {/* sr-only: the empty-state and populated layouts below are visually
          self-explanatory (a question over the input, then a message thread), but the
          page otherwise has no heading or landmark identifying it. */}
      <h1 className="sr-only">Ask Holster AI</h1>
      {!empty && (
        // relative: keeps the cards' sr-only text, which is absolutely
        // positioned, inside this scroller; it would stretch the page. The
        // scroll effect's offsetTop is measured from it too.
        // tabIndex: Safari doesn't let the keyboard reach a scroller without
        // it.
        <div
          ref={listRef}
          onScroll={handleScroll}
          tabIndex={0}
          role="region"
          aria-label="Chat messages"
          className="relative min-h-0 flex-1 overflow-y-auto outline-none focus-visible:ring-3 focus-visible:ring-ring/50 focus-visible:ring-inset motion-safe:scroll-smooth"
        >
          <div className="mx-auto max-w-2xl space-y-6 p-4">
            {turns.map((turn, i) => (
              <TurnView
                key={turn.id}
                ref={i === turns.length - 1 ? newestTurnRef : undefined}
                turn={turn}
                onRetry={() => submit(turn.userText)}
                busy={busy}
                {...verdictProps}
              />
            ))}
          </div>
        </div>
      )}
      {/* One composer for both layouts; only the classes change, so the
          input keeps its DOM node, and with it focus, when the first turn
          or loaded history fills the list. That holds while the list stays
          the single `{!empty && …}` slot before this one, and the new
          chat's heading a slot of its own before the input's div. */}
      <div
        className={
          empty
            ? "flex min-h-0 flex-1 flex-col items-center justify-center p-6"
            : "border-t p-4"
        }
      >
        {empty && (
          <h2 className="mb-6 max-w-2xl text-center text-3xl leading-tight text-balance sm:text-[38px]">
            What do you feel like watching?
          </h2>
        )}
        <div className={empty ? "w-full max-w-md" : undefined}>
          <ChatInput
            value={inputValue}
            onChange={setInputValue}
            onSubmit={handleSubmit}
            busy={busy}
            turnOnScreen={turns.some((t) => t.id === activeTurn)}
          />
          {guestNotice}
        </div>
      </div>
    </div>
  )
}
