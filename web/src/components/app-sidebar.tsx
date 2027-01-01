"use client"

import { useAuth } from "@clerk/nextjs"
import {
  Bookmark,
  House,
  Info,
  LogIn,
  MessageSquare,
  Plus,
  Trash2,
  Tv,
} from "lucide-react"
import Link from "next/link"
import { usePathname, useRouter, useSearchParams } from "next/navigation"
import { useCallback, useEffect, useRef, useState } from "react"

import { LoadError } from "@/components/browse/load-error"
import { ErrorMessage } from "@/components/error-message"
import { UserMenu } from "@/components/user-menu"
import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarGroupAction,
  SidebarGroupLabel,
  SidebarHeader,
  SidebarMenu,
  SidebarMenuAction,
  SidebarMenuButton,
  SidebarMenuItem,
} from "@/components/ui/sidebar"
import { useCloseSidebar } from "@/hooks/use-close-sidebar"
import { useRowStatus } from "@/hooks/use-row-status"
import { gatewayErrorText } from "@/lib/gateway"
import {
  CONVERSATIONS_CHANGED_EVENT,
  deleteConversation,
  fetchConversations,
  type ConversationSummary,
} from "@/lib/conversations"
import { signInHref } from "@/lib/guest"
import { SIDE_PARAM, browseHref, parseSide } from "@/lib/rows"

const nav = [
  { title: "Home", href: "/browse", icon: House },
  { title: "Ask Holster AI", href: "/chat", icon: MessageSquare },
  { title: "Watchlist", href: "/watchlist", icon: Bookmark },
  { title: "Services", href: "/services", icon: Tv },
]

// The sidebar's conversation list — newest first, a "New
// chat" action, and per-row delete. Kept local to the sidebar rather than a
// shared context: nothing else in the tree needs this list, only the one
// cross-subtree signal that a chat was created (CONVERSATIONS_CHANGED_EVENT).
// A guest keeps the header and "New chat" — the one way to reset context —
// but has no list to load, since nothing is persisted for it.
function ConversationsGroup({ guest }: { guest: boolean }) {
  const { getToken, isLoaded } = useAuth()
  const pathname = usePathname()
  const signIn = useSignInHref()
  const router = useRouter()
  const closeSidebar = useCloseSidebar()
  const [conversations, setConversations] = useState<
    ConversationSummary[] | null
  >(null)
  // Shown above whatever list is loaded, so a failure can't pass for "no
  // chats" or hide that a new one is missing.
  const [loadError, setLoadError] = useState<string | null>(null)
  const {
    status: deleteStatus,
    setPending,
    setSuccess,
    setFailure,
  } = useRowStatus()
  const groupRef = useRef<HTMLDivElement>(null)

  // Guards against an out-of-order response overwriting fresher state: an
  // earlier-fired GET that resolves after a later one (two refresh() calls
  // racing, e.g. mount plus a CONVERSATIONS_CHANGED_EVENT arriving close
  // together) must not clobber what the later one fetched. handleDelete
  // refreshes too, so its own removal can't be overwritten by a
  // slower, pre-delete GET landing after it and briefly resurrecting a
  // just-deleted conversation.
  const requestSeqRef = useRef(0)

  const refresh = useCallback(() => {
    if (guest || !isLoaded) return
    const seq = ++requestSeqRef.current
    fetchConversations(getToken)
      .then((data) => {
        if (seq === requestSeqRef.current) {
          setConversations(data)
          setLoadError(null)
        }
      })
      .catch((err) => {
        if (seq === requestSeqRef.current) {
          setLoadError(
            gatewayErrorText(err, "Can't reach your chats right now."),
          )
        }
      })
  }, [guest, isLoaded, getToken])

  useEffect(() => {
    refresh()
  }, [refresh])

  // Focus moves to the group first: the button is about to unmount, which
  // would drop focus to the page.
  const retry = () => {
    groupRef.current?.focus()
    setLoadError(null)
    refresh()
  }

  // Picks up a new conversation and its title. chat-session-provider.tsx
  // dispatches this when the gateway says one was created, so this component
  // doesn't poll.
  useEffect(() => {
    window.addEventListener(CONVERSATIONS_CHANGED_EVENT, refresh)
    return () =>
      window.removeEventListener(CONVERSATIONS_CHANGED_EVENT, refresh)
  }, [refresh])

  const handleDelete = useCallback(
    async (id: string) => {
      setPending(id)
      try {
        await deleteConversation(getToken, id)
        setSuccess(id)
        setConversations((prev) => prev?.filter((c) => c.id !== id) ?? prev)
        // Also drops any refresh from before this delete, which would bring
        // the row back.
        refresh()
        // After the delete, so a failed one leaves the open chat as it was. The
        // live URL, not pathname: the reader may have moved on meanwhile.
        if (window.location.pathname === `/chat/${id}`) {
          router.push(`/chat/${crypto.randomUUID()}`)
        }
      } catch (err) {
        setFailure(
          id,
          gatewayErrorText(err, "Couldn't delete that — try again"),
        )
      }
    },
    [getToken, refresh, router, setPending, setSuccess, setFailure],
  )

  return (
    <SidebarGroup
      ref={groupRef}
      tabIndex={-1}
      className="outline-none focus-visible:ring-3 focus-visible:ring-ring/50 focus-visible:ring-inset"
    >
      <SidebarGroupLabel>Chats</SidebarGroupLabel>
      <SidebarGroupAction
        aria-label="New chat"
        onClick={() => {
          closeSidebar()
          router.push(`/chat/${crypto.randomUUID()}`)
        }}
      >
        <Plus />
      </SidebarGroupAction>
      {guest ? (
        <p className="px-2 text-xs text-muted-foreground">
          <Link
            href={signIn}
            onNavigate={closeSidebar}
            className="text-primary underline underline-offset-4"
          >
            Sign in
          </Link>{" "}
          to save future chats.
        </p>
      ) : (
        <>
          {loadError && (
            <div className="px-2">
              <LoadError text={loadError} onRetry={retry} />
            </div>
          )}
          <SidebarMenu>
            {conversations?.map((c) => (
              <SidebarMenuItem key={c.id}>
                <SidebarMenuButton
                  isActive={pathname === `/chat/${c.id}`}
                  render={
                    <Link href={`/chat/${c.id}`} onNavigate={closeSidebar}>
                      <span className="truncate">{c.title}</span>
                    </Link>
                  }
                />
                <SidebarMenuAction
                  showOnHover
                  aria-label={`Delete "${c.title}"`}
                  disabled={deleteStatus[c.id]?.pending}
                  onClick={() => handleDelete(c.id)}
                >
                  <Trash2 />
                </SidebarMenuAction>
                {deleteStatus[c.id]?.error && (
                  <ErrorMessage className="px-2 pt-1 text-xs">
                    {deleteStatus[c.id]?.error}
                  </ErrorMessage>
                )}
              </SidebarMenuItem>
            ))}
          </SidebarMenu>
        </>
      )}
    </SidebarGroup>
  )
}

// Back to this page after signing in, and on Browse to the side a link opened.
// No other query is kept: /onboarding's would tick again a service the visitor
// has unticked since (streaming-picker.tsx's stripCarried).
function useSignInHref() {
  const pathname = usePathname()
  const side = parseSide(useSearchParams().get(SIDE_PARAM))
  return signInHref(
    pathname === "/browse" && side ? browseHref(side) : pathname,
  )
}

// Credits stays reachable for a guest: TMDB and JustWatch attribution is a
// shipping requirement (CLAUDE.md), not something behind the user menu.
function GuestMenu() {
  const signIn = useSignInHref()
  const closeSidebar = useCloseSidebar()

  return (
    <SidebarMenu>
      <SidebarMenuItem>
        <SidebarMenuButton
          size="lg"
          render={
            <Link href={signIn} onNavigate={closeSidebar}>
              <LogIn />
              <span>Sign in</span>
            </Link>
          }
        />
      </SidebarMenuItem>
      <SidebarMenuItem>
        <SidebarMenuButton
          render={
            <Link href="/credits" onNavigate={closeSidebar}>
              <Info />
              <span>Credits</span>
            </Link>
          }
        />
      </SidebarMenuItem>
    </SidebarMenu>
  )
}

// guest comes from the server layout's auth(), not Clerk's client state, so
// the shell renders in the right mode on the first paint with no flicker.
export function AppSidebar({ guest }: { guest: boolean }) {
  const pathname = usePathname()
  const closeSidebar = useCloseSidebar()

  return (
    <Sidebar>
      <SidebarHeader className="px-3 py-1.5">
        <Link
          href="/browse"
          // On Browse itself the side in the address makes this a different
          // link, which would otherwise add a second Browse for Back to step
          // through.
          replace={pathname === "/browse"}
          onNavigate={closeSidebar}
          className="flex min-h-11 w-fit items-center px-2 font-heading text-[23px] font-extrabold tracking-tight font-stretch-expanded"
        >
          Holster
        </Link>
      </SidebarHeader>
      <SidebarContent>
        <SidebarGroup>
          <nav aria-label="Main">
            <SidebarMenu>
              {nav.map((item) => (
                <SidebarMenuItem key={item.href}>
                  <SidebarMenuButton
                    isActive={
                      pathname === item.href ||
                      pathname.startsWith(`${item.href}/`)
                    }
                    render={
                      // A guest's thread lives only on the open socket, so
                      // sending them to /chat — which mints a fresh id — would
                      // discard it with no warning. Pointing the item at the
                      // conversation they are already in makes the click the
                      // no-op it looks like; "New chat" below is the explicit
                      // reset. An account's chats are saved and listed below,
                      // so it gets a new one.
                      <Link
                        href={
                          guest &&
                          item.href === "/chat" &&
                          pathname.startsWith("/chat/")
                            ? pathname
                            : item.href
                        }
                        // So Home adds no second Browse to the history.
                        replace={pathname === item.href}
                        onNavigate={closeSidebar}
                      >
                        <item.icon />
                        <span>{item.title}</span>
                      </Link>
                    }
                  />
                </SidebarMenuItem>
              ))}
            </SidebarMenu>
          </nav>
        </SidebarGroup>
        <ConversationsGroup guest={guest} />
      </SidebarContent>
      <SidebarFooter>{guest ? <GuestMenu /> : <UserMenu />}</SidebarFooter>
    </Sidebar>
  )
}
