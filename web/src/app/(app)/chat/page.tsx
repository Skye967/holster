import { redirect } from "next/navigation"
import { connection } from "next/server"

// Starts a new conversation. An account's past ones are in the sidebar's
// Chats list.
//
// connection() because a page prerendered at build would send everyone to one
// id. The layouts already make this per-request; this keeps it so without
// them. A page rather than a route handler because the browser's router
// remembers where an HTTP redirect led, and could reuse the id on the next
// click.
export default async function ChatIndexPage() {
  await connection()
  redirect(`/chat/${crypto.randomUUID()}`)
}
