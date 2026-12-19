import { ClerkProvider } from "@clerk/nextjs"
import type { Metadata } from "next"
import { Geist, Geist_Mono } from "next/font/google"
import "./globals.css"

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
})

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
})

// metadataBase makes the link preview's image URL absolute. Railway sets
// RAILWAY_PUBLIC_DOMAIN at runtime; unset, as it is locally, Next uses
// localhost. Only pages rendered per request, like /, see the runtime value:
// pages prerendered at build, the 404 page among them, keep localhost in their
// tags.
export const metadata: Metadata = {
  metadataBase: process.env.RAILWAY_PUBLIC_DOMAIN
    ? new URL(`https://${process.env.RAILWAY_PUBLIC_DOMAIN}`)
    : undefined,
  title: "Holster",
  description:
    "Search and recommendation across the streaming services you actually subscribe to.",
}

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}
    >
      <body className="flex min-h-full flex-col">
        <ClerkProvider>{children}</ClerkProvider>
      </body>
    </html>
  )
}
