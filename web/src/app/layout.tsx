import { ClerkProvider } from "@clerk/nextjs"
import type { Metadata } from "next"
import { Archivo, Geist, Geist_Mono } from "next/font/google"
import "./globals.css"

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
})

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
})

// Headings only, through globals.css's --font-heading; everything else is
// Geist. The width axis is for font-stretch-expanded.
const archivo = Archivo({
  subsets: ["latin"],
  axes: ["wdth"],
  variable: "--font-archivo",
})

// Clerk's sign-in and sign-up boxes, in globals.css's :root colors, repeated
// as hex because Clerk works out its own shades from them. The inside of the
// box is Clerk's, so it only partly follows these. Clerk draws its borders
// from colorBorder at a small fraction of its strength, too faint to mark a
// field whose fill is the box's own, so the fields, code boxes and checkbox
// get their edge and focus ring here: white at 35% is 3:1 against #1a1210.
// && doubles the class, to outrank Clerk's own rule for a field in its
// default state but not the ones for a field with an error.
const clerkFieldEdge = {
  "&&": { boxShadow: "0 0 0 1px #ffffff59" },
  "&&:focus": { boxShadow: "0 0 0 1px #fafafa, 0 0 0 4px #fafafa40" },
}

const clerkAppearance = {
  variables: {
    colorBackground: "#1a1210",
    colorForeground: "#fafafa",
    colorMutedForeground: "#b5a69f",
    colorMuted: "#2a1f1b",
    colorPrimary: "#ff6a2b",
    colorPrimaryForeground: "#160903",
    colorDanger: "#ff5c7a",
    colorInput: "#1a1210",
    colorInputForeground: "#fafafa",
    colorBorder: "#ffffff59",
    colorRing: "#fafafa",
    colorNeutral: "#fafafa",
    borderRadius: "0.625rem",
  },
  elements: {
    formFieldInput: clerkFieldEdge,
    otpCodeFieldInput: clerkFieldEdge,
    formFieldCheckboxInput: clerkFieldEdge,
  },
}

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
      // dark: shadcn's components style themselves for a dark page through
      // dark: variants, and there is no light version. scheme-dark matches
      // the browser's own parts, such as scrollbars, to it.
      className={`${geistSans.variable} ${geistMono.variable} ${archivo.variable} dark h-full antialiased scheme-dark`}
    >
      <body className="flex min-h-full flex-col">
        <ClerkProvider appearance={clerkAppearance}>{children}</ClerkProvider>
      </body>
    </html>
  )
}
