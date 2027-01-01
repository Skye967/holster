import { ImageResponse } from "next/og"

import { HEADLINE } from "@/lib/landing-content"

export const alt = "Holster"
export const size = { width: 1200, height: 630 }
export const contentType = "image/png"

// The link preview, made once at build. Colors are hex: the image renderer is
// not a browser, so oklch() and the CSS variables are left out. The orange is
// globals.css's --primary; the others are its .landing-colors background and
// foreground, the landing page's.
export default function Image() {
  return new ImageResponse(
    <div
      style={{
        width: "100%",
        height: "100%",
        display: "flex",
        flexDirection: "column",
        justifyContent: "center",
        padding: 96,
        gap: 32,
        background: "#0a0a0a",
      }}
    >
      <div style={{ fontSize: 48, color: "#ff6a2b" }}>Holster</div>
      <div style={{ fontSize: 72, color: "#fafafa", lineHeight: 1.15 }}>
        {HEADLINE}
      </div>
    </div>,
    size,
  )
}
