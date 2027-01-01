import { useEffect, useRef } from "react"

const FLIGHT_MS = 360

// Grows a card's poster into its details window as the window opens, and
// shrinks it back into the card as it closes: a copy of the poster flies
// between the two while both real ones are hidden. Pass onOpenChange to the
// window's Drawer, posterRef to the box around the card's poster image, and
// popupRef is the window (TitleWindowContent's ref).
//
// The box gets data-poster-flight while the copy flies, and must hide its own
// fill and contents on it (PosterCardTrigger's and TitleCard's boxes do, with
// data-poster-flight:bg-transparent and data-poster-flight:*:invisible). The
// box itself stays visible, so a focus ring drawn on it still shows when
// focus comes back to the card before the copy lands.
//
// No flight under "reduce motion", for a poster not loaded yet, for a card
// no longer on the page or not wholly in view, or for a window poster
// scrolled out of its window's body. A window opened or closed
// through its `open` prop, as the watchlist closes one after a remove,
// doesn't call onOpenChange, so it doesn't fly back to a card about to go.
export function usePosterFlight(popupRef: React.RefObject<HTMLElement | null>) {
  const posterRef = useRef<HTMLElement>(null)
  const stop = useRef<(() => void) | null>(null)
  useEffect(() => () => stop.current?.(), [])

  const onOpenChange = (open: boolean) => {
    stop.current?.()
    stop.current = null
    const box = posterRef.current
    const image = box?.querySelector("img")
    if (!box?.isConnected || !image?.complete || !image.naturalWidth) return
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return
    if (!open) {
      stop.current = fly(box, image, popupRef.current, false)
      return
    }
    // The window mounts in the render this open causes, so it is there a
    // frame later.
    const frame = requestAnimationFrame(() => {
      stop.current = fly(box, image, popupRef.current, true)
    })
    stop.current = () => cancelAnimationFrame(frame)
  }

  return { posterRef, onOpenChange }
}

// Whether el's box is wholly inside every scrolling or clipping box around it
// below upTo, such as a row's track, chat's message list or a window's body,
// with a pixel to spare for rounding; and, when upTo is <body>, inside the
// screen. A poster cut off by one would have the copy drawn outside it. A
// window's poster is checked only up to its window, since the window itself
// moves and may be partly off the screen after a swipe. The page's own
// scrolling is left to the screen check: Base UI's scroll lock sets overflow:
// hidden on <html>, <body> or both while a window is open. A card scrolled
// under the app's top bar on Browse still counts as in view; chat's list
// starts below the bar, so there it doesn't.
function inView(el: HTMLElement, upTo: HTMLElement = document.body) {
  const box = el.getBoundingClientRect()
  const inside = (
    c: { left: number; right: number; top: number; bottom: number },
    x: boolean,
    y: boolean,
  ) =>
    (!x || (box.left >= c.left - 1 && box.right <= c.right + 1)) &&
    (!y || (box.top >= c.top - 1 && box.bottom <= c.bottom + 1))
  for (let a = el.parentElement; a && a !== upTo; a = a.parentElement) {
    const { overflowX, overflowY } = getComputedStyle(a)
    const x = overflowX !== "visible"
    const y = overflowY !== "visible"
    if ((x || y) && !inside(a.getBoundingClientRect(), x, y)) return false
  }
  if (upTo !== document.body) return true
  const view = { left: 0, top: 0, right: innerWidth, bottom: innerHeight }
  return inside(view, true, true)
}

// Returns a function that ends the flight at once. The copy goes on the page
// only once it has decoded, so it never shows as an empty box; until then
// both real posters stay as they are, so while a window opens its own poster
// may show for a moment before the copy covers it. Both posters' boxes are read every
// frame rather than once at the start, because the window is moving too: it
// slides up or grows as it opens, starts closing from wherever a swipe left
// it, and the card may sit in a "See all" window that is itself animating.
// Once either poster leaves the page its last box is kept. The window's
// poster is hidden by data-poster-flight on the window, since its loading
// frame and its loaded one are different images.
function fly(
  card: HTMLElement,
  image: HTMLImageElement,
  popup: HTMLElement | null,
  opening: boolean,
): (() => void) | null {
  const windowPoster = () =>
    popup?.querySelector<HTMLImageElement>("[data-window-poster]") ?? null
  const target = windowPoster()
  if (!popup || !target) return null

  const copy = document.createElement("img")
  copy.src = image.currentSrc
  copy.alt = ""
  copy.setAttribute("aria-hidden", "true")
  // Above every window (z-50).
  copy.style.cssText =
    "position:fixed;z-index:60;margin:0;object-fit:cover;pointer-events:none"

  let frame = 0
  let ended = false
  const end = () => {
    if (ended) return
    ended = true
    cancelAnimationFrame(frame)
    copy.remove()
    delete popup.dataset.posterFlight
    delete card.dataset.posterFlight
  }

  // Top and bottom corners apart: a chat card's poster is rounded only at
  // the top, by its card.
  const corners = (el: HTMLElement) => {
    const style = getComputedStyle(el)
    return [
      parseFloat(style.borderTopLeftRadius) || 0,
      parseFloat(style.borderBottomLeftRadius) || 0,
    ]
  }

  // Opening, the window asks for a larger file than the card on some
  // screens, so the copy stays on the window's poster until the one showing
  // has decoded, rather than leave an empty box. Whichever is showing: the
  // loading frame's image can be swapped for the loaded one meanwhile.
  let waiting: HTMLImageElement | null = null
  let decoded = false
  const ready = (poster: HTMLImageElement | null) => {
    if (!poster) return true
    if (poster !== waiting) {
      waiting = poster
      decoded = false
      const settle = () => {
        if (waiting === poster) decoded = true
      }
      poster.decode().then(settle, settle)
    }
    return decoded
  }

  const reveal = () => {
    if (ended) return
    // The window's poster showing now: the one fly() found may have been
    // swapped for the loaded one while the copy decoded.
    const poster = windowPoster()
    if (
      !card.isConnected ||
      !poster ||
      !inView(card) ||
      !inView(poster, popup)
    ) {
      end()
      return
    }
    const [cardTop, cardBottom] = corners(card)
    const [windowTop, windowBottom] = corners(poster)
    let cardBox = card.getBoundingClientRect()
    let windowBox = poster.getBoundingClientRect()
    document.body.append(copy)
    popup.dataset.posterFlight = ""
    card.dataset.posterFlight = ""

    const start = performance.now()
    const step = (now: number) => {
      const t = Math.min((now - start) / FLIGHT_MS, 1)
      // Fast then settling, close to cubic-bezier(0.2, 0.8, 0.2, 1).
      const e = 1 - (1 - t) ** 4
      if (card.isConnected) cardBox = card.getBoundingClientRect()
      const current = windowPoster()
      if (current?.isConnected) windowBox = current.getBoundingClientRect()
      const [from, to] = opening ? [cardBox, windowBox] : [windowBox, cardBox]
      const [top0, top1, bottom0, bottom1] = opening
        ? [cardTop, windowTop, cardBottom, windowBottom]
        : [windowTop, cardTop, windowBottom, cardBottom]
      const mix = (a: number, b: number) => `${a + (b - a) * e}px`
      copy.style.left = mix(from.left, to.left)
      copy.style.top = mix(from.top, to.top)
      copy.style.width = mix(from.width, to.width)
      copy.style.height = mix(from.height, to.height)
      const top = mix(top0, top1)
      const bottom = mix(bottom0, bottom1)
      copy.style.borderRadius = `${top} ${top} ${bottom} ${bottom}`
      const landed =
        t === 1 && (!opening || ready(current) || now - start >= 2 * FLIGHT_MS)
      if (landed) end()
      else frame = requestAnimationFrame(step)
    }
    // Placed before the frame paints, or it shows for a frame unplaced.
    step(start)
  }
  // A copy that can't be decoded would fly as an empty box.
  copy.decode().then(reveal, end)
  return end
}
