import type { AgentProvider } from "./chat-socket"

export interface ServiceLink {
  name: string
  url: string
}

// The services the details window can open, each by TMDB's US provider ids:
// a service's other plans and stores open the same address, so Amazon Video
// opens Prime Video. The address is the service itself, not the title, since
// TMDB gives no title's address on any service. Netflix, Hulu and Peacock use
// a page their iPhone link rules open in the app, which their front pages
// don't; HBO Max's is its front page, since its /home is a 404 signed out.
// Add-on channels ("Starz Amazon Channel") are left off on purpose.
export const SERVICES: (ServiceLink & { ids: number[] })[] = [
  {
    name: "Netflix",
    url: "https://www.netflix.com/browse",
    ids: [8, 1796, 175],
  },
  { name: "Hulu", url: "https://www.hulu.com/hub/home", ids: [15] },
  { name: "Disney+", url: "https://www.disneyplus.com", ids: [337] },
  {
    name: "Prime Video",
    url: "https://www.primevideo.com",
    ids: [9, 2100, 613, 10],
  },
  { name: "Apple TV", url: "https://tv.apple.com", ids: [350, 2] },
  { name: "HBO Max", url: "https://www.hbomax.com", ids: [1899] },
  {
    name: "Peacock",
    url: "https://www.peacocktv.com/watch/home",
    ids: [386, 387],
  },
  {
    name: "Paramount+",
    url: "https://www.paramountplus.com",
    ids: [2616, 2303],
  },
  { name: "Tubi", url: "https://tubitv.com", ids: [73] },
  {
    name: "The Roku Channel",
    url: "https://therokuchannel.roku.com",
    ids: [207],
  },
  { name: "Pluto TV", url: "https://pluto.tv", ids: [300] },
  { name: "YouTube", url: "https://www.youtube.com", ids: [192, 235] },
  { name: "Starz", url: "https://www.starz.com", ids: [43] },
  { name: "AMC+", url: "https://www.amcplus.com", ids: [526] },
  { name: "MGM+", url: "https://www.mgmplus.com", ids: [34] },
  { name: "Crunchyroll", url: "https://www.crunchyroll.com", ids: [283] },
  { name: "YouTube TV", url: "https://tv.youtube.com", ids: [2528] },
  { name: "Philo", url: "https://www.philo.com", ids: [2383] },
  { name: "Kanopy", url: "https://www.kanopy.com", ids: [191] },
  {
    name: "Fandango At Home",
    url: "https://athome.fandango.com",
    ids: [7, 332],
  },
  {
    name: "Google Play",
    url: "https://play.google.com/store/movies",
    ids: [3],
  },
]

const BY_ID = new Map<number, ServiceLink>(
  SERVICES.flatMap(({ name, url, ids }) =>
    ids.map((id) => [id, { name, url }] as const),
  ),
)

// The services to offer for these providers, in their order, one per
// address, so Netflix and its ad plan make one line. Unlisted ones are
// dropped: they keep their logo but get no line.
export function serviceLinks(providers: AgentProvider[]): ServiceLink[] {
  const links = new Map<string, ServiceLink>()
  for (const p of providers) {
    const link = BY_ID.get(p.provider_id)
    if (link && !links.has(link.url)) links.set(link.url, link)
  }
  return [...links.values()]
}
