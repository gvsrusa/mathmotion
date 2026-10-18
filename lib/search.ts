import Fuse from "fuse.js";
import symbols from "@/content/symbols.json";
import paths from "@/content/paths.json";
import { byId, lessonHref, nodes } from "@/lib/curriculum";

export type Hit = { kind: "lesson" | "symbol" | "path"; title: string; sub: string; href: string; built?: boolean };
type Entry = Hit & { keys: string };

const entries: Entry[] = [
  ...nodes.map((n) => ({
    kind: "lesson" as const,
    title: n.title,
    sub: `${n.level} · ${n.topicTitle}${n.built ? "" : " · coming soon"}`,
    href: lessonHref(n),
    built: n.built,
    keys: [n.id.replace(/-/g, " "), n.visual, n.topicTitle, ...n.tags].join(" "),
  })),
  ...symbols.map((s) => ({
    kind: "symbol" as const,
    title: `${s.s}  ${s.name}`,
    sub: s.meaning,
    href: `/symbols/#sym-${encodeURIComponent(s.name.toLowerCase().replace(/\W+/g, "-"))}`,
    keys: [s.s, s.say, s.tex, ...s.kw].join(" "),
  })),
  ...paths.map((p) => ({ kind: "path" as const, title: p.title, sub: p.blurb, href: `/paths/#${p.id}`, keys: p.target })),
];

const fuse = new Fuse(entries, {
  keys: [
    { name: "title", weight: 2 },
    { name: "keys", weight: 1 },
  ],
  threshold: 0.35,
  ignoreLocation: true,
});

/** Fuzzy search; a symbol hit also surfaces the lessons that use it (∇ → gradient, div, curl). */
export function search(q: string, limit = 12): Hit[] {
  const query = q.trim();
  if (!query) return [];
  const out: Hit[] = [];
  const seen = new Set<string>();
  const push = (h: Hit) => !seen.has(h.href) && (seen.add(h.href), out.push(h));
  // exact symbol match first (single glyphs fuzzy-match poorly)
  for (const s of symbols) if (s.s === query || s.tex === query) for (const id of s.lessons) {
    const n = byId.get(id);
    if (n) push({ kind: "lesson", title: n.title, sub: `uses ${s.s} · ${n.level}`, href: lessonHref(n), built: n.built });
  }
  for (const r of fuse.search(query, { limit })) {
    push(r.item);
    if (r.item.kind === "symbol") {
      const s = symbols.find((x) => r.item.title.startsWith(x.s + " "));
      for (const id of s?.lessons ?? []) {
        const n = byId.get(id);
        if (n) push({ kind: "lesson", title: n.title, sub: `uses ${s!.s} · ${n.level}`, href: lessonHref(n), built: n.built });
      }
    }
  }
  return out.slice(0, limit);
}
