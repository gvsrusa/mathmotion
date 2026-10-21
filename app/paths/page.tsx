import Link from "next/link";
import type { Metadata } from "next";
import paths from "@/content/paths.json";
import { byId, lessonHref, nodes, pathTo } from "@/lib/curriculum";

export const metadata: Metadata = { title: "Learning Paths" };

/**
 * Union of prerequisite chains for the target (and extras), kept in curriculum order.
 * `only` paths (e.g. AI for Kids, taken at Hook depth) list just the extras then the target, in that order.
 */
function route(target: string, extra: string[] = [], only = false) {
  if (only) return [...extra, target].map((id) => byId.get(id)!);
  const ids = new Set([target, ...extra].flatMap((id) => pathTo(id)));
  return nodes.filter((n) => ids.has(n.id)).sort((a, b) => {
    const pa = pathTo(a.id).length;
    const pb = pathTo(b.id).length;
    return pa - pb || a.level.localeCompare(b.level);
  });
}

export default function Paths() {
  return (
    <div className="mx-auto max-w-4xl px-4 py-8">
      <h1 className="text-3xl font-bold">Curated paths</h1>
      <p className="mt-1 text-muted">Each path is every prerequisite you need, in an order that works.</p>
      <div className="mt-8 space-y-8">
        {paths.map((p) => {
          const steps = route(p.target, (p as { extra?: string[] }).extra, (p as { only?: boolean }).only);
          return (
            <section key={p.id} id={p.id} aria-labelledby={`${p.id}-h`} className="scroll-mt-24 rounded-2xl border border-line bg-surface p-5 target:border-accent">
              <h2 id={`${p.id}-h`} className="text-xl font-semibold">{p.title}</h2>
              <p className="mt-1 text-muted">{p.blurb}</p>
              <p className="mt-1 font-mono text-xs text-muted">
                {steps.length} steps · target: {byId.get(p.target)!.title}
              </p>
              <ol className="mt-3 flex flex-wrap gap-2">
                {steps.map((n, i) => (
                  <li key={n.id}>
                    <Link href={lessonHref(n)} className="inline-block rounded-full border border-line px-3 py-1 text-sm hover:border-accent">
                      <span className="mr-1 font-mono text-xs text-muted">{i + 1}</span>
                      {n.title}
                    </Link>
                  </li>
                ))}
              </ol>
              <div className="mt-3 flex flex-wrap items-center gap-4 text-sm">
                <Link href={lessonHref(steps[0])} className="rounded-lg bg-accent px-3 py-1.5 font-semibold text-accent-ink">
                  Start: {steps[0].title}
                </Link>
                <Link href={`/map/?target=${p.target}`} className="text-accent underline">
                  Show on the map
                </Link>
              </div>
            </section>
          );
        })}
      </div>
    </div>
  );
}
