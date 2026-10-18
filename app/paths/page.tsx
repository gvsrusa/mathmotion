import Link from "next/link";
import type { Metadata } from "next";
import paths from "@/content/paths.json";
import { byId, lessonHref, nodes, pathTo } from "@/lib/curriculum";

export const metadata: Metadata = { title: "Learning Paths" };

/** Union of prerequisite chains for the target (and extras), kept in curriculum order. */
function route(target: string, extra: string[] = []) {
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
      <p className="mt-1 text-muted">Each path is every prerequisite you need, in an order that works. Orange = ready now.</p>
      <div className="mt-8 space-y-8">
        {paths.map((p) => {
          const steps = route(p.target, (p as { extra?: string[] }).extra);
          const ready = steps.filter((n) => n.built).length;
          return (
            <section key={p.id} id={p.id} aria-labelledby={`${p.id}-h`} className="scroll-mt-24 rounded-2xl border border-line bg-surface p-5 target:border-accent">
              <h2 id={`${p.id}-h`} className="text-xl font-semibold">{p.title}</h2>
              <p className="mt-1 text-muted">{p.blurb}</p>
              <p className="mt-1 font-mono text-xs text-muted">
                {steps.length} steps · {ready} ready · target: {byId.get(p.target)!.title}
              </p>
              <ol className="mt-3 flex flex-wrap gap-2">
                {steps.map((n, i) => (
                  <li key={n.id}>
                    <Link href={lessonHref(n)} className={`inline-block rounded-full border px-3 py-1 text-sm ${n.built ? "border-accent" : "border-line text-muted"}`}>
                      <span className="mr-1 font-mono text-xs text-muted">{i + 1}</span>
                      {n.title}
                    </Link>
                  </li>
                ))}
              </ol>
              <Link href={`/map/?target=${p.target}`} className="mt-3 inline-block text-sm text-accent underline">
                Show on the map
              </Link>
            </section>
          );
        })}
      </div>
    </div>
  );
}
