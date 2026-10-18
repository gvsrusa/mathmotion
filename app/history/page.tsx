import Link from "next/link";
import type { Metadata } from "next";
import history from "@/content/history.json";
import { byId, lessonHref } from "@/lib/curriculum";

export const metadata: Metadata = { title: "History of Math" };
const year = (y: number) => (y < 0 ? `${-y} BCE` : `${y}`);

export default function History() {
  return (
    <div className="mx-auto max-w-3xl px-4 py-8">
      <h1 className="text-3xl font-bold">A timeline of ideas</h1>
      <p className="mt-1 text-muted">Who saw it first — and the lesson where you can see it too.</p>
      <ol className="relative mt-8 border-l border-line pl-6">
        {history.map((h) => {
          const n = byId.get(h.lesson);
          return (
            <li key={h.year + h.who} className="mb-8">
              <span className="absolute -left-[5px] mt-1.5 h-2.5 w-2.5 rounded-full bg-accent" aria-hidden />
              <p className="font-mono text-sm text-accent">{year(h.year)}</p>
              <h2 className="font-semibold">{h.who}</h2>
              <p className="text-muted">{h.what}</p>
              {n && (
                <Link href={lessonHref(n)} className={`mt-1 inline-block text-sm ${n.built ? "text-accent underline" : "text-muted underline"}`}>
                  → {n.title}
                </Link>
              )}
            </li>
          );
        })}
      </ol>
    </div>
  );
}
