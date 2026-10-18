import Link from "next/link";
import type { Metadata } from "next";
import symbols from "@/content/symbols.json";
import { byId, lessonHref } from "@/lib/curriculum";
import { tex } from "@/components/lesson/MathText";
import { FilterBox } from "@/components/ui/FilterBox";

export const metadata: Metadata = { title: "Symbol Dictionary" };
const slug = (s: string) => s.toLowerCase().replace(/\W+/g, "-");

export default function Symbols() {
  return (
    <div className="mx-auto max-w-5xl px-4 py-8">
      <h1 className="text-3xl font-bold">Symbol Dictionary</h1>
      <p className="mt-1 text-muted">Every symbol with its name, how to say it, what it means, and an example.</p>
      <div className="mt-4">
        <FilterBox target="#symbols" label="Filter symbols (name, glyph or meaning)…" />
      </div>
      <ul id="symbols" className="mt-6 grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
        {symbols.map((s) => (
          <li
            key={s.name}
            id={`sym-${slug(s.name)}`}
            data-search={[s.s, s.name, s.say, s.meaning, ...s.kw].join(" ").toLowerCase()}
            className="scroll-mt-24 rounded-2xl border border-line bg-surface p-4 target:border-accent"
          >
            <div className="flex items-baseline gap-3">
              <span className="text-3xl text-accent" dangerouslySetInnerHTML={{ __html: tex(s.tex) }} />
              <div>
                <h2 className="font-semibold">{s.name}</h2>
                <p className="text-xs text-muted">say: “{s.say}”</p>
              </div>
            </div>
            <p className="mt-2 text-sm">{s.meaning}</p>
            <div className="mt-2 overflow-x-auto rounded-lg bg-bg px-3 py-2" dangerouslySetInnerHTML={{ __html: tex(s.ex) }} />
            <p className="mt-2 flex flex-wrap gap-1 text-xs">
              {s.lessons.map((id) => {
                const n = byId.get(id);
                return n ? (
                  <Link key={id} href={lessonHref(n)} className={`rounded-full border px-2 py-0.5 ${n.built ? "border-accent" : "border-line text-muted"}`}>
                    {n.title}
                  </Link>
                ) : null;
              })}
            </p>
          </li>
        ))}
      </ul>
    </div>
  );
}
