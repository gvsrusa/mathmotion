"use client";
import { useEffect, useState } from "react";
import * as V from "@/components/visuals";
import { demos } from "@/components/visuals/demos.gen";
import { LessonProvider } from "@/components/lesson/LessonContext";
import { WhenVisible } from "./WhenVisible";

type AnyComp = React.ComponentType<Record<string, unknown>>;
const names = Object.keys(demos).sort();

function Demo({ name }: { name: string }) {
  const [props, setProps] = useState<Record<string, unknown> | null>(null);
  useEffect(() => {
    demos[name]().then((p) => setProps(p as Record<string, unknown>));
  }, [name]);
  const C = (V as unknown as Record<string, AnyComp>)[name];
  if (!props) return null;
  return (
    <>
      <pre tabIndex={0} className="mt-2 overflow-x-auto rounded-lg bg-surface p-3 font-mono text-xs text-muted">
        {`<${name} ${Object.entries(props).map(([k, v]) => (typeof v === "string" ? `${k}="${v}"` : `${k}={${JSON.stringify(v)}}`)).join(" ")} />`}
      </pre>
      <C {...props} />
    </>
  );
}

/** Every registered visual rendered with its exported `demo` props (auto-discovered). */
export function Gallery() {
  return (
    <LessonProvider>
      <nav aria-label="Components" className="mt-4 flex flex-wrap gap-2 text-sm">
        {names.map((n) => (
          <a key={n} href={`#${n}`} className="rounded-full border border-line px-3 py-1 hover:border-accent">
            {n}
          </a>
        ))}
      </nav>
      {names.map((n) => (
        <section key={n} id={n} aria-labelledby={`g-${n}`} className="scroll-mt-24 border-t border-line py-8">
          <h2 id={`g-${n}`} className="text-xl font-semibold">{n}</h2>
          <WhenVisible minHeight={300}>
            <Demo name={n} />
          </WhenVisible>
        </section>
      ))}
    </LessonProvider>
  );
}
