"use client";
// @visual ssr
import katex from "katex";
import { useEffect, useMemo, useRef } from "react";
import { linkColor, useLesson } from "@/components/lesson/LessonContext";

export type Links = Record<string, { c: number; label: string }>;

/** `[[id: tex]]` → `\htmlData{link=id}{tex}` so authors can tag symbols tersely. */
export function expandLinks(src: string) {
  return src.replace(/\[\[([\w-]+):\s*(.+?)\]\]/g, "\\htmlData{link=$1}{$2}");
}

export function renderLinked(src: string, display: boolean) {
  return katex.renderToString(expandLinks(src), {
    displayMode: display,
    throwOnError: false,
    output: "htmlAndMathml",
    strict: "ignore",
    trust: (ctx) => ctx.command === "\\htmlData",
  });
}

export type LinkedFormulaProps = {
  /** KaTeX source; tag symbols as [[id: \theta]]. */
  tex: string;
  /** id → colour slot (1–5, colour-blind safe) + spoken label. */
  links?: Links;
  display?: boolean;
  caption?: string;
};

/**
 * Formula whose tagged symbols light up the matching parts of any visual on the page
 * (and vice-versa). Keyboard users get a row of toggle chips, since KaTeX's visual
 * layer is aria-hidden (screen readers read the MathML instead).
 */
export function LinkedFormula({ tex, links = {}, display = true, caption }: LinkedFormulaProps) {
  const ref = useRef<HTMLDivElement>(null);
  const { active, setActive } = useLesson();
  const html = useMemo(() => renderLinked(tex, display), [tex, display]);

  useEffect(() => {
    const root = ref.current!;
    root.querySelectorAll<HTMLElement>("[data-link]").forEach((el) => {
      const id = el.dataset.link!;
      el.style.color = linkColor(links[id]?.c);
      el.classList.toggle("is-active", id === active);
    });
  }, [html, links, active]);

  const fromEvent = (e: React.PointerEvent) =>
    (e.target as HTMLElement).closest<HTMLElement>("[data-link]")?.dataset.link ?? null;

  return (
    <figure className="my-4">
      <div
        ref={ref}
        className="mm-formula overflow-x-auto py-2 text-xl"
        tabIndex={0} // wide formulas scroll sideways on phones; keyboard users need to reach them
        onPointerOver={(e) => setActive(fromEvent(e))}
        onPointerLeave={() => setActive(null)}
        dangerouslySetInnerHTML={{ __html: html }}
      />
      {Object.keys(links).length > 0 && (
        <div className="mt-1 flex flex-wrap gap-2" role="group" aria-label="Highlight a symbol in the picture">
          {Object.entries(links).map(([id, l]) => (
            <button
              key={id}
              type="button"
              aria-pressed={active === id}
              onClick={() => setActive(active === id ? null : id)}
              className="rounded-full border px-2.5 py-0.5 text-xs"
              style={{ borderColor: linkColor(l.c), color: linkColor(l.c) }}
            >
              {l.label}
            </button>
          ))}
        </div>
      )}
      {caption && <figcaption className="mt-1 text-sm text-muted">{caption}</figcaption>}
    </figure>
  );
}

export const demo: LinkedFormulaProps = { tex: "[[theta: \\theta]] = \\frac{[[arc: s]]}{[[radius: r]]}", links: { theta: { c: 5, label: "θ" }, arc: { c: 3, label: "arc s" }, radius: { c: 4, label: "radius r" } } };
