"use client";
import { useDeferredValue, useMemo, useState } from "react";
import { FunctionPlot } from "@/components/visuals";
import { freeSymbols, latexToMath } from "@/lib/math/expr";

/** Free-form plotter: one expression per line; any letter other than x becomes a slider. */
export function Plotter() {
  const [src, setSrc] = useState("a*sin(b*x)\nx^2/4 - 2");
  const deferred = useDeferredValue(src);
  const { exprs, params } = useMemo(() => {
    const exprs = deferred.split("\n").map((l) => l.trim()).filter(Boolean).slice(0, 5);
    const names = new Set<string>();
    for (const e of exprs) {
      try {
        freeSymbols(latexToMath(e)).forEach((s) => s !== "x" && names.add(s));
      } catch {
        // invalid line: FunctionPlot reports it
      }
    }
    return { exprs, params: [...names].map((name) => ({ name, min: -5, max: 5, step: 0.1, value: 1 })) };
  }, [deferred]);
  return (
    <section aria-labelledby="plot-h">
      <h2 id="plot-h" className="text-xl font-semibold">Function plotter</h2>
      <label className="mt-2 block text-sm text-muted" htmlFor="plot-src">
        One function of x per line (up to 5). Extra letters become sliders.
      </label>
      <textarea id="plot-src" value={src} onChange={(e) => setSrc(e.target.value)} rows={3} className="mt-1 w-full rounded-lg border border-line bg-surface p-3 font-mono" />
      <FunctionPlot key={exprs.join("|") + params.map((p) => p.name).join()} exprs={exprs} params={params} title="Your functions" view={{ x: [-8, 8], y: [-5, 5] }} />
    </section>
  );
}
