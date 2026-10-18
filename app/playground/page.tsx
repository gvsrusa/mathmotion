import type { Metadata } from "next";
import { LazyExplain as ExplainThis } from "@/components/ui/LazyExplain";
import { ComplexMapper, Plotter } from "@/components/ui/LazyTools";

export const metadata: Metadata = { title: "Playground" };

const SOON = ["3D surface plotter", "Geometry constructor (compass & straightedge)", "Vector / matrix transformer", "Fractal explorer", "Probability simulator", "Graph / network builder"];

export default function Playground() {
  return (
    <div className="mx-auto max-w-4xl space-y-12 px-4 py-8">
      <header>
        <h1 className="text-3xl font-bold">Playground</h1>
        <p className="mt-1 text-muted">A free canvas. Type, drag, break things.</p>
      </header>
      <ExplainThis initial="\sin(x) \cdot x" />
      <Plotter />
      <ComplexMapper />
      <section aria-labelledby="soon-h">
        <h2 id="soon-h" className="text-xl font-semibold">Coming in Phase 2</h2>
        <ul className="mt-2 grid gap-2 sm:grid-cols-2">
          {SOON.map((s) => (
            <li key={s} className="rounded-lg border border-dashed border-line px-3 py-2 text-muted">{s}</li>
          ))}
        </ul>
      </section>
    </div>
  );
}
