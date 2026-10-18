import type { Metadata } from "next";
import { LazyExplain as ExplainThis } from "@/components/ui/LazyExplain";
import { ComplexMapper, PlaygroundTools, Plotter } from "@/components/ui/LazyTools";

export const metadata: Metadata = { title: "Playground" };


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
      <PlaygroundTools />
    </div>
  );
}
