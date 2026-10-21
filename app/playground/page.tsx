import type { Metadata } from "next";
import { LazyExplain as ExplainThis } from "@/components/ui/LazyExplain";
import { ComplexMapper, PlaygroundTools, Plotter } from "@/components/ui/LazyTools";

export const metadata: Metadata = { title: "Playground" };


const TOOLS = [
  ["plot-h", "Plotter"], ["cmap-h", "Complex maps"], ["surf-h", "3D surface"], ["vf-h", "Vector field"], ["mat-h", "Matrix"],
  ["geo-h", "Geometry"], ["frac-h", "Fractals"], ["graph-h", "Graphs"], ["qc-h", "Quantum circuit"], ["epi-h", "Fourier drawing"],
  ["lor-h", "Lorenz"], ["bloch-h", "Bloch sphere"], ["prob-h", "Probability"], ["nn-h", "Neural network"], ["cnn-h", "Draw for a CNN"],
  ["gpt-h", "Tiny GPT"], ["gan-h", "GAN duel"], ["diff-h", "Diffusion"],
] as const;

export default function Playground() {
  return (
    <div className="mx-auto max-w-4xl space-y-12 px-4 py-8">
      <header>
        <h1 className="text-3xl font-bold">Playground</h1>
        <p className="mt-1 text-muted">A free canvas. Type, drag, break things.</p>
        <nav aria-label="Playground tools" className="mt-4 flex flex-wrap gap-2 text-sm">
          {TOOLS.map(([id, label]) => (
            <a key={id} href={`#${id}`} className="rounded-full border border-line px-3 py-1 text-muted hover:border-accent hover:text-ink">{label}</a>
          ))}
        </nav>
      </header>
      <ExplainThis initial="\sin(x) \cdot x" />
      <Plotter />
      <ComplexMapper />
      <PlaygroundTools />
    </div>
  );
}
