"use client";
import { useDeferredValue, useState } from "react";
import { BlochSphere, DiffusionSwarm, DrawToCNN, Epicycles, FractalExplorer, GANDuel, GeometryBoard, GraphNetwork, LorenzAttractor, MatrixTransform, NetworkDiagram, ProbabilitySim, QuantumCircuit, Surface3D, TinyGPTPlayground, VectorField } from "@/components/visuals";
import { LessonProvider } from "@/components/lesson/LessonContext";

function Field({ label, value, onChange }: { label: string; value: string; onChange: (v: string) => void }) {
  return (
    <label className="flex flex-1 basis-52 items-center gap-2 font-mono text-sm">
      <span className="shrink-0">{label}</span>
      <input value={value} onChange={(e) => onChange(e.target.value)} className="min-w-0 flex-1 rounded-lg border border-line bg-surface px-3 py-2" />
    </label>
  );
}

export function SurfaceTool() {
  const [expr, setExpr] = useState("sin(x)*cos(y)");
  const e = useDeferredValue(expr);
  return (
    <section aria-labelledby="surf-h">
      <h2 id="surf-h" className="text-xl font-semibold">3D surface plotter</h2>
      <div className="mt-2 flex flex-wrap gap-2">
        <Field label="z =" value={expr} onChange={setExpr} />
      </div>
      <Surface3D key={e} expr={e} domain={{ x: [-3, 3], y: [-3, 3] }} gradient contours={10} title={`z = ${e}`} />
    </section>
  );
}

export function FieldTool() {
  const [P, setP] = useState("-y");
  const [Q, setQ] = useState("x - 0.2*y");
  const p = useDeferredValue(P);
  const q = useDeferredValue(Q);
  return (
    <section aria-labelledby="vf-h">
      <h2 id="vf-h" className="text-xl font-semibold">Vector field & phase portrait</h2>
      <p className="mt-1 text-sm text-muted">Click the plane to drop trajectories. The probe shows divergence and curl.</p>
      <div className="mt-2 flex flex-wrap gap-2">
        <Field label="P(x,y) =" value={P} onChange={setP} />
        <Field label="Q(x,y) =" value={Q} onChange={setQ} />
      </div>
      <VectorField key={p + "|" + q} P={p} Q={q} probe={[1, 0.5]} seedOnClick title={`F = (${p}, ${q})`} />
    </section>
  );
}

/** Playground sandboxes; wrapped in a LessonProvider so linked highlights/tasks work. */
export function PlaygroundTools() {
  return (
    <LessonProvider>
      <div className="space-y-12">
        <SurfaceTool />
        <FieldTool />
        <section aria-labelledby="mat-h">
          <h2 id="mat-h" className="text-xl font-semibold">Vector / matrix transformer</h2>
          <p className="mt-1 text-sm text-muted">Drag î and ĵ or pick a preset; the unit square&apos;s area is the determinant.</p>
          <MatrixTransform showEigen title="Transform the plane" />
        </section>
        <section aria-labelledby="geo-h">
          <h2 id="geo-h" className="text-xl font-semibold">Geometry constructor</h2>
          <p className="mt-1 text-sm text-muted">Compass and straightedge: pick a tool, then click the board.</p>
          <GeometryBoard title="Free construction" />
        </section>
        <section aria-labelledby="frac-h">
          <h2 id="frac-h" className="text-xl font-semibold">Fractal explorer</h2>
          <p className="mt-1 text-sm text-muted">Pick c in the Mandelbrot set to see its Julia set; zoom with clicks or + / −.</p>
          <FractalExplorer title="Mandelbrot & Julia" />
        </section>
        <section aria-labelledby="graph-h">
          <h2 id="graph-h" className="text-xl font-semibold">Graph / network builder</h2>
          <p className="mt-1 text-sm text-muted">Add nodes and edges, then run Euler, BFS, Dijkstra, spanning trees or colouring.</p>
          <GraphNetwork preset="empty" presets title="Build a network" />
        </section>
        <section aria-labelledby="qc-h">
          <h2 id="qc-h" className="text-xl font-semibold">Quantum circuit simulator</h2>
          <p className="mt-1 text-sm text-muted">Up to 10 qubits: tap a wire to place gates, or load Bell, GHZ, Deutsch–Jozsa, Grover or QFT.</p>
          <QuantumCircuit title="Build a circuit" />
        </section>
        <section aria-labelledby="epi-h">
          <h2 id="epi-h" className="text-xl font-semibold">Fourier drawing machine</h2>
          <p className="mt-1 text-sm text-muted">Pick ✎ Draw and sketch any loop — spinning circles redraw it. More circles, sharper copy.</p>
          <Epicycles preset="heart" n={20} title="Draw with circles" />
        </section>
        <section aria-labelledby="lor-h">
          <h2 id="lor-h" className="text-xl font-semibold">Lorenz attractor</h2>
          <p className="mt-1 text-sm text-muted">Two almost identical starts drift apart: the butterfly effect. Change σ, ρ, β and watch the wings.</p>
          <LorenzAttractor title="Chaos in 3D" />
        </section>
        <section aria-labelledby="bloch-h">
          <h2 id="bloch-h" className="text-xl font-semibold">Bloch sphere</h2>
          <p className="mt-1 text-sm text-muted">One qubit is a point on a sphere. Apply gates and measure.</p>
          <BlochSphere theta={60} phi={120} title="A single qubit" />
        </section>
        <section aria-labelledby="prob-h">
          <h2 id="prob-h" className="text-xl font-semibold">Probability simulator</h2>
          <ProbabilitySim experiment="diceSum" k={2} picker title="Run an experiment" />
        </section>
        <section aria-labelledby="nn-h">
          <h2 id="nn-h" className="text-xl font-semibold">Neural network lab</h2>
          <p className="mt-1 text-sm text-muted">Pick a dataset, add layers and neurons, press train. Every neuron shows the picture it has learned.</p>
          <NetworkDiagram preset="spiral" hidden={[6, 6, 4]} features={["x", "y"]} activation="tanh" lr={0.03} title="Train a network" />
        </section>
        <section aria-labelledby="cnn-h">
          <h2 id="cnn-h" className="text-xl font-semibold">Draw for a CNN</h2>
          <p className="mt-1 text-sm text-muted">Draw a shape and watch every layer of a tiny convolutional network react, then see its guess.</p>
          <DrawToCNN start="star" transforms title="Draw and classify" />
        </section>
        <section aria-labelledby="gpt-h">
          <h2 id="gpt-h" className="text-xl font-semibold">Tiny GPT</h2>
          <p className="mt-1 text-sm text-muted">Type the start of a story; a 106k-parameter language model writes the rest, one letter at a time.</p>
          <TinyGPTPlayground title="Write with a tiny GPT" />
        </section>
        <section aria-labelledby="gan-h">
          <h2 id="gan-h" className="text-xl font-semibold">GAN duel</h2>
          <p className="mt-1 text-sm text-muted">A forger and a detective train against each other on 2D data. Draw your own real data to copy.</p>
          <GANDuel title="Forger vs detective" />
        </section>
        <section aria-labelledby="diff-h">
          <h2 id="diff-h" className="text-xl font-semibold">Diffusion swarm</h2>
          <p className="mt-1 text-sm text-muted">Noise a shape into static, then run the film backwards. Draw any shape you like.</p>
          <DiffusionSwarm shape="swiss" title="Noise in, shape out" />
        </section>
      </div>
    </LessonProvider>
  );
}
