"use client";
// @visual view
// @height 720
import { useMemo, useState } from "react";
import { Frame, Slider, fmt } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { makeDoodles, pca, pcaProject, pcaReconstruct } from "@/lib/ml/repr";
import { PixelSheet } from "./pix";

export type EigenDoodlesProps = {
  title?: string;
  /** doodle kinds: digits "0"–"9" or ring, square, triangle, plus, cross, bar (default 0, 1, 7, ring, cross) */
  kinds?: string[];
  /** doodles per kind (default 30) */
  perKind?: number;
  /** starting number of components k (default 3) */
  k?: number;
  /** picture size in pixels per side (default 12) */
  size?: number;
  seed?: number;
  /** on: "k" | "kept" (fraction of variance kept, 0–1) | "error" (mean squared reconstruction error) */
  task?: TaskSpec & { on?: "k" | "kept" | "error" };
};

/**
 * EigenDoodles — PCA on real pictures. 150 small doodles (each a point in 144-dimensional space) are decomposed
 * into "eigen-doodles": the principal directions, drawn as images (orange = add ink, blue = remove ink). Any doodle
 * is rebuilt as the average doodle plus k eigen-doodles with the right amounts (the bars). Slide k: the scree chart
 * shows how much spread each component carries, and the rebuilt pictures sharpen. Click a doodle to pick it.
 * Links: "mean" (3 yellow, average doodle), "components" (5 accent, eigen-doodles + scree bars kept),
 * "coef" (1 blue, the amounts), "recon" (2 green, rebuilt pictures), "error" (4 pink, what is still missing).
 */
export function EigenDoodles({ title = "Eigen-doodles", kinds = ["0", "1", "7", "ring", "cross"], perKind = 30, k: k0 = 3, size = 12, seed = 2, task }: EigenDoodlesProps) {
  const [k, setK] = useState(k0);
  const [pick, setPick] = useState(0);
  const mL = useLink("mean");
  const cL = useLink("components");
  const fL = useLink("coef");
  const rL = useLink("recon");
  const eL = useLink("error");
  const kindKey = kinds.join(",");
  const { data, p } = useMemo(() => {
    const d = makeDoodles({ size, perKind, kinds: kindKey.split(","), seed });
    return { data: d, p: pca(d.X) };
  }, [size, perKind, kindKey, seed]);
  const d2 = size * size;
  const SHOW = 8;
  const samples = useMemo(() => {
    const out: number[] = [];
    const seen = new Set<number>();
    for (let i = 0; i < data.X.length && out.length < SHOW; i++) if (!seen.has(data.y[i]) || seen.size >= kindKey.split(",").length) { seen.add(data.y[i]); out.push(i); }
    return out;
  }, [data, kindKey]);
  const orig = useMemo(() => { const a = new Float32Array(SHOW * d2); samples.forEach((s, q) => a.set(data.X[s], q * d2)); return a; }, [samples, data, d2]);
  const recon = useMemo(() => { const a = new Float32Array(SHOW * d2); samples.forEach((s, q) => a.set(Array.from(pcaReconstruct(p, data.X[s], k), (v) => Math.max(0, Math.min(1, v))), q * d2)); return a; }, [samples, data, p, k, d2]);
  const NE = 8;
  const eig = useMemo(() => {
    const a = new Float32Array(NE * d2);
    p.vectors.slice(0, NE).forEach((e, q) => { const mx = Math.max(...Array.from(e, Math.abs)) || 1; for (let i = 0; i < d2; i++) a[q * d2 + i] = e[i] / mx; });
    return a;
  }, [p, d2]);
  const mean = useMemo(() => Float32Array.from(p.mean), [p]);
  const x = data.X[samples[pick]];
  const coef = pcaProject(p, x, Math.min(k, 8));
  const cMax = Math.max(1e-6, ...pcaProject(p, x, 8).map(Math.abs));
  const kept = p.values.slice(0, k).reduce((s, v) => s + v, 0) / p.total;
  const err = p.values.slice(k).reduce((s, v) => s + v, 0);
  const done = useTask(task, { k, kept, error: err }[task?.on ?? "kept"]);
  const SC = 24;
  const vmax = p.values[0];
  const resid = useMemo(() => { const r = pcaReconstruct(p, x, k); return Float32Array.from(x, (v, i) => Math.min(1, Math.abs(v - r[i]))); }, [p, x, k]);
  const one = (q: number) => new Float32Array(recon.buffer, q * d2 * 4, d2);

  return (
    <Frame
      title={title}
      desc={`${data.X.length} doodles of ${size} by ${size} pixels. Using ${k} of ${d2} components keeps ${fmt(kept * 100, 0)} percent of the variance; mean squared error ${fmt(err, 3)}.`}
      controls={<Slider label="components k" value={k} min={0} max={30} step={1} onChange={setK} color="var(--accent)" />}
    >
      <TaskBanner task={task} done={done} />
      <div className="space-y-3">
        <div>
          <p className="mb-1 text-xs text-muted">pick a doodle · top: real · bottom: rebuilt from {k} component{k === 1 ? "" : "s"}</p>
          <div className="grid grid-cols-8 gap-1">
            {samples.map((s, q) => (
              <button key={s} type="button" aria-pressed={q === pick} aria-label={`Doodle ${q + 1} (${kindKey.split(",")[data.y[s]]})`} onClick={() => setPick(q)} className="rounded-md border border-line p-0.5 aria-pressed:border-accent">
                <PixelSheet data={new Float32Array(orig.buffer, q * d2 * 4, d2)} n={size} count={1} cols={1} gap={0} className="w-full rounded-sm" />
                <span {...rL.props} className="mt-0.5 block"><PixelSheet data={one(q)} n={size} count={1} cols={1} gap={0} tone="--link-2" className="w-full rounded-sm" /></span>
              </button>
            ))}
          </div>
        </div>
        <div className="grid gap-3 sm:grid-cols-2">
          <div>
            <p className="mb-1 text-xs text-muted">the recipe for the picked doodle</p>
            <div className="flex items-center gap-1.5 text-xs">
              <span {...mL.props} className="w-12 shrink-0"><PixelSheet data={mean} n={size} count={1} cols={1} gap={0} tone="--link-3" className="w-full rounded-sm" /></span>
              <span className="text-muted">+</span>
              <div className="grid flex-1 grid-cols-8 gap-1" {...cL.props}>
                {Array.from({ length: 8 }, (_, q) => (
                  <div key={q} style={{ opacity: q < k ? 1 : 0.25 }}>
                    <PixelSheet data={new Float32Array(eig.buffer, q * d2 * 4, d2)} n={size} count={1} cols={1} gap={0} signed className="w-full rounded-sm" />
                    <svg viewBox="0 0 20 30" className="w-full" aria-hidden {...fL.props}>
                      <line x1={0} x2={20} y1={15} y2={15} stroke="var(--line)" />
                      {q < k && <rect x={5} width={10} y={coef[q] >= 0 ? 15 - (coef[q] / cMax) * 14 : 15} height={Math.abs(coef[q] / cMax) * 14} fill="var(--link-1)" opacity={fL.on ? 1 : 0.8} />}
                    </svg>
                  </div>
                ))}
              </div>
            </div>
            <div className="mt-2 flex items-center gap-2 text-xs">
              <span className="w-16 shrink-0"><PixelSheet data={one(pick)} n={size} count={1} cols={1} gap={0} tone="--link-2" className="w-full rounded-sm" /></span>
              <span className="text-muted">rebuilt</span>
              <span {...eL.props} className="ml-2 w-16 shrink-0"><PixelSheet data={resid} n={size} count={1} cols={1} gap={0} tone="--link-4" className="w-full rounded-sm" /></span>
              <span className="text-muted">still missing</span>
            </div>
          </div>
          <div>
            <p className="mb-1 text-xs text-muted">scree: spread carried by each component</p>
            <svg viewBox="0 0 240 110" className="w-full rounded-md border border-line bg-surface-2" role="img" aria-label={`Scree plot. The first component carries ${fmt((100 * p.values[0]) / p.total, 0)} percent of the variance; ${k} components carry ${fmt(kept * 100, 0)} percent.`}>
              {p.values.slice(0, SC).map((v, i) => (
                <rect key={i} {...(i < k ? cL.props : eL.props)} x={6 + i * 9.5} y={96 - (v / vmax) * 84} width={7} height={(v / vmax) * 84} fill={i < k ? "var(--accent)" : "var(--link-4)"} opacity={i < k ? 0.95 : 0.45} />
              ))}
              <path d={p.values.slice(0, SC).map((_, i) => `${i ? "L" : "M"}${(9.5 + i * 9.5).toFixed(1)},${(96 - (p.values.slice(0, i + 1).reduce((s, v) => s + v, 0) / p.total) * 84).toFixed(1)}`).join("")} fill="none" stroke="var(--ink)" strokeWidth={1.2} strokeDasharray="3 2" />
              <text x={234} y={10} textAnchor="end" fontSize={9} fill="var(--muted)">dashed: running total</text>
              <line x1={4} x2={236} y1={96.5} y2={96.5} stroke="var(--line)" />
              <text x={6} y={107} fontSize={9} fill="var(--muted)">1</text>
              <text x={6 + 23 * 9.5} y={107} fontSize={9} fill="var(--muted)">24</text>
            </svg>
            <p className="mt-1 font-mono text-xs tabular-nums">
              <span style={{ color: "var(--accent)" }}>kept {fmt(kept * 100, 1)}%</span>{" · "}
              <span style={{ color: "var(--link-4)" }}>error {fmt(err, 3)}</span>{" · "}
              <span className="text-muted">{k} of {d2} numbers</span>
            </p>
          </div>
        </div>
      </div>
    </Frame>
  );
}

export const demo: EigenDoodlesProps = {};
