"use client";
// @visual view
// @height 760
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { aeFloor, makeDoodles, pca, type AEMode } from "@/lib/ml/repr";
import { Pills } from "../aiKit";
import { PixelSheet, Stat } from "./pix";
import { useReprTrainer } from "./useReprTrainer";

export type BottleneckSqueezeProps = {
  title?: string;
  /** starting bottleneck width (default 2) */
  k?: number;
  /** largest width on the slider (default 8) */
  maxK?: number;
  /** "linear" (d → k → d, no squashing: the PCA twin) | "deep" (d → 32 → k → 32 → d, tanh) — default linear */
  mode?: AEMode;
  /** offer the linear / deep switch (default true) */
  modes?: boolean;
  /** doodle kinds (default 0, 1, 7, ring, cross) */
  kinds?: string[];
  /** start training when it scrolls into view (default true) */
  autoplay?: boolean;
  seed?: number;
  /**
   * on: "k" | "loss" (½ mean squared error) | "gap" (loss − PCA floor, linear mode) | "epoch"
   */
  task?: TaskSpec & { on?: "k" | "loss" | "gap" | "epoch" };
};

/**
 * BottleneckSqueeze — an autoencoder training live (in a Web Worker) on 150 tiny doodles (12×12 = 144 numbers each).
 * The picture must squeeze through k bottleneck neurons and be rebuilt on the other side; the code neurons glow with
 * their values for the first doodle. Slide k: with 1 neuron everything blurs to a blob, with 8 the doodles come back.
 * The loss chart shows training (pink) against the best any linear squeeze can do, the PCA floor (yellow dashed): a
 * linear autoencoder slides down onto it (Baldi & Hornik 1989). "deep" adds tanh layers and can beat the floor.
 * Links: "encoder" (1 blue), "code" (5 accent, bottleneck), "decoder" (2 green, rebuilt row), "floor" (3 yellow),
 * "loss" (4 pink).
 */
export function BottleneckSqueeze({ title = "Squeeze through the bottleneck", k: k0 = 2, maxK = 8, mode: mode0 = "linear", modes = true, kinds = ["0", "1", "7", "ring", "cross"], autoplay = true, seed = 3, task }: BottleneckSqueezeProps) {
  const announce = useAnnounce();
  const [k, setK] = useState(k0);
  const [mode, setMode] = useState<AEMode>(mode0);
  const box = useRef<HTMLDivElement>(null);
  const [seen, setSeen] = useState(false);
  const eL = useLink("encoder");
  const cL = useLink("code");
  const dL = useLink("decoder");
  const fL = useLink("floor");
  const lL = useLink("loss");
  const kindKey = kinds.join(",");
  const { X, p } = useMemo(() => {
    const d = makeDoodles({ size: 12, perKind: 30, kinds: kindKey.split(","), seed });
    return { X: d.X.map((x) => Array.from(x)), p: pca(d.X) };
  }, [kindKey, seed]);
  useEffect(() => {
    if (!box.current) return;
    const io = new IntersectionObserver(([e]) => e.isIntersecting && setSeen(true), { threshold: 0.25 });
    io.observe(box.current);
    return () => io.disconnect();
  }, []);
  const lr = mode === "linear" ? 0.01 : 0.004;
  const tr = useReprTrainer("ae", { k, mode, lr, seed }, X, { autoplay: autoplay && seen });
  const s = tr.snap?.kind === "ae" ? tr.snap : null;
  const floor = aeFloor(p, k);
  const loss = s?.loss ?? NaN;
  const P = 6;
  const inputs = useMemo(() => { const a = new Float32Array(P * 144); for (let i = 0; i < P; i++) a.set(X[i], i * 144); return a; }, [X]);
  const recon = useMemo(() => (s ? Float32Array.from(s.recon, (v) => Math.max(0, Math.min(1, v))) : null), [s]);
  const tv = { k, loss, gap: loss - floor, epoch: s?.epoch ?? 0 };
  const done = useTask(task, tv[task?.on ?? "loss"]);
  const hist = s?.history ?? [];
  const yMax = aeFloor(p, 0) * 1.05; // the loss of always drawing the average doodle
  const code = s ? Array.from(s.codes.slice(0, s.k)) : [];
  const cMax = Math.max(1e-6, ...(s ? Array.from(s.codes, Math.abs) : [1]));
  const setWidth = (v: number) => { setK(v); announce(`Bottleneck ${v} neuron${v === 1 ? "" : "s"}. Retraining.`); };
  const funnel = (k / maxK) * 70 + 8;

  return (
    <Frame
      title={title}
      desc={`${mode} autoencoder, 144 to ${k} to 144, epoch ${s?.epoch ?? 0}, loss ${fmt(loss, 3)}; the best linear squeeze (PCA) reaches ${fmt(floor, 3)}.`}
      controls={
        <>
          <PlayButton playing={tr.playing} onToggle={tr.toggle} />
          <Button onClick={() => tr.step(10)}>+10 epochs</Button>
          <Button onClick={() => tr.reset()}>Reset</Button>
          <Slider label="bottleneck k" value={k} min={1} max={maxK} step={1} onChange={setWidth} color="var(--accent)" />
          {modes && <Pills label="kind" value={mode} options={[{ v: "linear", label: "linear" }, { v: "deep", label: "deep (tanh)" }]} onChange={(m) => setMode(m)} />}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div ref={box} className="space-y-3">
        <svg viewBox="0 0 400 120" className="w-full" role="img" aria-label={`Funnel: 144 pixels squeeze into ${k} code neurons and expand back to 144.`}>
          <path {...eL.props} d={`M10,8 L170,${60 - funnel / 2} L170,${60 + funnel / 2} L10,112Z`} fill="var(--link-1)" fillOpacity={eL.on ? 0.4 : 0.18} stroke="var(--link-1)" />
          <path {...dL.props} d={`M390,8 L230,${60 - funnel / 2} L230,${60 + funnel / 2} L390,112Z`} fill="var(--link-2)" fillOpacity={dL.on ? 0.4 : 0.18} stroke="var(--link-2)" />
          <text x={22} y={64} fontSize={12} fill="var(--ink)">144 pixels in</text>
          <text x={378} y={64} fontSize={12} textAnchor="end" fill="var(--ink)">144 out</text>
          <g {...cL.props}>
            {Array.from({ length: k }, (_, i) => {
              const stp = Math.max(9, Math.min(16, funnel / k));
              const cy = 60 + (i - (k - 1) / 2) * stp;
              const v = code[i] ?? 0;
              return (
                <g key={i}>
                  <circle cx={200} cy={cy} r={stp / 2 - 1} fill="var(--accent)" fillOpacity={0.15 + 0.85 * Math.min(1, Math.abs(v) / cMax)} stroke="var(--accent)" strokeWidth={cL.on ? 2.5 : 1.2} />
                </g>
              );
            })}
            <text x={200} y={118} fontSize={11} textAnchor="middle" fill="var(--accent)">{k} code number{k === 1 ? "" : "s"}</text>
          </g>
        </svg>
        <div className="grid grid-cols-[3.5rem_minmax(0,1fr)] items-center gap-2 text-xs">
          <span className="text-muted" style={{ color: "var(--link-1)" }}>in</span>
          <PixelSheet data={inputs} n={12} count={P} cols={P} gap={2} className="w-full rounded-md" />
          <span {...dL.props} style={{ color: "var(--link-2)" }}>rebuilt</span>
          <span {...dL.props}><PixelSheet data={recon} n={12} count={P} cols={P} gap={2} tone="--link-2" className="w-full rounded-md" /></span>
        </div>
        <div className="grid items-start gap-3 sm:grid-cols-[minmax(0,1fr)_auto]">
          <svg viewBox="0 0 300 110" className="w-full rounded-md border border-line bg-surface-2" role="img" aria-label={`Training loss ${fmt(loss, 3)} against the PCA floor ${fmt(floor, 3)}.`}>
            <line {...fL.props} x1={0} x2={300} y1={100 - (floor / yMax) * 92} y2={100 - (floor / yMax) * 92} stroke="var(--link-3)" strokeWidth={fL.on ? 3 : 1.6} strokeDasharray="5 4" />
            <text x={296} y={96 - (floor / yMax) * 92} fontSize={9} textAnchor="end" fill="var(--link-3)">PCA floor (k = {k})</text>
            <path {...lL.props} d={hist.map((v, i) => `${i ? "L" : "M"}${((i / Math.max(1, hist.length - 1)) * 296 + 2).toFixed(1)},${(100 - (Math.min(v, yMax) / yMax) * 92).toFixed(1)}`).join("")} fill="none" stroke="var(--link-4)" strokeWidth={lL.on ? 3 : 2} />
            <text x={4} y={12} fontSize={9} fill="var(--muted)">loss over training</text>
          </svg>
          <div className="flex gap-2 sm:flex-col">
            <Stat label="epoch" value={String(s?.epoch ?? 0)} />
            <Stat {...lL.props} label="loss" value={fmt(loss, 3)} color="var(--link-4)" />
            <Stat {...fL.props} label="PCA floor" value={fmt(floor, 3)} color="var(--link-3)" />
          </div>
        </div>
        {s?.diverged && <p className="text-sm" style={{ color: "var(--bad)" }}>Training blew up. Press Reset.</p>}
      </div>
    </Frame>
  );
}

export const demo: BottleneckSqueezeProps = { autoplay: false };
