"use client";
// @visual view
// @height 720
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { CURVES, evalRelu, mlp1, relu, reluInterp, reluPart, sampledFn, supError } from "@/lib/ml/neural";
import { useTrainer } from "../useTrainer";
import { Pills } from "../aiKit";

type CurveName = keyof typeof CURVES;

export type ReLUBumpBuilderProps = {
  /** starting curve: wave | smile | step | heartbeat | zigzag (default "wave"); the learner can also draw one */
  curve?: CurveName;
  curves?: CurveName[];
  /** hidden ReLU neurons (default 6; 1–40 when building, 1–24 when training) */
  neurons?: number;
  /** "build": the exact construction (each neuron adds a kink at an evenly spaced knot);
   *  "train": gradient descent (Adam) in a Web Worker finds its own kinks (default "build") */
  mode?: "build" | "train";
  /** show the mode switch (default true) */
  modes?: boolean;
  /** build mode: draw the pieces as "ramps" (one per neuron) or "bumps" (towers of 3 ReLUs; default "ramps") */
  view?: "ramps" | "bumps";
  /** let the learner draw the target (default true) */
  draw?: boolean;
  title?: string;
  /** Visual exercise. `on`: "error" (largest gap between curve and network), "neurons", "epoch" (train mode). */
  task?: TaskSpec & { on?: "error" | "neurons" | "epoch" };
};

const NS = 65; // target samples on [−1, 1]
const W = 400;
const H = 260;
const YR = 1.25;
const sx = (x: number) => ((x + 1) / 2) * W;
const sy = (y: number) => H / 2 - (y / YR) * (H / 2);
const xAt = (i: number) => -1 + (2 * i) / (NS - 1);
const PART_COLORS = ["var(--link-1)", "var(--link-2)", "var(--link-4)", "var(--link-3)"];

/**
 * ReLUBumpBuilder — universal approximation you can draw. Draw any curve (drag across the box; keyboard: arrows move a
 * cursor, Up/Down raise or lower the curve there), choose how many ReLU neurons the one hidden layer gets, and watch the
 * network's output (accent) follow it. Build mode is the constructive proof: neuron k switches on at an evenly spaced
 * knot and bends the line, so n neurons give the broken line through n + 1 points of your curve; "bumps" shows the same
 * function as towers, each made of three ReLUs. Train mode lets gradient descent place the kinks itself (Web Worker;
 * Play / Step / Reset). The readout is the largest gap between curve and network: it shrinks like 1/n² on smooth
 * curves, but a jump (the "step" preset) never closes. Links: "target" (1 blue, your curve), "sum" (5 accent, the
 * network's output), "parts" (2 green, the individual neurons), "knots" (3 yellow, where each neuron switches on).
 */
export function ReLUBumpBuilder({ curve: c0 = "wave", curves = ["wave", "smile", "heartbeat", "zigzag", "step"], neurons: n0 = 6, mode: m0 = "build", modes = true, view: v0 = "ramps", draw = true, title = "Build any curve out of ReLUs", task }: ReLUBumpBuilderProps) {
  const announce = useAnnounce();
  const [preset, setPreset] = useState<CurveName | null>(c0);
  const [ys, setYs] = useState<number[]>(() => Array.from({ length: NS }, (_, i) => CURVES[c0].f(xAt(i))));
  const [mode, setMode] = useState(m0);
  const [nB, setNB] = useState(Math.max(1, Math.min(40, n0)));
  const [nT, setNT] = useState(Math.max(1, Math.min(24, n0)));
  const [view, setView] = useState(v0);
  const [cursor, setCursor] = useState<number | null>(null);
  const svg = useRef<SVGSVGElement>(null);
  const last = useRef<number | null>(null);
  const tL = useLink("target");
  const sL = useLink("sum");
  const pL = useLink("parts");
  const kL = useLink("knots");

  const target = useMemo(() => sampledFn(ys), [ys]);
  const model = useMemo(() => reluInterp(target, nB), [target, nB]);

  // ---- train mode (worker)
  const data = useMemo(() => ({ train: Array.from({ length: 49 }, (_, i) => { const x = -1 + i / 24; return { x, y: 0, label: target(x) }; }), test: [] }), [target]);
  const cfg = useMemo(() => ({ hidden: [nT], activation: "relu" as const, features: ["x" as const], problem: "regression" as const, optimizer: "adam" as const, lr: 0.01, batch: 16, seed: 3, grid: 0, neuronGrid: 0, speed: 4, maxEpochs: 4000 }), [nT]);
  const tr = useTrainer(cfg, data);
  const s = tr.snap && tr.snap.sizes.join() === `1,${nT},1` ? tr.snap : null;

  const n = mode === "build" ? nB : nT;
  const net = (x: number) => (mode === "build" ? evalRelu(model, x) : s ? mlp1(s.W, s.b, s.sizes, s.acts, x) : 0);
  const err = mode === "train" && !s ? NaN : supError(target, net, -1, 1, 401);
  const tv: Record<string, number> = { error: err, neurons: n, epoch: s?.epoch ?? 0 };
  const done = useTask(task, tv[task?.on ?? "error"]);

  // ---- drawing
  const setRange = (i0: number, y0: number, i1: number, y1: number) => {
    setYs((old) => {
      const nx = old.slice();
      const [a, b] = i0 <= i1 ? [i0, i1] : [i1, i0];
      for (let i = a; i <= b; i++) {
        const t = b === a ? 1 : (i - i0) / (i1 - i0);
        nx[i] = Math.max(-1.1, Math.min(1.1, y0 + (y1 - y0) * (Number.isFinite(t) ? t : 1)));
      }
      return nx;
    });
    setPreset(null);
  };
  const toData = (e: React.PointerEvent): [number, number] => {
    const r = svg.current!.getBoundingClientRect();
    const i = Math.max(0, Math.min(NS - 1, Math.round(((e.clientX - r.left) / r.width) * (NS - 1))));
    const y = (((r.height / 2 - (e.clientY - r.top)) / (r.height / 2)) * YR);
    return [i, y];
  };
  const prevY = useRef(0);
  const onDown = (e: React.PointerEvent) => {
    if (!draw) return;
    svg.current!.setPointerCapture(e.pointerId);
    const [i, y] = toData(e);
    last.current = i;
    prevY.current = y;
    setRange(i, y, i, y);
  };
  const onMove = (e: React.PointerEvent) => {
    if (last.current === null) return;
    const [i, y] = toData(e);
    setRange(last.current, prevY.current, i, y);
    last.current = i;
    prevY.current = y;
  };
  const onUp = () => {
    if (last.current !== null) announce("New curve drawn.");
    last.current = null;
  };
  const onKey = (e: React.KeyboardEvent) => {
    if (!draw) return;
    const c = cursor ?? (NS - 1) / 2;
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      setCursor(Math.max(0, Math.min(NS - 1, c + (e.key === "ArrowLeft" ? -2 : 2))));
    } else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
      e.preventDefault();
      const d = (e.key === "ArrowUp" ? 1 : -1) * (e.shiftKey ? 0.3 : 0.1);
      setYs((old) => old.map((v, i) => Math.max(-1.1, Math.min(1.1, v + d * Math.exp(-(((i - c) / 5) ** 2))))));
      setPreset(null);
      announce(`Curve at x = ${fmt(xAt(c))} is now ${fmt(ys[c] + d)}`);
    }
  };

  // ---- pictures
  const curvePath = (f: (x: number) => number, res = 200) => {
    let d = "";
    for (let i = 0; i <= res; i++) {
      const x = -1 + (2 * i) / res;
      d += `${i ? "L" : "M"}${sx(x).toFixed(1)},${sy(Math.max(-YR * 1.4, Math.min(YR * 1.4, f(x)))).toFixed(1)}`;
    }
    return d;
  };
  const targetD = useMemo(() => curvePath(target, NS - 1), [target]);  
  const sumD = curvePath(net, 240);

  type Part = { d: string; fill?: boolean; color: string; dead?: boolean };
  const parts: Part[] = [];
  const knots: { x: number; dead?: boolean }[] = [];
  if (mode === "build") {
    const h = 2 / nB;
    if (view === "ramps") {
      for (let k = 0; k < nB; k++) {
        parts.push({ d: curvePath((x) => reluPart(model, k, x) + (k === 0 ? model.c : 0), 60), color: PART_COLORS[k % 4] });
        knots.push({ x: model.knots[k] });
      }
    } else {
      for (let k = 0; k <= nB; k++) {
        const m = -1 + k * h;
        const yk = target(m);
        // the tower yₖ·hat(x; m, h), cut to [−1, 1] (the two end towers are half towers)
        const xsK = [m - h, m, m + h].map((x) => Math.max(-1, Math.min(1, x)));
        const pts = xsK.map((x) => `${sx(x).toFixed(1)},${sy(yk * Math.max(0, 1 - Math.abs(x - m) / h)).toFixed(1)}`);
        parts.push({ d: `M${sx(xsK[0]).toFixed(1)},${sy(0)}L${pts.join("L")}L${sx(xsK[2]).toFixed(1)},${sy(0)}Z`, fill: true, color: PART_COLORS[k % 4] });
        knots.push({ x: m });
      }
    }
  } else if (s) {
    for (let k = 0; k < nT; k++) {
      const w = s.W[0][k];
      const b = s.b[0][k];
      const v = s.W[1][k];
      const dead = Math.abs(w) + b <= 0;
      parts.push({ d: curvePath((x) => v * relu(w * x + b), 60), color: PART_COLORS[k % 4], dead });
      if (Math.abs(w) > 1e-6 && Math.abs(-b / w) <= 1) knots.push({ x: -b / w, dead });
    }
  }
  const deadCount = parts.filter((p) => p.dead).length;
  const errText = Number.isFinite(err) ? fmt(err, 3) : "–";
  const bumpsUse = view === "bumps" && mode === "build";

  return (
    <Frame
      title={title}
      desc={`${mode === "build" ? "Exact construction" : "Gradient descent"} with ${n} ReLU neurons. Largest gap between your curve and the network: ${errText}.${mode === "train" ? ` Epoch ${s?.epoch ?? 0}.` : ""}${deadCount ? ` ${deadCount} neurons are off everywhere.` : ""}`}
      controls={
        <>
          <Pills label="Curve" value={preset ?? ("" as CurveName)} options={curves.map((v) => ({ v, label: CURVES[v].label }))} onChange={(v) => { setPreset(v); setYs(Array.from({ length: NS }, (_, i) => CURVES[v].f(xAt(i)))); announce(`${CURVES[v].label} curve`); }} />
          {modes && <Pills label="Who places the kinks" value={mode} options={[{ v: "build", label: "we do (exact)" }, { v: "train", label: "gradient descent" }]} onChange={(v) => { setMode(v); announce(v === "build" ? "Exact construction" : "Training with gradient descent: press Play"); }} />}
          {mode === "build" ? (
            <Slider label="neurons" value={nB} min={1} max={40} step={1} onChange={setNB} color="var(--link-2)" />
          ) : (
            <Slider label="neurons" value={nT} min={1} max={24} step={1} onChange={setNT} color="var(--link-2)" />
          )}
          {mode === "build" && <Pills label="Show pieces as" value={view} options={[{ v: "ramps", label: "ramps" }, { v: "bumps", label: "bumps" }]} onChange={setView} />}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {mode === "train" && (
        <div className="mb-3 flex flex-wrap items-center gap-2">
          <PlayButton playing={tr.playing} onToggle={tr.toggle} />
          <Button onClick={() => tr.step(20)}>Step ×20</Button>
          <Button onClick={() => { tr.reset(); announce("New random neurons."); }}>↺ Reset</Button>
          <span className="font-mono text-sm tabular-nums text-muted">epoch <span className="text-ink">{s?.epoch ?? 0}</span></span>
        </div>
      )}
      <div
        role="group"
        tabIndex={draw ? 0 : -1}
        aria-label={draw ? "Drawing area. Drag to draw a curve. Keyboard: Left and Right move a cursor, Up and Down raise or lower the curve there." : "The curve and the network's output"}
        onKeyDown={onKey}
        onFocus={() => setCursor((c) => c ?? (NS - 1) / 2)}
        onBlur={() => setCursor(null)}
        className="rounded-xl outline-offset-2"
      >
        <svg
          ref={svg}
          viewBox={`0 0 ${W} ${H}`}
          className={`w-full touch-none select-none rounded-xl border border-line bg-surface-2 ${draw ? "cursor-crosshair" : ""}`}
          aria-hidden
          onPointerDown={onDown}
          onPointerMove={onMove}
          onPointerUp={onUp}
          onPointerCancel={onUp}
        >
          <line x1={0} x2={W} y1={sy(0)} y2={sy(0)} stroke="var(--ink)" strokeOpacity={0.25} />
          {[-0.5, 0.5].map((t) => <line key={t} x1={sx(t)} x2={sx(t)} y1={0} y2={H} stroke="var(--ink)" strokeOpacity={0.06} />)}
          <g {...pL.props} opacity={pL.on ? 1 : 0.75}>
            {parts.map((p, k) => (
              <path key={k} d={p.d} fill={p.fill ? p.color : "none"} fillOpacity={p.fill ? 0.18 : 0} stroke={p.dead ? "var(--muted)" : p.color} strokeOpacity={p.dead ? 0.35 : 0.8} strokeWidth={pL.on ? 2.4 : 1.4} strokeDasharray={p.dead ? "2 3" : undefined} />
            ))}
          </g>
          <path d={targetD} fill="none" stroke="var(--link-1)" strokeWidth={tL.on ? 9 : 7} strokeOpacity={0.45} strokeLinecap="round" strokeLinejoin="round" {...tL.props} />
          <path d={sumD} fill="none" stroke="var(--accent)" strokeWidth={sL.on ? 4.5 : 3} strokeLinejoin="round" {...sL.props} />
          <g {...kL.props}>
            {knots.map((k, i) => (
              <path key={i} d={`M${sx(k.x)},${H - 11}l-5,9h10z`} fill={k.dead ? "var(--muted)" : "var(--link-3)"} opacity={kL.on ? 1 : 0.8} />
            ))}
          </g>
          {cursor !== null && <line x1={sx(xAt(cursor))} x2={sx(xAt(cursor))} y1={0} y2={H} stroke="var(--ink)" strokeWidth={2} strokeDasharray="4 3" />}
        </svg>
      </div>
      <p className="mt-2 flex flex-wrap gap-x-4 gap-y-1 font-mono text-sm tabular-nums">
        <span style={{ color: "var(--link-2)" }}>{n} neuron{n === 1 ? "" : "s"}{bumpsUse ? ` → ${n + 1} bumps` : ""}</span>
        <span>largest gap <span style={{ color: "var(--accent)" }}>{errText}</span></span>
        {deadCount > 0 && <span style={{ color: "var(--link-4)" }}>{deadCount} off everywhere</span>}
      </p>
      <p className="mt-1 text-xs text-muted">
        <span style={{ color: "var(--link-1)" }}>━ your curve</span> · <span style={{ color: "var(--accent)" }}>━ the network</span> · <span style={{ color: "var(--link-3)" }}>▲ where a neuron switches on</span>
        {draw ? " · drag in the box to draw" : ""}
      </p>
    </Frame>
  );
}

export const demo: ReLUBumpBuilderProps = { curve: "wave", neurons: 6 };
