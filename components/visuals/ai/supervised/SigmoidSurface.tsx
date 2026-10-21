"use client";
// @visual view
// @height 780
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { gridPoint } from "@/lib/ml/nn";
import { linearlySeparable, logAccuracy, logGrad, logLoss, sigmoid, twoBlobs, type LP, type P2 } from "@/lib/ml/supervised";
import { Heatmap, PX, PY, PlaneGrid, classColor } from "../aiKit";
import { svgPoint } from "../training/parts";
import { makeIso, wireframe } from "./iso";

type Preset = "overlap" | "separable" | "xor";
export type SigmoidSurfaceProps = {
  /** Data: "overlap" (two noisy blobs), "separable" (two tight blobs), "xor" (four corners). Default "overlap". */
  preset?: Preset;
  /** Offer the preset buttons (default true). */
  presets?: boolean;
  /** Starting weights w = (w₁, w₂) and bias b (default [0.5, −0.3], 0). */
  w?: [number, number];
  b?: number;
  /** Learning rate for Train (default 1.5). */
  lr?: number;
  seed?: number;
  title?: string;
  /** on: "loss" (mean cross-entropy, nats), "accuracy" (0–1), "norm" (‖w‖, the steepness), "epoch" */
  task?: TaskSpec & { on?: "loss" | "accuracy" | "norm" | "epoch" };
};

const GN = 40;
const SW = 340;
const SH = 270;
const XOR: LP[] = [
  [0.55, 0.55, 1], [0.7, 0.4, 1], [0.4, 0.75, 1], [-0.55, -0.55, 1], [-0.7, -0.4, 1], [-0.4, -0.75, 1],
  [0.55, -0.55, 0], [0.7, -0.4, 0], [0.4, -0.75, 0], [-0.55, 0.55, 0], [-0.7, 0.4, 0], [-0.4, 0.75, 0],
].map(([x, y, label]) => ({ x, y, label }));

/**
 * SigmoidSurface — logistic regression as a smooth ramp. Left: the plane, shaded by p(orange) = σ(w·x + b), with the
 * decision line p = ½. Drag the line (centre handle) to shift it, drag the arrow tip to turn it and make it steeper
 * (keys: Tab to a handle, then arrows). Right: the same p as a 3D surface; each example sits at height 1 (orange) or
 * 0 (blue), and the pink stick is how wrong the ramp is there. Train runs gradient descent on cross-entropy. On
 * separable data the loss keeps falling only by making the ramp steeper forever (‖w‖ → ∞); on XOR no ramp fits.
 * Links: "ramp" (5 accent, the surface and shading), "boundary" (1 blue, the p = ½ line), "w" (2 green, the arrow),
 * "loss" (4 pink, error sticks and the loss), "b" (3 yellow, the centre handle).
 */
export function SigmoidSurface({ preset: p0 = "overlap", presets = true, w: w0 = [0.5, -0.3], b: b0 = 0, lr = 1.5, seed = 5, title = "The sigmoid ramp", task }: SigmoidSurfaceProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [preset, setPreset] = useState<Preset>(p0);
  const [w, setW] = useState<P2>(w0);
  const [b, setB] = useState(b0);
  const [epoch, setEpoch] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [yaw, setYaw] = useState(-0.5);
  const drag = useRef<"c" | "t" | "turn" | null>(null);
  const rL = useLink("ramp");
  const bdL = useLink("boundary");
  const wL = useLink("w");
  const lL = useLink("loss");
  const bL = useLink("b");

  const data = useMemo(() => (preset === "xor" ? XOR : twoBlobs(28, [0.38, 0.22], preset === "separable" ? 0.13 : 0.3, seed)), [preset, seed]);
  const sep = useMemo(() => linearlySeparable(data), [data]);
  const loss = logLoss(data, w, b);
  const acc = logAccuracy(data, w, b);
  const norm = Math.hypot(w[0], w[1]);
  const tv = { loss, accuracy: acc, norm, epoch };
  const done = useTask(task, tv[task?.on ?? "loss"]);

  const trainN = (n: number) => {
    let ww = w;
    let bb = b;
    for (let i = 0; i < n; i++) {
      const g = logGrad(data, ww, bb);
      ww = [ww[0] - lr * g[0], ww[1] - lr * g[1]];
      bb -= lr * g[2];
      if (Math.hypot(ww[0], ww[1]) > 60) break;
    }
    setW(ww);
    setB(bb);
    setEpoch((e) => e + n);
  };
  useRaf(playing, () => {
    trainN(3);
    if (epoch > 3000 || norm > 60) setPlaying(false);
  });

  const grid = useMemo(() => {
    const g = new Float32Array(GN * GN);
    for (let j = 0; j < GN; j++)
      for (let i = 0; i < GN; i++) {
        const [x, y] = gridPoint(i, j, GN);
        g[j * GN + i] = sigmoid(w[0] * x + w[1] * y + b);
      }
    return g;
  }, [w, b]);
  // geometry of the decision line: closest point to the origin c = −b w/‖w‖², tip = c + w / 4 (clamped)
  const n2 = Math.max(1e-6, norm * norm);
  const c: P2 = [(-b * w[0]) / n2, (-b * w[1]) / n2];
  const cc: P2 = [Math.max(-0.9, Math.min(0.9, c[0])), Math.max(-0.9, Math.min(0.9, c[1]))];
  const arrowLen = Math.min(0.75, 0.08 * norm + 0.12);
  const tip: P2 = [cc[0] + (w[0] / Math.max(norm, 1e-6)) * arrowLen, cc[1] + (w[1] / Math.max(norm, 1e-6)) * arrowLen];
  const dir: P2 = [-w[1] / Math.max(norm, 1e-6), w[0] / Math.max(norm, 1e-6)];
  const lineD = `M${PX(c[0] - 3 * dir[0])},${PY(c[1] - 3 * dir[1])}L${PX(c[0] + 3 * dir[0])},${PY(c[1] + 3 * dir[1])}`;
  const setFromTip = (t: P2) => {
    // keep the line through cc, set direction and steepness from the tip
    const v: P2 = [t[0] - cc[0], t[1] - cc[1]];
    const len = Math.hypot(v[0], v[1]);
    if (len < 0.05) return;
    const nn = Math.max(0.1, (Math.min(0.75, len) - 0.12) / 0.08);
    const nw: P2 = [(v[0] / len) * nn, (v[1] / len) * nn];
    setW(nw);
    setB(-(nw[0] * cc[0] + nw[1] * cc[1]));
  };
  const setCentre = (p: P2) => setB(-(w[0] * p[0] + w[1] * p[1]));
  const reset = (pr: Preset = preset) => {
    setPlaying(false);
    setW(w0);
    setB(b0);
    setEpoch(0);
    setPreset(pr);
  };

  const iso = makeIso([-1, 1], [-1, 1], [0, 1], SW, SH, yaw, 0.6, 0.85);
  const wire = wireframe((x, y) => sigmoid(w[0] * x + w[1] * y + b), [-1, 1], [-1, 1], iso, 14, 24);
  const level = Array.from({ length: 41 }, (_, i) => -3 + (i / 40) * 6)
    .map((t) => [c[0] + t * dir[0], c[1] + t * dir[1]] as P2)
    .filter(([x, y]) => Math.abs(x) <= 1 && Math.abs(y) <= 1)
    .map((p, i) => `${i ? "L" : "M"}${iso.p(p[0], p[1], 0.5).map((v) => v.toFixed(1)).join(" ")}`)
    .join("");
  const corners = ([[-1, -1], [1, -1], [1, 1], [-1, 1]] as P2[]).map((p) => iso.p(p[0], p[1], 0));

  const warn = sep && norm > 12 ? "Every point is on the right side, so Train keeps making the ramp steeper: the loss creeps toward 0 but never gets there." : preset === "xor" && epoch > 100 ? "No single ramp can put both orange corners high and both blue corners low." : "";

  return (
    <Frame
      title={title}
      desc={`w = (${fmt(w[0], 2)}, ${fmt(w[1], 2)}), b = ${fmt(b, 2)}, steepness ${fmt(norm, 2)}. Cross-entropy ${fmt(loss, 3)}, accuracy ${Math.round(acc * 100)}% on ${data.length} points. ${warn}`}
      controls={
        <>
          <div className="flex flex-wrap gap-2">
            <PlayButton playing={playing} onToggle={() => (reduced ? trainN(200) : setPlaying(!playing))} />
            <Button onClick={() => { setPlaying(false); trainN(1); }}>Step</Button>
            <Button onClick={() => { reset(); announce("Weights reset."); }}>Reset</Button>
            {presets &&
              (["overlap", "separable", "xor"] as Preset[]).map((p) => (
                <Button key={p} pressed={preset === p} onClick={() => { reset(p); announce(`${p} data.`); }}>
                  {p === "overlap" ? "Overlapping" : p === "separable" ? "Separable" : "XOR"}
                </Button>
              ))}
          </div>
          <Slider label="turn 3D" value={yaw} min={-1.6} max={1.6} step={0.05} onChange={setYaw} format={(v) => `${Math.round((v * 180) / Math.PI)}°`} />
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="flex flex-col gap-3 md:flex-row md:items-start">
        <div className="mx-auto w-full max-w-[22rem] shrink-0">
          <div className="relative aspect-square w-full overflow-hidden rounded-xl border border-line bg-surface-2" {...rL.props}>
            <Heatmap grid={grid} n={GN} mode="binary" strength={rL.on ? 0.7 : 0.5} className="absolute inset-0 h-full w-full" />
            <svg
              viewBox="0 0 400 400"
              className="absolute inset-0 h-full w-full touch-none select-none"
              role="group"
              aria-label="Plane shaded by the predicted probability of orange, with the decision line and two handles"
              onPointerMove={(e) => {
                if (!drag.current || !e.buttons) return;
                const [u, v] = svgPoint(e, 400, 400);
                const p: P2 = [u / 200 - 1, 1 - v / 200];
                setPlaying(false);
                if (drag.current === "c") setCentre(p);
                else setFromTip(p);
              }}
              onPointerUp={() => (drag.current = null)}
            >
              <PlaneGrid />
              <path d={lineD} stroke="var(--link-1)" strokeWidth={bdL.on ? 5 : 3} {...bdL.props} />
              {data.map((p, i) => (
                <circle key={i} cx={PX(p.x)} cy={PY(p.y)} r={7} fill={classColor(p.label)} stroke={(w[0] * p.x + w[1] * p.y + b >= 0 ? 1 : 0) === p.label ? "var(--surface)" : "var(--bad)"} strokeWidth={(w[0] * p.x + w[1] * p.y + b >= 0 ? 1 : 0) === p.label ? 1.5 : 3} />
              ))}
              <g {...wL.props}>
                <line x1={PX(cc[0])} y1={PY(cc[1])} x2={PX(tip[0])} y2={PY(tip[1])} stroke="var(--link-2)" strokeWidth={wL.on ? 6 : 4} strokeLinecap="round" />
              </g>
              {(["c", "t"] as const).map((h) => {
                const at = h === "c" ? cc : tip;
                return (
                  <g
                    key={h}
                    role="slider"
                    tabIndex={0}
                    aria-label={h === "c" ? "Line position: arrow keys slide the line" : "Arrow tip: left and right turn the line, up and down change the steepness"}
                    aria-valuemin={h === "c" ? -10 : 0}
                    aria-valuemax={h === "c" ? 10 : 60}
                    aria-valuenow={Math.round(h === "c" ? b * 10 : norm * 10) / 10}
                    aria-valuetext={h === "c" ? `bias ${fmt(b, 2)}` : `steepness ${fmt(norm, 2)}, angle ${Math.round((Math.atan2(w[1], w[0]) * 180) / Math.PI)}°`}
                    className="cursor-grab outline-none [&:focus-visible>circle:last-child]:stroke-[var(--ink)]"
                    onPointerDown={(e) => {
                      setPlaying(false);
                      drag.current = h;
                      ((e.currentTarget as SVGGraphicsElement).ownerSVGElement)?.setPointerCapture?.(e.pointerId);
                    }}
                    onKeyDown={(e) => {
                      const s = e.shiftKey ? 5 : 1;
                      const k = e.key;
                      if (!["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(k)) return;
                      e.preventDefault();
                      setPlaying(false);
                      if (h === "c") {
                        const dlt = (k === "ArrowUp" || k === "ArrowRight" ? 0.04 : -0.04) * s;
                        const u: P2 = [w[0] / Math.max(norm, 1e-6), w[1] / Math.max(norm, 1e-6)];
                        setCentre([c[0] + u[0] * dlt, c[1] + u[1] * dlt]);
                      } else if (k === "ArrowUp" || k === "ArrowDown") {
                        const f = k === "ArrowUp" ? 1.15 ** s : 1 / 1.15 ** s;
                        setW([w[0] * f, w[1] * f]);
                        setB(b * f);
                      } else {
                        const a = (k === "ArrowLeft" ? 0.08 : -0.08) * s;
                        const nw: P2 = [w[0] * Math.cos(a) - w[1] * Math.sin(a), w[0] * Math.sin(a) + w[1] * Math.cos(a)];
                        setW(nw);
                        setB(-(nw[0] * cc[0] + nw[1] * cc[1]));
                      }
                    }}
                    {...(h === "c" ? bL.props : wL.props)}
                  >
                    <circle cx={PX(at[0])} cy={PY(at[1])} r={20} fill="transparent" />
                    <circle cx={PX(at[0])} cy={PY(at[1])} r={h === "c" ? 9 : 8} fill={h === "c" ? "var(--link-3)" : "var(--link-2)"} stroke="var(--surface)" strokeWidth={2.5} />
                  </g>
                );
              })}
            </svg>
          </div>
        </div>
        <div className="flex min-w-0 flex-1 flex-col gap-2">
          <svg viewBox={`0 0 ${SW} ${SH}`} className="w-full rounded-lg border border-line" role="img" aria-label={`3D ramp of the probability of orange; steepness ${fmt(norm, 1)}`}>
            <path d={`M${corners.map((p) => p.map((v) => v.toFixed(1)).join(" ")).join("L")}Z`} fill="var(--ink)" fillOpacity={0.04} stroke="var(--line)" />
            <g fill="none" stroke="var(--accent)" strokeOpacity={rL.on ? 0.75 : 0.38} strokeWidth={rL.on ? 1.4 : 1} {...rL.props}>
              <path d={wire[0]} />
              <path d={wire[1]} />
            </g>
            <path d={level} fill="none" stroke="var(--link-1)" strokeWidth={bdL.on ? 4 : 2.5} />
            <g {...lL.props}>
              {data.map((p, i) => {
                const pr = sigmoid(w[0] * p.x + w[1] * p.y + b);
                const [x1, y1] = iso.p(p.x, p.y, p.label);
                const [x2, y2] = iso.p(p.x, p.y, pr);
                return (
                  <g key={i}>
                    <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="var(--link-4)" strokeWidth={lL.on ? 3.5 : 2} strokeOpacity={0.85} />
                    <circle cx={x1} cy={y1} r={4.5} fill={classColor(p.label)} stroke="var(--surface)" strokeWidth={1} />
                  </g>
                );
              })}
            </g>
            <text x={8} y={16} fontSize={11} fill="var(--muted)">height = p(orange): 1 at the top, 0 at the floor</text>
          </svg>
          <dl className="grid grid-cols-3 gap-2 font-mono text-xs tabular-nums" aria-live="polite">
            <div className="rounded-lg border border-line px-2 py-1.5" {...lL.props}>
              <dt className="text-muted">cross-entropy</dt>
              <dd className="text-base" style={{ color: "var(--link-4)" }}>{fmt(loss, 3)}</dd>
            </div>
            <div className="rounded-lg border border-line px-2 py-1.5">
              <dt className="text-muted">accuracy</dt>
              <dd className="text-base">{Math.round(acc * 100)}%</dd>
            </div>
            <div className="rounded-lg border border-line px-2 py-1.5" {...wL.props}>
              <dt className="text-muted">steepness</dt>
              <dd className="text-base" style={{ color: "var(--link-2)" }}>{fmt(norm, 2)}</dd>
            </div>
          </dl>
          <p className="font-mono text-xs text-muted">
            epoch {epoch} · w = ({fmt(w[0], 2)}, {fmt(w[1], 2)}) · b = {fmt(b, 2)}
          </p>
          {warn && <p className="text-sm" style={{ color: "var(--link-4)" }}>{warn}</p>}
        </div>
      </div>
    </Frame>
  );
}

export const demo: SigmoidSurfaceProps = {};
