"use client";
// @visual view
// @height 760
import { useMemo, useRef, useState } from "react";
import { Button, Frame, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { lineData, mae, mse, ols, type XY } from "@/lib/ml/supervised";
import { Contours, makeView, svgPoint } from "../training/parts";

export type HypothesisDragProps = {
  /** Starting line: heights of the two handles at 1 hour and 9 hours (default [52, 62], a bad guess). */
  start?: [number, number];
  /** Residual picture: "squares" (squared error, MSE) or "sticks" (absolute error, MAE). Default "squares". */
  residuals?: "squares" | "sticks";
  /** Show the (w, b) hypothesis-space map (default true). */
  space?: boolean;
  /** Start with the brand-new (test) points visible (default false). */
  showTest?: boolean;
  /** Start with the prankster outlier added (default false). */
  outlier?: boolean;
  seed?: number;
  title?: string;
  /** on: "mse" | "mae" (training loss), "testMse" (loss on the new points), "w" (slope), "b" (intercept), "gap" (your MSE − best MSE) */
  task?: TaskSpec & { on?: "mse" | "mae" | "testMse" | "w" | "b" | "gap" };
};

const W = 420;
const H = 300;
const P = { l: 40, r: 10, t: 12, b: 34 };
const X0 = 0;
const X1 = 10;
const Y0 = 0;
const Y1 = 110;
const sx = (x: number) => P.l + ((x - X0) / (X1 - X0)) * (W - P.l - P.r);
const sy = (y: number) => H - P.b - ((y - Y0) / (Y1 - Y0)) * (H - P.t - P.b);
const iy = (py: number) => Y0 + ((H - P.b - py) / (H - P.t - P.b)) * (Y1 - Y0);
const XA = 1;
const XB = 9;
const MW = 260;
const MH = 200;
const mview = makeView([0, 14], [-20, 60], MW, MH);
const OUT: XY = { x: 8.5, y: 6 };

/**
 * HypothesisDrag — the supervised-learning setup made touchable. Ten examples (hours of practice → points scored)
 * and one hypothesis, a straight line you drag by its two handles (or Tab + ↑/↓). Each example's error is drawn as a
 * literal square (its area is the squared error) or as a stick (absolute error), and the loss counter is their
 * average. The small map is hypothesis space: every line is one point (w, b); contours show the MSE, the star is the
 * best line. Click the map to jump to any line. "New points" reveals test examples the line never saw;
 * "Prankster" adds an outlier whose giant square drags the best line. "Best line" glides to least squares.
 * Links: "h" (5 accent, the line), "data" (2 green, the examples), "loss" (4 pink, residual squares/sticks and the
 * counter), "space" (1 blue, the (w, b) map and its dot), "best" (3 yellow, the best line / star).
 */
export function HypothesisDrag({ start = [52, 62], residuals = "squares", space = true, showTest = false, outlier: out0 = false, seed = 4, title = "Draw a rule through the examples", task }: HypothesisDragProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [ya, setYa] = useState(start[0]);
  const [yb, setYb] = useState(start[1]);
  const [mode, setMode] = useState(residuals);
  const [test, setTest] = useState(showTest);
  const [outlier, setOutlier] = useState(out0);
  const [glide, setGlide] = useState<[number, number] | null>(null);
  const drag = useRef<"a" | "b" | null>(null);
  const hL = useLink("h");
  const dL = useLink("data");
  const lL = useLink("loss");
  const sL = useLink("space");
  const bL = useLink("best");

  const base = useMemo(() => lineData(10, 7, 20, 7, seed, 0.3, 9.7), [seed]);
  const fresh = useMemo(() => lineData(8, 7, 20, 7, seed + 50, 0.6, 9.4), [seed]);
  const data = useMemo(() => (outlier ? [...base, OUT] : base), [base, outlier]);
  const w = (yb - ya) / (XB - XA);
  const b = ya - w * XA;
  const best = useMemo(() => ols(data), [data]);
  const L = mode === "squares" ? mse(data, w, b) : mae(data, w, b);
  const Lmse = mse(data, w, b);
  const Lbest = mode === "squares" ? mse(data, ...best) : mae(data, ...best);
  const Ltest = mse(fresh, w, b);
  const tv = { mse: Lmse, mae: mae(data, w, b), testMse: Ltest, w, b, gap: Lmse - mse(data, ...best) };
  const done = useTask(task, tv[task?.on ?? "mse"]);

  // glide toward a target line (best fit or a clicked map point)
  useRaf(!!glide, (dt) => {
    if (!glide) return;
    const k = Math.min(1, dt * 6);
    const na = ya + (glide[0] - ya) * k;
    const nb = yb + (glide[1] - yb) * k;
    if (Math.abs(na - glide[0]) + Math.abs(nb - glide[1]) < 0.05) {
      setYa(glide[0]);
      setYb(glide[1]);
      setGlide(null);
    } else {
      setYa(na);
      setYb(nb);
    }
  });
  const goTo = (wv: number, bv: number, msg: string) => {
    const t: [number, number] = [wv * XA + bv, wv * XB + bv];
    if (reduced) {
      setYa(t[0]);
      setYb(t[1]);
    } else setGlide(t);
    announce(msg);
  };
  const clampY = (v: number) => Math.max(-20, Math.min(130, v));
  const setHandle = (h: "a" | "b", v: number) => {
    setGlide(null);
    if (h === "a") setYa(clampY(v));
    else setYb(clampY(v));
  };

  const linePts = [X0, X1].map((x) => [sx(x), sy(w * x + b)]);
  const maxSide = 150;
  const side = (r: number) => Math.min(maxSide, Math.abs(sy(0) - sy(r)));

  return (
    <Frame
      title={title}
      desc={`Line h(x) = ${fmt(w, 2)} x + ${fmt(b, 1)}. ${mode === "squares" ? "Mean squared error" : "Mean absolute error"} ${fmt(L, 1)}; the best line scores ${fmt(Lbest, 1)}.${test ? ` On ${fresh.length} new points the MSE is ${fmt(Ltest, 1)}.` : ""}${outlier ? " An outlier is present." : ""}`}
      controls={
        <>
          <div className="flex flex-wrap gap-2">
            <Button pressed={mode === "squares"} onClick={() => setMode("squares")}>■ Squares (MSE)</Button>
            <Button pressed={mode === "sticks"} onClick={() => setMode("sticks")}>│ Sticks (MAE)</Button>
            <Button pressed={test} onClick={() => { setTest(!test); announce(test ? "New points hidden." : `New points shown. Your line's error on them: ${fmt(Ltest, 1)}.`); }}>New points</Button>
            <Button pressed={outlier} onClick={() => { setOutlier(!outlier); announce(outlier ? "Prankster removed." : "A prankster point appeared far below the others."); }}>Prankster</Button>
            <Button onClick={() => goTo(best[0], best[1], `Best line: h(x) = ${fmt(best[0], 2)} x + ${fmt(best[1], 1)}.`)}>★ Best line</Button>
          </div>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="flex flex-col gap-3 md:flex-row md:items-start">
        <div className="min-w-0 flex-[3]">
          <svg
            viewBox={`0 0 ${W} ${H}`}
            className="w-full touch-none select-none"
            role="group"
            aria-label="Scatter of practice hours against points, with a draggable line"
            onPointerMove={(e) => {
              if (!drag.current || !e.buttons) return;
              const [, py] = svgPoint(e, W, H);
              setHandle(drag.current, iy(py));
            }}
            onPointerUp={() => (drag.current = null)}
          >
            {/* axes */}
            <g fontSize={11} fill="var(--muted)">
              {[0, 25, 50, 75, 100].map((t) => (
                <g key={t}>
                  <line x1={P.l} x2={W - P.r} y1={sy(t)} y2={sy(t)} stroke="var(--line)" strokeWidth={0.6} />
                  <text x={P.l - 5} y={sy(t) + 4} textAnchor="end">{t}</text>
                </g>
              ))}
              {[0, 2, 4, 6, 8, 10].map((t) => (
                <text key={t} x={sx(t)} y={H - P.b + 14} textAnchor="middle">{t}</text>
              ))}
              <text x={(W + P.l) / 2} y={H - 4} textAnchor="middle">hours of practice x →</text>
              <text x={P.l + 4} y={P.t + 10}>points y</text>
            </g>
            <defs>
              <clipPath id="hd-clip">
                <rect x={P.l} y={P.t} width={W - P.l - P.r} height={H - P.t - P.b} />
              </clipPath>
            </defs>
            <g clipPath="url(#hd-clip)">
              {/* residuals */}
              <g {...lL.props}>
                {data.map((p, i) => {
                  const r = w * p.x + b - p.y;
                  const x = sx(p.x);
                  const y1 = sy(p.y);
                  const y2 = sy(w * p.x + b);
                  if (mode === "sticks") return <line key={i} x1={x} x2={x} y1={y1} y2={y2} stroke="var(--link-4)" strokeWidth={lL.on ? 5 : 3} strokeLinecap="round" />;
                  const s = side(r);
                  const left = x + s > W - P.r ? x - s : x;
                  return <rect key={i} x={left} y={Math.min(y1, y2)} width={s} height={s} fill="var(--link-4)" fillOpacity={lL.on ? 0.42 : 0.22} stroke="var(--link-4)" strokeWidth={lL.on ? 2 : 1} />;
                })}
              </g>
              {/* best line */}
              {bL.on && <line x1={sx(X0)} x2={sx(X1)} y1={sy(best[1])} y2={sy(best[0] * X1 + best[1])} stroke="var(--link-3)" strokeWidth={3} strokeDasharray="6 5" />}
              {/* hypothesis */}
              <line x1={linePts[0][0]} y1={linePts[0][1]} x2={linePts[1][0]} y2={linePts[1][1]} stroke="var(--accent)" strokeWidth={hL.on ? 6 : 3.5} strokeLinecap="round" {...hL.props} />
              {/* test points */}
              {test && fresh.map((p, i) => <circle key={`t${i}`} cx={sx(p.x)} cy={sy(p.y)} r={6} fill="var(--surface)" stroke="var(--link-1)" strokeWidth={2.5} />)}
              {/* examples */}
              <g {...dL.props}>
                {data.map((p, i) => (
                  <circle key={i} cx={sx(p.x)} cy={sy(p.y)} r={dL.on ? 8 : 6} fill={outlier && i === data.length - 1 ? "var(--link-4)" : "var(--link-2)"} stroke="var(--surface)" strokeWidth={1.5} />
                ))}
              </g>
            </g>
            {(["a", "b"] as const).map((h) => {
              const xv = h === "a" ? XA : XB;
              const yv = h === "a" ? ya : yb;
              return (
                <g
                  key={h}
                  role="slider"
                  tabIndex={0}
                  aria-label={`Line handle at ${xv} hours: up and down arrows move it`}
                  aria-valuemin={-20}
                  aria-valuemax={130}
                  aria-valuenow={Math.round(yv)}
                  aria-valuetext={`${fmt(yv, 1)} points at ${xv} hours`}
                  className="cursor-grab outline-none [&:focus-visible>circle:last-child]:stroke-[var(--ink)]"
                  onPointerDown={(e) => {
                    drag.current = h;
                    (e.currentTarget.ownerSVGElement as SVGSVGElement | null)?.setPointerCapture?.(e.pointerId);
                  }}
                  onKeyDown={(e) => {
                    const st = e.shiftKey ? 10 : 2;
                    if (e.key === "ArrowUp" || e.key === "ArrowRight") setHandle(h, yv + st);
                    else if (e.key === "ArrowDown" || e.key === "ArrowLeft") setHandle(h, yv - st);
                    else return;
                    e.preventDefault();
                  }}
                >
                  <circle cx={sx(xv)} cy={sy(Math.max(-5, Math.min(112, yv)))} r={20} fill="transparent" />
                  <circle cx={sx(xv)} cy={sy(Math.max(-5, Math.min(112, yv)))} r={9} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2.5} />
                </g>
              );
            })}
          </svg>
          <p className="mt-1 font-mono text-sm tabular-nums" aria-live="polite">
            <span style={{ color: "var(--accent)" }}>h(x) = {fmt(w, 2)}·x {b < 0 ? "−" : "+"} {fmt(Math.abs(b), 1)}</span>
          </p>
        </div>
        <div className="flex min-w-0 flex-[2] flex-col gap-2">
          <div className="rounded-lg border border-line p-3" {...lL.props} style={{ borderColor: lL.on ? "var(--link-4)" : undefined }}>
            <div className="text-[11px] uppercase tracking-wider text-muted">{mode === "squares" ? "loss = average square area (MSE)" : "loss = average stick length (MAE)"}</div>
            <div className="font-mono text-3xl tabular-nums" style={{ color: "var(--link-4)" }}>{fmt(L, 1)}</div>
            <div className="mt-1 h-2 w-full overflow-hidden rounded-full bg-surface-2" aria-hidden>
              <div className="h-full rounded-full" style={{ width: `${Math.min(100, (Lbest / Math.max(L, 1e-9)) * 100)}%`, background: "var(--link-4)" }} />
            </div>
            <div className="mt-1 text-xs text-muted" {...bL.props}>
              best possible: <span style={{ color: "var(--link-3)" }}>{fmt(Lbest, 1)}</span>
              {test && (
                <>
                  {" "}· on new points: <span style={{ color: "var(--link-1)" }}>{fmt(Ltest, 1)}</span>
                </>
              )}
            </div>
          </div>
          {space && (
            <div {...sL.props}>
              <div className="mb-1 text-[11px] uppercase tracking-wider text-muted">hypothesis space: every line is a dot</div>
              <svg
                viewBox={`0 0 ${MW} ${MH + 22}`}
                className="w-full cursor-crosshair touch-none select-none rounded-lg border border-line"
                style={{ borderColor: sL.on ? "var(--link-1)" : undefined }}
                role="group"
                aria-label={`Map of all lines: slope w across, intercept b up. Your line is at w ${fmt(w, 2)}, b ${fmt(b, 1)}. Click to jump to a line.`}
                onPointerDown={(e) => {
                  const [px, py] = svgPoint(e, MW, MH + 22);
                  if (py > MH) return;
                  const [wv, bv] = mview.inv(px, py);
                  goTo(wv, bv, `Jumped to the line w ${fmt(wv, 2)}, b ${fmt(bv, 1)}.`);
                }}
              >
                <Contours f={(a, c) => mse(data, a, c)} view={mview} id={`hd${outlier}${seed}`} fmin={mse(data, ...best)} fmax={mse(data, 0, -20) * 1.5} n={11} res={52} />
                <g {...bL.props}>
                  <text x={mview.sx(best[0])} y={mview.sy(best[1]) + 5} textAnchor="middle" fontSize={bL.on ? 22 : 16} fill="var(--link-3)">★</text>
                </g>
                <circle cx={mview.sx(Math.max(0.3, Math.min(13.7, w)))} cy={mview.sy(Math.max(-18, Math.min(58, b)))} r={sL.on ? 8 : 6} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} />
                <g fontSize={10} fill="var(--muted)">
                  <text x={4} y={MH + 15}>slope w: 0</text>
                  <text x={MW - 4} y={MH + 15} textAnchor="end">14</text>
                  <text x={4} y={12}>intercept b: 60</text>
                  <text x={4} y={MH - 4}>−20</text>
                </g>
              </svg>
            </div>
          )}
        </div>
      </div>
    </Frame>
  );
}

export const demo: HypothesisDragProps = {};
