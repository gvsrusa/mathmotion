"use client";
// @visual view
// @height 820
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { eig2, gdPath, lineData, mse, mseGrad, mseHessian, ols, stepsToTol, type P2, type XY } from "@/lib/ml/supervised";
import { Contours, Handle, LineChart, makeView, svgPoint } from "../training/parts";
import { makeIso, wireframe } from "./iso";

export type RegressionBowlProps = {
  /** Learning rate η (default 0.15). The stability limit 2/λmax is about 0.47 for the default data. */
  lr?: number;
  /** Starting (w, b) (default [−1.2, 1.7]). */
  start?: [number, number];
  /** Steps computed (default 80). */
  steps?: number;
  /** "map" (contours) or "bowl" (3D wireframe) for the loss view (default "bowl"). */
  view?: "map" | "bowl";
  /** Centre the inputs (x − x̄): the bowl becomes round (default false). */
  centred?: boolean;
  seed?: number;
  title?: string;
  /** on: "loss" (final MSE), "steps" (first step within 0.1% of the best loss; 999 if never), "lr", "w", "b", "diverged" (1/0) */
  task?: TaskSpec & { on?: "loss" | "steps" | "lr" | "w" | "b" | "diverged" };
};

const DW = 300;
const DH = 230;
const DP = { l: 30, r: 8, t: 8, b: 24 };
const WR: P2 = [-1.6, 2.6];
const BR: P2 = [-1.2, 2.2];
const MW = 340;
const MH = 276;
const mview = makeView(WR, BR, MW, MH);

/**
 * RegressionBowl — linear regression trained by gradient descent, shown in two linked places. Left: the data and
 * the line y = w x + b. Right: the MSE over every (w, b), as a contour map or a 3D bowl you can turn (height √MSE, so the floor stays visible). The ball is
 * the current (w, b); press Play and it rolls downhill while the line swings into place. Drag (or Tab + arrows)
 * the start, drag data points to reshape the bowl live, change η: past 2/λmax the ball zig-zags out of the bowl.
 * "Centre x" subtracts the mean input, which makes the bowl round. The star is the exact least-squares answer.
 * Links: "line" (5 accent, the line and the ball), "data" (2 green), "bowl" (1 blue, the loss surface),
 * "grad" (4 pink, the downhill arrow −η∇L), "best" (3 yellow, the star).
 */
export function RegressionBowl({ lr: lr0 = 0.15, start = [-1.2, 1.7], steps = 80, view: v0 = "bowl", centred: c0 = false, seed = 3, title = "Roll down the loss bowl", task }: RegressionBowlProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [lr, setLr] = useState(lr0);
  const [p0, setP0] = useState<P2>(start);
  const [mode, setMode] = useState(v0);
  const [centred, setCentred] = useState(c0);
  const [yaw, setYaw] = useState(-0.6);
  const raw = useMemo(() => lineData(12, 0.8, 0.5, 0.25, seed, 0.05, 1.95), [seed]);
  const [moved, setMoved] = useState<XY[] | null>(null);
  const base = moved ?? raw;
  const xbar = base.reduce((s, p) => s + p.x, 0) / base.length;
  const data = useMemo(() => (centred ? base.map((p) => ({ x: p.x - xbar, y: p.y })) : base), [base, centred, xbar]);
  const [k, setK] = useState(reduced ? steps : 0);
  const [playing, setPlaying] = useState(false);
  const acc = useRef(0);
  const drag = useRef<"start" | number | null>(null);
  const lL = useLink("line");
  const dL = useLink("data");
  const bwL = useLink("bowl");
  const gL = useLink("grad");
  const sL = useLink("best");

  const best = useMemo(() => ols(data), [data]);
  const Lbest = mse(data, ...best);
  const H = mseHessian(data);
  const e = eig2(...H);
  const run = useMemo(() => gdPath((p) => mseGrad(data, p[0], p[1]), p0, lr, steps, 60), [data, p0, lr, steps]);
  const losses = run.path.map((p) => mse(data, ...p));
  const kk = Math.min(k, run.path.length - 1);
  const [w, b] = run.path[kk];
  const L = losses[kk];
  const hit = stepsToTol(losses, Lbest, 1e-3);
  const final = run.diverged ? Infinity : losses.at(-1)!;
  const tv = { loss: final, steps: hit < 0 || run.diverged ? 999 : hit, lr, w, b, diverged: run.diverged ? 1 : 0 };
  const done = useTask(task, tv[task?.on ?? "loss"]);

  useRaf(playing, (dt) => {
    acc.current += dt * 14;
    if (acc.current < 1) return;
    const n = Math.floor(acc.current);
    acc.current -= n;
    const nv = Math.min(run.path.length - 1, kk + n);
    setK(nv);
    if (nv >= run.path.length - 1) setPlaying(false);
  });
  const restart = (msg?: string) => {
    acc.current = 0;
    setK(reduced ? steps : 0);
    setPlaying(false);
    if (msg) announce(msg);
  };
  const setStart = (p: P2) => {
    setP0([Math.max(WR[0], Math.min(WR[1], p[0])), Math.max(BR[0], Math.min(BR[1], p[1]))]);
    restart();
  };

  // left panel scales
  const xs = (x: number) => DP.l + ((x - (centred ? -1.1 : 0)) / 2.2) * (DW - DP.l - DP.r);
  const ys = (y: number) => DH - DP.b - ((y + 0.5) / 3.3) * (DH - DP.t - DP.b);
  const yInv = (py: number) => -0.5 + ((DH - DP.b - py) / (DH - DP.t - DP.b)) * 3.3;
  const xInv = (px: number) => (centred ? -1.1 : 0) + ((px - DP.l) / (DW - DP.l - DP.r)) * 2.2;
  const xa = centred ? -1.1 : 0;
  const xb = xa + 2.2;

  // bowl
  const f = (u: number, v: number) => mse(data, u, v);
  const zTop = Math.max(f(WR[0], BR[1]), f(WR[1], BR[0])) * 0.6;
  const iso = makeIso(WR, BR, [0, Math.sqrt(zTop * 1.5)], MW, MH, yaw);
  const fz = (u: number, v: number) => Math.sqrt(f(u, v)); // the bowl is drawn at height √loss so its floor stays visible
  const key = `${centred}${seed}${moved ? base.map((p) => p.y.toFixed(2) + p.x.toFixed(2)).join() : ""}`;
  const wire = useMemo(() => (mode === "bowl" ? wireframe(fz, WR, BR, iso, 14, 26) : ["", ""]), [mode, yaw, key]); // eslint-disable-line react-hooks/exhaustive-deps
  const toS = (p: P2): [number, number] => (mode === "bowl" ? iso.p(p[0], p[1], fz(p[0], p[1])) : [mview.sx(p[0]), mview.sy(p[1])]);
  const pathD = run.path.slice(0, kk + 1).map((p, i) => `${i ? "L" : "M"}${toS(p).map((v) => v.toFixed(1)).join(" ")}`).join("");
  const g = mseGrad(data, w, b);
  const tip: P2 = [w - lr * g[0], b - lr * g[1]];
  const ball = toS([w, b]);
  const star = mode === "bowl" ? iso.p(best[0], best[1], Math.sqrt(Lbest)) : [mview.sx(best[0]), mview.sy(best[1])];
  const startS = toS(p0);
  const limit = 2 / e.l1;

  return (
    <Frame
      title={title}
      desc={`Gradient descent with η ${fmt(lr, 2)} (stability limit ${fmt(limit, 2)}). Step ${kk}: w ${fmt(w, 3)}, b ${fmt(b, 3)}, loss ${fmt(L, 4)}. Best possible loss ${fmt(Lbest, 4)} at w ${fmt(best[0], 3)}, b ${fmt(best[1], 3)}.${run.diverged ? " The run diverged." : ""}`}
      controls={
        <>
          <div className="flex flex-wrap gap-2">
            <PlayButton playing={playing} onToggle={() => (kk >= run.path.length - 1 ? (setK(0), setPlaying(!reduced)) : reduced ? setK(run.path.length - 1) : setPlaying(!playing))} />
            <Button onClick={() => { setPlaying(false); setK(Math.min(run.path.length - 1, kk + 1)); }}>Step</Button>
            <Button onClick={() => restart("Back to the start.")}>Reset</Button>
            <Button pressed={mode === "bowl"} onClick={() => setMode("bowl")}>3D bowl</Button>
            <Button pressed={mode === "map"} onClick={() => setMode("map")}>Map</Button>
            <Button pressed={centred} onClick={() => { setCentred(!centred); restart(centred ? "Raw inputs: a long tilted valley." : "Centred inputs: the bowl is round now."); }}>Centre x</Button>
            {moved && <Button onClick={() => { setMoved(null); restart("Data reset."); }}>Reset data</Button>}
          </div>
          <Slider label="learning rate η" value={lr} min={0.01} max={1} step={0.01} onChange={(v) => { setLr(v); restart(); }} format={(v) => fmt(v, 2)} color="var(--link-4)" />
          {mode === "bowl" && <Slider label="turn" value={yaw} min={-1.6} max={1.6} step={0.05} onChange={setYaw} format={(v) => `${Math.round((v * 180) / Math.PI)}°`} />}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="flex flex-col gap-3 md:flex-row">
        <div className="min-w-0 flex-1">
          <svg
            viewBox={`0 0 ${DW} ${DH}`}
            className="w-full touch-none select-none"
            role="img"
            aria-label={`Data and the current line y = ${fmt(w, 2)} x + ${fmt(b, 2)}. Drag points to change the data.`}
            onPointerMove={(ev) => {
              if (typeof drag.current !== "number" || !ev.buttons) return;
              const [px, py] = svgPoint(ev, DW, DH);
              const i = drag.current;
              const nx = Math.max(0.02, Math.min(1.98, xInv(px) + (centred ? xbar : 0)));
              setMoved(base.map((p, j) => (j === i ? { x: nx, y: Math.max(-0.4, Math.min(2.7, yInv(py))) } : p)));
              restart();
            }}
            onPointerUp={() => (drag.current = null)}
          >
            <g fontSize={10} fill="var(--muted)">
              {[0, 1, 2].map((t) => (
                <g key={t}>
                  <line x1={DP.l} x2={DW - DP.r} y1={ys(t)} y2={ys(t)} stroke="var(--line)" strokeWidth={0.6} />
                  <text x={DP.l - 4} y={ys(t) + 3} textAnchor="end">{t}</text>
                </g>
              ))}
              <text x={DW - DP.r} y={DH - 6} textAnchor="end">x{centred ? " − x̄" : ""} →</text>
              <text x={DP.l + 3} y={DP.t + 9}>y</text>
            </g>
            <defs>
              <clipPath id="rb-clip">
                <rect x={DP.l} y={DP.t} width={DW - DP.l - DP.r} height={DH - DP.t - DP.b} />
              </clipPath>
            </defs>
            <g clipPath="url(#rb-clip)">
            <line x1={xs(xa)} x2={xs(xb)} y1={ys(w * xa + b)} y2={ys(w * xb + b)} stroke="var(--accent)" strokeWidth={lL.on ? 5 : 3} {...lL.props} />
            {sL.on && <line x1={xs(xa)} x2={xs(xb)} y1={ys(best[0] * xa + best[1])} y2={ys(best[0] * xb + best[1])} stroke="var(--link-3)" strokeWidth={2.5} strokeDasharray="5 4" />}
            </g>
            <g {...dL.props}>
              {data.map((p, i) => (
                <circle
                  key={i}
                  cx={xs(p.x)}
                  cy={ys(p.y)}
                  r={dL.on ? 7.5 : 6}
                  fill="var(--link-2)"
                  stroke="var(--surface)"
                  strokeWidth={1.5}
                  className="cursor-grab"
                  onPointerDown={(ev) => {
                    drag.current = i;
                    (ev.currentTarget.ownerSVGElement as SVGSVGElement | null)?.setPointerCapture?.(ev.pointerId);
                  }}
                />
              ))}
            </g>
          </svg>
          <p className="font-mono text-sm tabular-nums" aria-live="polite">
            step {kk} · <span style={{ color: "var(--accent)" }}>w {fmt(w, 3)} · b {fmt(b, 3)}</span>
          </p>
          <p className="font-mono text-sm tabular-nums">
            {run.diverged ? (
              <span style={{ color: "var(--bad)" }}>η is past the limit {fmt(limit, 2)}: the ball flies out of the bowl.</span>
            ) : (
              <>
                loss <span style={{ color: "var(--link-1)" }}>{fmt(L, 4)}</span> · best <span style={{ color: "var(--link-3)" }}>{fmt(Lbest, 4)}</span>
              </>
            )}
          </p>
          <p className="text-xs text-muted">
            bowl curvatures {fmt(e.l1, 2)} and {fmt(e.l2, 2)} · safe η below <span className="font-mono">2/{fmt(e.l1, 2)} = {fmt(limit, 2)}</span>
          </p>
        </div>
        <div className="min-w-0 flex-[1.2]">
          <svg
            viewBox={`0 0 ${MW} ${MH}`}
            className="w-full touch-none select-none rounded-lg border border-line"
            role="group"
            aria-label={mode === "bowl" ? "3D bowl of the loss over w and b with the ball's path" : "Contour map of the loss over w (across) and b (up) with the ball's path"}
            onPointerDown={(ev) => {
              if (mode === "map" && ev.target === ev.currentTarget) {
                drag.current = "start";
                setStart(mview.inv(...svgPoint(ev, MW, MH)));
              }
            }}
            onPointerMove={(ev) => {
              if (drag.current !== "start" || !ev.buttons) return;
              if (mode === "map") setStart(mview.inv(...svgPoint(ev, MW, MH)));
              else setYaw((y) => Math.max(-1.6, Math.min(1.6, y + ev.movementX * 0.01)));
            }}
            onPointerUp={() => (drag.current = null)}
          >
            {mode === "bowl" ? (
              <>
                <rect width={MW} height={MH} fill="transparent" onPointerDown={() => (drag.current = "start")} />
                <g {...bwL.props} fill="none" stroke="var(--link-1)" strokeOpacity={bwL.on ? 0.7 : 0.32} strokeWidth={bwL.on ? 1.4 : 1} pointerEvents="none">
                  <path d={wire[0]} />
                  <path d={wire[1]} />
                </g>
                <text x={MW - 6} y={MH - 6} fontSize={10} fill="var(--muted)" textAnchor="end">drag to turn</text>
              </>
            ) : (
              <g pointerEvents="none" {...bwL.props}>
                <Contours f={f} view={mview} id={`rb${key}`} fmin={Lbest} fmax={zTop * 1.6} n={13} res={60} />
                <g fontSize={10} fill="var(--muted)">
                  <text x={MW - 4} y={mview.sy(0) - 4} textAnchor="end">w →</text>
                  <text x={mview.sx(0) + 4} y={12}>b ↑</text>
                </g>
                <path d={`M${mview.sx(WR[0])} ${mview.sy(0)}H${MW}M${mview.sx(0)} 0V${MH}`} stroke="var(--ink)" strokeOpacity={0.2} />
              </g>
            )}
            <text x={star[0]} y={star[1] + 6} textAnchor="middle" fontSize={sL.on ? 24 : 18} fill="var(--link-3)" pointerEvents="none" {...sL.props}>★</text>
            <path d={pathD} fill="none" stroke="var(--accent)" strokeWidth={2.2} strokeLinejoin="round" pointerEvents="none" />
            {!run.diverged && (
              <line x1={ball[0]} y1={ball[1]} x2={toS(tip)[0]} y2={toS(tip)[1]} stroke="var(--link-4)" strokeWidth={gL.on ? 5 : 3} strokeLinecap="round" markerEnd="" {...gL.props} />
            )}
            <circle cx={ball[0]} cy={ball[1]} r={lL.on ? 10 : 8} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} pointerEvents="none" />
            <Handle
              cx={startS[0]}
              cy={startS[1]}
              r={6}
              color="var(--ink)"
              label="Start point (w, b): arrow keys move it"
              valueText={`start w ${fmt(p0[0], 1)}, b ${fmt(p0[1], 1)}`}
              onKey={(dx, dy) => setStart([p0[0] + dx * 0.1, p0[1] + dy * 0.1])}
              onPointerDown={(ev) => {
                if (mode === "bowl") return;
                drag.current = "start";
                ((ev.currentTarget as SVGGraphicsElement).ownerSVGElement)?.setPointerCapture?.(ev.pointerId);
              }}
            />
          </svg>
          <div className="mt-2">
            <LineChart
              label={`Loss per step, log scale; best ${fmt(Lbest, 4)}`}
              series={[{ label: "MSE", pts: losses, color: "var(--link-1)" }]}
              xMax={steps}
              log
              yMin={Math.max(1e-3, Lbest * 0.8)}
              yMax={Math.max(10, losses[0] * 2)}
              marker={kk}
              height={120}
              legend={false}
            />
          </div>
        </div>
      </div>
    </Frame>
  );
}

export const demo: RegressionBowlProps = {};
