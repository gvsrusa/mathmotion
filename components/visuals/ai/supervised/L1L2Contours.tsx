"use client";
// @visual view
// @height 760
import { useMemo, useRef, useState } from "react";
import { Button, Frame, Slider, fmt } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { eig2, l1, l2, lasso2, lassoLambdaMax, quadH, quadLoss, ridge2, type P2, type Quad } from "@/lib/ml/supervised";
import { Handle, LineChart, makeView, svgPoint } from "../training/parts";

export type L1L2ContoursProps = {
  /** Penalty shown: "l1" (lasso, diamond), "l2" (ridge, circle) or "both" (default "both"). */
  penalty?: "l1" | "l2" | "both";
  /** Penalty strength λ (default 0.6). */
  lambda?: number;
  /** The unregularised optimum w* (green star, draggable; default [1.05, 0.55]). */
  wstar?: [number, number];
  /** Tilt of the loss ellipses in degrees (default 25). */
  tilt?: number;
  /** Show the regularisation-path chart (default true). */
  chart?: boolean;
  title?: string;
  /** on: "zeros" (exact zeros in the lasso solution), "lambda", "w1" | "w2" (lasso if shown, else ridge), "l1norm" (‖ŵ_lasso‖₁), "l2norm" (‖ŵ_ridge‖₂) */
  task?: TaskSpec & { on?: "zeros" | "lambda" | "w1" | "w2" | "l1norm" | "l2norm" };
};

const W = 340;
const V = makeView([-1.7, 1.7], [-1.7, 1.7], W, W);
const L1C = 3;
const L2C = 0.7;
const ell = (q: Quad, c: number) => {
  // level set ½(w−w*)ᵀH(w−w*) = c as an SVG path
  const e = eig2(...q.H);
  const r1 = Math.sqrt((2 * c) / e.l1);
  const r2 = Math.sqrt((2 * c) / e.l2);
  let d = "";
  for (let i = 0; i <= 72; i++) {
    const t = (i / 72) * 2 * Math.PI;
    const x = q.ws[0] + r1 * Math.cos(t) * e.v1[0] + r2 * Math.sin(t) * e.v2[0];
    const y = q.ws[1] + r1 * Math.cos(t) * e.v1[1] + r2 * Math.sin(t) * e.v2[1];
    d += `${i ? "L" : "M"}${V.sx(x).toFixed(1)} ${V.sy(y).toFixed(1)}`;
  }
  return d;
};

/**
 * L1L2Contours — why L1 makes weights exactly zero and L2 only shrinks them. The plane is two weights (w₁, w₂). The
 * green star w* is where the data alone would put them (drag it, or Tab + arrows); the ellipses are the data loss.
 * The penalty is a leash to the origin: a diamond for L1 (lasso), a circle for L2 (ridge). Raise λ and the solution
 * slides along its regularisation path until the smallest ellipse just touches the region. The diamond's corners sit
 * on the axes, so the touch often lands there and a weight becomes exactly 0; the circle has no corners. The chart
 * shows both weights against λ.
 * Links: "loss" (3 yellow, the ellipses), "star" (2 green, w*), "lasso" (5 accent, diamond + L1 solution),
 * "ridge" (1 blue, circle + L2 solution), "lambda" (4 pink, the λ marker on the chart).
 */
export function L1L2Contours({ penalty: pen0 = "both", lambda: lam0 = 0.6, wstar = [1.05, 0.55], tilt: tilt0 = 25, chart = true, title = "Diamond vs circle: the weight leash", task }: L1L2ContoursProps) {
  const announce = useAnnounce();
  const [pen, setPen] = useState(pen0);
  const [lam, setLam] = useState(lam0);
  const [ws, setWs] = useState<P2>(wstar);
  const [tilt, setTilt] = useState(tilt0);
  const drag = useRef(false);
  const lossL = useLink("loss");
  const starL = useLink("star");
  const laL = useLink("lasso");
  const riL = useLink("ridge");
  const lamL = useLink("lambda");

  const q: Quad = useMemo(() => ({ H: quadH(L1C, L2C, (tilt * Math.PI) / 180), ws }), [tilt, ws]);
  const lmax = lassoLambdaMax(q);
  const LAM = Math.max(3, Math.ceil(lmax * 1.2 * 10) / 10);
  const wl = lasso2(q, lam);
  const wr = ridge2(q, lam);
  const zeros = wl.filter((v) => v === 0).length;
  const showL = pen !== "l2";
  const showR = pen !== "l1";
  const lams = useMemo(() => Array.from({ length: 61 }, (_, i) => (i / 60) * LAM), [LAM]);
  const pathL = useMemo(() => lams.map((t) => lasso2(q, t)), [lams, q]);
  const pathR = useMemo(() => lams.map((t) => ridge2(q, t)), [lams, q]);
  const main = showL ? wl : wr;
  const tv = { zeros, lambda: lam, w1: main[0], w2: main[1], l1norm: l1(wl), l2norm: l2(wr) };
  const done = useTask(task, tv[task?.on ?? "zeros"]);
  const poly = (ps: P2[]) => ps.map((p, i) => `${i ? "L" : "M"}${V.sx(p[0]).toFixed(1)} ${V.sy(p[1]).toFixed(1)}`).join("");
  const t1 = l1(wl);
  const r2 = l2(wr);
  const moveStar = (p: P2) => setWs([Math.max(-1.5, Math.min(1.5, p[0])), Math.max(-1.5, Math.min(1.5, p[1]))]);
  const levels = [0.04, 0.15, 0.4, 0.8, 1.4];

  return (
    <Frame
      title={title}
      desc={`λ ${fmt(lam, 2)}. Data optimum w* (${fmt(ws[0], 2)}, ${fmt(ws[1], 2)}). Lasso solution (${fmt(wl[0], 3)}, ${fmt(wl[1], 3)}) with ${zeros} exact zero${zeros === 1 ? "" : "s"}; ridge solution (${fmt(wr[0], 3)}, ${fmt(wr[1], 3)}).`}
      controls={
        <>
          <div className="flex flex-wrap gap-2">
            <Button pressed={pen === "l1"} onClick={() => setPen("l1")}>◇ L1 lasso</Button>
            <Button pressed={pen === "l2"} onClick={() => setPen("l2")}>○ L2 ridge</Button>
            <Button pressed={pen === "both"} onClick={() => setPen("both")}>Both</Button>
          </div>
          <Slider
            label="λ (leash strength)"
            value={lam}
            min={0}
            max={LAM}
            step={0.02}
            onChange={(v) => {
              const z0 = lasso2(q, lam).filter((x) => x === 0).length;
              const z1 = lasso2(q, v).filter((x) => x === 0).length;
              setLam(v);
              if (showL && z1 !== z0) announce(z1 > z0 ? `Lasso: ${z1 === 2 ? "both weights are" : "a weight is"} now exactly zero.` : "Lasso: a weight came back to life.");
            }}
            format={(v) => fmt(v, 2)}
            color="var(--link-4)"
          />
          <Slider label="tilt" value={tilt} min={-80} max={80} step={1} onChange={setTilt} format={(v) => `${v}°`} />
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="flex flex-col gap-3 md:flex-row md:items-start">
        <div className="mx-auto w-full max-w-[24rem] shrink-0">
          <svg
            viewBox={`0 0 ${W} ${W}`}
            className="w-full touch-none select-none rounded-lg border border-line"
            role="group"
            aria-label="Weight plane: w1 across, w2 up, with loss ellipses and the L1 diamond and L2 circle"
            onPointerMove={(e) => drag.current && e.buttons && moveStar(V.inv(...svgPoint(e, W, W)))}
            onPointerUp={() => (drag.current = false)}
          >
            <path d={`M0 ${V.sy(0)}H${W}M${V.sx(0)} 0V${W}`} stroke="var(--ink)" strokeOpacity={0.3} />
            <g fontSize={11} fill="var(--muted)">
              <text x={W - 6} y={V.sy(0) - 6} textAnchor="end">w₁</text>
              <text x={V.sx(0) + 6} y={14}>w₂</text>
            </g>
            <g fill="none" stroke="var(--link-3)" {...lossL.props}>
              {levels.map((c) => (
                <path key={c} d={ell(q, c)} strokeOpacity={lossL.on ? 0.7 : 0.28} strokeWidth={1} />
              ))}
            </g>
            {showR && (
              <g {...riL.props}>
                {r2 > 1e-6 && <circle cx={V.sx(0)} cy={V.sy(0)} r={V.sx(r2) - V.sx(0)} fill="var(--link-1)" fillOpacity={0.1} stroke="var(--link-1)" strokeWidth={riL.on ? 3.5 : 2} />}
                <path d={poly(pathR)} fill="none" stroke="var(--link-1)" strokeWidth={1.5} strokeDasharray="3 4" />
                {quadLoss(q, wr) > 1e-9 && <path d={ell(q, quadLoss(q, wr))} fill="none" stroke="var(--link-1)" strokeOpacity={0.75} strokeWidth={1.4} />}
              </g>
            )}
            {showL && (
              <g {...laL.props}>
                {t1 > 1e-6 && (
                  <path
                    d={`M${V.sx(t1)} ${V.sy(0)}L${V.sx(0)} ${V.sy(t1)}L${V.sx(-t1)} ${V.sy(0)}L${V.sx(0)} ${V.sy(-t1)}Z`}
                    fill="var(--accent)"
                    fillOpacity={0.12}
                    stroke="var(--accent)"
                    strokeWidth={laL.on ? 3.5 : 2}
                    strokeLinejoin="round"
                  />
                )}
                <path d={poly(pathL)} fill="none" stroke="var(--accent)" strokeWidth={1.5} strokeDasharray="3 4" />
                {quadLoss(q, wl) > 1e-9 && <path d={ell(q, quadLoss(q, wl))} fill="none" stroke="var(--accent)" strokeOpacity={0.75} strokeWidth={1.4} />}
              </g>
            )}
            {showR && <circle cx={V.sx(wr[0])} cy={V.sy(wr[1])} r={riL.on ? 9 : 7} fill="var(--link-1)" stroke="var(--surface)" strokeWidth={2} pointerEvents="none" />}
            {showL && <rect x={V.sx(wl[0]) - 7} y={V.sy(wl[1]) - 7} width={14} height={14} transform={`rotate(45 ${V.sx(wl[0])} ${V.sy(wl[1])})`} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} pointerEvents="none" />}
            {showL && zeros > 0 && (
              <text x={V.sx(wl[0]) + (wl[0] > 0.3 ? -14 : 14)} y={V.sy(wl[1]) + (wl[1] > 0 ? 22 : -14)} textAnchor={wl[0] > 0.3 ? "end" : "start"} fontSize={13} fontWeight={700} fill="var(--accent)" pointerEvents="none">
                {zeros === 2 ? "both = 0!" : wl[0] === 0 ? "w₁ = 0!" : "w₂ = 0!"}
              </text>
            )}
            <g {...starL.props}>
              <text x={V.sx(ws[0])} y={V.sy(ws[1]) + 6} textAnchor="middle" fontSize={starL.on ? 26 : 20} fill="var(--link-2)" pointerEvents="none">★</text>
            </g>
            <Handle
              cx={V.sx(ws[0])}
              cy={V.sy(ws[1])}
              r={4}
              color="var(--link-2)"
              label="Data optimum w*: arrow keys move it"
              valueText={`w* = ${fmt(ws[0], 2)}, ${fmt(ws[1], 2)}`}
              onKey={(dx, dy) => moveStar([ws[0] + dx * 0.05, ws[1] + dy * 0.05])}
              onPointerDown={(e) => {
                drag.current = true;
                ((e.currentTarget as SVGGraphicsElement).ownerSVGElement)?.setPointerCapture?.(e.pointerId);
              }}
            />
          </svg>
        </div>
        <div className="flex min-w-0 flex-1 flex-col gap-2">
          <dl className="grid grid-cols-2 gap-2 font-mono text-xs tabular-nums">
            {showL && (
              <div className="rounded-lg border border-line px-2 py-1.5" {...laL.props}>
                <dt className="text-muted">L1 · lasso ◆</dt>
                <dd className="text-sm" style={{ color: "var(--accent)" }}>
                  ({fmt(wl[0], 3)}, {fmt(wl[1], 3)})
                </dd>
                <dd className="text-muted">zeros: {zeros}</dd>
              </div>
            )}
            {showR && (
              <div className="rounded-lg border border-line px-2 py-1.5" {...riL.props}>
                <dt className="text-muted">L2 · ridge ●</dt>
                <dd className="text-sm" style={{ color: "var(--link-1)" }}>
                  ({fmt(wr[0], 3)}, {fmt(wr[1], 3)})
                </dd>
                <dd className="text-muted">zeros: {wr.filter((v) => Math.abs(v) < 1e-12).length}</dd>
              </div>
            )}
          </dl>
          {chart && (
            <div {...lamL.props}>
              <LineChart
                label={`Regularisation path: both weights against λ. Lasso weights hit zero at finite λ; ridge weights only approach zero.`}
                series={[
                  ...(showL
                    ? [
                        { label: "lasso w₁", pts: pathL.map((p) => p[0]), color: "var(--accent)" },
                        { label: "lasso w₂", pts: pathL.map((p) => p[1]), color: "var(--accent)", dash: "2 3", width: 2.5 },
                      ]
                    : []),
                  ...(showR
                    ? [
                        { label: "ridge w₁", pts: pathR.map((p) => p[0]), color: "var(--link-1)" },
                        { label: "ridge w₂", pts: pathR.map((p) => p[1]), color: "var(--link-1)", dash: "2 3", width: 2.5 },
                      ]
                    : []),
                ]}
                xMax={60}
                marker={(lam / LAM) * 60}
                xLabel={`λ (0 to ${fmt(LAM, 1)})`}
                yLabel="weight"
                yMin={Math.min(-0.2, ...pathL.flat(), ...pathR.flat())}
                yMax={Math.max(0.2, ...pathL.flat(), ...pathR.flat())}
                height={170}
              />
            </div>
          )}
          <p className="text-xs text-muted">
            Lasso is all zeros once λ ≥ ‖H w*‖<sub>∞</sub> = <span className="font-mono">{fmt(lmax, 2)}</span>.
          </p>
        </div>
      </div>
    </Frame>
  );
}

export const demo: L1L2ContoursProps = {};
