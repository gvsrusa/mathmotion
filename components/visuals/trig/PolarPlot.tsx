"use client";
// @visual view
// @height 520
import { useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { useExprFn } from "@/lib/math/useExpr";
import { polarToCartesian, samplePolar } from "@/lib/math/trig";

const NAN = () => NaN;
const toX = (expr: string) => expr.replace(/\\theta|θ/g, "theta").replace(/\btheta\b/g, "x");
/** does the formula use this parameter? (unused sliders are hidden, e.g. k for the cardioid) */
const uses = (expr: string, name: string) => new RegExp(`\\b${name}\\b`).test(expr);
/** kid-friendly display: θ for theta, · for * */
const pretty = (expr: string) => expr.replace(/theta/g, "θ").replace(/\s*\*\s*/g, "·");

export type PolarParam = { name: string; min: number; max: number; value: number; step?: number };
export type PolarPreset = { label: string; expr: string; thetaMax?: number };

export type PolarPlotProps = {
  /** r as a function of θ in mathjs syntax; write θ as `theta` (or θ). e.g. "2*sin(k*theta)" */
  expr?: string;
  /** slider parameters used in expr */
  params?: PolarParam[];
  /** sweep θ from 0 to thetaMax (radians; default 2π — use more for spirals) */
  thetaMax?: number;
  /** radius shown at the edge of the plot */
  rMax?: number;
  /** quick-switch buttons (e.g. rose / cardioid / spiral) */
  presets?: PolarPreset[];
  autoplay?: boolean;
  title?: string;
  /** on: "theta" (current sweep angle, radians), "r" (current radius), or a param name */
  task?: TaskSpec & { on?: string };
};

/**
 * Polar curves r = f(θ): an arm of length r sweeps round as θ grows, and its tip traces the
 * curve — roses, cardioids, spirals. Negative r points the arm backwards (drawn dashed).
 * Drag the θ slider or press play; params become sliders (hidden while the current preset's
 * formula does not use them); presets swap curves.
 * Links: r(5, the arm), theta(3, the angle), curve(1, traced curve).
 */
export function PolarPlot({ expr: expr0 = "2*sin(k*theta)", params = [{ name: "k", min: 1, max: 7, value: 3, step: 1 }], thetaMax: tmax0 = Math.PI * 2, rMax = 2.5, presets, autoplay = true, title = "Polar curves", task }: PolarPlotProps) {
  const reduced = useReducedMotion();
  const [expr, setExpr] = useState(expr0);
  const [thetaMax, setThetaMax] = useState(tmax0);
  const [vals, setVals] = useState<Record<string, number>>(() => Object.fromEntries(params.map((p) => [p.name, p.value])));
  const [theta, setTheta] = useState(autoplay && !reduced ? 0 : tmax0);
  const [playing, setPlaying] = useState(autoplay);
  const announce = useAnnounce();
  const L = { r: useLink("r"), theta: useLink("theta"), curve: useLink("curve") };
  const f = useExprFn(toX(expr), vals, NAN)!;
  const th = reduced && playing ? thetaMax : Math.min(theta, thetaMax);

  // sweep θ forward, stopping at the end
  const speed = thetaMax / 6; // full sweep in ~6 s
  useRaf(playing, (dt) =>
    setTheta((t) => {
      const n = t + dt * speed;
      if (n >= thetaMax) {
        setPlaying(false);
        return thetaMax;
      }
      return n;
    }),
  );

  const N = 900;
  const S = 160 / rMax;
  const P = (x: number, y: number) => `${(180 + S * x).toFixed(1)},${(180 - S * y).toFixed(1)}`;
  const pts = useMemo(() => samplePolar(f, thetaMax, N), [f, thetaMax]);
  const path = (upto: number) => {
    const segs: string[] = [];
    let cur: string[] = [];
    const k = Math.round((upto / thetaMax) * N);
    for (let i = 0; i <= k; i++) {
      const p = pts[i];
      if (!p || Math.hypot(p[0], p[1]) > rMax * 1.3) {
        if (cur.length > 1) segs.push("M" + cur.join(" L"));
        cur = [];
      } else cur.push(P(p[0], p[1]));
    }
    if (cur.length > 1) segs.push("M" + cur.join(" L"));
    return segs.join(" ");
  };
  const r = f(th);
  const [px, py] = Number.isFinite(r) ? polarToCartesian(r, th) : [0, 0];
  const value = task?.on === "r" ? r : task?.on && task.on !== "theta" ? vals[task.on] : th;
  const done = useTask(task, value);
  const shown = Number.isFinite(r) && Math.hypot(px, py) <= rMax * 1.3;
  const ux = Math.cos(th), uy = Math.sin(th);

  const restart = () => {
    setTheta(0);
    setPlaying(true);
  };

  return (
    <Frame
      title={title}
      desc={`r = ${expr}${params.length ? ` with ${params.map((p) => `${p.name} = ${fmt(vals[p.name])}`).join(", ")}` : ""}. At θ = ${fmt(th / Math.PI)}π the radius is ${fmt(r)}.`}
      controls={
        <>
          <PlayButton playing={playing} onToggle={() => (theta >= thetaMax - 1e-6 && !playing ? restart() : setPlaying((p) => !p))} />
          <Slider label="θ" value={Number(th.toFixed(2))} min={0} max={Number(thetaMax.toFixed(2))} step={0.01} onChange={(v) => { setPlaying(false); setTheta(v); }} format={(v) => `${fmt(v / Math.PI)}π`} color="var(--link-3)" />
          {params.filter((p) => uses(expr, p.name)).map((p) => (
            <Slider
              key={p.name}
              label={p.name}
              value={vals[p.name]}
              min={p.min}
              max={p.max}
              step={p.step ?? 0.1}
              onChange={(v) => {
                setVals((o) => ({ ...o, [p.name]: v }));
                announce(`${p.name} = ${fmt(v)}`);
              }}
            />
          ))}
          {presets && (
            <div className="flex flex-wrap gap-2" role="group" aria-label="Curve presets">
              {presets.map((pr) => (
                <Button
                  key={pr.label}
                  pressed={expr === pr.expr}
                  onClick={() => {
                    setExpr(pr.expr);
                    setThetaMax(pr.thetaMax ?? tmax0);
                    setTheta(0);
                    setPlaying(true);
                    announce(`${pr.label}: r = ${pr.expr}`);
                  }}
                >
                  {pr.label}
                </Button>
              ))}
            </div>
          )}
          <p className="font-mono text-sm tabular-nums">
            <span style={{ color: "var(--link-5)" }}>r = {pretty(expr)}</span>
            <span className="text-muted"> = {fmt(r)}</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox="0 0 360 360" className="mx-auto w-full max-w-md select-none">
        {/* polar grid */}
        {Array.from({ length: Math.floor(rMax) }, (_, i) => (
          <circle key={i} cx={180} cy={180} r={S * (i + 1)} fill="none" stroke="var(--line)" strokeOpacity={0.7} />
        ))}
        {Array.from({ length: 12 }, (_, i) => {
          const a = (i * Math.PI) / 6;
          return <line key={i} x1={180} y1={180} x2={180 + 172 * Math.cos(a)} y2={180 - 172 * Math.sin(a)} stroke="var(--line)" strokeOpacity={i % 3 === 0 ? 0.9 : 0.4} />;
        })}
        {Array.from({ length: Math.floor(rMax) }, (_, i) => (
          <text key={i} x={180 + S * (i + 1) + 2} y={175} fontSize={12} fill="var(--muted)" className="font-mono">{i + 1}</text>
        ))}
        {/* full curve (faint) and traced part */}
        <path d={path(thetaMax)} fill="none" stroke="var(--ink)" strokeOpacity={0.14} strokeWidth={2} />
        <path d={path(th)} fill="none" stroke="var(--link-1)" strokeWidth={L.curve.on ? 5 : 2.5} strokeLinejoin="round" {...L.curve.props} />
        {/* angle wedge */}
        <path
          d={`M${180 + 22},180 A22,22 0 ${(th % (2 * Math.PI)) > Math.PI ? 1 : 0} 0 ${180 + 22 * ux},${180 - 22 * uy}`}
          fill="none"
          stroke="var(--link-3)"
          strokeWidth={L.theta.on ? 5 : 2.5}
          {...L.theta.props}
        />
        {/* direction ray for θ, then the arm of length r */}
        <line x1={180} y1={180} x2={180 + 172 * ux} y2={180 - 172 * uy} stroke="var(--link-3)" strokeOpacity={0.35} strokeDasharray="3 5" />
        {shown && (
          <>
            <line x1={180} y1={180} x2={180 + S * px} y2={180 - S * py} stroke="var(--link-5)" strokeWidth={L.r.on ? 6 : 3.5} strokeDasharray={r < 0 ? "6 4" : undefined} {...L.r.props} />
            <circle cx={180 + S * px} cy={180 - S * py} r={6} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} />
          </>
        )}
        {r < 0 && shown && (
          <text x={8} y={350} fontSize={14} fill="var(--link-5)" className="font-mono">r &lt; 0: the arm points backwards</text>
        )}
      </svg>
    </Frame>
  );
}

export const demo: PolarPlotProps = {
  presets: [
    { label: "Rose", expr: "2*sin(k*theta)" },
    { label: "Cardioid", expr: "1 + cos(theta)" },
    { label: "Spiral", expr: "theta/8", thetaMax: 6 * Math.PI },
  ],
};
