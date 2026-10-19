"use client";
// @visual view
// @height 980
import { useMemo, useState } from "react";
import { Button, fmt } from "../shared";
import { Surface3D } from "../multivar/Surface3D";
import { LOSSES, lossCurve, type LossName } from "@/lib/math/ml";
import type { TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type LossLandscapeProps = {
  /** Starting landscape: "bowl", "ravine" (steep walls, flat floor), "valleys" (two minima), "saddle". */
  surface?: LossName;
  /** Show the landscape picker (default true). */
  picker?: boolean;
  /** Initial learning rate (default: the preset's "about right" value). */
  lr?: number;
  /** Initial momentum β; when set, a momentum slider appears (0 = plain gradient descent). */
  momentum?: number;
  /** Start point (default: the preset's). */
  start?: [number, number];
  /** Show the loss-vs-step chart comparing too-small / about-right / too-big learning rates (default true). */
  curves?: boolean;
  title?: string;
  /** Forwarded to Surface3D: `on` "steps" | "loss" (the rolling ball), "x" | "y" (start point), "z", … */
  task?: TaskSpec & { on?: string };
};

/**
 * LossLandscape — training as a hike downhill. Wraps Surface3D in descent mode on preset loss surfaces (bowl, ravine,
 * two valleys, saddle): drag the start, set the learning rate (and momentum β when `momentum` is given), then Step /
 * Play the ball. Below, a chart of loss against step for three fixed learning rates (too small: crawls, about right,
 * too big: bounces or explodes) plus the about-right rate with momentum 0.8. Links (from Surface3D): "grad" (5 accent,
 * the ball and its path), "z" (3 yellow, the loss value); chart: "lr" (4 pink, the learning-rate curves).
 */
export function LossLandscape({ surface: s0 = "ravine", picker = true, lr, momentum, start, curves = true, title = "Training is a hike downhill", task }: LossLandscapeProps) {
  const announce = useAnnounce();
  const [name, setName] = useState<LossName>(s0);
  const L = LOSSES[name];
  const first = name === s0;
  return (
    <div>
      {picker && (
        <div className="not-prose mt-6 -mb-4 flex flex-wrap gap-2" role="group" aria-label="Loss landscape">
          {(Object.keys(LOSSES) as LossName[]).map((n) => (
            <Button key={n} pressed={name === n} onClick={() => { setName(n); announce(`${LOSSES[n].label}. ${LOSSES[n].note}`); }}>
              {LOSSES[n].label}
            </Button>
          ))}
        </div>
      )}
      <Surface3D
        key={name}
        expr={L.expr}
        point={first && start ? start : L.start}
        descent={{ lr: first && lr !== undefined ? lr : L.lr, maxSteps: 80, momentum }}
        contours={10}
        title={`${title} — ${L.label.toLowerCase()}`}
        task={task}
      />
      <p className="not-prose -mt-4 mb-2 text-sm text-muted">{L.note}</p>
      {curves && <LossCurves name={name} />}
    </div>
  );
}

function LossCurves({ name }: { name: LossName }) {
  const l = useLink("lr");
  const L = LOSSES[name];
  const STEPS = 60;
  const series = useMemo(() => {
    const [a, b, c] = L.lrs;
    return [
      { label: `lr ${a} (too small)`, pts: lossCurve(L.f, L.start, a, STEPS), color: "var(--link-1)", dash: undefined },
      { label: `lr ${b} (about right)`, pts: lossCurve(L.f, L.start, b, STEPS), color: "var(--link-2)", dash: undefined },
      { label: `lr ${c} (too big)`, pts: lossCurve(L.f, L.start, c, STEPS), color: "var(--link-4)", dash: undefined },
      { label: `lr ${b} + momentum 0.8`, pts: lossCurve(L.f, L.start, b, STEPS, 0.8), color: "var(--link-5)", dash: "6 4" },
    ];
  }, [L]);
  const all = series.flatMap((s) => s.pts);
  const lo = Math.min(...all);
  const hi = L.f(...L.start) * 1.3 + 0.1 * Math.abs(lo);
  const W = 320;
  const H = 180;
  const P = 34;
  const X = (k: number) => P + (k / STEPS) * (W - P - 10);
  const Y = (v: number) => 10 + ((hi - Math.min(hi, Math.max(lo, v))) / (hi - lo || 1)) * (H - P - 10);
  return (
    <figure className="not-prose mb-6 rounded-2xl border border-line bg-surface p-3" aria-labelledby={`lc-${name}`}>
      <figcaption id={`lc-${name}`} className="mb-2 font-mono text-xs uppercase tracking-widest text-muted">
        Loss after each step, four ways
      </figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full max-w-xl" role="img" aria-label={series.map((s) => `${s.label}: loss ${fmt(s.pts[Math.min(s.pts.length - 1, 20)], 3)} after 20 steps${s.pts.length <= STEPS ? ", blew up" : ""}`).join("; ")} {...l.props}>
        <line x1={P} x2={W - 10} y1={H - P} y2={H - P} stroke="var(--line)" />
        <line x1={P} x2={P} y1={10} y2={H - P} stroke="var(--line)" />
        <text x={(W + P) / 2} y={H - 8} fontSize={12} textAnchor="middle" fill="var(--muted)">step →</text>
        <text x={12} y={(H - P) / 2 + 5} fontSize={12} textAnchor="middle" fill="var(--muted)" transform={`rotate(-90 12 ${(H - P) / 2 + 5})`}>loss</text>
        <text x={P - 4} y={Y(lo) + 4} fontSize={12} textAnchor="end" fill="var(--muted)">{fmt(lo, 2)}</text>
        <text x={P - 4} y={Y(hi) + 8} fontSize={12} textAnchor="end" fill="var(--muted)">{fmt(hi, 1)}</text>
        {series.map((s) => (
          <polyline key={s.label} points={s.pts.map((v, k) => `${X(k)},${Y(v)}`).join(" ")} fill="none" stroke={s.color} strokeWidth={l.on ? 3.5 : 2} strokeDasharray={s.dash} strokeLinejoin="round" />
        ))}
      </svg>
      <ul className="mt-1 flex flex-wrap gap-x-4 gap-y-1 text-xs">
        {series.map((s) => (
          <li key={s.label} style={{ color: s.color }}>
            ━ {s.label}
            {s.pts.length <= STEPS ? " — blew up" : ""}
          </li>
        ))}
      </ul>
    </figure>
  );
}

export const demo: LossLandscapeProps = { surface: "ravine", momentum: 0 };
