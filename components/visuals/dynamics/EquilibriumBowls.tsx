"use client";
// @visual view
// @height 900
import { useMemo, useState } from "react";
import { Button, Frame, Slider, fmt, useRaf } from "../shared";
import { Curve, Head, Plot, Pt, Txt, type R2 } from "./kit";
import { classify, eig2, isStable, type EqKind } from "@/lib/math/dynamics";
import { trajectory } from "@/lib/math/multivar";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

/** Task index order for `on: "kind"`. */
const KINDS: EqKind[] = ["stable node", "unstable node", "saddle", "stable spiral", "unstable spiral", "centre", "degenerate"];
const PRESETS: Record<string, [number, number, number, number]> = {
  "stable node": [-2, 0, 0, -1],
  "unstable node": [2, 0, 0, 1],
  saddle: [1, 0, 0, -1],
  "stable spiral": [-0.5, 2, -2, -0.5],
  "unstable spiral": [0.5, 2, -2, 0.5],
  centre: [0, 2, -2, 0],
};
const KIND_COLOR: Record<EqKind, string> = {
  "stable node": "var(--link-2)",
  "stable spiral": "var(--link-2)",
  "unstable node": "var(--link-4)",
  "unstable spiral": "var(--link-4)",
  saddle: "var(--link-3)",
  centre: "var(--link-1)",
  degenerate: "var(--muted)",
};

export type EquilibriumBowlsProps = {
  /** "bowls" (balls in a bowl, on a hilltop, on a saddle), "chart" (x' = Ax classifier) or "both" (default). */
  show?: "bowls" | "chart" | "both";
  /** Starting matrix A = [a, b, c, d] for the chart (sliders −3…3). Default stable spiral [−0.5, 2, −2, −0.5]. */
  matrix?: [number, number, number, number];
  /** Show the one-click preset buttons under the chart (hide them when a task asks for the sliders). Default true. */
  presets?: boolean;
  /** Friction in the bowls (default 0.6). */
  friction?: number;
  title?: string;
  /**
   * on: "kind" (index into [stable node, unstable node, saddle, stable spiral, unstable spiral, centre, degenerate]) |
   * "tr" | "det" (of A) | "stable" (1 if A's equilibrium is stable) | "a" | "b" | "c" | "d" | "nudges" (nudge presses).
   */
  task?: TaskSpec & { on?: "kind" | "tr" | "det" | "stable" | "a" | "b" | "c" | "d" | "nudges" };
};

type Ball = { x: number; v: number; y: number; w: number };
const REST: Ball[] = [0, 1, 2].map(() => ({ x: 0, v: 0, y: 0, w: 0 }));

/**
 * Stability as balls in landscapes: press Nudge and the ball in the bowl rolls back (stable), the
 * ball on the hilltop rolls away (unstable), and the ball on a saddle comes back along one direction
 * but escapes along the other. The chart classifies the linear system x' = Ax from its trace τ and
 * determinant Δ (eigenvalues λ = τ/2 ± √(τ²/4 − Δ)): saddles below the τ-axis, nodes and spirals
 * either side of the parabola Δ = τ²/4, centres on the positive Δ-axis, with a live mini phase
 * portrait. Links: "bowl" (2 green), "hill" (4 pink), "saddle" (3 yellow), "tr" (1 blue, τ),
 * "det" (4 pink, Δ), "lambda" (5 accent, the eigenvalues and the point on the chart).
 */
export function EquilibriumBowls({ show = "both", matrix = [-0.5, 2, -2, -0.5], presets = true, friction = 0.6, title = "Balls in bowls", task }: EquilibriumBowlsProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [m, setM] = useState(matrix);
  const [nudges, setNudges] = useState(0);
  const [balls, setBalls] = useState<Ball[]>(REST);
  const [running, setRunning] = useState(false);
  const bowls = show !== "chart";
  const chart = show !== "bowls";

  useRaf(running, (dt) => {
    const c = friction;
    let moving = false;
    const next = balls.map((q) => ({ ...q }));
    for (let s = 0; s < 4; s++) {
      const h = dt / 4;
      const [b, hl, sd] = next;
      // bowl V = x²: x'' = −2x − c x'
      b.v += h * (-2 * b.x - c * b.v);
      b.x += h * b.v;
      // hill V = −x²: x'' = +2x − c x' (stops at the edge)
      if (Math.abs(hl.x) < 1.6) {
        hl.v += h * (2 * hl.x - c * hl.v);
        hl.x += h * hl.v;
      } else hl.v = 0;
      // saddle V = x² − y²
      if (Math.abs(sd.y) < 1.6) {
        sd.v += h * (-2 * sd.x - c * sd.v);
        sd.x += h * sd.v;
        sd.w += h * (2 * sd.y - c * sd.w);
        sd.y += h * sd.w;
      } else sd.w = 0;
    }
    for (const q of next) if (Math.abs(q.v) + Math.abs(q.w) > 1e-3 || (Math.abs(q.x) > 1e-3 && Math.abs(q.x) < 1.6)) moving = true;
    setBalls(next);
    if (!moving) setRunning(false);
  });

  const nudge = () => {
    const sgn = nudges % 2 ? -1 : 1;
    const next = balls.map((q) => ({ ...q }));
    const [b, hl, sd] = next;
    if (reduced) {
      b.x = 0;
      hl.x = 1.6 * sgn;
      sd.x = 0;
      sd.y = 1.6 * sgn;
    } else {
      b.v += 1.6 * sgn;
      hl.v += 0.25 * sgn;
      sd.v += 1.4 * sgn;
      sd.w += 0.12 * sgn;
      setRunning(true);
    }
    setNudges(nudges + 1);
    setBalls(next);
    announce("Nudged: the bowl ball rolls back, the hilltop ball rolls away, the saddle ball returns along one line and escapes along the other.");
  };
  const reset = () => {
    setBalls(REST);
    setRunning(false);
  };

  const [a, b, c, d] = m;
  const e = eig2(a, b, c, d);
  const kind = classify(e.tr, e.det);
  const value = { kind: KINDS.indexOf(kind), tr: e.tr, det: e.det, stable: isStable(kind) ? 1 : 0, a, b, c, d, nudges }[task?.on ?? "kind"];
  const done = useTask(task, value);
  const setEntry = (i: number, v: number) => {
    const n = m.slice() as typeof m;
    n[i] = v;
    setM(n);
    const k = eig2(...n);
    announce(`τ = ${fmt(k.tr)}, Δ = ${fmt(k.det)}: ${classify(k.tr, k.det)}`);
  };

  const [B, HL, SD] = balls;
  return (
    <Frame
      title={title}
      desc={`${bowls ? "Three balls: in a bowl (stable), on a hilltop (unstable), on a saddle (unstable). " : ""}${chart ? `Matrix A = [[${fmt(a)}, ${fmt(b)}], [${fmt(c)}, ${fmt(d)}]], trace ${fmt(e.tr)}, determinant ${fmt(e.det)}, eigenvalues ${eigText(e)}: ${kind}.` : ""}`}
      controls={
        <>
          {bowls && (
            <>
              <Button onClick={nudge}>Nudge the balls</Button>
              <Button onClick={reset}>↺ Reset</Button>
            </>
          )}
          {chart && (
            <>
              <div className="grid w-full grid-cols-1 gap-x-5 gap-y-2 sm:grid-cols-2">
                {(["a", "b", "c", "d"] as const).map((n, i) => (
                  <Slider key={n} label={n} value={m[i]} min={-3} max={3} step={0.25} format={(v) => fmt(v)} onChange={(v) => setEntry(i, v)} />
                ))}
              </div>
              {presets && <div className="flex flex-wrap gap-2">
                {Object.entries(PRESETS).map(([k, p]) => (
                  <Button key={k} pressed={kind === k} onClick={() => { setM(p); announce(k); }}>
                    {k}
                  </Button>
                ))}
              </div>}
              <p className="w-full font-mono text-sm tabular-nums" aria-live="polite">
                <span style={{ color: "var(--link-1)" }}>τ = {fmt(e.tr)}</span> · <span style={{ color: "var(--link-4)" }}>Δ = {fmt(e.det)}</span> · <span style={{ color: "var(--accent)" }}>λ = {eigText(e)}</span> → <b style={{ color: KIND_COLOR[kind] }}>{kind}</b>
              </p>
            </>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {bowls && (
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
          <Landscape kind="bowl" x={B.x} label="Bowl: stable" color="var(--link-2)" />
          <Landscape kind="hill" x={HL.x} label="Hilltop: unstable" color="var(--link-4)" />
          <SaddleTop x={SD.x} y={SD.y} />
        </div>
      )}
      {chart && (
        <div className={`grid gap-3 ${bowls ? "mt-4" : ""} sm:grid-cols-[1.4fr_1fr]`}>
          <TraceDetChart tr={e.tr} det={e.det} kind={kind} />
          <MiniPortrait m={m} kind={kind} />
        </div>
      )}
    </Frame>
  );
}

function eigText(e: ReturnType<typeof eig2>) {
  if (e.im[1] === 0) return `${fmt(e.re[0])}, ${fmt(e.re[1])}`;
  return `${fmt(e.re[0])} ± ${fmt(e.im[1])}i`;
}

function Landscape({ kind, x, label, color }: { kind: "bowl" | "hill"; x: number; label: string; color: string }) {
  const l = useLink(kind);
  const s = kind === "bowl" ? 1 : -1;
  const curve = Array.from({ length: 61 }, (_, i): R2 => {
    const u = -1.8 + (3.6 * i) / 60;
    return [u, s * u * u * 0.5];
  });
  const cx = Math.max(-1.8, Math.min(1.8, x));
  const y = s * cx * cx * 0.5;
  // offset ball centre along the normal so it sits on the curve
  const slope = s * cx;
  const nlen = Math.hypot(slope, 1);
  const rad = 0.17;
  const bc: R2 = [cx - (slope / nlen) * rad * 0.62, y + (1 / nlen) * rad];
  return (
    <div {...(l.props as React.HTMLAttributes<HTMLDivElement>)}>
      <Plot x={[-2, 2]} y={kind === "bowl" ? [-0.2, 1.8] : [-1.8, 0.4]} W={220} H={140} pad={[8, 8, 8, 8]} ticks={false} grid={false} label={label}>
        <Curve pts={curve} color={color} width={l.on ? 6 : 3.5} link={kind} />
        <Pt at={bc} r={9} color="var(--accent)" />
        <Txt at={[0, kind === "bowl" ? 1.6 : -1.6]} anchor="middle" color={color}>
          {label}
        </Txt>
      </Plot>
    </div>
  );
}

function SaddleTop({ x, y }: { x: number; y: number }) {
  const l = useLink("saddle");
  // top view of z = x² − y²: level curves are hyperbolas; dashed lines are the stable (x) and unstable (y) directions
  const hyp = (k: number, axis: "x" | "y") =>
    Array.from({ length: 41 }, (_, i): R2 => {
      const t = -1.6 + (3.2 * i) / 40;
      const r = Math.sqrt(k + t * t);
      return axis === "x" ? [r, t] : [t, r];
    });
  const lv = [0.3, 0.9, 1.6];
  return (
    <div {...(l.props as React.HTMLAttributes<HTMLDivElement>)}>
      <Plot x={[-2, 2]} y={[-2, 2]} W={220} H={140} pad={[8, 8, 8, 8]} ticks={false} grid={false} label="Saddle seen from above: stable left-right, unstable up-down">
        {lv.map((k) => (
          <g key={k}>
            <Curve pts={hyp(k, "x")} color="var(--link-3)" width={1} opacity={0.6} />
            <Curve pts={hyp(k, "x").map(([a, b]): R2 => [-a, b])} color="var(--link-3)" width={1} opacity={0.6} />
            <Curve pts={hyp(k, "y")} color="var(--link-4)" width={1} opacity={0.6} />
            <Curve pts={hyp(k, "y").map(([a, b]): R2 => [a, -b])} color="var(--link-4)" width={1} opacity={0.6} />
          </g>
        ))}
        <Curve pts={[[-2, 0], [2, 0]]} color="var(--link-2)" width={l.on ? 4 : 2} dash="5 4" />
        <Curve pts={[[0, -2], [0, 2]]} color="var(--link-4)" width={l.on ? 4 : 2} dash="5 4" />
        <Pt at={[Math.max(-1.8, Math.min(1.8, x)), Math.max(-1.8, Math.min(1.8, y))]} r={9} color="var(--accent)" />
        <Txt at={[-1.9, 1.65]} color="var(--link-3)">
          Saddle (top view)
        </Txt>
      </Plot>
    </div>
  );
}

function TraceDetChart({ tr, det, kind }: { tr: number; det: number; kind: EqKind }) {
  const lt = useLink("tr");
  const ld = useLink("det");
  const par = Array.from({ length: 81 }, (_, i): R2 => {
    const t = -6 + (12 * i) / 80;
    return [t, (t * t) / 4];
  });
  const p: R2 = [Math.max(-6, Math.min(6, tr)), Math.max(-5, Math.min(9, det))];
  return (
    <Plot x={[-6, 6]} y={[-5, 9]} W={380} H={320} label={`Trace–determinant chart; current point is a ${kind}`} xLabel="τ = trace" yLabel="Δ = det">
      <Curve pts={par} color="var(--muted)" width={2} dash="6 4" />
      <Curve pts={[[0, 0], [0, 9]]} color="var(--link-1)" width={3} />
      <Txt at={[0, -2.6]} anchor="middle" color="var(--link-3)">
        saddles (Δ &lt; 0)
      </Txt>
      <Txt at={[-4.3, 2]} anchor="middle" color="var(--link-2)">
        stable node
      </Txt>
      <Txt at={[4.3, 2]} anchor="middle" color="var(--link-4)">
        unstable node
      </Txt>
      <Txt at={[-1.7, 7.4]} anchor="middle" color="var(--link-2)">
        stable spiral
      </Txt>
      <Txt at={[1.8, 7.4]} anchor="middle" color="var(--link-4)">
        unstable spiral
      </Txt>
      <Txt at={[0.2, 8.4]} color="var(--link-1)">
        centres
      </Txt>
      <Txt at={[4.6, 5.9]} anchor="middle" color="var(--muted)" size={11}>
        Δ = τ²/4
      </Txt>
      <g {...(lt.props as React.SVGProps<SVGGElement>)}>
        <Curve pts={[[0, p[1]], p]} color="var(--link-1)" width={lt.on ? 4 : 1.5} dash="3 3" />
      </g>
      <g {...(ld.props as React.SVGProps<SVGGElement>)}>
        <Curve pts={[[p[0], 0], p]} color="var(--link-4)" width={ld.on ? 4 : 1.5} dash="3 3" />
      </g>
      <Pt at={p} r={8} color="var(--accent)" link="lambda" />
    </Plot>
  );
}

function MiniPortrait({ m, kind }: { m: [number, number, number, number]; kind: EqKind }) {
  const [a, b, c, d] = m;
  const trajs = useMemo(() => {
    const F = (x: number, y: number): [number, number] => [a * x + b * y, c * x + d * y];
    const bounds = { x: [-2, 2] as R2, y: [-2, 2] as R2 };
    const out: R2[][] = [];
    for (let k = 0; k < 8; k++) {
      const t = (2 * Math.PI * k) / 8 + 0.13;
      const p0: R2 = [1.2 * Math.cos(t), 1.2 * Math.sin(t)];
      const fw = trajectory(F, p0, { dt: 0.02, steps: 300, bounds });
      const bw = trajectory(F, p0, { dt: -0.02, steps: 300, bounds }).reverse();
      out.push([...bw, ...fw.slice(1)] as R2[]);
    }
    return out;
  }, [a, b, c, d]);
  const col = KIND_COLOR[kind];
  return (
    <Plot x={[-2, 2]} y={[-2, 2]} W={300} H={300} label={`Phase portrait of x' = Ax: ${kind}`} xLabel="x" yLabel="y" ticks={false}>
      {trajs.map((t, i) => (
        <g key={i}>
          <Curve pts={t} color={col} width={1.8} opacity={0.85} />
          <FlowArrow pts={t} color={col} />
        </g>
      ))}
      <Pt at={[0, 0]} r={5} color="var(--ink)" />
    </Plot>
  );
}

/** Arrowhead in the direction of travel, two-thirds along a trajectory. */
function FlowArrow({ pts, color }: { pts: R2[]; color: string }) {
  if (pts.length < 6) return null;
  const i = Math.floor(pts.length * 0.62);
  const p = pts[i];
  const q = pts[Math.min(pts.length - 1, i + 3)];
  return <Head p={p} q={q} color={color} />;
}

export const demo: EquilibriumBowlsProps = {};
