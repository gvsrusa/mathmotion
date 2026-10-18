"use client";
// @visual view
// @height 700
import { useId, useMemo, useState } from "react";
import { Button, Frame, PlayButton, fmt, useRaf } from "../shared";
import { SYMMETRIES, angularMomentum, drift, energy2, momentumX, potential, simulate, type PotentialName, type State2 } from "@/lib/math/fields";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

const WORLDS: PotentialName[] = ["free", "central", "field", "ellipse", "pulsing"];
const WORLD_LABEL: Record<PotentialName, string> = {
  free: "empty space",
  central: "round bowl",
  field: "uniform gravity",
  ellipse: "oval bowl",
  pulsing: "breathing bowl",
};
const START: Record<PotentialName, { s: State2; T: number }> = {
  free: { s: { x: -2, y: -1, vx: 0.6, vy: 0.3 }, T: 7 },
  central: { s: { x: 1.4, y: 0, vx: 0.2, vy: 0.9 }, T: 20 },
  field: { s: { x: -2, y: -1.5, vx: 0.7, vy: 1.6 }, T: 5.8 },
  ellipse: { s: { x: 1.4, y: 0, vx: 0.2, vy: 0.9 }, T: 20 },
  pulsing: { s: { x: 1.4, y: 0, vx: 0.2, vy: 0.9 }, T: 20 },
};
type Sym = "time" | "shift" | "rotate";
const SYM_INDEX: Record<Sym, number> = { time: 0, shift: 1, rotate: 2 };
const QTY: { key: "E" | "p" | "L"; sym: Sym; name: string; c: number; link: string }[] = [
  { key: "E", sym: "time", name: "energy E", c: 1, link: "energy" },
  { key: "p", sym: "shift", name: "momentum pₓ", c: 2, link: "momentum" },
  { key: "L", sym: "rotate", name: "angular momentum L", c: 4, link: "angular" },
];

export type NoetherSymmetryProps = {
  title?: string;
  /** Starting world: "free" | "central" | "field" | "ellipse" | "pulsing" (default "central"). */
  world?: PotentialName;
  /** Symmetry being tested: "time" | "shift" | "rotate" (default "rotate"). */
  symmetry?: Sym;
  /** Show the world buttons (default true). */
  worlds?: boolean;
  /**
   * on: "world" (index 0 free, 1 central, 2 field, 3 ellipse, 4 pulsing) | "Edrift" | "pdrift" | "Ldrift"
   * (largest relative change over the run) | "symmetries" (how many of the three symmetries the world has).
   */
  task?: TaskSpec & { on?: "world" | "Edrift" | "pdrift" | "Ldrift" | "symmetries" };
};

const R = 2.6, AW = 300;
const ax = (x: number) => AW / 2 + (x / R) * (AW / 2), ay = (y: number) => AW / 2 - (y / R) * (AW / 2);

/** Marching-squares-free contour: sample V on a grid and draw short segments where it crosses each level. */
function contours(V: (x: number, y: number) => number, levels: number[], n = 40): string {
  const h = (2 * R) / n;
  let d = "";
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) {
      const x0 = -R + i * h, y0 = -R + j * h;
      const v = [V(x0, y0), V(x0 + h, y0), V(x0 + h, y0 + h), V(x0, y0 + h)];
      const P: [number, number][] = [[x0, y0], [x0 + h, y0], [x0 + h, y0 + h], [x0, y0 + h]];
      for (const L of levels) {
        const pts: [number, number][] = [];
        for (let e = 0; e < 4; e++) {
          const a = v[e] - L, b = v[(e + 1) % 4] - L;
          if (a * b < 0) {
            const t = a / (a - b);
            pts.push([P[e][0] + t * (P[(e + 1) % 4][0] - P[e][0]), P[e][1] + t * (P[(e + 1) % 4][1] - P[e][1])]);
          }
        }
        if (pts.length >= 2) d += `M${ax(pts[0][0]).toFixed(1)},${ay(pts[0][1]).toFixed(1)}L${ax(pts[1][0]).toFixed(1)},${ay(pts[1][1]).toFixed(1)}`;
        if (pts.length === 4) d += `M${ax(pts[2][0]).toFixed(1)},${ay(pts[2][1]).toFixed(1)}L${ax(pts[3][0]).toFixed(1)},${ay(pts[3][1]).toFixed(1)}`;
      }
    }
  return d;
}

/**
 * Noether's theorem as an experiment. Pick a world (potential V): empty space, a round bowl ½r², uniform
 * gravity, an oval bowl ½(x²+4y²) or a "breathing" bowl whose strength changes in time. Pick a symmetry —
 * shift in time, shift sideways in x, rotate — and its ghost (dashed pink contours) shows whether the world
 * looks the same after the move. A ball is launched and simulated (velocity Verlet); the three graphs show
 * energy E, momentum pₓ and angular momentum L along the trajectory. The quantity paired with the chosen
 * symmetry is highlighted: flat line ⇔ symmetry present. Links: "energy" (slot 1 blue), "momentum"
 * (slot 2 green), "angular" (slot 4 pink), "symmetry" (slot 5 accent, the ghost/test move), "path" (slot 3 yellow, trajectory).
 */
export function NoetherSymmetry({ title, world: w0 = "central", symmetry: s0 = "rotate", worlds = true, task }: NoetherSymmetryProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [world, setWorld] = useState<PotentialName>(w0);
  const [sym, setSym] = useState<Sym>(s0);
  const [prog, setProg] = useState(reduced ? 1 : 0);
  const [playing, setPlaying] = useState(!reduced);
  useRaf(playing, (dt) =>
    setProg((p) => {
      const n = p + dt / 8;
      if (n >= 1) { setPlaying(false); return 1; }
      return n;
    }),
  );

  const run = useMemo(() => {
    const { s, T } = START[world];
    const r = simulate(world, s, T, 0.005);
    const step = Math.max(1, Math.floor(r.states.length / 400));
    const idx = Array.from({ length: Math.floor((r.states.length - 1) / step) + 1 }, (_, i) => i * step);
    const E = idx.map((i) => energy2(world, r.states[i], r.t[i]));
    const p = idx.map((i) => momentumX(r.states[i]));
    const L = idx.map((i) => angularMomentum(r.states[i]));
    const full = {
      E: drift(r.states.map((st, i) => energy2(world, st, r.t[i])), 0.1),
      p: drift(r.states.map(momentumX), 0.1),
      L: drift(r.states.map(angularMomentum), 0.1),
    };
    return { states: idx.map((i) => r.states[i]), t: idx.map((i) => r.t[i]), series: { E, p, L }, drift: full, T };
  }, [world]);
  const n = run.states.length;
  const k = Math.max(0, Math.min(n - 1, Math.round(prog * (n - 1))));
  const tNow = run.t[k];
  const has = SYMMETRIES[world];
  const symOK = has[SYM_INDEX[sym]];

  const levels = world === "field" ? [-1.2, -0.6, 0, 0.6, 1.2] : world === "free" ? [] : [0.25, 0.75, 1.5, 2.5];
  const Vnow = (x: number, y: number) => potential(world, x, y, tNow);
  const ghostV = (x: number, y: number) => {
    if (sym === "time") return potential(world, x, y, tNow + 1.1);
    if (sym === "shift") return potential(world, x - 0.8, y, tNow);
    const a = -Math.PI / 6, c = Math.cos(a), s = Math.sin(a);
    return potential(world, c * x - s * y, s * x + c * y, tNow);
  };
  const cMain = useMemo(() => (levels.length ? contours(Vnow, levels) : ""), [world, tNow]); // eslint-disable-line react-hooks/exhaustive-deps
  const cGhost = useMemo(() => (levels.length ? contours(ghostV, levels) : ""), [world, tNow, sym]); // eslint-disable-line react-hooks/exhaustive-deps

  const value =
    task?.on === "world" ? WORLDS.indexOf(world) : task?.on === "Edrift" ? run.drift.E : task?.on === "pdrift" ? run.drift.p : task?.on === "Ldrift" ? run.drift.L : task?.on === "symmetries" ? has.filter(Boolean).length : WORLDS.indexOf(world);
  const done = useTask(task, value);
  const symL = useLink("symmetry"), pathL = useLink("path");
  const cid = `ns${useId().replace(/[^a-zA-Z0-9]/g, "")}`;
  const links = { energy: useLink("energy"), momentum: useLink("momentum"), angular: useLink("angular") };

  const st = run.states[k];
  const trail = run.states.slice(0, k + 1).map((q, i) => `${i ? "L" : "M"}${ax(q.x).toFixed(1)},${ay(q.y).toFixed(1)}`).join("");
  const symName = sym === "time" ? "shift in time" : sym === "shift" ? "shift sideways" : "rotation";
  const pair = QTY.find((q) => q.sym === sym)!;
  const desc = `World: ${WORLD_LABEL[world]}. Symmetries: time shift ${has[0] ? "yes" : "no"}, sideways shift ${has[1] ? "yes" : "no"}, rotation ${has[2] ? "yes" : "no"}. Testing ${symName}: ${symOK ? "the world looks the same" : "the world changes"}, so ${pair.name} is ${symOK ? "conserved" : "not conserved"}. Relative drift over the run: E ${fmt(run.drift.E, 3)}, pₓ ${fmt(run.drift.p, 3)}, L ${fmt(run.drift.L, 3)}.`;

  const GW = 220, GH = 54;
  const graph = (vals: number[]) => {
    const v0 = vals[0];
    let dev = 0;
    for (const v of vals) dev = Math.max(dev, Math.abs(v - v0));
    const rng = Math.max(dev, 0.15 * Math.abs(v0) + 0.15);
    const y = (v: number) => GH / 2 - ((v - v0) / rng) * (GH / 2 - 4);
    return vals.map((v, i) => `${i ? "L" : "M"}${((i / (vals.length - 1)) * GW).toFixed(1)},${y(v).toFixed(1)}`).join("");
  };

  return (
    <Frame
      title={title ?? "Symmetry in, conservation out"}
      desc={desc}
      controls={
        <>
          {worlds && (
            <div className="flex flex-wrap gap-2" role="group" aria-label="World">
              {WORLDS.map((wd) => (
                <Button key={wd} pressed={world === wd} onClick={() => { setWorld(wd); setProg(reduced ? 1 : 0); setPlaying(!reduced); announce(`World: ${WORLD_LABEL[wd]}`); }}>
                  {WORLD_LABEL[wd]}
                </Button>
              ))}
            </div>
          )}
          <div className="flex flex-wrap gap-2" role="group" aria-label="Symmetry to test">
            {(["time", "shift", "rotate"] as Sym[]).map((s) => (
              <Button key={s} pressed={sym === s} onClick={() => { setSym(s); const ok = has[SYM_INDEX[s]]; announce(`${s === "time" ? "Time shift" : s === "shift" ? "Sideways shift" : "Rotation"}: ${ok ? "symmetric, so" : "not symmetric, so"} ${QTY.find((q) => q.sym === s)!.name} ${ok ? "is" : "is not"} conserved.`); }}>
                {s === "time" ? "⟳ shift time" : s === "shift" ? "→ shift space" : "↻ rotate"}
              </Button>
            ))}
          </div>
          <PlayButton playing={playing} onToggle={() => { if (prog >= 1) setProg(0); setPlaying((x) => !x); }} />
          <p className="w-full font-mono text-sm" aria-live="polite">
            <span style={{ color: "var(--accent)" }}>{symName}: {symOK ? "looks the same ✓" : "changes ✗"}</span>
            <span className="text-muted"> ⇒ </span>
            <span style={{ color: `var(--link-${pair.c})` }}>{pair.name} {symOK ? "conserved" : "not conserved"}</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="grid items-start gap-3 md:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <svg viewBox={`0 0 ${AW} ${AW}`} className="mx-auto block w-full max-w-sm" role="img" aria-label={`Arena: ${WORLD_LABEL[world]}, the ball's path, and the ${symName} test.`}>
          <rect width={AW} height={AW} fill="none" stroke="var(--line)" />
          <line x1={ax(-R)} x2={ax(R)} y1={ay(0)} y2={ay(0)} stroke="var(--line)" strokeDasharray="2 5" />
          <line y1={ay(-R)} y2={ay(R)} x1={ax(0)} x2={ax(0)} stroke="var(--line)" strokeDasharray="2 5" />
          <path d={cMain} stroke="var(--muted)" strokeWidth={1.3} fill="none" />
          <path d={cGhost} stroke="var(--accent)" strokeWidth={symL.on ? 2.4 : 1.4} strokeDasharray="5 4" strokeOpacity={0.85} fill="none" {...(symL.props as React.SVGProps<SVGPathElement>)} data-link-el="symmetry" />
          {world === "free" && <text x={AW / 2} y={24} textAnchor="middle" fontSize={11} fill="var(--muted)" className="font-mono">no forces anywhere</text>}
          {world === "field" && <text x={AW - 8} y={20} textAnchor="end" fontSize={11} fill="var(--muted)" className="font-mono">gravity ↓</text>}
          <path d={trail} stroke="var(--link-3)" strokeWidth={pathL.on ? 3.5 : 2} fill="none" {...(pathL.props as React.SVGProps<SVGPathElement>)} data-link-el="path" />
          <line x1={ax(st.x)} y1={ay(st.y)} x2={ax(st.x + st.vx * 0.5)} y2={ay(st.y + st.vy * 0.5)} stroke="var(--ink)" strokeWidth={2} />
          <circle cx={ax(st.x)} cy={ay(st.y)} r={7} fill="var(--ink)" />
          <text x={8} y={AW - 8} fontSize={10} fill="var(--accent)" className="font-mono">dashed = world after the move</text>
        </svg>
        <div className="flex flex-col gap-2">
          {QTY.map((q) => {
            const l = links[q.link as keyof typeof links];
            const hl = q.sym === sym;
            const vals = run.series[q.key];
            const dv = run.drift[q.key];
            const conserved = has[SYM_INDEX[q.sym]];
            return (
              <div key={q.key} className={`rounded-md border px-2 py-1 ${hl ? "border-accent" : "border-line"}`} {...(l.props as React.HTMLAttributes<HTMLDivElement>)} data-link-el={q.link}>
                <div className="flex flex-wrap items-baseline justify-between gap-x-2 font-mono text-xs">
                  <span style={{ color: `var(--link-${q.c})` }}>{q.name}</span>
                  <span className="text-muted">{conserved ? "constant" : `changes ${fmt(dv * 100, 0)}%`}</span>
                </div>
                <svg viewBox={`0 0 ${GW} ${GH}`} className="block w-full" aria-hidden>
                  <line x1={0} x2={GW} y1={GH / 2} y2={GH / 2} stroke="var(--line)" strokeDasharray="2 4" />
                  <path d={graph(vals)} fill="none" stroke={`var(--link-${q.c})`} strokeWidth={l.on || hl ? 2.6 : 1.5} strokeOpacity={0.3} />
                  <clipPath id={`${cid}-${q.key}`}>
                    <rect x={0} y={0} width={(k / Math.max(1, n - 1)) * GW + 1} height={GH} />
                  </clipPath>
                  <path d={graph(vals)} fill="none" stroke={`var(--link-${q.c})`} strokeWidth={l.on || hl ? 2.6 : 1.5} clipPath={`url(#${cid}-${q.key})`} />
                  <line x1={(k / Math.max(1, n - 1)) * GW} x2={(k / Math.max(1, n - 1)) * GW} y1={0} y2={GH} stroke="var(--muted)" strokeOpacity={0.6} />
                </svg>
              </div>
            );
          })}
          <p className="font-mono text-xs text-muted">t = {fmt(tNow, 1)} of {fmt(run.T, 1)}</p>
        </div>
      </div>
    </Frame>
  );
}

export const demo: NoetherSymmetryProps = { world: "central", symmetry: "rotate" };
