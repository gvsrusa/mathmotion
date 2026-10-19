"use client";
// @visual view
// @height 620
import { useMemo, useState } from "react";
import { Button, Frame, PlayButton, fmt, useRaf } from "../shared";
import { chainDisplacement, chainFrequencies, chainModeShape, fockKet, modeCoordinates, modeEnergies } from "@/lib/math/fields";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

type Mode = "pluck" | "quanta";

export type SpringMattressProps = {
  title?: string;
  /** Number of beads (masses) in the chain, 3–10 (default 8). Ends are fixed walls; k = m = ħ = 1. */
  beads?: number;
  /** "pluck" (default): drag beads, watch the classical motion split into normal modes. "quanta": add/remove quanta per mode (Fock space). */
  mode?: Mode;
  /** Show the pluck/quanta switch (default true). */
  modes?: boolean;
  /** Initial occupation numbers n₁, n₂, … (quanta mode). */
  occupation?: number[];
  /** Initial pluck: which bead (1-based) starts displaced (pluck mode; default middle). Use 0 with `startMode`. */
  pluck?: number;
  /** Start in a pure normal mode k (pluck mode), overriding `pluck`. */
  startMode?: number;
  /**
   * on: "total" (Σ n_k, quanta) | "energy" (Σ n_k ω_k above the vacuum, in units ħ√(k/m)) |
   * "highest" (highest occupied mode index, 0 if vacuum) | "dominant" (pluck mode: index of the mode holding the most energy) |
   * "beads" (the bead count).
   */
  task?: TaskSpec & { on?: "total" | "energy" | "highest" | "dominant" | "beads" };
};

const W = 400, H = 180, Y0 = 90;

/**
 * A "mattress of springs" in one dimension: N beads joined by springs between two walls. In pluck mode the
 * learner drags beads (or focuses a bead and uses ↑/↓); the motion is evolved exactly as a sum of normal
 * modes ω_k = 2√(k/m)·sin(kπ/2(N+1)) and the bars show the energy in each mode (constant in time). In quanta
 * mode each mode is a separate oscillator whose energy comes in lumps ħω_k: +/− buttons add quanta and
 * the ket |n₁,n₂,…⟩ is the Fock state. Links: "omega" (slot 1 blue — mode frequencies), "mode" (slot 2
 * green — mode shapes), "n" (slot 5 accent — quanta / occupation numbers), "half" (slot 3 yellow — zero-point ½).
 */
export function SpringMattress({ title, beads = 8, mode: mode0 = "pluck", modes = true, occupation, pluck, startMode, task }: SpringMattressProps) {
  const N = Math.max(3, Math.min(10, Math.round(beads)));
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const omegas = useMemo(() => chainFrequencies(N), [N]);
  const [mode, setMode] = useState<Mode>(mode0);
  const initQ = () => {
    if (startMode && startMode >= 1 && startMode <= N) {
      const q = new Array(N).fill(0);
      q[startMode - 1] = 0.9;
      return q;
    }
    const u = new Array(N).fill(0);
    u[Math.max(0, Math.min(N - 1, (pluck ?? Math.ceil(N / 2)) - 1))] = 0.9;
    return modeCoordinates(u, undefined).q;
  };
  const [q0, setQ0] = useState<number[]>(initQ);
  const [p0, setP0] = useState<number[]>(() => new Array(N).fill(0));
  const [occ, setOcc] = useState<number[]>(() => Array.from({ length: N }, (_, i) => occupation?.[i] ?? 0));
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(!reduced);
  const [drag, setDrag] = useState<number | null>(null);
  useRaf(playing && drag === null, (dt) => setT((x) => x + dt * 2.2));

  const phases = useMemo(() => Array.from({ length: N }, (_, i) => (i * 2.399) % (2 * Math.PI)), [N]);
  const u = useMemo(() => {
    if (mode === "pluck") return chainDisplacement(q0, p0, omegas, t);
    const out = new Array(N).fill(0);
    occ.forEach((n, k) => {
      const A = 0.32 * Math.sqrt((2 * n + 1) / omegas[k]) * (n === 0 ? 0.35 : 1);
      const phi = chainModeShape(N, k + 1);
      const c = A * Math.cos(omegas[k] * t + phases[k]);
      for (let j = 0; j < N; j++) out[j] += c * phi[j];
    });
    return out;
  }, [mode, q0, p0, omegas, t, occ, N, phases]);

  const energies = useMemo(() => modeEnergies(q0, p0, omegas), [q0, p0, omegas]);
  const Etot = energies.reduce((a, b) => a + b, 0);
  const dominant = Etot > 1e-9 ? energies.indexOf(Math.max(...energies)) + 1 : 0;
  const total = occ.reduce((a, b) => a + b, 0);
  const eAbove = occ.reduce((s, n, k) => s + n * omegas[k], 0);
  const highest = occ.reduce((h, n, k) => (n > 0 ? k + 1 : h), 0);
  const value =
    task?.on === "energy" ? eAbove : task?.on === "highest" ? highest : task?.on === "dominant" ? dominant : task?.on === "beads" ? N : total;
  const done = useTask(task, value);

  const omL = useLink("omega"), modeL = useLink("mode"), nL = useLink("n"), halfL = useLink("half");
  const xs = Array.from({ length: N }, (_, j) => 20 + ((j + 1) * (W - 40)) / (N + 1));
  const ys = u.map((v) => Y0 - v * 60);

  const setBead = (j: number, val: number) => {
    const cur = u.slice();
    cur[j] = Math.max(-1.2, Math.min(1.2, val));
    const m = modeCoordinates(cur, undefined);
    setQ0(m.q);
    setP0(new Array(N).fill(0));
    setT(0);
  };
  const pureMode = (k: number) => {
    const q = new Array(N).fill(0);
    q[k - 1] = 0.9;
    setQ0(q);
    setP0(new Array(N).fill(0));
    setT(0);
    announce(`Pure mode ${k}: frequency ${fmt(omegas[k - 1], 3)}.`);
  };
  const changeOcc = (k: number, d: number) => {
    setOcc((o) => {
      const n = o.slice();
      n[k] = Math.max(0, Math.min(5, n[k] + d));
      announce(`Mode ${k + 1} now has ${n[k]} quanta. State ${fockKet(n)}.`);
      return n;
    });
  };

  const spring = (x1: number, y1: number, x2: number, y2: number) => {
    const n = 8, dx = (x2 - x1) / n, dy = (y2 - y1) / n, len = Math.hypot(x2 - x1, y2 - y1) || 1;
    const nx = -(y2 - y1) / len, ny = (x2 - x1) / len;
    let d = `M${x1},${y1}`;
    for (let i = 1; i < n; i++) {
      const s = i % 2 ? 6 : -6;
      d += `L${(x1 + dx * i + nx * s).toFixed(1)},${(y1 + dy * i + ny * s).toFixed(1)}`;
    }
    return d + `L${x2},${y2}`;
  };

  const svgPoint = (e: React.PointerEvent<SVGElement>) => {
    const svg = (e.currentTarget as SVGElement).ownerSVGElement ?? (e.currentTarget as SVGSVGElement);
    const r = svg.getBoundingClientRect();
    return ((e.clientY - r.top) / r.height) * H;
  };

  const maxE = Math.max(0.05, ...energies);
  const desc =
    mode === "pluck"
      ? `${N} beads on springs. Energy by mode: ${energies.map((e, k) => `mode ${k + 1} ${fmt(e, 3)}`).join(", ")}. Most energy in mode ${dominant}.`
      : `${N} oscillator modes. Fock state ${fockKet(occ)}: ${total} quanta, energy above the vacuum ${fmt(eAbove, 3)} ħω units.`;

  return (
    <Frame
      title={title ?? (mode === "pluck" ? "Pluck the mattress" : "Count the quanta")}
      desc={desc}
      controls={
        <>
          {modes && (
            <div className="flex flex-wrap gap-2" role="group" aria-label="Picture">
              <Button pressed={mode === "pluck"} onClick={() => setMode("pluck")}>Classical: pluck</Button>
              <Button pressed={mode === "quanta"} onClick={() => setMode("quanta")}>Quantum: quanta</Button>
            </div>
          )}
          <PlayButton playing={playing} onToggle={() => setPlaying((x) => !x)} />
          {mode === "pluck" ? (
            <div className="flex flex-wrap gap-2" role="group" aria-label="Start in a pure mode">
              {[1, 2, 3].map((k) => (
                <Button key={k} onClick={() => pureMode(k)}>mode {k}</Button>
              ))}
              <Button onClick={() => setBead(0, 0.9)}>pluck end bead</Button>
            </div>
          ) : (
            <Button onClick={() => setOcc(new Array(N).fill(0))}>empty (vacuum)</Button>
          )}
          <p className="w-full font-mono text-sm" aria-live="polite">
            {mode === "pluck" ? (
              <>
                <span className="text-muted">total energy {fmt(Etot, 3)} (stays fixed) · most in </span>
                <span style={{ color: "var(--link-2)" }}>mode {dominant}</span>
              </>
            ) : (
              <>
                <span style={{ color: "var(--accent)" }} {...(nL.props as React.HTMLAttributes<HTMLSpanElement>)}>{fockKet(occ)}</span>
                <span className="text-muted"> · {total} quanta · E − E₀ = {fmt(eAbove, 3)} ħ (k = m = 1)</span>
              </>
            )}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox={`0 0 ${W} ${H}`} className="block w-full select-none" role="group" aria-label="Chain of beads on springs" style={{ touchAction: "none" }}>
        <line x1={20} x2={W - 20} y1={Y0} y2={Y0} stroke="var(--line)" strokeDasharray="3 5" />
        <rect x={8} y={Y0 - 50} width={12} height={100} fill="var(--muted)" opacity={0.5} />
        <rect x={W - 20} y={Y0 - 50} width={12} height={100} fill="var(--muted)" opacity={0.5} />
        {[...xs, W - 20].map((x, j) => {
          const xa = j === 0 ? 20 : xs[j - 1], ya = j === 0 ? Y0 : ys[j - 1];
          const yb = j === N ? Y0 : ys[j];
          return <path key={`s${j}`} d={spring(xa, ya, x, yb)} fill="none" stroke="var(--ink)" strokeOpacity={0.55} strokeWidth={1.5} />;
        })}
        {xs.map((x, j) => (
          <g
            key={j}
            role="slider"
            tabIndex={0}
            aria-label={`Bead ${j + 1}`}
            aria-valuemin={-1.2}
            aria-valuemax={1.2}
            aria-valuenow={Number(u[j].toFixed(2))}
            className="cursor-grab outline-none focus-visible:[&>circle]:stroke-[var(--accent)]"
            onKeyDown={(e) => {
              if (mode !== "pluck") return;
              if (e.key === "ArrowUp" || e.key === "ArrowRight") setBead(j, u[j] + 0.15);
              else if (e.key === "ArrowDown" || e.key === "ArrowLeft") setBead(j, u[j] - 0.15);
              else return;
              e.preventDefault();
            }}
            onPointerDown={(e) => {
              if (mode !== "pluck") return;
              (e.currentTarget as Element).setPointerCapture(e.pointerId);
              setDrag(j);
            }}
            onPointerMove={(e) => {
              if (drag !== j) return;
              setBead(j, (Y0 - svgPoint(e)) / 60);
            }}
            onPointerUp={() => {
              if (drag === j) announce(`Plucked bead ${j + 1}.`);
              setDrag(null);
            }}
          >
            <circle cx={x} cy={ys[j]} r={16} fill="transparent" />
            <circle cx={x} cy={ys[j]} r={8} fill={drag === j ? "var(--accent)" : "var(--ink)"} stroke="var(--surface)" strokeWidth={2} />
          </g>
        ))}
        {mode === "quanta" && total === 0 && (
          <text x={W / 2} y={H - 8} textAnchor="middle" fontSize={14} fill="var(--link-3)" className="font-mono" {...(halfL.props as React.SVGProps<SVGTextElement>)}>
            vacuum: still jiggling (zero-point ½ħω per mode)
          </text>
        )}
      </svg>
      <div className="mt-2 grid gap-1" style={{ gridTemplateColumns: `repeat(${N}, minmax(0, 1fr))` }}>
        {omegas.map((w, k) => {
          const shape = chainModeShape(N, k + 1);
          const pts = [0, ...shape, 0].map((v, j) => `${(j * 40) / (N + 1)},${12 - v * 16}`).join(" ");
          return (
            <div key={k} className="flex min-w-0 flex-col items-center gap-1 rounded-md border border-line px-0.5 py-1">
              <svg viewBox="-2 0 44 24" className="w-full" aria-hidden {...(modeL.props as React.SVGProps<SVGSVGElement>)} data-link-el="mode">
                <polyline points={pts} fill="none" stroke="var(--link-2)" strokeWidth={modeL.on ? 3 : 1.6} />
              </svg>
              <span className="flex flex-col items-center font-mono text-[11px] leading-tight sm:flex-row sm:text-xs" style={{ color: "var(--link-1)", fontWeight: omL.on ? 700 : 400 }} {...(omL.props as React.HTMLAttributes<HTMLSpanElement>)} data-link-el="omega">
                <span>ω{k + 1}</span>
                <span className="hidden sm:inline">=</span>
                <span>{fmt(w, 2)}</span>
              </span>
              {mode === "pluck" ? (
                <div className="flex h-16 w-full items-end justify-center" aria-hidden>
                  <div className="w-3/5 rounded-t" style={{ height: `${Math.max(2, (energies[k] / maxE) * 100)}%`, background: "var(--link-2)", opacity: 0.85 }} />
                </div>
              ) : (
                <>
                  <div className="flex h-16 w-full flex-col-reverse items-center justify-start gap-0.5" aria-hidden {...(nL.props as React.HTMLAttributes<HTMLDivElement>)} data-link-el="n">
                    {Array.from({ length: occ[k] }, (_, i) => (
                      <span key={i} className="block rounded-full" style={{ width: nL.on ? 11 : 9, height: nL.on ? 11 : 9, background: "var(--accent)" }} />
                    ))}
                  </div>
                  <span className="font-mono text-xs" style={{ color: "var(--accent)" }}>n={occ[k]}</span>
                  <div className="flex w-full flex-col items-center gap-1">
                    <button type="button" aria-label={`Add a quantum to mode ${k + 1}`} onClick={() => changeOcc(k, 1)} className="h-11 w-full max-w-11 rounded border border-line text-sm hover:border-accent">+</button>
                    <button type="button" aria-label={`Remove a quantum from mode ${k + 1}`} onClick={() => changeOcc(k, -1)} className="h-11 w-full max-w-11 rounded border border-line text-sm hover:border-accent">−</button>
                  </div>
                </>
              )}
            </div>
          );
        })}
      </div>
      <p className="mt-1 text-center font-mono text-xs text-muted">
        {mode === "pluck" ? "green bars: energy in each normal mode (never changes)" : "each orange dot = one quantum ħω of that mode"}
      </p>
    </Frame>
  );
}

export const demo: SpringMattressProps = { beads: 8, mode: "pluck" };
