"use client";
// @visual view
// @height 760
import { useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { Choice, polyD } from "../fourier/kit";
import {
  barrierPotential,
  barrierTransmission,
  boxCoefficients,
  boxEvolve,
  energyExpectation,
  gaussianPacket,
  makeBoxBasis,
  makeGrid,
  makeStepper,
  momentumDensity,
  momentumStats,
  normalize,
  packetTransmission,
  positionStats,
  probabilityBeyond,
  splitStep,
  type Psi,
} from "@/lib/math/quantum-waves";
import { c, type Complex } from "@/lib/math/complex";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

type Mode = "free" | "box" | "barrier";

export type WavePacketProps = {
  title?: string;
  /** "free" (Gaussian packet on an open line), "box" (infinite square well 0 ≤ x ≤ 10) or "barrier" (packet hits a rectangular barrier on 0 ≤ x ≤ a). Default "free". */
  mode?: Mode;
  /** Starting width σ = Δx of the Gaussian (defaults: free 1.5, box 1, barrier 4). */
  sigma?: number;
  /** Mean momentum k₀ = ⟨p⟩/ħ (defaults: free 0, box 1.2, barrier 1.5). */
  k0?: number;
  /** Starting centre x₀ (defaults: free 0, box 3, barrier −25). */
  x0?: number;
  /** Barrier height V₀ (default 1.6: the whole default packet, k₀ = 1.5, σ = 4, has E < V₀, so what gets through really tunnels) and width a (default 1). */
  V0?: number;
  width?: number;
  /** Box only: start in the n-th energy eigenstate instead of a packet (0 = packet, default). */
  n?: number;
  /** Show the sliders (default true). */
  edit?: boolean;
  /** Start running (default false). */
  autoplay?: boolean;
  /** Free / barrier: start over automatically once the packet has spread out or passed (default = autoplay). */
  loop?: boolean;
  /** on: "sigma", "dx", "dp", "dxdp" (Δx·Δp now), "T" (probability past the barrier now), "E" (⟨H⟩), "n" (box eigenstate), "t" (time). */
  task?: TaskSpec & { on?: "sigma" | "dx" | "dp" | "dxdp" | "T" | "E" | "n" | "t" };
};

const GRID = makeGrid(1024, 200);
const DT = 0.05;
const BOXL = 10;
const BOX = makeBoxBasis(BOXL, 401, 100);
const PAD = makeGrid(2048, 2048 * BOX.dx);
const DEF = {
  free: { sigma: 1.5, k0: 0, x0: 0, view: [-30, 30], kv: 4, rate: 1 },
  box: { sigma: 1, k0: 1.2, x0: 3, view: [-0.6, BOXL + 0.6], kv: 6, rate: 2 },
  barrier: { sigma: 4, k0: 1.5, x0: -25, view: [-50, 50], kv: 3.5, rate: 6 },
} as const;

/** Box state on BOX.x → zero-padded periodic grid PAD, for momentum statistics. */
function padBox(psi: Psi): Psi {
  const re = new Float64Array(PAD.N);
  const im = new Float64Array(PAD.N);
  const off = PAD.N / 2 - Math.floor(BOX.x.length / 2);
  for (let j = 0; j < BOX.x.length; j++) {
    re[off + j] = psi.re[j];
    im[off + j] = psi.im[j];
  }
  return { re, im };
}

/**
 * WavePacket — the time-dependent Schrödinger equation iħψₜ = −(ħ²/2m)ψₓₓ + Vψ in 1D (ħ = m = 1),
 * solved live. "free": a Gaussian packet of width σ; squeeze it (small σ) and its momentum spread
 * Δp = 1/(2σ) grows, so it spreads out faster — the gauge shows Δx·Δp, which starts at exactly ½
 * and never goes below (red zone). "box": an infinite square well; a packet bounces and smears,
 * while an energy eigenstate (n slider) just sits there; the ladder shows the levels Eₙ ∝ n² and
 * how much of the state is on each. "barrier": the packet hits a wall taller than its energy and
 * part of it tunnels through; the readout compares the transmitted probability with the exact
 * rectangular-barrier formula. Free/barrier use the split-step Fourier method (exactly unitary);
 * the box uses the exact sine-mode expansion. Links: "density" (5 accent, |ψ|²), "re" (1 blue,
 * Re ψ), "V" (3 yellow, the potential and energy), "dx" (4 pink, Δx), "dp" (2 green, momentum
 * distribution and Δp).
 */
export function WavePacket({ title, mode = "free", sigma: s0, k0: k00, x0: xx0, V0: v00 = 1.6, width: a0 = 1, n: n0 = 0, edit = true, autoplay = false, loop = autoplay, task }: WavePacketProps) {
  const announce = useAnnounce();
  const D = DEF[mode];
  const [sigma, setSigma] = useState(s0 ?? D.sigma);
  const [k0, setK0] = useState(k00 ?? D.k0);
  const [V0, setV0] = useState(v00);
  const [a, setA] = useState(a0);
  const [nState, setNState] = useState(n0);
  const [showRe, setShowRe] = useState<"off" | "on">("off");
  const [playing, setPlaying] = useState(autoplay);
  const [speed, setSpeed] = useState<number>(D.rate);
  const x0 = xx0 ?? D.x0;
  const lD = useLink("density");
  const lRe = useLink("re");
  const lV = useLink("V");
  const lDx = useLink("dx");
  const lDp = useLink("dp");

  const key = `${mode}|${sigma}|${k0}|${V0}|${a}|${nState}|${x0}`;
  const box = mode === "box";

  // initial state and evolution operators
  const V = useMemo(() => (mode === "barrier" ? barrierPotential(GRID.x, V0, a) : new Float64Array(GRID.N)), [mode, V0, a]);
  const stepper = useMemo(() => makeStepper(V, GRID.k, DT), [V]);
  const psi0 = useMemo(() => (box ? null : gaussianPacket(GRID.x, x0, sigma, k0, GRID.dx)), [box, x0, sigma, k0]);
  const coef = useMemo<Complex[]>(() => {
    if (!box) return [];
    if (nState > 0) return Array.from({ length: BOX.M }, (_, i) => c(i === nState - 1 ? 1 : 0));
    const g = gaussianPacket(BOX.x, x0, sigma, k0, BOX.dx);
    // a Gaussian near a wall is cut off there: renormalise inside the box
    g.re[0] = g.im[0] = g.re[BOX.x.length - 1] = g.im[BOX.x.length - 1] = 0;
    normalize(g, BOX.dx);
    const cs = boxCoefficients(BOX, g);
    const s = Math.sqrt(cs.reduce((acc, z) => acc + z.re ** 2 + z.im ** 2, 0));
    return cs.map((z) => c(z.re / s, z.im / s));
  }, [box, nState, x0, sigma, k0]);

  const [sim, setSim] = useState<{ key: string; psi: Psi | null; t: number }>({ key, psi: psi0, t: 0 });
  const live = sim.key === key ? sim : { key, psi: psi0, t: 0 };
  const t = live.t;

  const psi: Psi = box ? boxEvolve(BOX, coef, t) : (live.psi ?? psi0!);
  const xs = box ? BOX.x : GRID.x;
  const dxg = box ? BOX.dx : GRID.dx;
  const ps = positionStats(psi, xs, dxg);
  const mpsi = box ? padBox(psi) : psi;
  const kgrid = box ? PAD.k : GRID.k;
  const ms = momentumStats(mpsi, kgrid);
  const prod = ps.sd * ms.sd;
  const edgeP = box ? 0 : 1 - probabilityBeyond(psi, GRID.x, -85, GRID.dx) + probabilityBeyond(psi, GRID.x, 85, GRID.dx);
  const atEdge = edgeP > 0.005;
  const Tnow = mode === "barrier" ? probabilityBeyond(psi, GRID.x, a, GRID.dx) : NaN;
  const Tk0 = mode === "barrier" ? barrierTransmission(0.5 * k0 * k0, V0, a) : NaN;
  const Tavg = useMemo(() => (mode === "barrier" && psi0 ? packetTransmission(psi0, GRID.k, V0, a) : NaN), [mode, psi0, V0, a]);
  const Ebox = box ? coef.reduce((s, z, i) => s + (z.re ** 2 + z.im ** 2) * BOX.E[i], 0) : NaN;
  const E = box ? Ebox : energyExpectation(psi, V, GRID.k, GRID.dx);

  const reset = () => setSim({ key, psi: psi0, t: 0 });
  const advance = (dtSim: number) => {
    if (loop && !box && (atEdge || (mode === "free" ? ps.sd > 14 : t > (D.view[1] - x0) / Math.max(0.4, Math.abs(k0))))) {
      reset();
      return;
    }
    if (box) {
      setSim({ key, psi: null, t: t + dtSim });
      return;
    }
    if (atEdge) return;
    const steps = Math.max(1, Math.round(dtSim / DT));
    const next = splitStep(live.psi ?? psi0!, stepper, steps);
    setSim({ key, psi: next, t: t + steps * DT });
  };
  useRaf(playing && (loop || !atEdge), (dt) => advance(dt * speed));

  // ---------- drawing ----------
  const W = 800;
  const H1 = 300;
  const [v0, v1] = D.view;
  const X = (x: number) => 20 + ((x - v0) / (v1 - v0)) * (W - 40);
  const base = H1 - 38;
  const peak0 = useMemo(() => {
    let m = 0;
    const p = box ? boxEvolve(BOX, coef, 0) : psi0!;
    for (let j = 0; j < p.re.length; j++) m = Math.max(m, p.re[j] ** 2 + p.im[j] ** 2);
    return Math.max(m, 0.05);
  }, [box, coef, psi0]);
  const yScale = (base - 50) / (peak0 * (box ? 1.8 : 1.05));
  const vis: number[] = [];
  for (let j = 0; j < xs.length; j++) if (xs[j] >= v0 && xs[j] <= v1) vis.push(j);
  const dens = polyD([[X(xs[vis[0]]), base] as const, ...vis.map((j) => [X(xs[j]), base - (psi.re[j] ** 2 + psi.im[j] ** 2) * yScale] as const), [X(xs[vis[vis.length - 1]]), base] as const], true);
  const reAmp = Math.sqrt(peak0);
  const reD = showRe === "on" ? polyD(vis.map((j) => [X(xs[j]), base - 120 - (psi.re[j] / reAmp) * 70] as const)) : "";

  // energy scale for the potential
  const Escale = mode === "barrier" ? (base - 60) / (Math.max(V0, 0.5 * k0 * k0, 0.2) * 1.25) : 0;
  const E0 = 0.5 * k0 * k0 + 1 / (8 * sigma * sigma);

  // lower panel: momentum (free / barrier) or energy ladder (box)
  const H2 = box ? 290 : 210;
  const kv = D.kv;
  const KX = (k: number) => 20 + ((k + kv) / (2 * kv)) * (W - 40);
  const kb = H2 - 38;
  const pk = useMemo(() => (box ? null : momentumDensity(psi0!)), [box, psi0]);
  const pkPeak = pk ? Math.max(...pk) : 1;
  const pNow = box ? null : momentumDensity(psi);
  const kOrder: number[] = [];
  if (pNow) {
    for (let j = GRID.N / 2; j < GRID.N; j++) if (Math.abs(GRID.k[j]) <= kv) kOrder.push(j);
    for (let j = 0; j < GRID.N / 2; j++) if (Math.abs(GRID.k[j]) <= kv) kOrder.push(j);
  }
  const momD = pNow ? polyD([[KX(GRID.k[kOrder[0]]), kb] as const, ...kOrder.map((j) => [KX(GRID.k[j]), kb - (pNow[j] / pkPeak) * (kb - 40)] as const), [KX(GRID.k[kOrder[kOrder.length - 1]]), kb] as const], true) : "";

  const value = !task
    ? NaN
    : task.on === "sigma"
      ? sigma
      : task.on === "dx"
        ? ps.sd
        : task.on === "dp"
          ? ms.sd
          : task.on === "T"
            ? Tnow
            : task.on === "E"
              ? E
              : task.on === "n"
                ? nState
                : task.on === "t"
                  ? t
                  : prod;
  const done = useTask(task, value);

  const status = `${mode} mode, t = ${fmt(t, 1)}. Position spread ${fmt(ps.sd, 2)}, momentum spread ${fmt(ms.sd, 2)}, product ${fmt(prod, 3)} (never below 0.5).${mode === "barrier" ? ` Transmitted so far ${fmt(Tnow * 100, 1)}%; formula ${fmt(Tavg * 100, 1)}%.` : ""}${box ? ` Energy ${fmt(Ebox, 3)}.` : ""}${atEdge ? " Packet reached the edge: press reset." : ""}`;

  // gauge
  const GX = (v: number) => 20 + (Math.min(v, 3) / 3) * (W - 40);

  return (
    <Frame
      title={title ?? (mode === "free" ? "Squeeze a wave packet" : mode === "box" ? "Particle in a box" : "Tunnelling through a barrier")}
      desc={status}
      controls={
        <>
          <PlayButton
            playing={playing}
            onToggle={() => {
              if (!playing && atEdge) reset();
              setPlaying((p) => !p);
            }}
          />
          <Button onClick={() => advance(5)}>+5 time</Button>
          <Button onClick={reset}>Reset</Button>
          <Choice
            label="real part"
            value={showRe}
            options={[
              { id: "off", label: "Hide" },
              { id: "on", label: "Show" },
            ]}
            onChange={setShowRe}
          />
          <Slider label="Speed" value={speed} min={0.5} max={12} step={0.5} onChange={setSpeed} format={(v) => `×${fmt(v)}`} />
          {edit && (!box || nState === 0) && (
            <Slider
              label="width σ"
              value={sigma}
              min={0.3}
              max={box ? 2 : 6}
              step={0.05}
              onChange={(v) => {
                setSigma(v);
                announce(`Width ${fmt(v)}; momentum spread ${fmt(1 / (2 * v))}.`);
              }}
              color="var(--link-4)"
            />
          )}
          {edit && (!box || nState === 0) && <Slider label="momentum k₀" value={k0} min={mode === "barrier" ? 0.4 : -4} max={mode === "barrier" ? 3 : 4} step={0.05} onChange={setK0} color="var(--link-2)" />}
          {edit && mode === "barrier" && <Slider label="height V₀" value={V0} min={0} max={4} step={0.05} onChange={setV0} color="var(--link-3)" />}
          {edit && mode === "barrier" && <Slider label="width a" value={a} min={0.2} max={4} step={0.05} onChange={setA} color="var(--link-3)" />}
          {edit && box && <Slider label="eigenstate n" value={nState} min={0} max={6} onChange={setNState} format={(v) => (v === 0 ? "packet" : String(v))} />}
          <p className="w-full font-mono text-sm tabular-nums" aria-live="off">
            t = {fmt(t, 1)}
            <span style={{ color: "var(--link-4)" }}>{"  "}Δx = {fmt(ps.sd, 3)}</span>
            <span style={{ color: "var(--link-2)" }}>{"  "}Δp = {fmt(ms.sd, 3)}</span>
            <span style={{ color: prod < 0.5 - 1e-3 ? "var(--bad)" : "var(--accent)" }}>{"  "}Δx·Δp = {fmt(prod, 3)} ≥ ½</span>
            {box && <span style={{ color: "var(--link-3)" }}>{"  "}⟨E⟩ = {fmt(Ebox, 3)}</span>}
            {mode === "barrier" && (
              <>
                <br />
                <span style={{ color: "var(--accent)" }}>transmitted now: {fmt(Tnow * 100, 1)}%</span>
                <span className="text-muted">
                  {"  "}formula T(E = {fmt(0.5 * k0 * k0, 2)}) = {fmt(Tk0 * 100, 1)}% · averaged over the packet {fmt(Tavg * 100, 1)}%
                </span>
              </>
            )}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox={`0 0 ${W} ${H1}`} className="w-full" role="img" aria-label={status}>
        <line x1={20} x2={W - 20} y1={base} y2={base} stroke="var(--line)" />
        {(box ? [0, BOXL / 2, BOXL] : [v0, (v0 + v1) / 2, v1]).map((x) => (
          <text key={x} x={X(x)} y={base + 26} fontSize={28} textAnchor={box ? "middle" : x === v0 ? "start" : x === v1 ? "end" : "middle"} fill="var(--muted)">
            x = {fmt(x, 1)}
          </text>
        ))}
        {box && (
          <g {...lV.props}>
            <rect x={X(-0.6)} y={16} width={X(0) - X(-0.6)} height={base - 16} fill="var(--link-3)" opacity={lV.on ? 0.6 : 0.3} />
            <rect x={X(BOXL)} y={16} width={X(BOXL + 0.6) - X(BOXL)} height={base - 16} fill="var(--link-3)" opacity={lV.on ? 0.6 : 0.3} />
          </g>
        )}
        {mode === "barrier" && (
          <g {...lV.props}>
            <rect x={X(0)} y={base - V0 * Escale} width={Math.max(2, X(a) - X(0))} height={V0 * Escale} fill="var(--link-3)" opacity={lV.on ? 0.65 : 0.4} />
            <text x={X(a) + 6} y={base - V0 * Escale + 22} fontSize={26} fill="var(--link-3)">
              V₀ = {fmt(V0)}
            </text>
            <line x1={20} x2={W - 20} y1={base - E0 * Escale} y2={base - E0 * Escale} stroke="var(--link-3)" strokeDasharray="6 6" opacity={0.8} />
            <text x={24} y={base - E0 * Escale - 8} fontSize={26} fill="var(--link-3)">
              packet energy E ≈ {fmt(E0, 2)}
            </text>
          </g>
        )}
        <path d={dens} fill="var(--accent)" fillOpacity={lD.on ? 0.55 : 0.3} stroke="var(--accent)" strokeWidth={lD.on ? 4 : 2.5} {...lD.props} />
        {reD && <path d={reD} fill="none" stroke="var(--link-1)" strokeWidth={lRe.on ? 3.5 : 1.8} {...lRe.props} />}
        <g {...lDx.props}>
          {(() => {
            const l = X(Math.max(v0, ps.mean - ps.sd));
            const r = X(Math.min(v1, ps.mean + ps.sd));
            const y = 36;
            return (
              <>
                <line x1={l} x2={r} y1={y} y2={y} stroke="var(--link-4)" strokeWidth={lDx.on ? 5 : 3} />
                <line x1={l} x2={l} y1={y - 8} y2={y + 8} stroke="var(--link-4)" strokeWidth={3} />
                <line x1={r} x2={r} y1={y - 8} y2={y + 8} stroke="var(--link-4)" strokeWidth={3} />
                <text x={(l + r) / 2} y={y - 10} fontSize={28} textAnchor="middle" fill="var(--link-4)">
                  2Δx
                </text>
              </>
            );
          })()}
        </g>
        <text x={box ? X(0) + 10 : W - 24} y={box ? 36 : base - 8} fontSize={28} textAnchor={box ? "start" : "end"} fill="var(--accent)">
          |ψ(x, t)|²
        </text>
        {atEdge && (
          <text x={W / 2} y={80} fontSize={28} textAnchor="middle" fill="var(--bad)">
            reached the edge of the simulated world — press Reset
          </text>
        )}
      </svg>

      {box ? (
        <svg viewBox={`0 0 ${W} ${H2}`} className="mt-1 w-full" role="img" aria-label={`Energy ladder: levels grow like n squared. Energy ${fmt(Ebox, 3)}.`} {...lV.props}>
          <text x={20} y={28} fontSize={26} fill="var(--muted)">
            levels Eₙ ∝ n² · bars = share |cₙ|²
          </text>
          {Array.from({ length: 6 }, (_, i) => {
            const n = i + 1;
            const y = H2 - 14 - (n * n * (H2 - 62)) / 36;
            const w = (coef[i]?.re ?? 0) ** 2 + (coef[i]?.im ?? 0) ** 2;
            return (
              <g key={n}>
                <line x1={60} x2={300} y1={y} y2={y} stroke="var(--link-3)" strokeWidth={2} />
                <text x={52} y={y + 7} fontSize={22} textAnchor="end" fill="var(--muted)">
                  n={n}
                </text>
                <rect x={310} y={y - 5} width={Math.max(0, w * 400)} height={10} rx={3} fill="var(--accent)" />
                {w > 0.01 && (
                  <text x={316 + w * 400} y={y + 6} fontSize={22} fill="var(--muted)">
                    {fmt(w * 100, 0)}%
                  </text>
                )}
              </g>
            );
          })}
          <text x={W - 20} y={28} fontSize={26} textAnchor="end" fill="var(--muted)">
            higher n: {fmt(Math.max(0, 1 - coef.slice(0, 6).reduce((s, z) => s + z.re ** 2 + z.im ** 2, 0)) * 100, 0)}%
          </text>
        </svg>
      ) : (
        <svg viewBox={`0 0 ${W} ${H2}`} className="mt-1 w-full" role="img" aria-label={`Momentum distribution centred at ${fmt(ms.mean, 2)} with spread ${fmt(ms.sd, 2)}.`}>
          <line x1={20} x2={W - 20} y1={kb} y2={kb} stroke="var(--line)" />
          <path d={momD} fill="var(--link-2)" fillOpacity={lDp.on ? 0.5 : 0.28} stroke="var(--link-2)" strokeWidth={lDp.on ? 4 : 2.2} {...lDp.props} />
          {[-kv, 0, kv].map((k) => (
            <text key={k} x={KX(k)} y={kb + 26} fontSize={28} textAnchor={k < 0 ? "start" : k > 0 ? "end" : "middle"} fill="var(--muted)">
              p = {fmt(k, 1)}
            </text>
          ))}
          <g {...lDp.props}>
            <line x1={KX(Math.max(-kv, ms.mean - ms.sd))} x2={KX(Math.min(kv, ms.mean + ms.sd))} y1={36} y2={36} stroke="var(--link-2)" strokeWidth={3} />
            <text x={KX(ms.mean)} y={24} fontSize={28} textAnchor="middle" fill="var(--link-2)">
              2Δp
            </text>
          </g>
          <text x={W - 24} y={kb - 8} fontSize={28} textAnchor="end" fill="var(--link-2)">
            momentum |φ(p)|²
          </text>
        </svg>
      )}

      <svg viewBox={`0 0 ${W} 86`} className="mt-1 w-full" role="img" aria-label={`Uncertainty gauge: Δx times Δp is ${fmt(prod, 3)}; the forbidden zone is below one half.`}>
        <rect x={GX(0)} y={18} width={GX(0.5) - GX(0)} height={16} fill="var(--bad)" opacity={0.35} />
        <rect x={GX(0.5)} y={18} width={GX(3) - GX(0.5)} height={16} fill="var(--line)" opacity={0.4} />
        <line x1={GX(0.5)} x2={GX(0.5)} y1={10} y2={42} stroke="var(--bad)" strokeWidth={2} />
        <polygon points={`${GX(prod)},16 ${GX(prod) - 9},2 ${GX(prod) + 9},2`} fill="var(--accent)" />
        <text x={GX(0.25)} y={68} fontSize={26} textAnchor="middle" fill="var(--bad)">
          forbidden
        </text>
        <text x={GX(0.5) + 6} y={68} fontSize={26} fill="var(--muted)">
          ħ/2
        </text>
        <text x={GX(3) - 2} y={68} fontSize={26} textAnchor="end" fill="var(--muted)">
          Δx·Δp = {fmt(prod, 3)}
        </text>
      </svg>
    </Frame>
  );
}

export const demo: WavePacketProps = { mode: "barrier" };
