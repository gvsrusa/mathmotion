"use client";
// @visual view
// @height 640
import { useRef, useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { svgXY } from "../fourier/kit";
import { expectation, projectionProbs, rotatedBasis, sampleOutcome } from "@/lib/math/quantum-waves";
import { mulberry32 } from "@/lib/math/probability";
import { c } from "@/lib/math/complex";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type MeasurementProjectionProps = {
  title?: string;
  /** Angle of the prepared state |ψ⟩ = cos θ|0⟩ + sin θ|1⟩ in radians (default π/3). Draggable. */
  theta?: number;
  /** Angle of observable A's first eigenvector (default 0: A's eigenbasis is |0⟩, |1⟩). */
  alpha?: number;
  /** A's eigenvalues [λ₁, λ₂] — the numbers the meter can show (default [1, −1]). */
  values?: [number, number];
  /** Add a second observable B (eigenbasis at angle β, pink) to show that measuring B scrambles A (default false). */
  second?: boolean;
  /** Angle of B's first eigenvector (default π/4). */
  beta?: number;
  /** B's eigenvalues (default [1, −1]). */
  valuesB?: [number, number];
  /** Show the slider that turns A's eigenbasis (default true). */
  rotateA?: boolean;
  /** RNG seed for the measurements (default 7). */
  seed?: number;
  /** on: "p1" (Born probability of λ₁), "expect" (⟨A⟩), "count" (number of measurements made), "theta" (state angle in degrees), "freq1" (observed fraction of λ₁ among fresh copies). */
  task?: TaskSpec & { on?: "p1" | "expect" | "count" | "theta" | "freq1" };
};

const DEG = 180 / Math.PI;
const wrapDeg = (a: number) => ((Math.round(a * DEG) % 360) + 360) % 360;

/**
 * MeasurementProjection — measurement as projection. The state |ψ⟩ (orange arrow, drag or use ←/→)
 * lives in a plane; an observable A is a pair of perpendicular eigen-directions e₁ (blue) and e₂
 * (green), each labelled with its eigenvalue. The shadows of ψ on the two axes are the amplitudes
 * ⟨eₖ|ψ⟩, and their squares — the bars — are the Born probabilities, which always add to 1.
 * "Measure A" draws an outcome with those odds and collapses ψ onto that axis (measure again: same
 * answer). "100 fresh copies" re-prepares ψ each time and fills the histogram, which converges to
 * the bars; ⟨A⟩ = Σ pₖλₖ. With `second`, observable B (pink, angle β) is added: measuring B
 * between two A measurements makes the second A random again unless the bases line up (commuting).
 * Links: "psi" (5 accent), "e1" (1 blue, first eigenvector & its probability), "e2" (2 green),
 * "B" (4 pink, the second observable), "expect" (3 yellow, ⟨A⟩ marker).
 */
export function MeasurementProjection({
  title = "Measuring = projecting",
  theta = Math.PI / 3,
  alpha = 0,
  values = [1, -1],
  second = false,
  beta = Math.PI / 4,
  valuesB = [1, -1],
  rotateA = true,
  seed = 7,
  task,
}: MeasurementProjectionProps) {
  const announce = useAnnounce();
  const [prep, setPrep] = useState(theta);
  const [th, setTh] = useState(theta);
  const [al, setAl] = useState(alpha);
  const [be, setBe] = useState(beta);
  const [hist, setHist] = useState<string[]>([]);
  const [counts, setCounts] = useState<[number, number]>([0, 0]);
  const [nMeas, setNMeas] = useState(0);
  const [flash, setFlash] = useState(0);
  const rng = useRef(mulberry32(seed));
  const svg = useRef<SVGSVGElement>(null);
  const dragging = useRef(false);
  const lPsi = useLink("psi");
  const l1 = useLink("e1");
  const l2 = useLink("e2");
  const lB = useLink("B");
  const lE = useLink("expect");

  const psi = [c(Math.cos(th)), c(Math.sin(th))];
  const basisA = rotatedBasis(al);
  const pA = projectionProbs(psi, basisA);
  const pB = projectionProbs(psi, rotatedBasis(be));
  const ex = expectation(pA, values);
  const pPrep = projectionProbs([c(Math.cos(prep)), c(Math.sin(prep))], basisA);
  const total = counts[0] + counts[1];

  const setState = (a: number) => {
    setPrep(a);
    setTh(a);
    setCounts([0, 0]);
  };
  const measure = (which: "A" | "B") => {
    const ang = which === "A" ? al : be;
    const vals = which === "A" ? values : valuesB;
    const p = which === "A" ? pA : pB;
    const k = sampleOutcome(p, rng.current());
    const axis = ang + (k === 0 ? 0 : Math.PI / 2);
    const sign = Math.cos(th - axis) >= 0 ? 1 : -1;
    setTh(sign > 0 ? axis : axis + Math.PI);
    setNMeas((n) => n + 1);
    setFlash((f) => f + 1);
    setHist((h) => [...h.slice(-11), `${which}=${fmt(vals[k])}`]);
    announce(`Measured ${which}: got ${fmt(vals[k])} (chance was ${fmt(p[k] * 100, 0)}%). The state collapsed onto that eigenvector.`);
  };
  const fresh = (n: number) => {
    const c2: [number, number] = [counts[0], counts[1]];
    for (let i = 0; i < n; i++) c2[sampleOutcome(pPrep, rng.current())]++;
    setCounts(c2);
    setTh(prep); // fresh copies are freshly prepared, so the bars show ψ again
    setNMeas((m) => m + n);
    announce(`${c2[0] + c2[1]} fresh copies: ${fmt(values[0])} came up ${fmt((c2[0] / (c2[0] + c2[1])) * 100, 0)}% of the time.`);
  };

  // geometry
  const W = 800;
  const H = 452;
  const cx = 230;
  const cy = 210;
  const R = 165;
  const P = (a: number, r = R) => [cx + r * Math.cos(a), cy - r * Math.sin(a)] as const;
  const tip = P(th);
  const axisLine = (a: number) => {
    const [x1, y1] = P(a, R + 25);
    const [x2, y2] = P(a + Math.PI, R + 25);
    return { x1, y1, x2, y2 };
  };
  const proj = (a: number) => {
    const s = Math.cos(th - a);
    return P(a, R * s);
  };
  const pr1 = proj(al);
  const pr2 = proj(al + Math.PI / 2);

  const onPtr = (e: React.PointerEvent) => {
    const [x, y] = svgXY(svg.current!, e);
    if (x > cx + R + 40) return;
    const a = Math.atan2(cy - y, x - cx);
    setState(Math.round(a * DEG) / DEG);
  };
  const key = (e: React.KeyboardEvent) => {
    if (["ArrowLeft", "ArrowDown", "ArrowRight", "ArrowUp"].includes(e.key)) {
      e.preventDefault();
      const d = (e.key === "ArrowLeft" || e.key === "ArrowDown" ? -5 : 5) * (e.shiftKey ? 3 : 1);
      setState(th + d / DEG);
    }
  };

  const freq1 = total ? counts[0] / total : NaN;
  const value = !task ? NaN : task.on === "expect" ? ex : task.on === "count" ? nMeas : task.on === "theta" ? wrapDeg(th) : task.on === "freq1" ? (total >= 50 ? freq1 : NaN) : pA[0];
  const done = useTask(task, value);
  const status = `State at ${wrapDeg(th)}°. Observable A eigenvector at ${wrapDeg(al)}°. Chance of ${fmt(values[0])}: ${fmt(pA[0] * 100, 0)}%, of ${fmt(values[1])}: ${fmt(pA[1] * 100, 0)}%. Expected value ${fmt(ex, 2)}.${second ? ` B: ${fmt(pB[0] * 100, 0)}% / ${fmt(pB[1] * 100, 0)}%.` : ""}`;

  // bars panel
  const BX = 470;
  const BW = 300;
  const barY = (i: number) => 80 + i * 100;
  const ePos = BX + ((ex - Math.min(...values)) / (Math.max(...values) - Math.min(...values) || 1)) * BW;

  return (
    <Frame
      title={title}
      desc={status}
      controls={
        <>
          <Button onClick={() => measure("A")}>Measure A</Button>
          {second && <Button onClick={() => measure("B")}>Measure B</Button>}
          <Button onClick={() => setTh(prep)}>Prepare ψ again</Button>
          <Button onClick={() => fresh(100)}>100 fresh copies</Button>
          <Slider label="state θ" value={wrapDeg(th)} min={0} max={359} onChange={(v) => setState(v / DEG)} format={(v) => `${v}°`} color="var(--accent)" />
          {rotateA && <Slider label="A's axis" value={wrapDeg(al)} min={0} max={179} onChange={(v) => {
                setAl(v / DEG);
                setCounts([0, 0]);
              }} format={(v) => `${v}°`} color="var(--link-1)" />}
          {second && <Slider label="B's axis" value={wrapDeg(be)} min={0} max={179} onChange={(v) => setBe(v / DEG)} format={(v) => `${v}°`} color="var(--link-4)" />}
          <p className="w-full font-mono text-sm tabular-nums">
            <span style={{ color: "var(--link-1)" }}>P({fmt(values[0])}) = {fmt(pA[0], 3)}</span>
            {"  "}
            <span style={{ color: "var(--link-2)" }}>P({fmt(values[1])}) = {fmt(pA[1], 3)}</span>
            {"  "}
            <span style={{ color: "var(--link-3)" }}>⟨A⟩ = {fmt(ex, 3)}</span>
            {"  "}
            <span className="text-muted">measurements: {nMeas}</span>
          </p>
          {hist.length > 0 && (
            <p className="w-full font-mono text-xs text-muted" aria-live="off">
              last results: {hist.join("  ")}
            </p>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg
        ref={svg}
        viewBox={`0 0 ${W} ${H}`}
        className="w-full touch-none select-none"
        role="group"
        aria-label="State arrow and the observable's eigen-axes"
        onPointerDown={(e) => {
          dragging.current = true;
          (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
          onPtr(e);
        }}
        onPointerMove={(e) => dragging.current && onPtr(e)}
        onPointerUp={() => (dragging.current = false)}
      >
        <circle cx={cx} cy={cy} r={R} fill="none" stroke="var(--line)" />
        {second && (
          <g {...lB.props} opacity={lB.on ? 1 : 0.7}>
            {[be, be + Math.PI / 2].map((a, i) => (
              <line key={i} {...axisLine(a)} stroke="var(--link-4)" strokeWidth={lB.on ? 3 : 1.6} strokeDasharray="8 6" />
            ))}
            <text x={P(be, R + 30)[0]} y={P(be, R + 30)[1]} fontSize={28} fill="var(--link-4)" textAnchor="middle">
              B={fmt(valuesB[0])}
            </text>
          </g>
        )}
        {[0, 1].map((i) => {
          const a = al + (i * Math.PI) / 2;
          const l = i === 0 ? l1 : l2;
          const col = `var(--link-${i + 1})`;
          const pr = i === 0 ? pr1 : pr2;
          const [lx, ly] = P(a, R + 22);
          return (
            <g key={i} {...l.props}>
              <line {...axisLine(a)} stroke={col} strokeWidth={l.on ? 3 : 1.6} opacity={0.75} />
              <line x1={tip[0]} y1={tip[1]} x2={pr[0]} y2={pr[1]} stroke={col} strokeDasharray="4 5" strokeWidth={1.5} />
              <line x1={cx} y1={cy} x2={pr[0]} y2={pr[1]} stroke={col} strokeWidth={l.on ? 10 : 7} strokeLinecap="round" opacity={0.85} />
              <text x={lx} y={ly + 10} fontSize={30} fill={col} textAnchor={lx > cx + 5 ? "start" : lx < cx - 5 ? "end" : "middle"}>
                e{i + 1} ({fmt(values[i])})
              </text>
            </g>
          );
        })}
        <g {...lPsi.props}>
          <line x1={cx} y1={cy} x2={tip[0]} y2={tip[1]} stroke="var(--accent)" strokeWidth={lPsi.on ? 7 : 5} strokeLinecap="round" />
          {flash > 0 && (
            <circle key={flash} cx={tip[0]} cy={tip[1]} r={22} fill="none" stroke="var(--accent)" strokeWidth={2} className="motion-safe:animate-ping" opacity={0.6} />
          )}
          <g
            role="slider"
            tabIndex={0}
            aria-label="State angle (arrow keys turn it)"
            aria-valuemin={0}
            aria-valuemax={359}
            aria-valuenow={wrapDeg(th)}
            aria-valuetext={`${wrapDeg(th)} degrees`}
            onKeyDown={key}
            className="cursor-grab outline-none [&:focus-visible>circle]:stroke-[var(--ink)]"
          >
            <circle cx={tip[0]} cy={tip[1]} r={12} fill="var(--accent)" stroke="var(--surface)" strokeWidth={3} />
          </g>
          <text x={tip[0] + 16} y={tip[1] - 12} fontSize={32} fill="var(--accent)">
            |ψ⟩
          </text>
        </g>
        {/* Born bars + histogram */}
        <text x={BX} y={32} fontSize={28} fill="var(--muted)">
          chance = (shadow)²
        </text>
        {[0, 1].map((i) => {
          const col = `var(--link-${i + 1})`;
          const l = i === 0 ? l1 : l2;
          const obs = total ? counts[i] / total : 0;
          return (
            <g key={i} {...l.props}>
              <rect x={BX} y={barY(i)} width={BW} height={26} rx={5} fill="var(--line)" opacity={0.35} />
              <rect x={BX} y={barY(i)} width={BW * pA[i]} height={26} rx={5} fill={col} opacity={0.9} />
              {total > 0 && <rect x={BX} y={barY(i) + 32} width={Math.max(1, BW * obs)} height={10} rx={3} fill="none" stroke={col} strokeWidth={2} />}
              <text x={BX} y={barY(i) - 8} fontSize={28} fill={col}>
                A = {fmt(values[i])}: {fmt(pA[i] * 100, 0)}%
              </text>
              {total > 0 && (
                <text x={BX + BW} y={barY(i) + 68} fontSize={24} textAnchor="end" fill="var(--muted)">
                  seen {fmt(obs * 100, 0)}% of {total}
                </text>
              )}
            </g>
          );
        })}
        <g {...lE.props}>
          <line x1={BX} x2={BX + BW} y1={318} y2={318} stroke="var(--line)" />
          <text x={BX} y={346} fontSize={24} fill="var(--muted)">
            {fmt(Math.min(...values))}
          </text>
          <text x={BX + BW} y={346} fontSize={24} textAnchor="end" fill="var(--muted)">
            {fmt(Math.max(...values))}
          </text>
          <polygon points={`${ePos},318 ${ePos - 10},300 ${ePos + 10},300`} fill="var(--link-3)" />
          <text x={Math.max(BX + 80, Math.min(BX + BW - 80, ePos))} y={292} fontSize={28} textAnchor="middle" fill="var(--link-3)">
            ⟨A⟩ = {fmt(ex, 2)}
          </text>
        </g>
        {second && (
          <g {...lB.props}>
            <text x={BX} y={386} fontSize={24} fill="var(--link-4)">
              B = {fmt(valuesB[0])}: {fmt(pB[0] * 100, 0)}% · B = {fmt(valuesB[1])}: {fmt(pB[1] * 100, 0)}%
            </text>
            <rect x={BX} y={396} width={BW} height={14} rx={4} fill="var(--line)" opacity={0.35} />
            <rect x={BX} y={396} width={BW * pB[0]} height={14} rx={4} fill="var(--link-4)" />
          </g>
        )}
        <text x={BX} y={H - 10} fontSize={24} fill="var(--muted)">
          drag the orange tip
        </text>
      </svg>
    </Frame>
  );
}

export const demo: MeasurementProjectionProps = { second: true };
