"use client";
// @visual view
// @height 640
import { useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { babylonian, bisectSqrt, decimalTruncations, fracValue, supCheck, tailSpread } from "@/lib/math/analysis";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { useMinFont } from "./useMinFont";

type Mode = "bisect" | "cauchy" | "sup";
const W = 600;
const R2 = Math.SQRT2;
const SUB = "₀₁₂₃₄₅₆₇₈₉";
const sub = (k: number) => String(k).split("").map((d) => SUB[Number(d)]).join("");

export type NestedIntervalsProps = {
  /** "bisect": halving nests closing on √2; "cauchy": a Cauchy sequence of rationals whose limit is missing from ℚ; "sup": a ceiling sliding down onto sup{x : x² < 2}. */
  mode?: Mode;
  /** Bisection steps shown at the start (bisect), terms (cauchy). */
  steps?: number;
  /** Cauchy sequence: "newton" (1, 3/2, 17/12, 577/408, …) or "decimal" (1, 1.4, 1.41, …). */
  sequence?: "newton" | "decimal";
  /** Starting ceiling b (sup mode). */
  ceiling?: number;
  /** Show the mode buttons (default true). */
  switchable?: boolean;
  title?: string;
  /** `on`: "steps" (bisection steps / terms), "width" (current interval width), "spread" (tail spread of the Cauchy sequence), "b" (the ceiling), "gap" (b − sup when b is an upper bound, else NaN). */
  task?: TaskSpec & { on?: "steps" | "width" | "spread" | "b" | "gap" };
};

/**
 * Completeness of ℝ, three ways, all aimed at √2. Bisect: start from [1, 2] and keep the half
 * whose left end squares below 2 — each interval sits inside the one above it and the widths
 * halve; the magnifier below follows the newest interval. Cauchy: rational approximations crowd
 * together (the shaded tail band has width = the spread of all later terms) but in ℚ the place
 * they crowd towards is a hole. Sup: the set S = {x ∈ ℚ : x > 0, x² < 2} (dots) under a ceiling
 * b; slide b down — it stays an upper bound until it passes √2, the least upper bound.
 * Links: "a" (1) left ends / terms, "b" (4) right ends / the ceiling, "width" (3) interval width
 * or tail band, "limit" (5) the point √2.
 */
export function NestedIntervals({ mode: m0 = "bisect", steps = 3, sequence = "newton", ceiling = 1.9, switchable = true, title = "Closing in on √2", task }: NestedIntervalsProps) {
  const [mode, setMode] = useState<Mode>(m0);
  const [k, setK] = useState(steps);
  const [seq, setSeq] = useState(sequence);
  const [rationalOnly, setRationalOnly] = useState(true);
  const [b, setB] = useState(ceiling);
  const [playing, setPlaying] = useState(false);
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const lk = { a: useLink("a"), b: useLink("b"), w: useLink("width"), lim: useLink("limit") };
  const [svgRef, fs] = useMinFont(W, 17);

  const nests = useMemo(() => bisectSqrt(2, 24), []);
  const terms = useMemo(() => (seq === "newton" ? babylonian(6).map(fracValue) : decimalTruncations(10)), [seq]);
  const fracs = useMemo(() => babylonian(6), []);
  const nT = Math.min(k + 1, terms.length);
  const spread = tailSpread(terms.slice(0, nT), Math.max(0, nT - 3));
  const iv = nests[Math.min(k, 24)];
  const sup = supCheck(b);

  useRaf(playing && mode === "sup", (dt) => {
    setB((v) => {
      const nv = R2 + (v - R2) * Math.exp(-dt * 1.2);
      if (nv - R2 < 1e-4) setPlaying(false);
      return nv;
    });
  });

  const value = task?.on === "width" ? iv[1] - iv[0] : task?.on === "spread" ? spread : task?.on === "b" ? b : task?.on === "gap" ? (b >= R2 ? b - R2 : NaN) : k;
  const done = useTask(task, value);

  const changeK = (v: number) => {
    setK(v);
    if (mode === "bisect") {
      const [a, bb] = nests[v];
      announce(`Step ${v}: [${a}, ${bb}], width ${fmt(bb - a, 6)}`);
    }
  };

  // number line helpers
  const line = (lo: number, hi: number, y: number) => {
    const X = (v: number) => 20 + ((W - 40) * (v - lo)) / (hi - lo);
    return { X, y };
  };

  const top = line(0.9, 2.1, 40);
  const zoomW = Math.max(iv[1] - iv[0], 1e-12) * 3;
  const mid = (iv[0] + iv[1]) / 2;
  const mag = line(mid - zoomW / 2, mid + zoomW / 2, 0);
  const digits = Math.min(12, Math.max(2, Math.ceil(-Math.log10(iv[1] - iv[0])) + 1));

  const barsEnd = 62 + Math.min(k, 20) * 7;
  const magY = barsEnd + 64;
  const H = mode === "bisect" ? magY + 50 : mode === "cauchy" ? 250 : 280;

  return (
    <Frame
      title={title}
      desc={
        mode === "bisect"
          ? `Bisection step ${k}: interval [${iv[0]}, ${iv[1]}] of width ${fmt(iv[1] - iv[0], 8)}; every interval contains √2 ≈ 1.41421356.`
          : mode === "cauchy"
            ? `${nT} terms of a Cauchy sequence of rationals approaching √2; the last three terms are within ${fmt(spread, 8)} of each other. ${rationalOnly ? "In ℚ the limit point is missing." : "In ℝ the limit √2 exists."}`
            : `Ceiling b = ${fmt(b, 5)}. ${sup.upper ? (sup.smaller ? `b is an upper bound of S, but ${fmt(sup.smaller, 5)} is a smaller one.` : "b is the least upper bound √2.") : `Not an upper bound: ${sup.witness} is in S and above b.`}`
      }
      controls={
        <>
          {switchable && (
            <div className="flex w-full flex-wrap gap-2" role="group" aria-label="View">
              <Button onClick={() => setMode("bisect")} pressed={mode === "bisect"}>Nested intervals</Button>
              <Button onClick={() => setMode("cauchy")} pressed={mode === "cauchy"}>Cauchy sequence</Button>
              <Button onClick={() => setMode("sup")} pressed={mode === "sup"}>Supremum</Button>
            </div>
          )}
          {mode === "bisect" && <Slider label="steps" value={k} min={0} max={24} onChange={changeK} />}
          {mode === "cauchy" && (
            <>
              <Slider label="terms" value={Math.min(k, terms.length - 1)} min={0} max={terms.length - 1} onChange={changeK} format={(v) => String(v + 1)} />
              <Button onClick={() => setSeq(seq === "newton" ? "decimal" : "newton")}>{seq === "newton" ? "Use decimals 1, 1.4, 1.41…" : "Use Newton 1, 3/2, 17/12…"}</Button>
              <Button onClick={() => setRationalOnly(!rationalOnly)} pressed={rationalOnly}>Only rationals (ℚ)</Button>
            </>
          )}
          {mode === "sup" && (
            <>
              <Slider label="ceiling b" value={Number(b.toFixed(4))} min={1} max={2} step={0.0005} onChange={(v) => { setB(v); setPlaying(false); }} format={(v) => fmt(v, 4)} color="var(--link-4)" />
              <PlayButton playing={playing} onToggle={() => (reduced ? setB(R2 + 1e-5) : setPlaying(!playing))} />
            </>
          )}
          <p className="w-full font-mono text-sm tabular-nums" aria-live="polite">
            {mode === "bisect" && (
              <>
                <span style={{ color: "var(--link-1)" }} {...lk.a.props}>a = {iv[0].toFixed(digits)}</span>
                <span className="text-muted"> ≤ √2 ≤ </span>
                <span style={{ color: "var(--link-4)" }} {...lk.b.props}>b = {iv[1].toFixed(digits)}</span>
                <span className="text-muted"> · </span>
                <span style={{ color: "var(--link-3)" }} {...lk.w.props}>width 2^(−{k}) = {fmt(iv[1] - iv[0], 8)}</span>
              </>
            )}
            {mode === "cauchy" && (
              <>
                <span style={{ color: "var(--link-1)" }}>
                  a{sub(nT)} = {seq === "newton" ? `${fracs[nT - 1][0]}/${fracs[nT - 1][1]}` : terms[nT - 1]}
                </span>
                <span className="text-muted"> · </span>
                <span style={{ color: "var(--link-3)" }}>last-3 spread = {fmt(spread, 10)}</span>
                {seq === "newton" && nT > 1 && <span className="text-muted"> · p² − 2q² = {String(fracs[nT - 1][0] ** 2n - 2n * fracs[nT - 1][1] ** 2n)}</span>}
              </>
            )}
            {mode === "sup" && (
              <span className={sup.upper ? "text-ok" : "text-bad"}>
                {sup.upper
                  ? sup.smaller
                    ? `b is an upper bound… but so is ${fmt(sup.smaller, 5)}. Slide lower.`
                    : "b = sup S = √2: the least upper bound. It is not in ℚ."
                  : `Not an upper bound: ${sup.witness} ∈ S (its square is ${fmt(sup.witness! ** 2, 6)} < 2) pokes above b.`}
              </span>
            )}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg ref={svgRef} viewBox={`0 0 ${W} ${H}`} className="w-full rounded-xl border border-line" role="img" aria-label={mode === "bisect" ? "Nested intervals on a number line, with a magnifier on the newest one" : mode === "cauchy" ? "Terms of a sequence on a number line, with a magnifier on the tail" : "The set S under a ceiling b"}>
        {mode === "bisect" && (
          <>
            <NumberAxis X={top.X} y={top.y} lo={1} hi={2} step={0.25} fs={fs} />
            {nests.slice(0, k + 1).map(([a, bb], i) => {
              const y = 62 + i * 7;
              if (i > 20) return null;
              return (
                <g key={i}>
                  <line x1={top.X(a)} x2={top.X(bb)} y1={y} y2={y} stroke="var(--link-3)" strokeWidth={lk.w.on ? 5 : 4} strokeOpacity={i === k ? 1 : 0.55} strokeLinecap="round" />
                  <circle cx={top.X(a)} cy={y} r={2.5} fill="var(--link-1)" />
                  <circle cx={top.X(bb)} cy={y} r={2.5} fill="var(--link-4)" />
                </g>
              );
            })}
            <line x1={top.X(R2)} x2={top.X(R2)} y1={30} y2={barsEnd + 8} stroke="var(--accent)" strokeDasharray="3 4" strokeWidth={lk.lim.on ? 3 : 1.5} {...lk.lim.props} />
            <text x={top.X(R2) - 5} y={22} fontSize={fs} textAnchor="end" fill="var(--accent)">√2</text>
            {/* magnifier */}
            <g transform={`translate(0, ${magY})`}>
              <rect x={10} y={-34} width={W - 20} height={66} rx={10} fill="var(--surface-2)" stroke="var(--line)" />
              <text x={18} y={-16} fontSize={fs} fill="var(--muted)">magnifier ×{fmt(1.2 / zoomW, 0)}</text>
              <line x1={20} x2={W - 20} y1={0} y2={0} stroke="var(--muted)" />
              <line x1={mag.X(iv[0])} x2={mag.X(iv[1])} y1={0} y2={0} stroke="var(--link-3)" strokeWidth={6} strokeLinecap="round" {...lk.w.props} />
              <circle cx={mag.X(iv[0])} cy={0} r={6} fill="var(--link-1)" {...lk.a.props} />
              <circle cx={mag.X(iv[1])} cy={0} r={6} fill="var(--link-4)" {...lk.b.props} />
              <line x1={mag.X(R2)} x2={mag.X(R2)} y1={-12} y2={12} stroke="var(--accent)" strokeWidth={2.5} />
              <text x={mag.X(iv[0])} y={24} fontSize={fs} textAnchor="middle" fill="var(--link-1)" className="font-mono">a</text>
              <text x={mag.X(iv[1])} y={24} fontSize={fs} textAnchor="middle" fill="var(--link-4)" className="font-mono">b</text>
              <text x={mag.X(R2)} y={-16} fontSize={fs} textAnchor="middle" fill="var(--accent)">√2</text>
            </g>
          </>
        )}
        {mode === "cauchy" && <CauchyView terms={terms.slice(0, nT)} rationalOnly={rationalOnly} spreadOn={lk.w.on} fs={fs} />}
        {mode === "sup" && <SupView b={b} upper={sup.upper} witness={sup.witness} bOn={lk.b.on} bProps={lk.b.props} limOn={lk.lim.on} fs={fs} />}
      </svg>
    </Frame>
  );
}

function NumberAxis({ X, y, lo, hi, step, fs }: { X: (v: number) => number; y: number; lo: number; hi: number; step: number; fs: number }) {
  const ticks: number[] = [];
  for (let v = lo; v <= hi + 1e-9; v += step) ticks.push(v);
  return (
    <g aria-hidden>
      <line x1={X(lo) - 10} x2={X(hi) + 10} y1={y} y2={y} stroke="var(--muted)" />
      {ticks.map((v) => (
        <g key={v}>
          <line x1={X(v)} x2={X(v)} y1={y - 5} y2={y + 5} stroke="var(--muted)" />
          <text x={X(v)} y={y - 9} fontSize={fs} textAnchor="middle" fill="var(--muted)" className="font-mono">{fmt(v, 2)}</text>
        </g>
      ))}
    </g>
  );
}

function CauchyView({ terms, rationalOnly, spreadOn, fs }: { terms: number[]; rationalOnly: boolean; spreadOn: boolean; fs: number }) {
  const X = (v: number) => 20 + ((W - 40) * (v - 0.9)) / 0.7;
  const last = terms[terms.length - 1];
  const tail = terms.slice(Math.max(0, terms.length - 3));
  const w = Math.max(...tail) - Math.min(...tail);
  const span = Math.max(w * 4, 1e-9, Math.abs(last - R2) * 4);
  const Z = (v: number) => W / 2 + ((v - last) / span) * (W - 80);
  return (
    <g>
      <NumberAxis X={X} y={50} lo={1} hi={1.5} step={0.1} fs={fs} />
      {terms.map((v, i) => (
        <g key={i}>
          <circle cx={X(v)} cy={50} r={6} fill="var(--link-1)" fillOpacity={0.85} />
          <text x={X(v)} y={74 + fs + (i % 2) * fs} fontSize={fs} textAnchor="middle" fill="var(--link-1)" className="font-mono">a{sub(i + 1)}</text>
        </g>
      ))}
      <g transform="translate(0, 180)">
        <rect x={10} y={-48} width={W - 20} height={92} rx={10} fill="var(--surface-2)" stroke="var(--line)" />
        <text x={18} y={-28} fontSize={fs} fill="var(--muted)">zoom on the last terms · window {span.toPrecision(2)}</text>
        {rationalOnly ? (
          <line x1={20} x2={W - 20} y1={0} y2={0} stroke="var(--muted)" strokeDasharray="1 3" strokeWidth={2} />
        ) : (
          <line x1={20} x2={W - 20} y1={0} y2={0} stroke="var(--muted)" />
        )}
        <rect x={Math.min(...tail.map(Z))} width={Math.max(2, Math.max(...tail.map(Z)) - Math.min(...tail.map(Z)))} y={-10} height={20} fill="var(--link-3)" fillOpacity={spreadOn ? 0.5 : 0.25} />
        {terms.map((v, i) => {
          const x = Z(v);
          return x > 14 && x < W - 14 ? <circle key={i} cx={x} cy={0} r={5} fill="var(--link-1)" /> : null;
        })}
        {rationalOnly ? (
          <circle cx={Z(R2)} cy={0} r={7} fill="var(--surface-2)" stroke="var(--accent)" strokeWidth={2.5} />
        ) : (
          <circle cx={Z(R2)} cy={0} r={6} fill="var(--accent)" />
        )}
        <text x={Z(R2)} y={30} fontSize={fs} textAnchor="middle" fill="var(--accent)">{rationalOnly ? "hole: √2 ∉ ℚ" : "√2 ∈ ℝ"}</text>
      </g>
    </g>
  );
}

function SupView({ b, upper, witness, bOn, bProps, limOn, fs }: { b: number; upper: boolean; witness: number | null; bOn: boolean; bProps: object; limOn: boolean; fs: number }) {
  const X = (v: number) => 20 + ((W - 40) * (v - 0.9)) / 1.2;
  const pts = useMemo(() => {
    const out: number[] = [];
    for (let q = 1; q <= 24; q++) for (let p = 1; p < 2 * q; p++) if ((p * p) / (q * q) < 2 && p / q >= 0.9) out.push(p / q);
    return out;
  }, []);
  return (
    <g>
      <NumberAxis X={X} y={190} lo={1} hi={2} step={0.25} fs={fs} />
      {pts.map((v, i) => (
        <circle key={i} cx={X(v)} cy={150 - (i % 9) * 11} r={2.6} fill={v > b ? "var(--bad)" : "var(--link-1)"} />
      ))}
      <line x1={X(R2)} x2={X(R2)} y1={50} y2={200} stroke="var(--accent)" strokeDasharray="3 4" strokeWidth={limOn ? 3 : 1.5} />
      <text x={X(R2)} y={208 + fs * 0.5} fontSize={fs} textAnchor="middle" fill="var(--accent)">√2</text>
      <g {...bProps}>
        <rect x={X(b)} y={36} width={6} height={150} fill={upper ? "var(--link-4)" : "var(--bad)"} opacity={bOn ? 1 : 0.85} />
        <text x={Math.min(X(b) + 10, W - fs * 5)} y={50} fontSize={fs + 1} fill={upper ? "var(--link-4)" : "var(--bad)"}>ceiling b</text>
      </g>
      {witness !== null && (
        <text x={X(witness)} y={30} fontSize={fs} textAnchor="middle" fill="var(--bad)" className="font-mono">{witness} ∈ S</text>
      )}
      <text x={20} y={238 + fs * 0.4} fontSize={fs} fill="var(--muted)">S = {"{"}x ∈ ℚ : x &gt; 0, x² &lt; 2{"}"}</text>
      <text x={20} y={240 + fs * 1.6} fontSize={fs} fill="var(--muted)">dots: the fractions p/q with q ≤ 24</text>
    </g>
  );
}

export const demo: NestedIntervalsProps = {};
