"use client";
// @visual ssr
// @height 560
import { useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { partialSums, terms as mkTerms } from "@/lib/math/algebra";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type SequenceStairsProps = {
  /** "arith": aₙ = a + (n − 1)d (equal steps). "geom": aₙ = a·rⁿ⁻¹ (equal ratios). */
  kind?: "arith" | "geom";
  /** First term a; common difference d (arith) or ratio r (geom); number of terms n. */
  a?: number;
  k?: number;
  n?: number;
  /** Max terms on the n slider (default 12). */
  maxN?: number;
  /** Show sliders for a and k (n always has a slider). */
  editable?: boolean;
  /** Sigma mode: stack the terms into a tower = partial sum Sₙ. */
  stack?: boolean;
  /** Show the kind switch (arithmetic ⇄ geometric). */
  switchable?: boolean;
  title?: string;
  /** on: "n" | "a" | "k" | "term" (the n-th term) | "sum" (Sₙ). */
  task?: TaskSpec & { on: "n" | "a" | "k" | "term" | "sum" };
};

/**
 * Sequences as staircases. Arithmetic: every step rises by the same d (a straight staircase).
 * Geometric: every step is r times the last (it curls up — or shrinks toward 0 when |r| < 1).
 * Sigma mode stacks the terms into a tower: its height is the partial sum Sₙ = Σ aᵢ; for
 * arithmetic sequences "Gauss" lays a flipped copy on top to make an n × (a₁ + aₙ) rectangle; for
 * geometric with |r| < 1 a dashed line marks the limit a/(1 − r).
 * Links: "a" (slot 4, first term), "d" (slot 5, step size d or ratio r), "n" (slot 3, the n-th bar), "terms" (slot 1), "sum" (slot 2, the tower).
 */
export function SequenceStairs({
  kind: kind0 = "arith",
  a: a0 = 1,
  k: k0,
  n: n0 = 5,
  maxN = 12,
  editable = false,
  stack = false,
  switchable = false,
  title,
  task,
}: SequenceStairsProps) {
  const [kind, setKind] = useState(kind0);
  const [a, setA] = useState(a0);
  const [k, setK] = useState(k0 ?? 2);
  const [n, setN] = useState(n0);
  const [gauss, setGauss] = useState(false);
  const announce = useAnnounce();
  const ts = mkTerms(kind, a, k, n);
  const S = partialSums(ts);
  const Sn = S[n - 1] ?? 0;
  const an = ts[n - 1] ?? 0;
  const value = task ? { n, a, k, term: an, sum: Sn }[task.on] : 0;
  const done = useTask(task, value);
  const la = useLink("a");
  const ld = useLink("d");
  const lnn = useLink("n");
  const lt = useLink("terms");
  const ls = useLink("sum");
  const arith = kind === "arith";
  const limit = !arith && Math.abs(k) < 1 ? a / (1 - k) : NaN;

  const say = (nk: typeof kind, na: number, nkk: number, nn: number) => {
    const t = mkTerms(nk, na, nkk, nn);
    const s = partialSums(t);
    announce(`Term ${nn} is ${fmt(t[nn - 1], 3)}${stack ? `; the first ${nn} terms add to ${fmt(s[nn - 1], 3)}` : ""}.`);
  };

  // scale
  const W = 420;
  const H = 300;
  const L = 34;
  const barsR = stack ? W - 100 : W - 12;
  const vals = [0, ...ts, ...(stack ? S : []), ...(Number.isFinite(limit) && stack ? [limit] : []), ...(gauss && arith ? [ts[0] + an] : [])];
  const hi = Math.max(...vals);
  const lo = Math.min(...vals);
  const span = hi - lo || 1;
  const Y = (v: number) => 26 + ((H - 56) * (hi - v)) / span;
  const bw = (barsR - L) / maxN;
  const bx = (i: number) => L + i * bw;
  const colX = W - 72;
  const colW = 52;
  const kLabel = arith ? "d" : "r";

  const heading = title ?? (stack ? "Stacking terms: Σ" : arith ? "Arithmetic staircase" : "Geometric staircase");
  const rule = arith ? `aₙ = ${fmt(a)} + (n − 1)·${fmt(k)}` : `aₙ = ${fmt(a)}·${fmt(k)}ⁿ⁻¹`;

  return (
    <Frame
      title={heading}
      desc={`${arith ? "Arithmetic" : "Geometric"} sequence ${rule}: ${ts.map((v) => fmt(v, 3)).join(", ")}.${stack ? ` Sum of the first ${n} terms: ${fmt(Sn, 3)}.` : ""}`}
      controls={
        <>
          <Slider label="n" value={n} min={1} max={maxN} onChange={(v) => { setN(v); say(kind, a, k, v); }} color="var(--link-3)" />
          {editable && <Slider label="a" value={a} min={arith ? -5 : 0.5} max={arith ? 10 : 8} step={arith ? 1 : 0.5} onChange={(v) => { setA(v); say(kind, v, k, n); }} format={(v) => fmt(v)} color="var(--link-4)" />}
          {editable && <Slider label={kLabel} value={k} min={arith ? -3 : 0.25} max={arith ? 5 : 2.5} step={arith ? 1 : 0.25} onChange={(v) => { setK(v); say(kind, a, v, n); }} format={(v) => fmt(v)} color="var(--link-5)" />}
          {switchable && (
            <Button onClick={() => { const nk = arith ? "geom" : "arith"; const kk = 2; setKind(nk); setK(kk); setGauss(false); say(nk, a, kk, n); }}>
              {arith ? "→ geometric (×)" : "→ arithmetic (+)"}
            </Button>
          )}
          {stack && arith && <Button onClick={() => setGauss((g) => !g)} pressed={gauss}>Gauss&apos;s trick</Button>}
          <p className="w-full font-mono text-sm tabular-nums sm:text-base">
            <span className="text-muted">{rule} → </span>
            <span style={{ color: "var(--link-3)" }} className={lnn.on ? "underline" : ""}>a<sub>{n}</sub> = {fmt(an, 3)}</span>
            {stack && (
              <span style={{ color: "var(--link-2)" }} className={ls.on ? "underline" : ""}>
                {"  ·  "}S<sub>{n}</sub> = {fmt(Sn, 3)}
              </span>
            )}
            {stack && Number.isFinite(limit) && <span className="text-muted">{"  "}(→ {fmt(limit, 3)} forever)</span>}
            {stack && gauss && arith && <span className="text-muted">{"  "}= {n}·({fmt(ts[0])} + {fmt(an)})/2</span>}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={`${n} terms as bars`}>
        <line x1={L - 4} x2={barsR} y1={Y(0)} y2={Y(0)} stroke="var(--line)" strokeWidth={2} />
        <text x={L - 8} y={Y(0) + 4} fontSize={13} textAnchor="end" fill="var(--muted)">0</text>
        <text x={L - 8} y={Y(hi) + 10} fontSize={13} textAnchor="end" fill="var(--muted)">{fmt(hi, 1)}</text>
        {ts.map((v, i) => {
          const isA = i === 0;
          const isN = i === n - 1;
          const color = isN ? "var(--link-3)" : isA ? "var(--link-4)" : "var(--link-1)";
          const lk = isN ? lnn : isA ? la : lt;
          const y0 = Y(Math.max(0, v));
          const h = Math.abs(Y(v) - Y(0));
          return (
            <g key={i} {...lk.props}>
              <rect x={bx(i) + 2} y={y0} width={bw - 4} height={Math.max(1, h)} rx={2} fill={color} fillOpacity={lk.on ? 0.95 : 0.65} stroke={color} />
              {gauss && arith && (
                <rect x={bx(i) + 2} y={Y(ts[0] + an)} width={bw - 4} height={Math.abs(Y(ts[0] + an) - Y(v))} rx={2} fill="var(--link-2)" fillOpacity={0.25} stroke="var(--link-2)" strokeDasharray="3 3" />
              )}
              {(bw > 22 || (i + 1) % 2 === 1) && <text x={bx(i) + bw / 2} y={H - 8} textAnchor="middle" fontSize={13} fill="var(--muted)">{i + 1}</text>}
            </g>
          );
        })}
        {/* step markers: the constant d (or ratio r) between neighbours */}
        <g {...ld.props}>
          {ts.slice(1).map((v, i) => (
            <g key={i}>
              <line x1={bx(i) + bw - 2} x2={bx(i + 1) + 2} y1={Y(ts[i])} y2={Y(ts[i])} stroke="var(--link-5)" strokeWidth={ld.on ? 3 : 1.5} />
              <line x1={bx(i + 1) + 2} x2={bx(i + 1) + 2} y1={Y(ts[i])} y2={Y(v)} stroke="var(--link-5)" strokeWidth={ld.on ? 4 : 2.5} />
            </g>
          ))}
          {ts.length > 1 && bw > 20 && (
            <text x={bx(1) + 6} y={Math.min(Y(ts[0]), Y(ts[1])) - 6} fontSize={14} fill="var(--link-5)" className="font-mono">
              {arith ? `+${fmt(k)}` : `×${fmt(k)}`}
            </text>
          )}
        </g>
        {stack && (
          <g {...ls.props}>
            <text x={colX + colW / 2} y={H - 8} textAnchor="middle" fontSize={14} fill="var(--link-2)" className="font-mono">S{n}</text>
            {S.map((s, i) => {
              const prev = i ? S[i - 1] : 0;
              const top = Y(Math.max(s, prev));
              const h = Math.abs(Y(s) - Y(prev));
              return (
                <rect key={i} x={colX} y={top} width={colW} height={Math.max(1, h)} fill={i % 2 ? "var(--link-2)" : "var(--link-1)"} fillOpacity={ts[i] < 0 ? 0.2 : ls.on ? 0.95 : 0.7} stroke={ts[i] < 0 ? "var(--bad)" : "var(--surface)"} />
              );
            })}
            <line x1={colX - 8} x2={colX + colW + 8} y1={Y(Sn)} y2={Y(Sn)} stroke="var(--link-2)" strokeWidth={2} />
            <text x={colX + colW / 2} y={Y(Sn) - 6} textAnchor="middle" fontSize={15} fill="var(--link-2)" className="font-mono">{fmt(Sn, 2)}</text>
            {Number.isFinite(limit) && (
              <line x1={colX - 16} x2={W - 4} y1={Y(limit)} y2={Y(limit)} stroke="var(--link-5)" strokeDasharray="5 4" />
            )}
          </g>
        )}
      </svg>
    </Frame>
  );
}

export const demo: SequenceStairsProps = { kind: "arith", a: 1, k: 2, n: 6, stack: true, editable: true };
