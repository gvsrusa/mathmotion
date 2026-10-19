"use client";
// @visual view
// @height 520
import { useMemo, useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { partialSums, ratioAt, seriesLimit, seriesTerm, type SeriesKind } from "@/lib/math/calctech";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

const NMAX = 200;
const LABEL: Record<SeriesKind, string> = {
  harmonic: "1/n",
  p: "1/nᵖ",
  geometric: "rⁿ⁻¹",
  alternating: "(−1)ⁿ⁺¹/n",
  factorial: "1/(n−1)!",
};

export type PartialSumsProps = {
  /** starting series: harmonic Σ1/n, p-series Σ1/nᵖ, geometric Σrⁿ⁻¹, alternating harmonic, Σ1/(n−1)! */
  kind?: SeriesKind;
  /** which series buttons to offer (default: all five) */
  kinds?: SeriesKind[];
  /** number of terms shown (1–200) */
  n?: number;
  /** exponent for the p-series and ratio for the geometric series */
  p?: number;
  r?: number;
  title?: string;
  /**
   * task on: "N" (terms); "S" (partial sum S_N); "gap" (|limit − S_N|, needs a convergent series);
   * "p"; "r".
   */
  task?: TaskSpec & { on: "N" | "S" | "gap" | "p" | "r" };
};

/**
 * Does an infinite sum settle? Top: the terms aₙ as bars (link "term", slot 1). Bottom: the
 * partial sums S_N (link "sum", slot 2) climbing toward the limit (dashed, link "limit", slot 5)
 * — or never stopping. Readouts: S_N, the gap to the limit and the ratio-test value
 * |aₙ₊₁/aₙ| with its verdict. Harmonic and p ≤ 1 diverge; p > 1, |r| < 1, the alternating
 * harmonic and Σ1/(n−1)! converge.
 */
export function PartialSums({
  kind: k0 = "harmonic",
  kinds = ["harmonic", "p", "geometric", "alternating", "factorial"],
  n: n0 = 20,
  p: p0 = 2,
  r: r0 = 0.5,
  title = "Partial sums: settle or run away?",
  task,
}: PartialSumsProps) {
  const [kind, setKind] = useState<SeriesKind>(k0);
  const [N, setN] = useState(n0);
  const [p, setP] = useState(p0);
  const [r, setR] = useState(r0);
  const announce = useAnnounce();
  const lt = useLink("term");
  const ls = useLink("sum");
  const ll = useLink("limit");

  const { terms, sums, limit } = useMemo(() => {
    const terms = Array.from({ length: NMAX + 1 }, (_, i) => seriesTerm(kind, i + 1, p, r));
    return { terms, sums: partialSums(terms), limit: seriesLimit(kind, p, r) };
  }, [kind, p, r]);
  const S = sums[N - 1];
  const finite = Number.isFinite(limit);
  const gap = finite ? Math.abs(limit - S) : Infinity;
  const ratio = ratioAt(kind, N, p, r);
  const ratioLimit = kind === "geometric" ? Math.abs(r) : kind === "factorial" ? 0 : 1;
  const verdict = ratioLimit < 1 ? "L < 1 → converges" : ratioLimit > 1 ? "L > 1 → diverges" : "L = 1 → test can't decide";
  const done = useTask(task, task?.on === "S" ? S : task?.on === "gap" ? gap : task?.on === "p" ? p : task?.on === "r" ? r : N);

  // scales
  const W = 360;
  const xs = Math.max(10, N);
  const X = (i: number) => 34 + ((i + 0.5) / xs) * (W - 44);
  const tmax = Math.min(20, Math.max(...terms.slice(0, NMAX).map(Math.abs)));
  const T = (v: number) => 85 - (Math.max(-tmax, Math.min(tmax, v)) / tmax) * 55; // top panel: 30..140, zero at 85
  const sLo = Math.max(-20, Math.min(0, ...sums.slice(0, NMAX), finite ? limit : 0));
  const sHi = Math.min(20, Math.max(...sums.slice(0, NMAX), finite ? limit : 0, 0.5));
  const SY = (v: number) => 305 - ((Math.max(sLo, Math.min(sHi, v)) - sLo) / (sHi - sLo || 1)) * 130; // bottom 175..305
  const bw = Math.max(0.6, ((W - 44) / xs) * 0.7);
  const pts = sums
    .slice(0, N)
    .map((v, i) => `${X(i)},${SY(v)}`)
    .join(" ");

  return (
    <Frame
      title={title}
      desc={`Series Σ ${LABEL[kind]}: after ${N} terms the sum is ${fmt(S, 4)}. ${finite ? `It heads to ${fmt(limit, 4)}.` : "It grows without bound."}`}
      controls={
        <>
          {kinds.length > 1 && (
            <div className="flex flex-wrap gap-2" role="group" aria-label="Series">
              {kinds.map((k) => (
                <Button
                  key={k}
                  pressed={kind === k}
                  onClick={() => {
                    setKind(k);
                    announce(`Series ${LABEL[k]}`);
                  }}
                >
                  Σ {LABEL[k]}
                </Button>
              ))}
            </div>
          )}
          <Slider
            label="N"
            value={N}
            min={1}
            max={NMAX}
            onChange={(v) => {
              setN(v);
              announce(`${v} terms: sum ${fmt(sums[v - 1], 4)}`);
            }}
          />
          {kind === "p" && <Slider label="p" value={p} min={0.5} max={3} step={0.1} format={(v) => fmt(v)} onChange={setP} />}
          {kind === "geometric" && <Slider label="r" value={r} min={-0.95} max={1.1} step={0.05} format={(v) => fmt(v)} onChange={setR} />}
          <p className="w-full font-mono text-sm tabular-nums">
            <span style={{ color: "var(--link-2)" }}>S_{N} = {fmt(S, 4)}</span>
            {"  "}
            <span style={{ color: "var(--accent)" }}>{finite ? `limit ${fmt(limit, 4)} · gap ${fmt(gap, 4)}` : "limit: none (diverges)"}</span>
            <br />
            <span className="text-muted">
              ratio |a₍ₙ₊₁₎/aₙ| = {fmt(ratio, 3)} · {verdict}
            </span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox={`0 0 ${W} 320`} className="w-full" role="img" aria-label="Bars of the terms above, partial sums below">
        <text x={4} y={20} fontSize={12} fill="var(--link-1)" className="font-mono">
          terms aₙ = {LABEL[kind]}
          {kind === "p" ? `, p = ${fmt(p)}` : kind === "geometric" ? `, r = ${fmt(r)}` : ""}
        </text>
        <line x1={30} x2={W - 6} y1={T(0)} y2={T(0)} stroke="var(--line)" />
        <g {...(lt.props as React.SVGProps<SVGGElement>)}>
          {terms.slice(0, N).map((v, i) => (
            <rect key={i} x={X(i) - bw / 2} y={Math.min(T(v), T(0))} width={bw} height={Math.max(0.5, Math.abs(T(v) - T(0)))} fill="var(--link-1)" fillOpacity={lt.on ? 0.95 : 0.7} />
          ))}
        </g>
        <text x={4} y={165} fontSize={12} fill="var(--link-2)" className="font-mono">
          partial sums S_N
        </text>
        <line x1={30} x2={W - 6} y1={SY(0)} y2={SY(0)} stroke="var(--line)" />
        {[sLo, sHi].map((v) => (
          <text key={v} x={28} y={SY(v) + 4} textAnchor="end" fontSize={11} fill="var(--muted)" className="font-mono">
            {fmt(v, 1)}
          </text>
        ))}
        {finite && limit >= sLo && limit <= sHi && (
          <g {...(ll.props as React.SVGProps<SVGGElement>)}>
            <line x1={30} x2={W - 6} y1={SY(limit)} y2={SY(limit)} stroke="var(--accent)" strokeDasharray="6 4" strokeWidth={ll.on ? 3 : 1.5} />
            <text x={W - 8} y={SY(limit) - 5} textAnchor="end" fontSize={12} fill="var(--accent)" className="font-mono">
              {fmt(limit, 3)}
            </text>
          </g>
        )}
        <g {...(ls.props as React.SVGProps<SVGGElement>)}>
          <polyline points={pts} fill="none" stroke="var(--link-2)" strokeWidth={ls.on ? 3.5 : 2} />
          {N <= 60 && sums.slice(0, N).map((v, i) => <circle key={i} cx={X(i)} cy={SY(v)} r={2.4} fill="var(--link-2)" />)}
          <circle cx={X(N - 1)} cy={SY(S)} r={5} fill="var(--link-2)" stroke="var(--surface)" strokeWidth={2} />
        </g>
        <text x={W - 6} y={318} textAnchor="end" fontSize={11.5} fill="var(--muted)" className="font-mono">
          n = 1 … {N}
        </text>
      </svg>
    </Frame>
  );
}

export const demo: PartialSumsProps = {};
