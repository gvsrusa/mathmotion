"use client";
// @visual ssr
// @height 760
import { useMemo, useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { continuedFraction, convergents, factorsFromPeriod, gcd, modPow, orderOf, recoverPeriod, shorQ, shorSpectrum } from "@/lib/math/quantum";
import { mulberry32 } from "@/lib/math/probability";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { useSvgScale } from "./useSvgScale";

export type PeriodFindingProps = {
  /** number to factor (default 15) */
  N?: number;
  /** base a (default 7) */
  a?: number;
  /** the N buttons offered (default [15, 21, 33, 35]) */
  choices?: number[];
  /** starting measured k (default: the second peak) */
  k?: number;
  title?: string;
  /** on: "r" = true period of a mod N; "recovered" = period recovered from the measured k (0 = failed);
   *  "k" = measured k; "factor" = smaller factor found (0 = none yet) */
  task?: TaskSpec & { on?: "r" | "recovered" | "k" | "factor" };
};

/**
 * PeriodFinding — the three acts of Shor's algorithm for small N. (1) f(x) = aˣ mod N repeats with period r
 * (dashed lines every r). (2) After the quantum Fourier transform on a Q = 2^q register (N² ≤ Q), measuring
 * gives k with probability P(k) — sharp peaks at multiples of Q/r (ticks). Tap the spectrum, use the k slider,
 * or press "measure" for a random draw. (3) Classical clean-up: the continued fraction of k/Q; the first
 * convergent denominator d < N with a^d ≡ 1 (mod N) is r. If r is even and a^{r/2} ≢ −1, then
 * gcd(a^{r/2} ± 1, N) are factors. Changing a to one sharing a factor with N short-circuits everything.
 * Links: "r" (slot 5, period marks), "peaks" (slot 1, multiples of Q/r), "k" (slot 2, the measured k).
 */
export function PeriodFinding({ N: N0 = 15, a: a0 = 7, choices = [15, 21, 33, 35], k: k0, title = "Shor: finding the period", task }: PeriodFindingProps) {
  const [N, setN] = useState(N0);
  const [a, setA] = useState(Math.min(a0, N0 - 1));
  const Q = shorQ(N);
  const r = orderOf(a, N);
  const g = gcd(a, N);
  const [k, setK] = useState(() => (k0 !== undefined ? k0 : r ? Math.round(Q / r) : 0));
  const [shot, setShot] = useState(1);
  const announce = useAnnounce();
  const L = { r: useLink("r"), peaks: useLink("peaks"), k: useLink("k") };
  const [svgRef, fk] = useSvgScale(520);

  const P = useMemo(() => (r ? shorSpectrum(Q, r) : []), [Q, r]);
  const pmax = useMemo(() => Math.max(1e-9, ...P), [P]);
  const kk = Math.min(k, Q - 1);
  const terms = continuedFraction(kk, Q);
  const conv = convergents(terms);
  const rec = r ? recoverPeriod(kk, Q, a, N) : 0;
  const fac = rec ? factorsFromPeriod(a, rec, N) : null;
  const smallFactor = g > 1 ? Math.min(g, N / g) : (fac?.[0] ?? 0);

  const value = task?.on === "r" ? r : task?.on === "recovered" ? rec : task?.on === "k" ? kk : smallFactor;
  const done = useTask(task, value);

  const pickN = (m: number) => {
    setN(m);
    const na = [7, 2, 5, 3].find((x) => x < m && gcd(x, m) === 1) ?? 2;
    setA(na);
    const nr = orderOf(na, m);
    setK(nr ? Math.round(shorQ(m) / nr) : 0);
    announce(`N = ${m}, a = ${na}, period ${nr}.`);
  };
  const pickA = (v: number) => {
    setA(v);
    const nr = orderOf(v, N);
    if (nr) setK(Math.round(Q / nr));
    announce(nr ? `a = ${v}: period r = ${nr}.` : `a = ${v} shares the factor ${gcd(v, N)} with ${N}!`);
  };
  const measure = () => {
    if (!r) return;
    const rnd = mulberry32(Math.imul(shot, 2654435761) ^ (N * 31 + a))();
    let acc = 0,
      pick = 0;
    for (let i = 0; i < Q; i++) {
      acc += P[i];
      if (rnd < acc) {
        pick = i;
        break;
      }
    }
    setShot(shot + 1);
    setK(pick);
    const rr = recoverPeriod(pick, Q, a, N);
    announce(`Measured k = ${pick}. ${rr ? `Continued fractions give r = ${rr}.` : "This k does not reveal r — measure again."}`);
  };

  // ---------- panel geometry
  const W = 520;
  const xs = Math.min(40, Math.max(16, (r || 6) * 3 + 1));
  const fx = Array.from({ length: xs }, (_, x) => modPow(a, x, N));
  const px = (x: number) => 30 + (x / (xs - 1)) * (W - 44);
  const py = (v: number) => 112 - (v / (N - 1)) * 92;
  const sx = (kv: number) => 30 + (kv / Q) * (W - 44);
  const sy = (p: number) => 128 - (p / pmax) * 105;
  const specPath = useMemo(() => {
    if (!P.length) return "";
    // downsample to ≤ 2 points per pixel column, keeping the max so peaks survive
    const cols = 480;
    const out: string[] = [];
    for (let c = 0; c < cols; c++) {
      const lo = Math.floor((c / cols) * Q),
        hi = Math.max(lo + 1, Math.floor(((c + 1) / cols) * Q));
      let m = 0;
      for (let i = lo; i < hi; i++) m = Math.max(m, P[i]);
      out.push(`${c ? "L" : "M"}${(30 + ((lo + hi) / 2 / Q) * (W - 44)).toFixed(1)},${(128 - (m / pmax) * 105).toFixed(1)}`);
    }
    return out.join(" ");
  }, [P, pmax, Q]);

  const tapSpectrum = (e: React.MouseEvent<SVGSVGElement>) => {
    const m = e.currentTarget.getScreenCTM();
    if (!m || !r) return;
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(m.inverse());
    let kv = Math.round(((p.x - 30) / (W - 44)) * Q);
    kv = Math.max(0, Math.min(Q - 1, kv));
    // snap to the most likely k within ±1% of Q
    const w = Math.max(1, Math.round(Q / 100));
    let best = kv;
    for (let i = Math.max(0, kv - w); i <= Math.min(Q - 1, kv + w); i++) if (P[i] > P[best]) best = i;
    setK(best);
    announce(`k = ${best}, probability ${fmt(P[best] * 100, 2)}%.`);
  };

  const recIdx = conv.findIndex(([, d]) => d === rec);

  return (
    <Frame
      title={title}
      desc={`N = ${N}, a = ${a}. ${r ? `Period r = ${r}. Register size Q = ${Q}; peaks at multiples of Q/r ≈ ${fmt(Q / r, 1)}. Measured k = ${kk}; continued fractions ${rec ? `give r = ${rec}` : "do not reveal r"}.` : `gcd(a, N) = ${g}: a shares a factor with N.`}${smallFactor ? ` Factors ${smallFactor} × ${N / smallFactor}.` : ""}`}
      controls={
        <>
          <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="number to factor">
            <span className="text-sm text-muted">N =</span>
            {choices.map((m) => (
              <Button key={m} pressed={N === m} onClick={() => pickN(m)}>
                {m}
              </Button>
            ))}
          </div>
          <Slider label="a" value={a} min={2} max={N - 1} onChange={pickA} />
          <Slider label="k" value={kk} min={0} max={Q - 1} onChange={(v) => setK(v)} color="var(--link-2)" />
          <Button onClick={measure}>🎲 measure</Button>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {/* act 1 */}
      <p className="font-mono text-xs tracking-wide text-muted">
        1 · f(x) = {a}ˣ mod {N}
      </p>
      <svg ref={svgRef} viewBox={`0 0 ${W} 130`} className="w-full" role="img" aria-label={`values of ${a} to the x mod ${N}: ${fx.slice(0, 12).join(", ")}…${r ? ` repeating every ${r}` : ""}`}>
        <line x1={30} x2={W - 14} y1={112} y2={112} stroke="var(--line)" />
        <text x={24} y={py(N - 1) + 4} fontSize={12 * fk} textAnchor="end" fill="var(--muted)" className="font-mono">
          {N - 1}
        </text>
        <text x={24} y={116} fontSize={12 * fk} textAnchor="end" fill="var(--muted)" className="font-mono">
          0
        </text>
        {r > 0 &&
          Array.from({ length: Math.floor((xs - 1) / r) + 1 }, (_, j) => (
            <g key={j} {...L.r.props}>
              <line x1={px(j * r)} x2={px(j * r)} y1={14} y2={112} stroke="var(--link-5)" strokeDasharray="4 3" strokeWidth={L.r.on ? 2.5 : 1.2} />
              <text x={px(j * r)} y={127} fontSize={12 * fk} textAnchor="middle" fill="var(--link-5)" className="font-mono">
                {j * r}
              </text>
            </g>
          ))}
        <polyline fill="none" stroke="var(--muted)" strokeOpacity={0.5} points={fx.map((v, x) => `${px(x)},${py(v)}`).join(" ")} />
        {fx.map((v, x) => (
          <circle key={x} cx={px(x)} cy={py(v)} r={3} fill={x < r ? "var(--link-5)" : "var(--ink)"} />
        ))}
        {r > 0 && (
          <text x={W - 14} y={4 + 10 * fk} fontSize={13 * fk} textAnchor="end" fill="var(--link-5)" className="font-mono">
            r = {r}
          </text>
        )}
      </svg>
      {/* act 2 */}
      <p className="mt-2 font-mono text-xs tracking-wide text-muted">2 · after the QFT on Q = {Q} states: P(k)</p>
      {r ? (
        <svg
          viewBox={`0 0 ${W} 146`}
          className="w-full cursor-crosshair"
          role="img"
          aria-label={`measurement probabilities with ${r} peaks at multiples of ${fmt(Q / r, 1)}; selected k = ${kk}`}
          onClick={tapSpectrum}
        >
          <line x1={30} x2={W - 14} y1={128} y2={128} stroke="var(--line)" />
          {Array.from({ length: r }, (_, j) => (
            <g key={j} {...L.peaks.props}>
              <line x1={sx((j * Q) / r)} x2={sx((j * Q) / r)} y1={128} y2={136} stroke="var(--link-1)" strokeWidth={L.peaks.on ? 3 : 1.5} />
              {(r <= 8 || j % 2 === 0) && (
                <text x={sx((j * Q) / r)} y={145} fontSize={11 * fk} textAnchor="middle" fill="var(--link-1)" className="font-mono">
                  {fmt((j * Q) / r, 0)}
                </text>
              )}
            </g>
          ))}
          <path d={specPath} fill="none" stroke="var(--link-1)" strokeWidth={1.4} />
          <g {...L.k.props}>
            <line x1={sx(kk)} x2={sx(kk)} y1={14} y2={128} stroke="var(--link-2)" strokeWidth={L.k.on ? 3.5 : 2} />
            <circle cx={sx(kk)} cy={sy(P[kk] ?? 0)} r={4} fill="var(--link-2)" />
            <text x={Math.min(W - 120 * fk, sx(kk) + 5)} y={22} fontSize={13 * fk} fill="var(--link-2)" className="font-mono">
              k = {kk} ({fmt((P[kk] ?? 0) * 100, 1)}%)
            </text>
          </g>
        </svg>
      ) : (
        <p className="my-3 rounded-lg border border-ok px-3 py-2 text-sm text-ok">
          gcd({a}, {N}) = {g} — a already shares a factor with N, so {N} = {g} × {N / g} with no quantum computer at all.
        </p>
      )}
      {/* act 3 */}
      {r > 0 && (
        <div className="mt-2 text-sm" aria-live="polite">
          <p className="font-mono text-xs tracking-wide text-muted">3 · continued fractions</p>
          <p className="mt-1 font-mono">
            <span style={{ color: "var(--link-2)" }}>{kk}</span>/{Q} = [{terms[0]}
            {terms.length > 1 ? "; " : ""}
            {terms.slice(1).join(", ")}]
          </p>
          <p className="mt-1 flex flex-wrap gap-x-3 gap-y-1 font-mono">
            <span className="text-muted">convergents:</span>
            {conv.map(([h, d], i) => (
              <span key={i} className={i === recIdx ? "font-bold" : d >= N ? "text-muted line-through" : ""} style={i === recIdx ? { color: "var(--link-5)" } : undefined}>
                {h}/{d}
              </span>
            ))}
          </p>
          <p className="mt-1">
            {kk === 0 ? (
              <span className="text-muted">k = 0 tells you nothing — measure again.</span>
            ) : rec ? (
              <>
                Denominator <strong style={{ color: "var(--link-5)" }}>{rec}</strong>: {a}
                <sup>{rec}</sup> mod {N} = 1 ✓ so <strong>r = {rec}</strong>.{" "}
                {fac ? (
                  <span className="text-ok">
                    gcd({a}
                    <sup>{rec / 2}</sup>±1, {N}) → {N} = {fac[0]} × {fac[1]}
                  </span>
                ) : (
                  <span className="text-muted">{rec % 2 ? "r is odd" : `${a}^${rec / 2} ≡ −1`} — unlucky a, try another.</span>
                )}
              </>
            ) : (
              <span className="text-muted">No denominator below {N} works — this k shares a factor with r (or missed the peak). Measure again.</span>
            )}
          </p>
        </div>
      )}
    </Frame>
  );
}

export const demo: PeriodFindingProps = { N: 15, a: 7 };
