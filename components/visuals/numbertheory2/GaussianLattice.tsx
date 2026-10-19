"use client";
// @visual view
// @height 620
import { useMemo, useState } from "react";
import { Frame, Slider, Button } from "../shared";
import { Choice } from "./svgkit";
import { factorInt, gFactor, gNorm, gToString, isGaussianPrime, primeType, r2, twoSquares, type G } from "@/lib/math/numbertheory2";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type GaussianLatticeProps = {
  /** "primes" = pick a lattice point and factor it; "squares" = which n are x² + y² (lattice points on a circle). */
  mode?: "primes" | "squares";
  /** Lattice half-width (points a + bi with |a|, |b| ≤ R), 4–12. */
  R?: number;
  /** Initially selected point [a, b] (primes mode). */
  z?: [number, number];
  /** Initial n (squares mode). The n slider stops below (R + 1)², so every lattice point on the circle is drawn. */
  n?: number;
  /** Highlight the Gaussian primes. */
  showPrimes?: boolean;
  title?: string;
  /** on: "norm" N(z) of the selection | "isprime" 1 if selection is a Gaussian prime | "factors" number of prime factors | "r2" lattice points on the circle | "n". */
  task?: TaskSpec & { on?: "norm" | "isprime" | "factors" | "r2" | "n" };
};

const VW = 400;
const sq = (v: number) => (v < 0 ? `(−${-v})²` : `${v}²`);
const sup = (e: number) => String(e).replace(/\d/g, (d) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[Number(d)]);

/**
 * The Gaussian integers ℤ[i] as a square lattice. Gaussian primes glow orange (the pattern has the
 * 8-fold symmetry of units and conjugation). Pick a point z = a + bi: its norm N(z) = a² + b² is the
 * squared distance (a dashed circle) and z factors into Gaussian primes — e.g. 5 = (2 + i)(2 − i).
 * Squares mode: slide n and see the lattice points on x² + y² = n; there are r₂(n) of them, and n is a
 * sum of two squares iff every prime ≡ 3 (mod 4) appears to an even power.
 * Links: "z" (slot 1, the selected point), "norm" (slot 3, circle), "prime" (slot 5, Gaussian primes),
 * "factor" (slot 2, the factors of z), "unit" (slot 4, ±1, ±i).
 */
export function GaussianLattice({ mode = "primes", R: R0 = 8, z = [5, 0], n: n0 = 25, showPrimes = true, title, task }: GaussianLatticeProps) {
  const R = Math.max(4, Math.min(12, R0));
  const [sel, setSel] = useState<G>(z);
  const [n, setN] = useState(n0);
  const [prm, setPrm] = useState(showPrimes);
  const [m, setM] = useState(mode);
  const announce = useAnnounce();
  const Lz = useLink("z");
  const Ln = useLink("norm");
  const Lp = useLink("prime");
  const Lf = useLink("factor");
  const Lu = useLink("unit");
  const U = (VW - 30) / (2 * R);
  const X = (a: number) => VW / 2 + a * U;
  const Y = (b: number) => VW / 2 - b * U;
  const pts = useMemo(() => {
    const out: { a: number; b: number; prime: boolean }[] = [];
    for (let a = -R; a <= R; a++) for (let b = -R; b <= R; b++) out.push({ a, b, prime: isGaussianPrime([a, b]) });
    return out;
  }, [R]);

  const N = gNorm(sel);
  const fac = N ? gFactor(sel) : null;
  const facStr = fac
    ? `${fac.unit[0] === 1 && fac.unit[1] === 0 ? "" : `${gToString(fac.unit)} · `}${fac.primes.map((p) => `(${gToString(p)})`).join(" · ") || "1"}`
    : "0";
  const isUnit = N === 1;
  const isP = isGaussianPrime(sel);
  const onCircle = m === "squares" ? twoSquares(n) : [];
  const nFac = factorInt(n);
  const sumOk = nFac.every(([p, e]) => p % 4 !== 3 || e % 2 === 0);

  const value =
    task?.on === "isprime" ? (isP ? 1 : 0) : task?.on === "factors" ? (fac?.primes.length ?? 0) : task?.on === "r2" ? r2(n) : task?.on === "n" ? n : N;
  const done = useTask(task, value);

  const choose = (g: G) => {
    const c: G = [Math.max(-R, Math.min(R, g[0])), Math.max(-R, Math.min(R, g[1]))];
    setSel(c);
    const nn = gNorm(c);
    announce(
      nn === 0
        ? "0"
        : `${gToString(c)}: norm ${nn}. ${isGaussianPrime(c) ? "A Gaussian prime." : nn === 1 ? "A unit." : `Factors: ${gFactor(c).primes.map(gToString).join(", ")}.`}`,
    );
  };
  const factorSet = new Set(fac?.primes.map((p) => p.join(",")) ?? []);

  return (
    <Frame
      title={title ?? (m === "primes" ? "The Gaussian integer lattice" : "Sums of two squares")}
      desc={
        m === "primes"
          ? `Selected ${gToString(sel)}, norm ${N}. ${isP ? "Gaussian prime." : `Factorisation ${facStr}.`}`
          : `n = ${n}: ${onCircle.length} lattice points on the circle x² + y² = ${n}.`
      }
      controls={
        <>
          <Choice
            label="show"
            value={m}
            options={[
              { id: "primes", label: "factor" },
              { id: "squares", label: "x² + y² = n" },
            ]}
            onChange={setM}
          />
          <Button pressed={prm} onClick={() => setPrm((v) => !v)}>
            Gaussian primes
          </Button>
          {m === "squares" && (
            <Slider
              label="n"
              value={n}
              min={1}
              max={Math.min(100, (R + 1) ** 2 - 1)}
              onChange={(v) => {
                setN(v);
                announce(`${v}: ${r2(v)} lattice points.`);
              }}
            />
          )}
          <div className="w-full font-mono text-sm">
            {m === "primes" ? (
              <>
                <p>
                  <span style={{ color: "var(--link-1)" }}>z = {gToString(sel)}</span> ·{" "}
                  <span style={{ color: "var(--link-3)" }}>
                    N(z) = {sq(sel[0])} + {sq(sel[1])} = {N}
                  </span>
                </p>
                <p>
                  {N === 0 ? (
                    "0 is not factored."
                  ) : isUnit ? (
                    <span style={{ color: "var(--link-4)" }}>a unit: it divides everything</span>
                  ) : isP ? (
                    <span className="text-accent">a Gaussian prime ✦</span>
                  ) : (
                    <>
                      z = <span style={{ color: "var(--link-2)" }}>{facStr}</span>
                    </>
                  )}
                </p>
                {sel[1] === 0 && sel[0] > 1 && Number.isInteger(sel[0]) && factorInt(sel[0]).length === 1 && factorInt(sel[0])[0][1] === 1 && (
                  <p className="text-muted">
                    {sel[0]} is a rational prime that is {primeType(sel[0])} in ℤ[i]
                    {primeType(sel[0]) === "split" ? " (p ≡ 1 mod 4)" : primeType(sel[0]) === "inert" ? " (p ≡ 3 mod 4)" : " (2 = −i(1 + i)²)"}
                  </p>
                )}
              </>
            ) : (
              <>
                <p>
                  <span className="text-accent">r₂({n}) = {onCircle.length}</span> lattice points ·{" "}
                  {onCircle.length ? `e.g. ${n} = ${Math.abs(onCircle[0][0])}² + ${Math.abs(onCircle[0][1])}²` : `${n} is not a sum of two squares`}
                </p>
                <p className="text-muted">
                  {n} = {nFac.map(([p, e]) => `${p}${e > 1 ? sup(e) : ""}`).join(" · ") || "1"} ·{" "}
                  {sumOk ? "every prime ≡ 3 (mod 4) has an even power ✓" : "a prime ≡ 3 (mod 4) has an odd power ✗"}
                </p>
              </>
            )}
          </div>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg
        viewBox={`0 0 ${VW} ${VW}`}
        className="mx-auto w-full max-w-md select-none"
        role="group"
        aria-label="Lattice of Gaussian integers"
      >
        <line x1={0} x2={VW} y1={Y(0)} y2={Y(0)} stroke="var(--muted)" aria-hidden />
        <line y1={0} y2={VW} x1={X(0)} x2={X(0)} stroke="var(--muted)" aria-hidden />
        <text x={VW - 6} y={Y(0) - 6} textAnchor="end" fontSize={14} fill="var(--muted)" aria-hidden>
          real
        </text>
        <text x={X(0) + 6} y={14} fontSize={14} fill="var(--muted)" aria-hidden>
          i
        </text>
        {m === "primes" && N > 0 && (
          <circle cx={X(0)} cy={Y(0)} r={Math.sqrt(N) * U} fill="none" stroke="var(--link-3)" strokeWidth={Ln.on ? 3.5 : 2} strokeDasharray="5 5" {...Ln.props} />
        )}
        {m === "squares" && <circle cx={X(0)} cy={Y(0)} r={Math.sqrt(n) * U} fill="none" stroke="var(--link-3)" strokeWidth={Ln.on ? 3.5 : 2} {...Ln.props} />}
        {pts.map(({ a, b, prime }) => {
          const key = `${a},${b}`;
          const unit = Math.abs(a) + Math.abs(b) === 1;
          const isSel = m === "primes" && a === sel[0] && b === sel[1];
          const isFac = m === "primes" && factorSet.has(key);
          const onC = m === "squares" && a * a + b * b === n;
          const r = isSel ? U * 0.42 : onC ? U * 0.32 : prime && prm ? U * 0.28 : U * 0.12;
          const fill = isSel
            ? "var(--link-1)"
            : onC
              ? "var(--link-3)"
              : isFac
                ? "var(--link-2)"
                : unit
                  ? "var(--link-4)"
                  : prime && prm
                    ? "var(--accent)"
                    : "var(--muted)";
          const link = isSel ? Lz : isFac ? Lf : onC ? Ln : unit ? Lu : prime && prm ? Lp : null;
          const big = link?.on;
          return (
            <circle
              key={key}
              cx={X(a)}
              cy={Y(b)}
              r={big ? r * 1.35 : r}
              fill={fill}
              fillOpacity={prime && prm && !isSel && !isFac && !onC ? 0.85 : 1}
              stroke={isFac ? "var(--ink)" : "none"}
              role="button"
              tabIndex={-1}
              aria-label={gToString([a, b])}
              className="cursor-pointer"
              onClick={() => (m === "primes" ? choose([a, b]) : (setN(Math.max(1, a * a + b * b)), announce(`n = ${a * a + b * b}`)))}
              {...(link?.props ?? {})}
            />
          );
        })}
        {m === "primes" && (
          <g
            role="slider"
            tabIndex={0}
            aria-label="Selected Gaussian integer (arrow keys move it)"
            aria-valuemin={0}
            aria-valuemax={2 * R * R}
            aria-valuenow={N}
            aria-valuetext={`${gToString(sel)}, norm ${N}`}
            className="outline-none [&:focus-visible>rect]:stroke-[3]"
            onKeyDown={(e) => {
              const d: Record<string, G> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] };
              const v = d[e.key];
              if (!v) return;
              e.preventDefault();
              choose([sel[0] + v[0], sel[1] + v[1]]);
            }}
          >
            <rect x={X(sel[0]) - U / 2} y={Y(sel[1]) - U / 2} width={U} height={U} rx={4} fill="none" stroke="var(--link-1)" strokeWidth={1.5} />
          </g>
        )}
      </svg>
    </Frame>
  );
}

export const demo: GaussianLatticeProps = { mode: "primes", z: [5, 0] };
