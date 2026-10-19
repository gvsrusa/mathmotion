"use client";
// @visual view
// @height 620
import { useMemo, useState } from "react";
import { Frame, Button, PlayButton, useRaf } from "../shared";
import { Choice } from "../numbertheory2/svgkit";
import { ap, countPoints, curvePoints, etaProductCoeffs, primesUpTo } from "@/lib/math/frontiers";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type LanglandsBridgeProps = {
  /** Prime selected at start (default 7). */
  p?: number;
  /** Largest prime offered (default 47, max 47). */
  maxP?: number;
  /** Show the right-hand continent (modular form). Off = only the curve, for a "predict" exercise. */
  showForm?: boolean;
  title?: string;
  /** on: "ap" a_p for the selected prime (default) | "count" #E(F_p) | "p" the prime | "matched" number of distinct primes compared. */
  task?: TaskSpec & { on?: "ap" | "count" | "p" | "matched" };
};

const VS = 300;
const COEF = etaProductCoeffs(50);

/**
 * Two continents joined by a bridge. Left: the elliptic curve y² + y = x³ − x² (conductor 11) over the
 * finite field F_p — every dot is a solution (x, y) mod p, counted by brute force; #E(F_p) adds the point
 * at infinity and a_p = p + 1 − #E(F_p). Right: the modular form f = q∏(1 − qⁿ)²(1 − q¹¹ⁿ)² written out
 * as a q-expansion, with the coefficient of q^p lit up. Pick a prime and watch both sides give the same
 * number (Eichler–Shimura; modularity). "Walk the bridge" steps through every prime ≤ maxP.
 * Links: "count" (slot 1, the solution dots / #E), "ap" (slot 5, a_p), "coef" (slot 2, coefficient of q^p),
 * "p" (slot 3, the prime).
 */
export function LanglandsBridge({ p: p0 = 7, maxP = 47, showForm = true, title, task }: LanglandsBridgeProps) {
  const primes = useMemo(() => primesUpTo(Math.min(47, maxP)), [maxP]);
  const [p, setP] = useState(primes.includes(p0) ? p0 : primes[2]);
  const [seen, setSeen] = useState<Set<number>>(() => new Set([primes.includes(p0) ? p0 : primes[2]]));
  const [walking, setWalking] = useState(false);
  const [acc, setAcc] = useState(0);
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const Lc = useLink("count");
  const La = useLink("ap");
  const Lf = useLink("coef");
  const Lp = useLink("p");

  const pts = useMemo(() => curvePoints(p), [p]);
  const N = countPoints(p);
  const a = ap(p);
  const c = COEF[p];

  const pick = (q: number) => {
    setP(q);
    setSeen((s) => new Set(s).add(q));
    announce(`p = ${q}: ${countPoints(q)} points, a_p = ${ap(q)}, coefficient of q^${q} = ${COEF[q]}. ${ap(q) === COEF[q] ? "They agree." : ""}`);
  };
  const walk = () => {
    if (reduced) {
      setSeen(new Set(primes));
      setP(primes[primes.length - 1]);
      announce(`All ${primes.length} primes agree.`);
      return;
    }
    setWalking((w) => !w);
  };
  useRaf(walking, (dt) => {
    const t = acc + dt;
    if (t < 0.7) return setAcc(t);
    setAcc(0);
    const i = primes.indexOf(p);
    const nxt = primes[(i + 1) % primes.length];
    pick(nxt);
    if (i + 1 >= primes.length - 1) setWalking(false);
  });

  const value = task?.on === "count" ? N : task?.on === "p" ? p : task?.on === "matched" ? seen.size : a;
  const done = useTask(task, value);
  const cell = VS / p;
  const r = Math.max(1.6, Math.min(7, cell * 0.36));

  return (
    <Frame
      title={title ?? "A bridge between two continents"}
      desc={`Prime ${p}. The curve has ${pts.length} solutions mod ${p} plus the point at infinity, so #E = ${N} and a_p = ${p} + 1 − ${N} = ${a}. ${showForm ? `The modular form's coefficient of q^${p} is ${c}.` : ""}`}
      controls={
        <>
          <Choice label="prime p" value={p} options={primes.map((q) => ({ id: q, label: `${seen.has(q) && showForm ? "✓" : ""}${q}` }))} onChange={pick} />
          {showForm && <PlayButton playing={walking} onToggle={walk} />}
          {showForm && <span className="text-sm text-muted">{walking || reduced ? "walk the bridge: every prime" : "Play walks the bridge through every prime"}</span>}
          {showForm && seen.size > 1 && <Button onClick={() => setSeen(new Set([p]))}>reset ✓</Button>}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className={`grid items-start gap-3 ${showForm ? "md:grid-cols-2" : ""}`}>
        <div className="rounded-xl border border-line p-2">
          <p className="mb-1 text-xs uppercase tracking-widest text-muted">continent 1 · counting solutions</p>
          <p className="mb-1 font-mono text-sm">
            y² + y = x³ − x² <span className="text-muted">(mod</span>{" "}
            <span style={{ color: "var(--link-3)", fontWeight: Lp.on ? 700 : 400 }} {...Lp.props}>
              {p}
            </span>
            <span className="text-muted">)</span>
          </p>
          <svg viewBox={`-14 -4 ${VS + 18} ${VS + 18}`} className="mx-auto w-full max-w-[340px]" role="img" aria-label={`Grid of x and y values mod ${p}; ${pts.length} dots are solutions.`}>
            <rect x={0} y={0} width={VS} height={VS} fill="none" stroke="var(--line)" />
            {p <= 23 &&
              Array.from({ length: p - 1 }, (_, i) => (
                <g key={i} stroke="var(--line)" strokeWidth={0.5} opacity={0.6}>
                  <line x1={(i + 1) * cell} y1={0} x2={(i + 1) * cell} y2={VS} />
                  <line x1={0} y1={(i + 1) * cell} x2={VS} y2={(i + 1) * cell} />
                </g>
              ))}
            <g {...Lc.props}>
              {pts.map(([x, y]) => (
                <circle key={`${x},${y}`} cx={(x + 0.5) * cell} cy={VS - (y + 0.5) * cell} r={Lc.on ? r * 1.3 : r} fill="var(--link-1)" />
              ))}
            </g>
            <text x={VS / 2} y={VS + 12} textAnchor="middle" fontSize={13} fill="var(--muted)">
              x = 0 … {p - 1}
            </text>
            <text x={-6} y={VS / 2} textAnchor="middle" fontSize={13} fill="var(--muted)" transform={`rotate(-90 -6 ${VS / 2})`}>
              y
            </text>
          </svg>
          <p className="mt-1 font-mono text-sm">
            <span style={{ color: "var(--link-1)", fontWeight: Lc.on ? 700 : 400 }} {...Lc.props}>
              #E = {pts.length} + 1 (∞) = {N}
            </span>
          </p>
          <p className="font-mono text-sm" {...La.props}>
            a<sub>p</sub> = {p} + 1 − {N} ={" "}
            <span className="text-accent" style={{ fontWeight: 700, fontSize: La.on ? "1.15em" : undefined }}>
              {a}
            </span>
          </p>
        </div>
        {showForm && (
          <div className="rounded-xl border border-line p-2">
            <p className="mb-1 text-xs uppercase tracking-widest text-muted">continent 2 · a modular form</p>
            <p className="mb-2 font-mono text-sm">f = q ∏ (1 − qⁿ)² (1 − q¹¹ⁿ)²</p>
            <div className="flex flex-wrap gap-1 font-mono text-xs" {...Lf.props}>
              {COEF.slice(1).map((v, i) => {
                const n = i + 1;
                const isP = n === p;
                const prime = primes.includes(n);
                return (
                  <span
                    key={n}
                    className="rounded border px-1 py-0.5 tabular-nums"
                    style={{
                      borderColor: isP ? "var(--link-2)" : "var(--line)",
                      color: isP ? "var(--link-2)" : prime ? "var(--ink)" : "var(--muted)",
                      fontWeight: isP || (Lf.on && prime) ? 700 : 400,
                      background: isP ? "color-mix(in srgb, var(--link-2) 15%, transparent)" : undefined,
                    }}
                  >
                    {v < 0 ? "−" : i ? "+" : ""}
                    {Math.abs(v) === 1 ? "" : Math.abs(v)}q{n > 1 && <sup>{n}</sup>}
                  </span>
                );
              })}
            </div>
            <p className="mt-2 font-mono text-sm">
              coefficient of q<sup>{p}</sup> ={" "}
              <span style={{ color: "var(--link-2)", fontWeight: 700 }} {...Lf.props}>
                {c}
              </span>
            </p>
          </div>
        )}
      </div>
      {showForm && (
        <div className="mt-3 flex flex-wrap items-center justify-center gap-2 rounded-xl border border-line px-3 py-2 font-mono text-sm" aria-live="polite">
          <span className="text-accent">a<sub>{p}</sub> = {a}</span>
          <svg viewBox="0 0 120 16" className="h-4 w-24" aria-hidden="true">
            <path d="M2 14 Q60 -6 118 14" fill="none" stroke={a === c ? "var(--ok)" : "var(--bad)"} strokeWidth={2.5} />
            {[20, 40, 60, 80, 100].map((x) => (
              <line key={x} x1={x} x2={x} y1={14} y2={4 + Math.abs(60 - x) / 10} stroke="var(--line)" strokeWidth={1.5} />
            ))}
          </svg>
          <span style={{ color: "var(--link-2)" }}>coef = {c}</span>
          <span className={a === c ? "text-ok" : "text-bad"}>{a === c ? "✓ same number" : "✗"}</span>
          <span className="w-full text-center text-xs text-muted">
            {seen.size} of {primes.length} primes compared · all agree so far
          </span>
        </div>
      )}
    </Frame>
  );
}

export const demo: LanglandsBridgeProps = { p: 7 };
