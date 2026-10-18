"use client";
// @visual ssr
// @height 560
import { useState } from "react";
import { animate } from "motion";
import { Button, Frame, Slider, fmt } from "../shared";
import { bestWithDenominator, isPerfectSquare } from "@/lib/math/prealgebra";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type SqrtDiagonalProps = {
  /** Horizontal leg (whole number 1–3). */
  a?: number;
  /** Vertical leg (whole number 1–3). */
  b?: number;
  /** Starting denominator for the fraction hunt. */
  q?: number;
  /** Hide the fraction-hunt magnifier. */
  noHunt?: boolean;
  title?: string;
  /** on "hyp": length of the diagonal; "q": denominator; "error": |p/q − diagonal| of the best fraction. */
  task?: TaskSpec & { on: "hyp" | "q" | "error" };
};

const U = 105; // px per unit
const OX = 40;

/**
 * √2 (and friends) built with a ruler and compass. A right triangle with legs a and b sits on the
 * number line; its diagonal has length √(a² + b²). "Swing" rotates the diagonal down onto the line
 * like a compass, so the irrational number gets an exact spot. Below, a magnifier hunts for a
 * fraction p/q at that spot: raising q gets closer and closer, but for √2, √5, … never exactly.
 * The badge says which number family the landing point belongs to.
 * Links: "a" (1, blue — leg), "b" (2, green — leg), "diag" (5, accent — the diagonal / root), "frac" (4, pink — p/q).
 */
export function SqrtDiagonal({ a: a0 = 1, b: b0 = 1, q: q0 = 5, noHunt = false, title = "A diagonal onto the number line", task }: SqrtDiagonalProps) {
  const [a, setA] = useState(a0);
  const [b, setB] = useState(b0);
  const [q, setQ] = useState(q0);
  const [t, setT] = useState(0); // 0 = standing diagonal, 1 = lying on the line
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const OY = 30 + b * U;
  const n = a * a + b * b;
  const hyp = Math.sqrt(n);
  const rational = isPerfectSquare(n);
  const best = bestWithDenominator(hyp, q);
  const done = useTask(task, task?.on === "q" ? q : task?.on === "error" ? best.error : hyp);
  const la = useLink("a");
  const lb = useLink("b");
  const ld = useLink("diag");
  const lf = useLink("frac");

  const theta = Math.atan2(b, a) * (1 - t);
  const tip = [OX + hyp * U * Math.cos(theta), OY - hyp * U * Math.sin(theta)];
  const arcEnd = [OX + hyp * U * Math.cos(Math.atan2(b, a)), OY - hyp * U * Math.sin(Math.atan2(b, a))];
  const swing = () => {
    const to = t < 0.5 ? 1 : 0;
    const say = () => announce(to ? `The diagonal lands at about ${fmt(hyp, 4)}${rational ? `, exactly ${hyp}` : ", the square root of " + n}.` : "Diagonal back up.");
    if (reduced) {
      setT(to);
      say();
      return;
    }
    animate(t, to, { duration: 1.2, ease: "easeInOut", onUpdate: setT, onComplete: say });
  };
  const legs = (na: number, nb: number) => {
    setA(na);
    setB(nb);
    setT(0);
    const nn = na * na + nb * nb;
    announce(`Legs ${na} and ${nb}: diagonal is the square root of ${nn}${isPerfectSquare(nn) ? `, which is exactly ${Math.sqrt(nn)}` : ""}.`);
  };

  // magnifier: ±0.12 around the landing point
  const M = { x0: 40, x1: 600, y: OY + 120, half: 0.12 };
  const MX = (v: number) => M.x0 + ((v - (hyp - M.half)) / (2 * M.half)) * (M.x1 - M.x0);
  const fracs: number[] = [];
  for (let p = Math.ceil((hyp - M.half) * q); p <= Math.floor((hyp + M.half) * q); p++) fracs.push(p);
  const family = rational ? "whole number → also an integer, a rational and a real" : "irrational → a real number that is not a fraction";

  return (
    <Frame
      title={title}
      desc={`Legs ${a} and ${b}. Diagonal length square root of ${n}, about ${fmt(hyp, 4)}. Best fraction with denominator ${q}: ${best.p}/${q}, off by ${fmt(best.error, 5)}.`}
      controls={
        <>
          <Button onClick={swing} pressed={t > 0.5}>
            {t > 0.5 ? "↺ Stand up" : "↷ Swing onto the line"}
          </Button>
          <Slider label="leg a" value={a} min={1} max={3} onChange={(v) => legs(v, b)} color="var(--link-1)" />
          <Slider label="leg b" value={b} min={1} max={3} onChange={(v) => legs(a, v)} color="var(--link-2)" />
          {!noHunt && <Slider label="denominator q" value={q} min={1} max={30} onChange={(v) => { setQ(v); const bb = bestWithDenominator(hyp, v); announce(`Closest fraction ${bb.p} over ${v}, off by ${fmt(bb.error, 5)}.`); }} color="var(--link-4)" />}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <p className="mb-1 text-center font-mono text-base sm:text-xl">
        <span style={{ color: "var(--accent)" }}>√{n}</span> = √(<span style={{ color: "var(--link-1)" }}>{a}</span>² +{" "}
        <span style={{ color: "var(--link-2)" }}>{b}</span>²) ≈ {fmt(hyp, 6)}
        <span className={`ml-2 block text-xs sm:inline sm:text-sm ${rational ? "text-ok" : "text-muted"}`}>{family}</span>
      </p>
      <svg viewBox={`0 0 640 ${OY + (noHunt ? 50 : 210)}`} className="w-full select-none" role="img" aria-label={`Right triangle with legs ${a} and ${b}; its diagonal swung onto the number line`}>
        {/* number line 0..5 */}
        <line x1={OX - 10} x2={OX + 5.6 * U} y1={OY} y2={OY} stroke="var(--muted)" strokeWidth={2} />
        {Array.from({ length: 6 }, (_, i) => (
          <g key={i}>
            <line x1={OX + i * U} x2={OX + i * U} y1={OY - 6} y2={OY + 6} stroke="var(--muted)" />
            <text x={OX + i * U} y={OY + 32} textAnchor="middle" fontSize={26} fill="var(--muted)" className="font-mono">
              {i}
            </text>
          </g>
        ))}
        {/* unit grid behind the triangle */}
        <rect x={OX} y={OY - b * U} width={a * U} height={b * U} fill="var(--ink)" fillOpacity={0.04} stroke="var(--line)" strokeDasharray="3 4" />
        {/* legs */}
        <g {...la.props}>
          <line x1={OX} y1={OY} x2={OX + a * U} y2={OY} stroke="var(--link-1)" strokeWidth={la.on ? 8 : 5} />
        </g>
        <g {...lb.props}>
          <line x1={OX + a * U} y1={OY} x2={OX + a * U} y2={OY - b * U} stroke="var(--link-2)" strokeWidth={lb.on ? 8 : 5} />
        </g>
        <path d={`M${OX + a * U - 12},${OY} v-12 h12`} fill="none" stroke="var(--muted)" />
        {/* compass arc */}
        <path d={`M${arcEnd[0]},${arcEnd[1]} A${hyp * U},${hyp * U} 0 0 1 ${OX + hyp * U},${OY}`} fill="none" stroke="var(--accent)" strokeDasharray="5 5" strokeOpacity={0.6} />
        <g {...ld.props}>
          <line x1={OX} y1={OY} x2={tip[0]} y2={tip[1]} stroke="var(--accent)" strokeWidth={ld.on ? 7 : 4} strokeLinecap="round" />
          <circle cx={tip[0]} cy={tip[1]} r={6} fill="var(--accent)" />
        </g>
        <circle cx={OX} cy={OY} r={4} fill="var(--ink)" />
        {t > 0.98 && (
          <text x={OX + hyp * U} y={OY - 14} textAnchor="middle" fontSize={22} fill="var(--accent)" className="font-mono font-bold">
            √{n}
          </text>
        )}
        {!noHunt && (
          <g>
            <text x={M.x0} y={M.y - 54} fontSize={22} fill="var(--muted)">
              zoomed in: fractions p/{q} near √{n}
            </text>
            <line x1={M.x0} x2={M.x1} y1={M.y} y2={M.y} stroke="var(--muted)" />
            {fracs.map((p) => {
              const isBest = p === best.p;
              return (
                <g key={p} {...(isBest ? lf.props : {})}>
                  <line x1={MX(p / q)} x2={MX(p / q)} y1={M.y - (isBest ? 14 : 8)} y2={M.y + (isBest ? 14 : 8)} stroke="var(--link-4)" strokeWidth={isBest ? (lf.on ? 5 : 3) : 1.5} />
                  {(isBest || fracs.length < 8) && (
                    <text x={MX(p / q)} y={M.y + 38} textAnchor="middle" fontSize={23} fill="var(--link-4)" className="font-mono">
                      {p}/{q}
                    </text>
                  )}
                </g>
              );
            })}
            <circle cx={MX(hyp)} cy={M.y} r={6} fill="var(--accent)" />
            <text x={MX(hyp)} y={M.y - 24} textAnchor="middle" fontSize={24} fill="var(--accent)" className="font-mono">
              √{n}
            </text>
            <text x={(M.x0 + M.x1) / 2} y={M.y + 70} textAnchor="middle" fontSize={23} fill={best.error < 1e-12 ? "var(--ok)" : "var(--ink)"} className="font-mono">
              {best.error < 1e-12 ? `${best.p}/${q} hits it exactly` : `closest: ${best.p}/${q} ≈ ${fmt(best.p / q, 6)}, off by ${best.error.toExponential(1).replace("-", "−")}`}
            </text>
          </g>
        )}
      </svg>
    </Frame>
  );
}

export const demo: SqrtDiagonalProps = { a: 1, b: 1, q: 5 };
