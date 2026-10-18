"use client";
// @visual ssr
// @height 640
import { useState } from "react";
import { Frame, Slider } from "../shared";
import { Choice, OpTable } from "./kit";
import { isPrime, modInverse, units, zeroDivisors } from "@/lib/math/groups";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type RingClockProps = {
  /** Modulus n (2–16). */
  n?: number;
  /** Let the learner change n (default true). */
  nSlider?: boolean;
  /** "add" or "mul" — which operation the clock and table show. */
  op?: "add" | "mul";
  /** Show the + / × switch (default true). */
  opToggle?: boolean;
  /** Starting a and b. */
  a?: number;
  b?: number;
  /** Show the operation table (default true). */
  table?: boolean;
  title?: string;
  /**
   * on: "n" (modulus), "result" (a + b or a·b mod n), "units" (how many units ℤ/n has),
   * "zeroDivisors" (how many zero divisors), "field" (1 when ℤ/n is a field).
   */
  task?: TaskSpec & { on?: "n" | "result" | "units" | "zeroDivisors" | "field" };
};

/**
 * RingClock — ℤ/n as a clock with n hours. Pick a (blue) and b (green); "+" walks a hours then b more,
 * "×" makes b hops of a hours each; the answer lands on the orange hour. The table beside it shows every
 * sum or product mod n: in the × table, **units** (rows containing a 1 — they have an inverse) are ringed
 * green and **zero divisors** (non-zero rows containing a 0) pink. When n is prime every non-zero row is a
 * unit row and ℤ/n is a field.
 * Links: "a" (slot 1), "b" (slot 2), "result" (slot 5), "unit" (slot 2, units), "zd" (slot 4, zero divisors).
 */
export function RingClock({ n: n0 = 12, nSlider = true, op: op0 = "mul", opToggle = true, a: a0 = 3, b: b0 = 4, table = true, title, task }: RingClockProps) {
  const [n, setN] = useState(Math.max(2, Math.min(16, n0)));
  const [op, setOp] = useState(op0);
  const [a, setA] = useState(a0 % n);
  const [b, setB] = useState(b0 % n);
  const announce = useAnnounce();
  const L = { a: useLink("a"), b: useLink("b"), r: useLink("result"), u: useLink("unit"), z: useLink("zd") };
  const A = Math.min(a, n - 1);
  const B = Math.min(b, n - 1);
  const res = op === "add" ? (A + B) % n : (A * B) % n;
  const U = units(n);
  const Z = zeroDivisors(n);
  const field = isPrime(n);
  const inv = op === "mul" ? modInverse(A, n) : (n - A) % n;
  const value = task?.on === "n" ? n : task?.on === "units" ? U.length : task?.on === "zeroDivisors" ? Z.length : task?.on === "field" ? (field ? 1 : 0) : res;
  const done = useTask(task, value);

  const R = 100;
  const pt = (k: number, r = R): [number, number] => [r * Math.sin((2 * Math.PI * k) / n), -r * Math.cos((2 * Math.PI * k) / n)];
  // hop path: + : 0 → a → a+b ; × : 0 → a → 2a → … (b hops)
  const hops: { from: number; len: number; c: string }[] = [];
  if (op === "add") {
    if (A) hops.push({ from: 0, len: A, c: "var(--link-1)" });
    if (B) hops.push({ from: A, len: B, c: "var(--link-2)" });
  } else for (let i = 0; i < B; i++) hops.push({ from: (i * A) % n, len: A, c: i % 2 ? "var(--link-1)" : "var(--link-2)" });
  const arc = (from: number, len: number, r: number) => {
    const pts: string[] = [];
    const steps = Math.max(2, len * 6);
    for (let s = 0; s <= steps; s++) {
      const [x, y] = pt(from + (len * s) / steps, r);
      pts.push(`${x.toFixed(1)},${y.toFixed(1)}`);
    }
    return pts.join(" ");
  };
  const tableVals = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (op === "add" ? (i + j) % n : (i * j) % n)));
  const isU = (k: number) => op === "mul" && U.includes(k);
  const isZ = (k: number) => op === "mul" && Z.includes(k);

  const setAB = (which: "a" | "b", v: number) => {
    if (which === "a") setA(v);
    else setB(v);
    const aa = which === "a" ? v : A;
    const bb = which === "b" ? v : B;
    announce(`${aa} ${op === "add" ? "plus" : "times"} ${bb} is ${op === "add" ? (aa + bb) % n : (aa * bb) % n} mod ${n}.`);
  };

  return (
    <Frame
      title={title ?? `Clock arithmetic: ℤ/${n}`}
      desc={`${A} ${op === "add" ? "+" : "×"} ${B} = ${res} mod ${n}. Units: ${U.join(", ") || "none"}. Zero divisors: ${Z.join(", ") || "none"}. ${field ? "A field." : "Not a field."}`}
      controls={
        <>
          {nSlider && (
            <Slider
              label="n"
              value={n}
              min={2}
              max={16}
              onChange={(v) => {
                setN(v);
                setA((x) => x % v);
                setB((x) => x % v);
                announce(`n = ${v}. ${isPrime(v) ? "Prime: a field." : `${zeroDivisors(v).length} zero divisors.`}`);
              }}
            />
          )}
          <Slider label="a" value={A} min={0} max={n - 1} onChange={(v) => setAB("a", v)} color="var(--link-1)" />
          <Slider label="b" value={B} min={0} max={n - 1} onChange={(v) => setAB("b", v)} color="var(--link-2)" />
          {opToggle && (
            <Choice
              label="Operation"
              value={op}
              onChange={setOp}
              options={[
                { id: "add", label: "+" },
                { id: "mul", label: "×" },
              ]}
            />
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className={table ? "grid items-center gap-4 md:grid-cols-2" : ""}>
        <div>
          <svg
            viewBox="-130 -130 260 260"
            className="mx-auto w-full max-w-xs"
            role="img"
            aria-label={`Clock with ${n} hours showing ${A} ${op === "add" ? "plus" : "times"} ${B} = ${res}`}
          >
            <circle r={R} fill="none" stroke="var(--line)" strokeWidth={2} />
            {hops.map((h, i) => (
              <polyline
                key={i}
                points={arc(h.from, h.len, R - 14 - (op === "mul" ? (i % 4) * 5 : i * 6))}
                fill="none"
                stroke={h.c}
                strokeWidth={op === "add" && (i === 0 ? L.a.on : L.b.on) ? 6 : 3}
                strokeLinecap="round"
                opacity={0.9}
                {...(op === "add" ? (i === 0 ? L.a.props : L.b.props) : {})}
              />
            ))}
            {Array.from({ length: n }, (_, k) => {
              const [x, y] = pt(k);
              const isRes = k === res;
              const ring = isU(k) ? "var(--link-2)" : isZ(k) ? "var(--link-4)" : "var(--line)";
              return (
                <g key={k}>
                  <circle
                    cx={x}
                    cy={y}
                    r={isRes ? 15 : 12}
                    fill={isRes ? "var(--accent)" : "var(--surface)"}
                    stroke={isRes ? "var(--accent)" : ring}
                    strokeWidth={isRes && L.r.on ? 5 : 2}
                    {...(isRes ? L.r.props : isU(k) ? L.u.props : isZ(k) ? L.z.props : {})}
                  />
                  <text x={x} y={y} dy="0.35em" textAnchor="middle" fontSize={12} fontWeight={isRes ? 700 : 500} fill={isRes ? "var(--accent-ink)" : "var(--ink)"}>
                    {k}
                  </text>
                </g>
              );
            })}
            <text y={-8} textAnchor="middle" fontSize={15} fill="var(--ink)" fontFamily="var(--font-glyph)">
              <tspan fill="var(--link-1)">{A}</tspan> {op === "add" ? "+" : "×"} <tspan fill="var(--link-2)">{B}</tspan>
            </text>
            <text y={14} textAnchor="middle" fontSize={15} fill="var(--accent)" fontFamily="var(--font-glyph)">
              ≡ {res} (mod {n})
            </text>
          </svg>
          <p className="mt-1 text-center text-sm">
            {op === "mul" ? (
              inv === null ? (
                <span style={{ color: "var(--link-4)" }}>
                  {A} has no inverse mod {n}
                </span>
              ) : (
                <span style={{ color: "var(--link-2)" }}>
                  {A}⁻¹ = {inv} (since {A}·{inv} ≡ 1)
                </span>
              )
            ) : (
              <span className="text-muted">
                −{A} = {inv} (since {A} + {inv} ≡ 0)
              </span>
            )}
          </p>
        </div>
        {table && (
          <div>
            <OpTable
              op={op === "add" ? "+" : "×"}
              rows={Array.from({ length: n }, (_, i) => String(i))}
              cols={Array.from({ length: n }, (_, i) => String(i))}
              values={tableVals}
              label={String}
              maxWidth={420}
              ariaLabel={`${op === "add" ? "Addition" : "Multiplication"} table mod ${n}`}
              style={(v, i, j) => ({
                fill: v === 0 ? "var(--surface-2)" : op === "mul" && v === 1 ? "var(--link-2)" : "var(--link-1)",
                opacity: v === 0 ? 1 : op === "mul" && v === 1 ? 0.55 : 0.08 + (0.4 * (v ?? 0)) / n,
                ring: i === A && j === B ? "var(--accent)" : undefined,
                bold: i === A && j === B,
                text: v === 0 ? "var(--muted)" : undefined,
              })}
              rowStyle={(i) => (isU(i) ? { ring: "var(--link-2)", text: "var(--ink)" } : isZ(i) ? { ring: "var(--link-4)", text: "var(--ink)" } : {})}
            />
          </div>
        )}
      </div>
      <p className="mt-2 flex flex-wrap justify-center gap-x-4 gap-y-1 text-sm">
        <span style={{ color: "var(--link-2)" }} className={L.u.on ? "underline" : ""} {...L.u.props}>
          units ({U.length}): {U.join(", ") || "—"}
        </span>
        <span style={{ color: "var(--link-4)" }} className={L.z.on ? "underline" : ""} {...L.z.props}>
          zero divisors ({Z.length}): {Z.join(", ") || "none"}
        </span>
        <span className={field ? "text-ok" : "text-muted"}>{field ? `✓ ℤ/${n} is a field` : `ℤ/${n} is not a field`}</span>
      </p>
    </Frame>
  );
}

export const demo: RingClockProps = { n: 12 };
