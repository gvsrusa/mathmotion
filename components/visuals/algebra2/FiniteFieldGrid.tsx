"use client";
// @visual ssr
// @height 680
import { useMemo, useState } from "react";
import { Frame } from "../shared";
import { Choice, OpTable } from "./kit";
import { GF_PRESETS, gfAddTable, gfMulTable, gfPowers, gfPrimitive, makeGF, polyLabel, type GF } from "@/lib/math/groups";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type FiniteFieldGridProps = {
  /** Field to start on: "2","3","5","7","11","13" (ℤ/p), "4","8","9","16" (polynomials mod an irreducible), or "Z4" (ℤ/4, not a field). */
  field?: string;
  /** Which fields the switch offers (default ["5","7","4","8","9","Z4"]). */
  fields?: string[];
  /** "mul" (default) or "add" table. */
  op?: "add" | "mul";
  /** Starting element g whose powers are traced. */
  g?: number;
  title?: string;
  /** on: "order" (multiplicative order of g), "q" (field size), "primitive" (1 when g generates every non-zero element). */
  task?: TaskSpec & { on?: "order" | "q" | "primitive" };
};

// ℤ/4 as a fake "field" for contrast (its × table has a zero divisor)
const Z4: GF = { ...makeGF(2, [0, 1]), p: 4, q: 4, name: "ℤ/4", label: String };
const getField = (k: string): GF => (k === "Z4" ? Z4 : (GF_PRESETS[k] ?? GF_PRESETS["7"]));
const tbl = (F: GF, op: "add" | "mul") =>
  F === Z4 ? Array.from({ length: 4 }, (_, a) => Array.from({ length: 4 }, (_, b) => (op === "add" ? (a + b) % 4 : (a * b) % 4))) : op === "add" ? gfAddTable(F) : gfMulTable(F);
const modText = (F: GF) => (F.k === 1 || F === Z4 ? "" : ` = 𝔽${sub(F.p)}[x]/(${polyLabel(F.modulus)})`);
const SUBS = "₀₁₂₃₄₅₆₇₈₉";
const sub = (k: number) =>
  String(k)
    .split("")
    .map((d) => SUBS[Number(d)])
    .join("");

/**
 * FiniteFieldGrid — a finite field as a coloured table. GF(p) is clock arithmetic mod a prime; GF(4), GF(8),
 * GF(9), GF(16) are polynomials with 𝔽ₚ coefficients reduced mod an irreducible (x²+x+1, x³+x+1, x²+1,
 * x⁴+x+1), labelled like "x+1". Pick g: its powers g, g², g³, … hop around the ring of non-zero elements
 * (placed in the order of a primitive element ω, so hops are equal jumps — GFˣ is cyclic). A **primitive**
 * g visits all q − 1 of them. ℤ/4 is included as a non-field: 2·2 = 0.
 * Links: "g" (slot 5, g and its powers), "one" (slot 2, the 1 entries), "zero" (slot 4, zero divisors).
 */
export function FiniteFieldGrid({ field = "8", fields = ["5", "7", "4", "8", "9", "Z4"], op: op0 = "mul", g: g0 = 2, title, task }: FiniteFieldGridProps) {
  const [key, setKey] = useState(field);
  const [op, setOp] = useState(op0);
  const F = getField(key);
  const [g, setG] = useState(Math.min(g0, F.q - 1));
  const announce = useAnnounce();
  const L = { g: useLink("g"), one: useLink("one"), zero: useLink("zero") };
  const T = useMemo(() => tbl(F, op), [F, op]);
  const mulT = useMemo(() => tbl(F, "mul"), [F]);
  const isField = F !== Z4;
  const G = Math.min(g, F.q - 1);
  const powers = useMemo(() => {
    if (G === 0) return [];
    const out = [G];
    while (out[out.length - 1] !== 1 && out.length < F.q) out.push(mulT[out[out.length - 1]][G]);
    return out[out.length - 1] === 1 ? out : [];
  }, [G, mulT, F.q]);
  const omega = useMemo(() => (isField ? gfPrimitive(F)[0] : null), [F, isField]);
  // ring order: ω⁰ = 1, ω, ω², …
  const ring = useMemo(() => (omega ? [1, ...gfPowers(F, omega).slice(0, -1)] : []), [F, omega]);
  const order = powers.length;
  const primitive = isField && order === F.q - 1;
  const value = task?.on === "q" ? F.q : task?.on === "primitive" ? (primitive ? 1 : 0) : order;
  const done = useTask(task, value);
  const lab = (v: number) => F.label(v);

  const R = 92;
  const nodeR = ring.length > 10 ? 16 : F.k > 1 ? 21 : 16;
  const ringPos = (idx: number): [number, number] => {
    const t = (2 * Math.PI * idx) / ring.length;
    return [R * Math.sin(t), -R * Math.cos(t)];
  };
  const posOf = (el: number) => ringPos(ring.indexOf(el));

  return (
    <Frame
      title={title ?? `The field ${F.name}`}
      desc={`${F.name}${modText(F)}, ${F.q} elements. g = ${lab(G)} has order ${order || "undefined"}${primitive ? ", a generator" : ""}.${isField ? "" : " Not a field: 2 times 2 is 0."}`}
      controls={
        <>
          {fields.length > 1 && (
          <Choice
            label="Field"
            value={key}
            onChange={(k) => {
              setKey(k);
              const nf = getField(k);
              setG((x) => Math.min(Math.max(1, x), nf.q - 1));
              announce(`${nf.name}, ${nf.q} elements.`);
            }}
            options={fields.map((k) => ({ id: k, label: k === "Z4" ? "ℤ/4" : getField(k).name }))}
          />
          )}
          <Choice
            label="Table"
            value={op}
            onChange={setOp}
            options={[
              { id: "mul", label: "×" },
              { id: "add", label: "+" },
            ]}
          />
          <div role="group" aria-label="Element g" className="flex flex-wrap items-center gap-1.5">
            <span className="mr-1 text-sm text-muted">g</span>
            {Array.from({ length: F.q - 1 }, (_, i) => i + 1).map((v) => (
              <button
                key={v}
                type="button"
                aria-pressed={G === v}
                onClick={() => {
                  setG(v);
                  const pw = gfPowersSafe(F, mulT, v);
                  announce(`g = ${lab(v)}: order ${pw.length || "none"}${pw.length === F.q - 1 && isField ? ", primitive" : ""}.`);
                }}
                className="min-h-9 min-w-9 rounded-lg border border-line px-2 font-mono text-sm hover:border-accent aria-pressed:border-accent aria-pressed:text-accent"
              >
                {lab(v)}
              </button>
            ))}
          </div>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <p className="mb-2 text-center font-mono text-sm text-muted">
        {F.name}
        {modText(F)} · {F.q} elements
      </p>
      <div className="grid items-center gap-4 md:grid-cols-2">
        <OpTable
          op={op === "add" ? "+" : "×"}
          rows={Array.from({ length: F.q }, (_, i) => lab(i))}
          cols={Array.from({ length: F.q }, (_, i) => lab(i))}
          values={T}
          label={lab}
          maxWidth={440}
          ariaLabel={`${op === "add" ? "Addition" : "Multiplication"} table of ${F.name}`}
          style={(v, i, j) => {
            const zd = op === "mul" && v === 0 && i > 0 && j > 0;
            const pw = op === "mul" && i === G && v !== null && powers.includes(v);
            return {
              fill: zd ? "var(--link-4)" : op === "mul" && v === 1 ? "var(--link-2)" : v === 0 ? "var(--surface-2)" : "var(--link-1)",
              opacity: zd ? (L.zero.on ? 0.9 : 0.6) : op === "mul" && v === 1 ? (L.one.on ? 0.85 : 0.5) : v === 0 ? 1 : 0.1 + (0.35 * (v ?? 0)) / F.q,
              ring: i === G && (op === "add" || pw) ? "var(--accent)" : undefined,
              text: v === 0 && !zd ? "var(--muted)" : undefined,
              bold: i === G,
            };
          }}
          rowStyle={(i) => (i === G ? { ring: "var(--accent)", text: "var(--accent)" } : {})}
        />
        <div>
          {isField ? (
            <svg viewBox="-125 -125 250 250" className="mx-auto w-full max-w-xs" role="img" aria-label={`Powers of ${lab(G)}: ${powers.map(lab).join(", ")}`}>
              <circle r={R} fill="none" stroke="var(--line)" />
              {powers.map((el, i) => {
                const [x1, y1] = i === 0 ? posOf(1) : posOf(powers[i - 1]);
                const [x2, y2] = posOf(el);
                return <line key={i} x1={x1} y1={y1} x2={x2} y2={y2} stroke="var(--accent)" strokeWidth={L.g.on ? 4 : 2.5} opacity={0.85} {...L.g.props} />;
              })}
              {ring.map((el, idx) => {
                const [x, y] = ringPos(idx);
                const k = powers.indexOf(el);
                return (
                  <g key={el}>
                    <circle
                      cx={x}
                      cy={y}
                      r={nodeR}
                      fill={el === 1 ? "var(--link-2)" : k >= 0 ? "var(--accent)" : "var(--surface)"}
                      fillOpacity={el === 1 || k >= 0 ? 0.35 : 1}
                      stroke={k >= 0 ? "var(--accent)" : "var(--line)"}
                      strokeWidth={2}
                    />
                    <text x={x} y={y} dy="0.35em" textAnchor="middle" fontSize={Math.min(11, (2.2 * nodeR) / (Math.max(2, lab(el).length) * 0.6))} fill="var(--ink)" fontFamily="var(--font-glyph)">
                      {lab(el)}
                    </text>
                    {k >= 0 && (
                      <text x={x * 1.27} y={y * 1.27} dy="0.35em" textAnchor="middle" fontSize={9.5} fill="var(--accent)">
                        {`g${supNum(k + 1)}`}
                      </text>
                    )}
                  </g>
                );
              })}
              <text y={-6} textAnchor="middle" fontSize={13} fill="var(--ink)">
                order of g
              </text>
              <text y={14} textAnchor="middle" fontSize={18} fontWeight={700} fill="var(--accent)">
                {order} / {F.q - 1}
              </text>
            </svg>
          ) : (
            <p className="rounded-xl border border-line p-3 text-sm">
              In ℤ/4,{" "}
              <span className="font-mono" style={{ color: "var(--link-4)" }}>
                2 × 2 = 0
              </span>
              : 2 is a zero divisor, so it has no inverse and ℤ/4 is <strong>not</strong> a field. The real field with four elements is GF(4), built from polynomials instead.
            </p>
          )}
          <p className="mt-2 text-center text-sm" aria-live="polite">
            {isField ? (
              primitive ? (
                <span className="text-ok">
                  ✓ g = {lab(G)} is primitive: its powers reach all {F.q - 1} non-zero elements
                </span>
              ) : (
                <span className="text-muted">
                  g = {lab(G)} reaches only {order} of {F.q - 1}
                </span>
              )
            ) : (
              <span style={{ color: "var(--link-4)" }}>zero divisor: 2</span>
            )}
          </p>
        </div>
      </div>
    </Frame>
  );
}

const SUP = "⁰¹²³⁴⁵⁶⁷⁸⁹";
const supNum = (k: number) =>
  k === 1
    ? ""
    : String(k)
        .split("")
        .map((d) => SUP[Number(d)])
        .join("");
function gfPowersSafe(F: GF, mulT: number[][], g: number) {
  const out = [g];
  while (out[out.length - 1] !== 1 && out.length < F.q) out.push(mulT[out[out.length - 1]][g]);
  return out[out.length - 1] === 1 ? out : [];
}

export const demo: FiniteFieldGridProps = { field: "8" };
