"use client";
// @visual view
// @height 620
import { useId, useMemo, useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { FN_LIBRARY, fnInner, polyEval, sampleFn } from "@/lib/math/linalg";
import { useLink } from "@/components/lesson/LessonContext";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";

export type FunctionVectorsProps = {
  title?: string;
  /** "combine" (default): a·f + b·g of two picked functions. "poly": c₀ + c₁x + c₂x² + c₃x³ from the polynomial basis. */
  mode?: "combine" | "poly";
  /** Names from the library: 1 x x2 x3 sin cos exp bump abs (default "sin" and "x"). */
  f?: string;
  g?: string;
  /** Starting coefficients a, b (combine mode), default [1, 1]. */
  ab?: [number, number];
  /** Starting polynomial coefficients [c0, c1, c2, c3] (poly mode), default [0, 0, 0, 0]. */
  coeffs?: number[];
  /** Poly mode: a library function to imitate, drawn dashed (e.g. "sin"). */
  target?: string;
  /** Show the functions as n sampled values (stems) — a function is a long list of numbers (default 0 = off). */
  samples?: number;
  /** Which functions the learner may pick in combine mode (default: all). */
  choices?: string[];
  /**
   * on: a | b (coefficients) | at1 (value of the result at x = 1) | dist (poly mode: root-mean-square
   * gap to the target on [−2, 2]) | inner (⟨f, g⟩ = ∫₋₃³ f g dx).
   */
  task?: TaskSpec & { on: "a" | "b" | "at1" | "dist" | "inner" };
};

const W = 600;
const H = 320;
const XR = 3;
const YR = 4;
const X = (x: number) => ((x + XR) / (2 * XR)) * W;
const Y = (y: number) => H / 2 - (y / YR) * (H / 2);
const xs = Array.from({ length: 241 }, (_, i) => -XR + (2 * XR * i) / 240);
const path = (f: (x: number) => number) =>
  "M" +
  xs
    .map((x) => {
      const y = Math.max(-YR * 3, Math.min(YR * 3, f(x)));
      return `${X(x).toFixed(1)},${Y(y).toFixed(1)}`;
    })
    .join(" L");

/**
 * Functions are vectors: you can add them and scale them. Combine mode draws f (link "f", slot 1
 * blue), g (link "g", slot 2 green) and a·f + b·g (link "sum", slot 5 accent); "samples" shows each
 * function as a list of n numbers (stems) — a vector in ℝⁿ. Poly mode builds c₀·1 + c₁x + c₂x² + c₃x³
 * from the monomial basis (each scaled basis function faint, slot 3) to imitate a target (dashed).
 */
export function FunctionVectors({
  title = "Functions are vectors too",
  mode = "combine",
  f: f0 = "sin",
  g: g0 = "x",
  ab = [1, 1],
  coeffs = [0, 0, 0, 0],
  target,
  samples = 0,
  choices,
  task,
}: FunctionVectorsProps) {
  const [fN, setF] = useState(f0);
  const [gN, setG] = useState(g0);
  const [[a, b], setAB] = useState<[number, number]>(ab);
  const [c, setC] = useState<number[]>([...coeffs, 0, 0, 0, 0].slice(0, 4));
  const [n, setN] = useState(samples);
  const clipId = `fv${useId().replace(/:/g, "")}`;
  const lf = useLink("f");
  const lg = useLink("g");
  const ls = useLink("sum");
  const lb = useLink("basis");
  const f = (FN_LIBRARY[fN] ?? FN_LIBRARY.sin).f;
  const g = (FN_LIBRARY[gN] ?? FN_LIBRARY.x).f;
  const tf = target ? FN_LIBRARY[target]?.f : undefined;
  const h = useMemo(() => (mode === "poly" ? (x: number) => polyEval(c, x) : (x: number) => a * f(x) + b * g(x)), [mode, c, a, b, f, g]);
  const dist = tf ? Math.sqrt(fnInner((x) => h(x) - tf(x), (x) => h(x) - tf(x), -2, 2) / 4) : NaN;
  const inner = fnInner(f, g, -3, 3);
  const value = !task ? NaN : { a, b, at1: h(1), dist, inner }[task.on];
  const done = useTask(task, value);
  const names = choices ?? Object.keys(FN_LIBRARY);
  const sx = n > 0 ? Array.from({ length: n }, (_, i) => -XR + 0.25 + ((2 * XR - 0.5) * i) / Math.max(1, n - 1)) : [];
  const vec = n > 0 ? sampleFn(h, -XR + 0.25, XR - 0.25, n) : [];
  // "+ −0.3·x²" reads badly: fold the sign into the operator
  const term = (k: number, t: string, first = false) => (first ? `${fmt(k)}${t}` : `${k < 0 ? " − " : " + "}${fmt(Math.abs(k))}${t}`);
  const label =
    mode === "poly"
      ? term(c[0], "", true) + term(c[1], "x") + term(c[2], "x²") + term(c[3], "x³")
      : term(a, `·${FN_LIBRARY[fN]?.label}`, true) + term(b, `·${FN_LIBRARY[gN]?.label}`);
  const pick = (cur: string, set: (s: string) => void, color: string, name: string) => (
    <div className="flex w-full flex-wrap items-center gap-1.5" role="group" aria-label={`Choose ${name}`}>
      <span className="w-6 font-mono text-sm" style={{ color }}>
        {name}
      </span>
      {names.map((k) => (
        <Button key={k} pressed={cur === k} onClick={() => set(k)}>
          {FN_LIBRARY[k].label}
        </Button>
      ))}
    </div>
  );

  return (
    <Frame
      title={title}
      desc={`Graph of ${label}.${tf ? ` Gap to the target ${fmt(dist)}.` : ""}`}
      controls={
        <>
          {mode === "combine" ? (
            <>
              {pick(fN, setF, "var(--link-1)", "f")}
              {pick(gN, setG, "var(--link-2)", "g")}
              <div className="grid w-full grid-cols-1 gap-x-6 gap-y-2 sm:grid-cols-2">
                <Slider label="a" value={a} min={-3} max={3} step={0.1} onChange={(v) => setAB([v, b])} format={fmt} color="var(--link-1)" />
                <Slider label="b" value={b} min={-3} max={3} step={0.1} onChange={(v) => setAB([a, v])} format={fmt} color="var(--link-2)" />
              </div>
            </>
          ) : (
            <div className="grid w-full grid-cols-1 gap-x-6 gap-y-2 sm:grid-cols-2">
              {["1", "x", "x²", "x³"].map((lab, i) => (
                <Slider key={i} label={`c${i} · ${lab}`} value={c[i]} min={-2} max={2} step={0.05} onChange={(v) => setC(c.map((x, j) => (j === i ? v : x)))} format={fmt} color="var(--link-3)" />
              ))}
            </div>
          )}
          <Slider label="samples" value={n} min={0} max={24} step={1} onChange={setN} format={(v) => (v ? String(v) : "off")} />
          <div className="w-full space-y-1 font-mono text-sm tabular-nums" aria-live="polite">
            <p style={{ color: "var(--accent)" }}>h(x) = {label}</p>
            {tf && <p className="text-muted">gap to {FN_LIBRARY[target!].label} on [−2, 2]: {fmt(dist, 3)}</p>}
            {mode === "combine" && (
              <p className="text-muted">
                ⟨f, g⟩ = ∫₋₃³ f·g dx = {fmt(inner, 3)}
                {Math.abs(inner) < 1e-6 ? " → f ⟂ g" : ""}
              </p>
            )}
            {n > 0 && (
              <p className="break-all text-muted">
                h as a vector in ℝ<sup>{n}</sup>: ({vec.map((v) => fmt(v, 1)).join(", ")})
              </p>
            )}
          </div>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox={`0 0 ${W} ${H}`} className="block w-full" role="img" aria-label={`Graph of ${label}`}>
        <defs>
          <clipPath id={clipId}>
            <rect width={W} height={H} />
          </clipPath>
        </defs>
        {[-3, -2, -1, 1, 2, 3].map((k) => (
          <g key={k} stroke="var(--line)">
            <line x1={X(k)} x2={X(k)} y1={0} y2={H} />
            <line x1={0} x2={W} y1={Y(k)} y2={Y(k)} />
            {Math.abs(k) < 3 && (
              <text x={X(k)} y={Y(0) + 18} fontSize={16} fill="var(--muted)" textAnchor="middle" stroke="none">
                {k}
              </text>
            )}
          </g>
        ))}
        <line x1={0} x2={W} y1={Y(0)} y2={Y(0)} stroke="var(--muted)" />
        <line x1={X(0)} x2={X(0)} y1={0} y2={H} stroke="var(--muted)" />
        <g clipPath={`url(#${clipId})`} fill="none">
          {mode === "combine" ? (
            <>
              <path d={path(f)} stroke="var(--link-1)" strokeWidth={lf.on ? 5 : 2} strokeOpacity={0.75} {...(lf.props as React.SVGProps<SVGPathElement>)} />
              <path d={path(g)} stroke="var(--link-2)" strokeWidth={lg.on ? 5 : 2} strokeOpacity={0.75} {...(lg.props as React.SVGProps<SVGPathElement>)} />
            </>
          ) : (
            c.map((k, i) =>
              Math.abs(k) > 1e-9 ? (
                <path key={i} d={path((x) => k * x ** i)} stroke="var(--link-3)" strokeWidth={lb.on ? 4 : 1.5} strokeOpacity={0.6} strokeDasharray="2 4" {...(lb.props as React.SVGProps<SVGPathElement>)} />
              ) : null,
            )
          )}
          {tf && <path d={path(tf)} stroke="var(--ink)" strokeWidth={2} strokeDasharray="6 5" />}
          <path d={path(h)} stroke="var(--accent)" strokeWidth={ls.on ? 6 : 3.5} {...(ls.props as React.SVGProps<SVGPathElement>)} />
          {sx.map((x, i) => (
            <g key={i}>
              <line x1={X(x)} x2={X(x)} y1={Y(0)} y2={Y(Math.max(-YR, Math.min(YR, vec[i])))} stroke="var(--accent)" strokeWidth={2} />
              <circle cx={X(x)} cy={Y(Math.max(-YR, Math.min(YR, vec[i])))} r={4} fill="var(--accent)" />
            </g>
          ))}
        </g>
      </svg>
    </Frame>
  );
}

export const demo: FunctionVectorsProps = { samples: 8 };
