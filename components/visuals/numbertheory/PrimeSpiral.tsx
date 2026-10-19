"use client";
// @visual ssr
// @height 640
import { useMemo, useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { Li, isPrime, primeFlags, primePiTable, ulam } from "@/lib/math/numbertheory";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type PrimeSpiralProps = {
  /** "ulam": numbers spiral out from 1, primes lit · "count": the staircase π(x) against x/ln x and Li(x) · "both" */
  mode?: "ulam" | "count" | "both";
  /** Ulam grid side (odd, 11–201) */
  size?: number;
  /** count mode: largest x (20 – 100 000) */
  x?: number;
  /** highlight the values of Euler's polynomial n² + n + 41 on the spiral */
  euler?: boolean;
  title?: string;
  /** on: "x" (count slider) · "pi" (π(x) at the slider) · "size" · "k" (the number under the Ulam cursor) · "isPrime" (1 when the cursor is on a prime) */
  task?: TaskSpec & { on?: "x" | "pi" | "size" | "k" | "isPrime" };
};

const XS = [20, 30, 50, 100, 200, 300, 500, 1000, 2000, 3000, 5000, 10000, 20000, 30000, 50000, 100000];

/**
 * Where do primes live? The Ulam spiral writes 1, 2, 3, … in a square spiral and lights the primes: they crowd onto
 * diagonal lines (each diagonal is a quadratic 4n² + bn + c). The "n² + n + 41" toggle marks Euler's polynomial
 * (prime for n = 0…39) in pink: on a spiral that starts at 1 its values scatter; they only line up on one diagonal
 * when the spiral starts at 41. A cursor (slider
 * or arrow keys) walks the spiral and says whether k is prime. The counting panel draws the staircase π(x) (number
 * of primes ≤ x, orange) with the Prime Number Theorem's x/ln x (green) and the far better Li(x) = ∫₂ˣ dt/ln t (blue).
 * Links: "pi" π(x) staircase / primes (5), "xlnx" x/ln x (2), "li" Li(x) (1), "diag" Euler-polynomial cells (4).
 */
export function PrimeSpiral({ mode = "both", size: size0 = 61, x: x0 = 1000, euler = false, title, task }: PrimeSpiralProps) {
  const [size, setSize] = useState(size0 % 2 ? size0 : size0 + 1);
  const [xi, setXi] = useState(() => {
    let best = 0;
    XS.forEach((v, i) => {
      if (Math.abs(Math.log(v / x0)) < Math.abs(Math.log(XS[best] / x0))) best = i;
    });
    return best;
  });
  const [k, setK] = useState(41);
  const [showEuler, setShowEuler] = useState(euler);
  const announce = useAnnounce();
  const lpi = useLink("pi");
  const lx = useLink("xlnx");
  const lli = useLink("li");
  const ld = useLink("diag");
  const X = XS[xi];
  const maxK = size * size;
  const flags = useMemo(() => primeFlags(maxK), [maxK]);
  const piT = useMemo(() => primePiTable(X), [X]);
  const piX = piT[X];

  const value = task?.on === "x" ? X : task?.on === "pi" ? piX : task?.on === "size" ? size : task?.on === "k" ? k : task?.on === "isPrime" ? (isPrime(k) ? 1 : 0) : piX;
  const done = useTask(task, value);

  // ---- Ulam ----
  const half = (size - 1) / 2;
  const cell = 300 / size;
  const eulerSet = useMemo(() => {
    const s = new Set<number>();
    for (let m = 0; m * m + m + 41 <= maxK; m++) s.add(m * m + m + 41);
    return s;
  }, [maxK]);
  const primePath = useMemo(() => {
    let d = "";
    let e = "";
    for (let q = 2; q <= maxK; q++) {
      if (!flags[q]) continue;
      const [ux, uy] = ulam(q);
      const px = (ux + half) * cell;
      const py = (half - uy) * cell;
      const seg = `M${px.toFixed(2)},${py.toFixed(2)}h${cell.toFixed(2)}v${cell.toFixed(2)}h${(-cell).toFixed(2)}z`;
      if (eulerSet.has(q)) e += seg;
      else d += seg;
    }
    return { d, e };
  }, [flags, maxK, half, cell, eulerSet]);
  const kk = Math.min(k, maxK);
  const [cx, cy] = ulam(kk);
  const setCursor = (v: number) => {
    const c = Math.max(1, Math.min(maxK, v));
    setK(c);
    announce(`${c}: ${isPrime(c) ? "prime" : c === 1 ? "neither prime nor composite" : "not prime"}.`);
  };
  const ulamEl = (
    <div>
      <svg viewBox="0 0 300 300" className="mx-auto w-full max-w-md" role="group" aria-label={`Ulam spiral of 1 to ${maxK}; primes are lit.`}>
        <rect x={0} y={0} width={300} height={300} fill="var(--surface)" />
        <path d={primePath.d} fill="var(--accent)" fillOpacity={lpi.on ? 1 : 0.85} {...lpi.props} />
        <path d={primePath.e} fill={showEuler ? "var(--link-4)" : "var(--accent)"} fillOpacity={showEuler ? 1 : 0.85} stroke={showEuler && ld.on ? "var(--ink)" : "none"} {...ld.props} />
        {size <= 21 &&
          Array.from({ length: maxK }, (_, i) => {
            const [ux, uy] = ulam(i + 1);
            return (
              <text key={i} x={(ux + half + 0.5) * cell} y={(half - uy + 0.5) * cell + 3} fontSize={Math.min(12, cell * 0.46)} textAnchor="middle" fill={flags[i + 1] ? "var(--surface)" : "var(--muted)"}>
                {i + 1}
              </text>
            );
          })}
        <g
          role="slider"
          tabIndex={0}
          aria-label="Spiral cursor"
          aria-valuemin={1}
          aria-valuemax={maxK}
          aria-valuenow={kk}
          aria-valuetext={`${kk}, ${isPrime(kk) ? "prime" : "not prime"}`}
          className="outline-none [&:focus-visible>rect]:stroke-[5]"
          onKeyDown={(e) => {
            const step = e.shiftKey ? 10 : 1;
            if (e.key === "ArrowRight" || e.key === "ArrowUp") setCursor(kk + step);
            else if (e.key === "ArrowLeft" || e.key === "ArrowDown") setCursor(kk - step);
            else if (e.key === "Home") setCursor(1);
            else if (e.key === "End") setCursor(maxK);
            else return;
            e.preventDefault();
          }}
        >
          <rect x={(cx + half) * cell - 2} y={(half - cy) * cell - 2} width={cell + 4} height={cell + 4} fill="none" stroke="var(--ink)" strokeWidth={3} />
        </g>
      </svg>
      <p className="text-center font-mono text-sm tabular-nums" aria-live="polite">
        cursor k = {kk}: {isPrime(kk) ? <span style={{ color: "var(--accent)" }}>prime</span> : kk === 1 ? "unit (not prime)" : "composite"}
        {showEuler && eulerSet.has(kk) ? " · on n² + n + 41" : ""}
      </p>
    </div>
  );

  // ---- counting ----
  const PW = 380;
  const PH = 230;
  const pad = 34;
  const yMax = Math.max(Li(X), piX) * 1.08;
  const sx = (v: number) => pad + ((v - 0) / X) * (PW - pad - 6);
  const sy = (v: number) => PH - 20 - (v / yMax) * (PH - 34);
  const stair = useMemo(() => {
    // sample the staircase at up to ~600 points (exact steps when X is small)
    const pts: string[] = [`M${sx(0)},${sy(0)}`];
    const stepPx = Math.max(1, Math.floor(X / 600));
    let last = 0;
    for (let v = 1; v <= X; v += stepPx) {
      const p = piT[v];
      if (p !== last) {
        pts.push(`H${sx(v).toFixed(1)}V${sy(p).toFixed(1)}`);
        last = p;
      }
    }
    pts.push(`H${sx(X).toFixed(1)}`);
    return pts.join("");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [X, piT, yMax]);
  const curve = (f: (v: number) => number, from: number) =>
    Array.from({ length: 121 }, (_, i) => from + ((X - from) * i) / 120)
      .map((v, i) => `${i ? "L" : "M"}${sx(v).toFixed(1)},${sy(Math.max(0, f(v))).toFixed(1)}`)
      .join("");
  const xln = X / Math.log(X);
  const li = Li(X);
  const countEl = (
    <div>
      <svg viewBox={`0 0 ${PW} ${PH}`} className="w-full" role="img" aria-label={`Prime counting up to ${X}: π(x) = ${piX}, x/ln x ≈ ${fmt(xln, 1)}, Li(x) ≈ ${fmt(li, 1)}.`}>
        <line x1={pad} x2={PW - 4} y1={sy(0)} y2={sy(0)} stroke="var(--line)" />
        <line x1={pad} x2={pad} y1={8} y2={sy(0)} stroke="var(--line)" />
        <text x={PW - 6} y={PH - 4} fontSize={13} textAnchor="end" fill="var(--muted)">
          x = {X.toLocaleString("en-US")}
        </text>
        <text x={pad - 4} y={sy(yMax / 1.08) + 4} fontSize={13} textAnchor="end" fill="var(--muted)">
          {Math.round(yMax / 1.08)}
        </text>
        <path d={curve((v) => v / Math.log(v), 3)} fill="none" stroke="var(--link-2)" strokeWidth={lx.on ? 4 : 2} {...lx.props} />
        <path d={curve(Li, 2)} fill="none" stroke="var(--link-1)" strokeWidth={lli.on ? 4 : 2} strokeDasharray="6 3" {...lli.props} />
        <path d={stair} fill="none" stroke="var(--accent)" strokeWidth={lpi.on ? 3.5 : 2} {...lpi.props} />
      </svg>
      <p className="font-mono text-sm tabular-nums">
        <span style={{ color: "var(--accent)" }}>π({X.toLocaleString("en-US")}) = {piX.toLocaleString("en-US")}</span> ·{" "}
        <span style={{ color: "var(--link-2)" }}>x/ln x ≈ {fmt(xln, 1)}</span> ({fmt((100 * (xln - piX)) / piX, 1)}%) ·{" "}
        <span style={{ color: "var(--link-1)" }}>Li(x) ≈ {fmt(li, 1)}</span> ({fmt((100 * (li - piX)) / piX, 2)}%)
      </p>
    </div>
  );

  return (
    <Frame
      title={title ?? (mode === "count" ? "Counting primes" : "Prime spiral")}
      desc={`${mode !== "count" ? `Ulam spiral ${size}×${size}, cursor on ${kk}. ` : ""}${mode !== "ulam" ? `π(${X}) = ${piX}; x/ln x ≈ ${fmt(xln, 1)}; Li(x) ≈ ${fmt(li, 1)}.` : ""}`}
      controls={
        <>
          {mode !== "count" && (
            <>
              <Slider label="spiral size" value={size} min={11} max={201} step={2} onChange={setSize} format={(v) => `${v}²`} />
              <Slider label="cursor k" value={kk} min={1} max={maxK} onChange={setCursor} />
              <Button onClick={() => setShowEuler((v) => !v)} pressed={showEuler}>
                n² + n + 41
              </Button>
            </>
          )}
          {mode !== "ulam" && <Slider label="x up to" value={xi} min={0} max={XS.length - 1} onChange={(i) => setXi(i)} format={(i) => XS[i].toLocaleString("en-US")} />}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className={mode === "both" ? "grid gap-4 md:grid-cols-2" : ""}>
        {mode !== "count" && ulamEl}
        {mode !== "ulam" && countEl}
      </div>
    </Frame>
  );
}

export const demo: PrimeSpiralProps = { mode: "both", size: 61, x: 1000, euler: true };
