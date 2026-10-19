"use client";
// @visual view
// @height 720
import { useId, useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { eigvals2, geomNormSq, laplacianEig, singular2, spectralRadius } from "@/lib/math/functional";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

type Mode = "matrix" | "shift" | "laplacian" | "compact";
const PRESETS: Record<string, number[][]> = {
  symmetric: [[2, 1], [1, 2]],
  shear: [[1, 1], [0, 1]],
  rotation: [[0.6, -0.8], [0.8, 0.6]],
  "rotate+scale": [[0.9, -0.9], [0.9, 0.9]],
  stretch: [[1.6, 0], [0, 0.5]],
};

export type OperatorSpectrumProps = {
  title?: string;
  /** "matrix" (default): a 2×2 matrix on the unit circle + its eigenvalues; "shift": shifts on ℓ²; "laplacian": discretised −d²/dx²; "compact": diag(1/k) vs the identity. */
  mode?: Mode;
  /** Mode buttons (default false). */
  modes?: boolean;
  /** Starting matrix (matrix mode). */
  matrix?: number[][];
  /** Grid points n and mode k (laplacian mode). */
  n?: number;
  k?: number;
  /** λ for the left-shift eigenvector (shift mode). */
  lambda?: number;
  /**
   * on: matrix — "lambda1" (largest |eigenvalue|) | "norm" (‖A‖ = σ₁) | "radius" (spectral radius) | "det" | "trace" | "a" "b" "c" "d";
   * shift — "lambda" | "normsq" (‖(1, λ, λ², …)‖²); laplacian — "k" | "n" | "eig" (λ_k) | "gap" (k² − λ_k); compact — "k".
   */
  task?: TaskSpec & { on?: string };
};

/**
 * Operators and their spectra. Matrix: A sends the unit circle to an ellipse whose longest semi-axis
 * is the operator norm ‖A‖ = σ₁; the eigenvalues (accent dots in the complex-plane panel) satisfy
 * |λ| ≤ ‖A‖; eigen-directions (yellow) are only stretched. Shift: the right shift on ℓ² keeps lengths
 * but has no eigenvalues; the left shift has every |λ| < 1 as an eigenvalue with eigenvector
 * (1, λ, λ², …), whose norm² 1/(1 − λ²) blows up at |λ| = 1 — the spectrum is the closed unit disc,
 * though every finite truncation sees only {0}. Laplacian: the n-point matrix for −u″ on (0, π) with
 * u = 0 at the ends has eigenvectors sin(kx) and eigenvalues (4/h²)sin²(kh/2) → k²: an infinite
 * spectrum 1, 4, 9, … (drum/string tones). Compact: diag(1, ½, ⅓, …) squeezes eᵢ to 0 and its
 * eigenvalues pile up only at 0; the identity is not compact. Links: "circle" (slot 1), "image" (slot 5,
 * ellipse), "eig" (slot 3, eigen-lines & eigenvalue dots), "norm" (slot 4, ‖A‖ circle), "spectrum"
 * (slot 2, spectrum region / dots), "mode" (slot 5, the eigenfunction), "k2" (slot 1, the k² curve).
 */
export function OperatorSpectrum({ title, mode: mode0 = "matrix", modes = false, matrix = [[2, 1], [1, 2]], n = 12, k = 2, lambda = 0.6, task }: OperatorSpectrumProps) {
  const [mode, setMode] = useState<Mode>(mode0);
  const titles: Record<Mode, string> = { matrix: "A matrix stretches the circle", shift: "The shift operator", laplacian: "The second derivative as a giant matrix", compact: "Compact vs not compact" };
  return (
    <Frame title={title ?? titles[mode]}>
      {modes && (
        <div className="mb-2 flex flex-wrap gap-2" role="group" aria-label="Operator">
          {(["matrix", "shift", "laplacian", "compact"] as Mode[]).map((x) => (
            <Button key={x} pressed={mode === x} onClick={() => setMode(x)}>{x === "matrix" ? "2×2 matrix" : x === "shift" ? "Shift" : x === "laplacian" ? "Laplacian" : "Compact"}</Button>
          ))}
        </div>
      )}
      {mode === "matrix" && <MatrixMode m0={matrix} task={task} />}
      {mode === "shift" && <ShiftMode l0={lambda} task={task} />}
      {mode === "laplacian" && <LaplacianMode n0={n} k0={k} task={task} />}
      {mode === "compact" && <CompactMode task={task} />}
    </Frame>
  );
}

const sub = (n: number) => String(n).replace(/\d/g, (d) => "₀₁₂₃₄₅₆₇₈₉"[Number(d)]);
const arrowEl = (x1: number, y1: number, x2: number, y2: number, color: string, w = 2.5) => {
  const dx = x2 - x1, dy = y2 - y1, l = Math.hypot(dx, dy);
  if (l < 2) return null;
  const ux = dx / l, uy = dy / l, h = 9;
  return (
    <g>
      <line x1={x1} y1={y1} x2={x2 - ux * h} y2={y2 - uy * h} stroke={color} strokeWidth={w} strokeLinecap="round" />
      <polygon points={`${x2},${y2} ${x2 - ux * h - uy * 4.5},${y2 - uy * h + ux * 4.5} ${x2 - ux * h + uy * 4.5},${y2 - uy * h - ux * 4.5}`} fill={color} />
    </g>
  );
};

function MatrixMode({ m0, task }: { m0: number[][]; task?: OperatorSpectrumProps["task"] }) {
  const announce = useAnnounce();
  const [A, setA] = useState(m0.map((r) => [...r]));
  const [ang, setAng] = useState(0.5);
  const [playing, setPlaying] = useState(false);
  useRaf(playing, (dt) => setAng((x) => (x + dt * 0.8) % (2 * Math.PI)));
  const ls = eigvals2(A);
  const [s1] = singular2(A);
  const rho = spectralRadius(ls);
  const det = A[0][0] * A[1][1] - A[0][1] * A[1][0], tr = A[0][0] + A[1][1];
  const real = ls[0][1] === 0;
  const cL = useLink("circle"), iL = useLink("image"), eL = useLink("eig"), nL = useLink("norm"), sL = useLink("spectrum");
  const ent = { a: A[0][0], b: A[0][1], c: A[1][0], d: A[1][1] } as Record<string, number>;
  const lam1 = Math.max(...ls.map((l) => Math.hypot(l[0], l[1])));
  const value = task?.on === "norm" ? s1 : task?.on === "radius" ? rho : task?.on === "det" ? det : task?.on === "trace" ? tr : task?.on && task.on in ent ? ent[task.on] : lam1;
  const done = useTask(task, value);
  const clip = useId().replace(/:/g, "");
  const R = Math.max(2, s1 * 1.12), S = 200 / 2 / R; // left panel: [-R, R]², 200 px
  const X = (x: number) => 100 + x * S, Y = (y: number) => 100 - y * S;
  const circle = Array.from({ length: 121 }, (_, i) => [Math.cos((i * Math.PI) / 60), Math.sin((i * Math.PI) / 60)]);
  const img = circle.map(([x, y]) => [A[0][0] * x + A[0][1] * y, A[1][0] * x + A[1][1] * y]);
  const pth = (pts: number[][]) => pts.map(([x, y], i) => `${i ? "L" : "M"}${X(x).toFixed(1)},${Y(y).toFixed(1)}`).join("");
  const v = [Math.cos(ang), Math.sin(ang)], Av = [A[0][0] * v[0] + A[0][1] * v[1], A[1][0] * v[0] + A[1][1] * v[1]];
  const eigDirs = real
    ? ls.map(([l]) => {
        const a = A[0][0] - l, b = A[0][1], c = A[1][0], d = A[1][1] - l;
        const dir = Math.hypot(a, b) > 1e-9 ? [-b, a] : Math.hypot(c, d) > 1e-9 ? [-d, c] : [1, 0];
        const nn = Math.hypot(dir[0], dir[1]);
        return [dir[0] / nn, dir[1] / nn];
      })
    : [];
  // right panel: complex plane [-RC, RC]²
  const RC = Math.max(1.5, s1 * 1.15), SC = 100 / RC;
  const CX = (x: number) => 300 + x * SC, CY = (y: number) => 100 - y * SC;
  const desc = `A = [[${A[0].map((x) => fmt(x)).join(", ")}], [${A[1].map((x) => fmt(x)).join(", ")}]]. Eigenvalues ${ls.map((l) => (l[1] ? `${fmt(l[0])} ${l[1] > 0 ? "+" : "−"} ${fmt(Math.abs(l[1]))}i` : fmt(l[0]))).join(" and ")}; operator norm ${fmt(s1, 3)}; spectral radius ${fmt(rho, 3)}.`;
  const set = (i: number, j: number, x: number) => setA((M) => M.map((r, a) => r.map((y, b) => (a === i && b === j ? x : y))));
  return (
    <>
      <TaskBanner task={task} done={done} />
      <svg viewBox="0 0 400 200" className="mx-auto block w-full max-w-2xl" role="img" aria-label={desc}>
        <defs>
          <clipPath id={`${clip}-l`}>
            <rect x={0} y={0} width={200} height={200} />
          </clipPath>
        </defs>
        <rect x={0} y={0} width={200} height={200} fill="none" stroke="var(--line)" />
        <g clipPath={`url(#${clip}-l)`}>
        <line x1={0} x2={200} y1={100} y2={100} stroke="var(--line)" />
        <line y1={0} y2={200} x1={100} x2={100} stroke="var(--line)" />
        {eigDirs.map((d, i) => (
          <line key={i} x1={X(-d[0] * 5)} y1={Y(-d[1] * 5)} x2={X(d[0] * 5)} y2={Y(d[1] * 5)} stroke="var(--link-3)" strokeWidth={eL.on ? 4 : 1.8} strokeDasharray="6 4" {...(eL.props as React.SVGProps<SVGLineElement>)} data-link-el="eig" />
        ))}
        <path d={pth(circle)} fill="none" stroke="var(--link-1)" strokeWidth={cL.on ? 4 : 1.8} {...(cL.props as React.SVGProps<SVGPathElement>)} data-link-el="circle" />
        <path d={pth(img)} fill="var(--accent)" fillOpacity={0.12} stroke="var(--accent)" strokeWidth={iL.on ? 5 : 2.5} {...(iL.props as React.SVGProps<SVGPathElement>)} data-link-el="image" />
        {arrowEl(X(0), Y(0), X(v[0]), Y(v[1]), "var(--link-1)")}
        {arrowEl(X(0), Y(0), X(Av[0]), Y(Av[1]), "var(--accent)", 3)}
        <text x={6} y={14} fontSize={13} fill="var(--muted)" className="font-mono">x ↦ Ax</text>
        </g>
        {/* complex plane */}
        <rect x={200} y={0} width={200} height={200} fill="none" stroke="var(--line)" />
        <line x1={200} x2={400} y1={100} y2={100} stroke="var(--line)" />
        <line y1={0} y2={200} x1={300} x2={300} stroke="var(--line)" />
        <circle cx={300} cy={100} r={s1 * SC} fill="none" stroke="var(--link-4)" strokeWidth={nL.on ? 4 : 1.6} strokeDasharray="5 4" {...(nL.props as React.SVGProps<SVGCircleElement>)} data-link-el="norm" />
        <circle cx={300} cy={100} r={rho * SC} fill="var(--link-2)" fillOpacity={sL.on ? 0.25 : 0.08} stroke="var(--link-2)" strokeWidth={1.2} {...(sL.props as React.SVGProps<SVGCircleElement>)} data-link-el="spectrum" />
        <circle cx={300} cy={100} r={SC} fill="none" stroke="var(--muted)" strokeOpacity={0.5} />
        {ls.map((l, i) => (
          <circle key={i} cx={CX(l[0])} cy={CY(l[1])} r={eL.on ? 8 : 6} fill="var(--link-3)" stroke="var(--surface)" strokeWidth={2} {...(eL.props as React.SVGProps<SVGCircleElement>)} data-link-el="eig" />
        ))}
        <text x={206} y={14} fontSize={13} fill="var(--muted)" className="font-mono">spectrum in ℂ</text>
      </svg>
      <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-3">
        <div className="flex flex-wrap gap-2" role="group" aria-label="Preset matrix">
          {Object.entries(PRESETS).map(([k, M]) => (
            <Button key={k} onClick={() => { setA(M.map((r) => [...r])); announce(`${k} matrix`); }}>{k}</Button>
          ))}
        </div>
        <PlayButton playing={playing} onToggle={() => setPlaying((p) => !p)} />
        {(["a", "b", "c", "d"] as const).map((nm, idx) => (
          <Slider key={nm} label={nm} value={A[idx >> 1][idx & 1]} min={-2} max={2} step={0.1} onChange={(x) => set(idx >> 1, idx & 1, x)} format={(x) => fmt(x)} />
        ))}
        <p className="w-full font-mono text-sm" aria-live="polite">
          <span style={{ color: "var(--link-3)" }}>λ = {ls.map((l) => (l[1] ? `${fmt(l[0])}${l[1] > 0 ? "+" : "−"}${fmt(Math.abs(l[1]))}i` : fmt(l[0]))).join(", ")}</span>
          <span className="text-muted"> · </span>
          <span style={{ color: "var(--link-4)" }}>‖A‖ = σ₁ = {fmt(s1, 3)}</span>
          <span className="text-muted"> · </span>
          <span style={{ color: "var(--link-2)" }}>spectral radius {fmt(rho, 3)}</span>
          <span className="text-muted"> · det {fmt(det, 3)}</span>
        </p>
      </div>
    </>
  );
}

function ShiftMode({ l0, task }: { l0: number; task?: OperatorSpectrumProps["task"] }) {
  const N = 14;
  const [x, setX] = useState(() => Array.from({ length: N }, (_, i) => (i < 4 ? [1, 0.8, 0.5, 0.3][i] : 0)));
  const [lam, setLam] = useState(l0);
  const nsq = geomNormSq(lam);
  const sL = useLink("spectrum");
  // an infinite norm² means (1, λ, λ², …) is not in ℓ², so it is not an eigenvector: never counts
  const value = task?.on === "normsq" ? (Number.isFinite(nsq) ? nsq : -1) : lam;
  const done = useTask(task, value);
  // x keeps every entry (shifting right never drops one), so ‖Sx‖ = ‖x‖; only the first N are drawn
  const norm = Math.sqrt(x.reduce((s, v) => s + v * v, 0));
  const shown = Array.from({ length: N }, (_, i) => x[i] ?? 0);
  const bars = (vals: number[], y0: number, color: string, h = 40) =>
    vals.map((v, i) => (
      <rect key={i} x={14 + i * 26} y={v >= 0 ? y0 - Math.min(1.2, v) * h : y0} width={18} height={Math.min(1.2, Math.abs(v)) * h} fill={color} fillOpacity={0.85} />
    ));
  const geo = Array.from({ length: N }, (_, i) => lam ** i);
  const desc = `Sequence x with ℓ² norm ${fmt(norm, 3)}. Left-shift eigenvector for λ = ${fmt(lam)}: (1, λ, λ², …) with norm² ${Number.isFinite(nsq) ? fmt(nsq, 3) : "infinite"}.`;
  return (
    <>
      <TaskBanner task={task} done={done} />
      <div className="grid items-center gap-3 md:grid-cols-[3fr_2fr]">
        <svg viewBox="0 0 380 210" className="mx-auto block w-full max-w-xl" role="img" aria-label={desc}>
          <text x={4} y={12} fontSize={13} fill="var(--muted)" className="font-mono">x = (x₀, x₁, x₂, …)  ‖x‖ = {fmt(norm, 3)}{x.slice(N).some((v) => v !== 0) ? " (more →)" : ""}</text>
          <line x1={10} x2={375} y1={70} y2={70} stroke="var(--line)" />
          {bars(shown, 70, "var(--link-1)")}
          {shown.map((_, i) => <text key={i} x={23 + i * 26} y={84} fontSize={12} textAnchor="middle" fill="var(--muted)" className="font-mono">{i}</text>)}
          <text x={4} y={108} fontSize={13} fill="var(--muted)" className="font-mono">(1, λ, λ², …): S* shifts it to λ·itself</text>
          <line x1={10} x2={375} y1={170} y2={170} stroke="var(--line)" />
          {bars(geo, 170, Math.abs(lam) < 1 ? "var(--accent)" : "var(--bad)")}
        </svg>
        <svg viewBox="-60 -60 120 120" className="mx-auto block w-full max-w-[12rem]" role="img" aria-label="Spectrum of the shift: the closed unit disc; truncated matrices only have eigenvalue 0">
          <circle r={40} fill="var(--link-2)" fillOpacity={sL.on ? 0.4 : 0.22} stroke="var(--link-2)" strokeWidth={2} {...(sL.props as React.SVGProps<SVGCircleElement>)} data-link-el="spectrum" />
          <line x1={-58} x2={58} y1={0} y2={0} stroke="var(--line)" />
          <line y1={-58} y2={58} x1={0} x2={0} stroke="var(--line)" />
          <circle cx={0} cy={0} r={3} fill="var(--ink)" />
          <circle cx={lam * 40} cy={0} r={5} fill={Math.abs(lam) < 1 ? "var(--accent)" : "var(--bad)"} stroke="var(--surface)" strokeWidth={1.5} />
          <text x={0} y={56} fontSize={8} textAnchor="middle" fill="var(--muted)" className="font-mono">σ(S) = closed unit disc</text>
          <text x={4} y={-6} fontSize={7} fill="var(--muted)" className="font-mono">0</text>
        </svg>
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-3">
        <Button onClick={() => setX((v) => [0, ...v])}>S: shift right →</Button>
        <Button onClick={() => setX((v) => v.slice(1))}>S*: shift left ←</Button>
        <Button onClick={() => setX(Array.from({ length: N }, (_, i) => (i < 4 ? [1, 0.8, 0.5, 0.3][i] : 0)))}>↺ reset</Button>
        <Slider label="λ" value={lam} min={-1.2} max={1.2} step={0.02} onChange={setLam} format={(v) => fmt(v)} color="var(--accent)" />
        <p className="w-full font-mono text-sm" aria-live="polite">
          <span style={{ color: "var(--accent)" }}>‖(1, λ, λ², …)‖² = 1/(1 − λ²) = {Number.isFinite(nsq) ? fmt(nsq, 3) : "∞ (not in ℓ²)"}</span>
        </p>
      </div>
    </>
  );
}

function LaplacianMode({ n0, k0, task }: { n0: number; k0: number; task?: OperatorSpectrumProps["task"] }) {
  const [n, setN] = useState(n0);
  const [k, setK] = useState(k0);
  const kk = Math.min(k, n);
  const lam = laplacianEig(n, kk);
  const mL = useLink("mode"), kL = useLink("k2"), sL = useLink("spectrum");
  const value = task?.on === "n" ? n : task?.on === "eig" ? lam : task?.on === "gap" ? kk * kk - lam : kk;
  const done = useTask(task, value);
  const xs = Array.from({ length: n + 2 }, (_, j) => (j * Math.PI) / (n + 1));
  const u = xs.map((x) => Math.sin(kk * x));
  const W = 380, H1 = 140;
  const px = (x: number) => 14 + (x / Math.PI) * (W - 28), py = (v: number) => H1 / 2 - v * (H1 / 2 - 14);
  const eigs = useMemo(() => Array.from({ length: Math.min(n, 30) }, (_, i) => laplacianEig(n, i + 1)), [n]);
  const KM = Math.min(n, 30), lamMax = Math.max(KM * KM, ...eigs) * 1.05;
  const ex = (j: number) => 20 + ((j - 0.5) / KM) * (W - 30), ey = (v: number) => 120 - (v / lamMax) * 105;
  const desc = `n = ${n} grid points, mode k = ${kk}: discrete eigenvalue ${fmt(lam, 3)} vs exact k² = ${kk * kk}.`;
  return (
    <>
      <TaskBanner task={task} done={done} />
      <svg viewBox={`0 0 ${W} ${H1}`} className="mx-auto block w-full max-w-xl" role="img" aria-label={`Eigenvector: the string shape sin(${kk}x) sampled at ${n} points`}>
        <line x1={14} x2={W - 14} y1={H1 / 2} y2={H1 / 2} stroke="var(--line)" />
        <path d={Array.from({ length: 201 }, (_, i) => { const x = (i * Math.PI) / 200; return `${i ? "L" : "M"}${px(x).toFixed(1)},${py(Math.sin(kk * x)).toFixed(1)}`; }).join("")} fill="none" stroke="var(--muted)" strokeDasharray="3 4" />
        <polyline points={xs.map((x, j) => `${px(x)},${py(u[j])}`).join(" ")} fill="none" stroke="var(--accent)" strokeWidth={mL.on ? 5 : 2.5} {...(mL.props as React.SVGProps<SVGPolylineElement>)} data-link-el="mode" />
        {xs.slice(1, -1).map((x, j) => <circle key={j} cx={px(x)} cy={py(u[j + 1])} r={3} fill="var(--accent)" />)}
        <circle cx={px(0)} cy={py(0)} r={4} fill="var(--ink)" />
        <circle cx={px(Math.PI)} cy={py(0)} r={4} fill="var(--ink)" />
      </svg>
      <svg viewBox={`0 0 ${W} 135`} className="mx-auto mt-1 block w-full max-w-xl" role="img" aria-label={desc}>
        <text x={4} y={12} fontSize={13} fill="var(--muted)" className="font-mono">eigenvalues λ₁ … λ{sub(KM)} (dots) vs k² (curve)</text>
        <line x1={14} x2={W - 6} y1={120} y2={120} stroke="var(--line)" />
        <path d={Array.from({ length: 101 }, (_, i) => { const j = 0.5 + (i / 100) * KM; return `${i ? "L" : "M"}${ex(j).toFixed(1)},${ey(Math.min(lamMax, j * j)).toFixed(1)}`; }).join("")} fill="none" stroke="var(--link-1)" strokeWidth={kL.on ? 4 : 1.8} {...(kL.props as React.SVGProps<SVGPathElement>)} data-link-el="k2" />
        <g {...(sL.props as React.SVGProps<SVGGElement>)} data-link-el="spectrum">
          {eigs.map((l, i) => <circle key={i} cx={ex(i + 1)} cy={ey(l)} r={i + 1 === kk ? 5.5 : 3} fill={i + 1 === kk ? "var(--accent)" : "var(--link-2)"} />)}
        </g>
      </svg>
      <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-3">
        <Slider label="grid points n" value={n} min={3} max={80} step={1} onChange={setN} />
        <Slider label="mode k" value={kk} min={1} max={Math.min(n, 30)} step={1} onChange={setK} color="var(--accent)" />
        <p className="w-full font-mono text-sm" aria-live="polite">
          <span style={{ color: "var(--link-2)" }}>λ{sub(kk)} = (4/h²)sin²(kh/2) = {fmt(lam, 3)}</span>
          <span className="text-muted"> vs </span>
          <span style={{ color: "var(--link-1)" }}>k² = {kk * kk}</span>
        </p>
      </div>
    </>
  );
}

function CompactMode({ task }: { task?: OperatorSpectrumProps["task"] }) {
  const [op, setOp] = useState<"diag" | "id">("diag");
  const [k, setK] = useState(3);
  const value = k;
  const done = useTask(task, value);
  const N = 14;
  const vals = Array.from({ length: N }, (_, i) => (op === "diag" ? 1 / (i + 1) : 1));
  const sL = useLink("spectrum");
  const desc = op === "diag" ? `D = diag(1, 1/2, 1/3, …) sends e_${k} to (1/${k})·e_${k}; eigenvalues 1/k pile up only at 0.` : `The identity keeps every e_k at length 1; the image of the unit ball is not compact.`;
  return (
    <>
      <TaskBanner task={task} done={done} />
      <svg viewBox="0 0 380 190" className="mx-auto block w-full max-w-xl" role="img" aria-label={desc}>
        <text x={4} y={12} fontSize={13} fill="var(--muted)" className="font-mono">length of T·eₖ for k = 1 … {N}</text>
        <line x1={10} x2={375} y1={110} y2={110} stroke="var(--line)" />
        {vals.map((v, i) => <rect key={i} x={14 + i * 26} y={110 - v * 85} width={18} height={v * 85} fill={i + 1 === k ? "var(--accent)" : "var(--link-1)"} fillOpacity={0.85} />)}
        {vals.map((_, i) => <text key={i} x={23 + i * 26} y={123} fontSize={12} textAnchor="middle" fill="var(--muted)" className="font-mono">{i + 1}</text>)}
        <text x={4} y={148} fontSize={13} fill="var(--muted)" className="font-mono">spectrum on [0, 1]</text>
        <line x1={20} x2={360} y1={170} y2={170} stroke="var(--line)" />
        <g {...(sL.props as React.SVGProps<SVGGElement>)} data-link-el="spectrum">
          {(op === "diag" ? Array.from({ length: 60 }, (_, i) => 1 / (i + 1)) : [1]).map((l, i) => <circle key={i} cx={20 + l * 340} cy={170} r={op === "id" ? 7 : 3.5} fill="var(--link-2)" fillOpacity={0.9} />)}
          {op === "diag" && <circle cx={20} cy={170} r={4} fill="none" stroke="var(--ink)" strokeWidth={1.5} />}
        </g>
        <text x={20} y={186} fontSize={12} textAnchor="middle" fill="var(--muted)" className="font-mono">0</text>
        <text x={360} y={186} fontSize={12} textAnchor="middle" fill="var(--muted)" className="font-mono">1</text>
      </svg>
      <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-3">
        <div className="flex flex-wrap gap-2" role="group" aria-label="Operator">
          <Button pressed={op === "diag"} onClick={() => setOp("diag")}>D = diag(1/k)</Button>
          <Button pressed={op === "id"} onClick={() => setOp("id")}>identity I</Button>
        </div>
        <Slider label="k" value={k} min={1} max={N} step={1} onChange={setK} color="var(--accent)" />
        <p className="w-full font-mono text-sm" aria-live="polite">
          ‖T e{sub(k)}‖ = {op === "diag" ? `1/${k} = ${fmt(1 / k, 3)}` : "1"}
          <span className="text-muted"> · {op === "diag" ? "→ 0: compact" : "never shrinks: not compact"}</span>
        </p>
      </div>
    </>
  );
}

export const demo: OperatorSpectrumProps = { modes: true };
