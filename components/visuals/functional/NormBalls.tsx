"use client";
// @visual view
// @height 700
import { useMemo, useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { Handle, Label, Poly, PolyLine, Seg, Stage, type P2 } from "../linalg/kit";
import {
  ballArea, fourierErrorSq, lpNorm, parallelogramGap, partialSum, ramp, rampDistL2, rampDistSup, unitBall, wave, waveCoeffs, waveNormSq,
  type WaveName,
} from "@/lib/math/functional";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

type Mode = "balls" | "cauchy" | "fourier";
export type NormBallsProps = {
  title?: string;
  /** "balls" (default): unit balls of ℓᵖ in ℝ²; "cauchy": ramp functions, Cauchy in L² but not in sup; "fourier": Fourier coordinates in L². */
  mode?: Mode;
  /** Mode buttons (default false). */
  modes?: boolean;
  /** Initial p (balls mode); use 99 for ∞. */
  p?: number;
  /** Initial point x (balls mode). */
  x?: [number, number];
  /** Also drag a second vector y and test the parallelogram law (balls mode, default false). */
  parallelogram?: boolean;
  /** Ramp indices n and m (cauchy mode). */
  n?: number;
  m?: number;
  /** Target wave and number of terms (fourier mode). */
  wave?: WaveName;
  terms?: number;
  /**
   * on: balls — "p" | "norm" (‖x‖_p) | "gap" (|parallelogram gap|) | "area"; cauchy — "dist2" | "distSup" | "n";
   * fourier — "N" | "error" (‖f − S_N f‖₂).
   */
  task?: TaskSpec & { on?: "p" | "norm" | "gap" | "area" | "dist2" | "distSup" | "n" | "N" | "error" };
};

const INF = 99;
const pOf = (p: number) => (p >= INF ? Infinity : p);
const pLabel = (p: number) => (p >= INF ? "∞" : fmt(p, 2));

/**
 * Norms on vector spaces. Balls: the unit ball {‖x‖_p ≤ 1} in ℝ² for p from 1 (diamond, blue) through
 * 2 (disc, green) to ∞ (square, yellow); the p slider morphs the accent ball. Drag x to read all its
 * norms; with `parallelogram`, drag y too: ‖x+y‖² + ‖x−y‖² = 2‖x‖² + 2‖y‖² holds for every x, y only
 * when p = 2 — only that norm comes from an inner product. Cauchy: ramps f_n get closer in L² but
 * stay ¼ apart in the sup norm; their L² limit is a step, outside C[0, 1] (not complete in L²).
 * Fourier: in the Hilbert space L²(−π, π) the functions sin kx, cos kx are orthogonal coordinates;
 * the partial sum S_N f is the best approximation by N terms and ‖f − S_N f‖ → 0 (Parseval).
 * Links: "ball" (slot 5 accent), "l1" (slot 1), "l2" (slot 2), "linf" (slot 3), "x" (slot 4, the point);
 * cauchy "fn" (slot 1), "fm" (slot 2), "diff" (slot 5); fourier "f" (slot 1), "SN" (slot 5),
 * "coef" (slot 3, coefficient bars), "error" (slot 4).
 */
export function NormBalls({ title, mode: mode0 = "balls", modes = false, p = 2, x = [0.8, 0.45], parallelogram = false, n = 4, m = 8, wave: wave0 = "square", terms = 3, task }: NormBallsProps) {
  const [mode, setMode] = useState<Mode>(mode0);
  const titles: Record<Mode, string> = { balls: "Unit balls of different norms", cauchy: "Close in one norm, far in another", fourier: "Fourier coordinates in a Hilbert space" };
  return (
    <Frame title={title ?? titles[mode]}>
      {modes && (
        <div className="mb-2 flex flex-wrap gap-2" role="group" aria-label="Mode">
          {(["balls", "cauchy", "fourier"] as Mode[]).map((k) => (
            <Button key={k} pressed={mode === k} onClick={() => setMode(k)}>{k === "balls" ? "Unit balls" : k === "cauchy" ? "Cauchy sequence" : "Fourier"}</Button>
          ))}
        </div>
      )}
      {mode === "balls" && <Balls p0={p} x0={x} para={parallelogram} task={task} />}
      {mode === "cauchy" && <Cauchy n0={n} m0={m} task={task} />}
      {mode === "fourier" && <Fourier w0={wave0} N0={terms} task={task} />}
    </Frame>
  );
}

function Balls({ p0, x0, para, task }: { p0: number; x0: [number, number]; para: boolean; task?: NormBallsProps["task"] }) {
  const announce = useAnnounce();
  const [p, setP] = useState(p0);
  const [x, setX] = useState<P2>(x0);
  const [y, setY] = useState<P2>([-0.3, 0.7]);
  const P = pOf(p);
  const ball = useMemo(() => unitBall(P, 240) as P2[], [P]);
  const l1 = useMemo(() => unitBall(1, 8) as P2[], []);
  const l2 = useMemo(() => unitBall(2, 120) as P2[], []);
  const li = useMemo(() => unitBall(Infinity, 8) as P2[], []);
  const np = lpNorm(x, P);
  const gap = parallelogramGap(x, y, P);
  const bL = useLink("ball"), xL = useLink("x");
  const value = task?.on === "p" ? (p >= INF ? Infinity : p) : task?.on === "gap" ? Math.abs(gap) : task?.on === "area" ? ballArea(P) : np;
  const done = useTask(task, value);
  const desc = `p = ${pLabel(p)}. x = (${fmt(x[0])}, ${fmt(x[1])}) has ‖x‖₁ = ${fmt(lpNorm(x, 1), 3)}, ‖x‖₂ = ${fmt(lpNorm(x, 2), 3)}, ‖x‖∞ = ${fmt(lpNorm(x, Infinity), 3)}; ‖x‖_p = ${fmt(np, 3)}, so x is ${np <= 1 + 1e-9 ? "inside" : "outside"} the unit ball.`;
  return (
    <>
      <TaskBanner task={task} done={done} />
      <Stage R={1.6} label="Unit balls in the plane" maxWidth={420}>
        <Poly pts={ball} fill="var(--accent)" opacity={bL.on ? 0.35 : 0.18} link="ball" />
        <PolyLine pts={li} color="var(--link-3)" width={1.5} dash="5 4" link="linf" />
        <PolyLine pts={l2} color="var(--link-2)" width={1.5} dash="5 4" link="l2" />
        <PolyLine pts={l1} color="var(--link-1)" width={1.5} dash="5 4" link="l1" />
        <PolyLine pts={ball} color="var(--accent)" width={bL.on ? 5 : 3} link="ball" />
        {para && (
          <>
            <Seg a={[0, 0]} b={y} color="var(--link-2)" width={2.5} />
            <Seg a={x} b={[x[0] + y[0], x[1] + y[1]]} color="var(--muted)" width={1.2} dash="4 4" />
            <Seg a={y} b={[x[0] + y[0], x[1] + y[1]]} color="var(--muted)" width={1.2} dash="4 4" />
            <Seg a={x} b={y} color="var(--muted)" width={1.2} dash="2 4" />
            <Label at={[y[0], y[1] + 0.15]} color="var(--link-2)">y</Label>
            <Handle at={y} onMove={setY} label="Vector y" color="var(--link-2)" step={0.1} snap={0.05} />
          </>
        )}
        <g {...(xL.props as React.SVGProps<SVGGElement>)}>
          <Seg a={[0, 0]} b={x} color="var(--link-4)" width={xL.on ? 5 : 2.5} link="x" />
        </g>
        <Label at={[x[0], x[1] + 0.15]} color="var(--link-4)">x</Label>
        <Handle at={x} onMove={setX} onEnd={() => announce(desc)} label="Point x" color="var(--link-4)" step={0.1} snap={0.05} />
      </Stage>
      <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-3">
        <Slider label="p" value={Math.min(p, 10)} min={1} max={10} step={0.1} onChange={setP} format={() => pLabel(p)} color="var(--accent)" />
        <div className="flex flex-wrap gap-2" role="group" aria-label="Preset p">
          {[1, 2, INF].map((q) => (
            <Button key={q} pressed={p === q} onClick={() => setP(q)}>p = {pLabel(q)}</Button>
          ))}
        </div>
        <p className="w-full font-mono text-sm" aria-live="polite">
          <span style={{ color: "var(--link-1)" }}>‖x‖₁ = {fmt(lpNorm(x, 1), 3)}</span>
          <span className="text-muted"> · </span>
          <span style={{ color: "var(--link-2)" }}>‖x‖₂ = {fmt(lpNorm(x, 2), 3)}</span>
          <span className="text-muted"> · </span>
          <span style={{ color: "var(--link-3)" }}>‖x‖∞ = {fmt(lpNorm(x, Infinity), 3)}</span>
          <span className="text-muted"> · </span>
          <span style={{ color: "var(--accent)" }}>‖x‖ₚ = {fmt(np, 3)} (p = {pLabel(p)})</span>
          <span className={np <= 1 + 1e-9 ? "text-ok" : "text-bad"}> {np <= 1 + 1e-9 ? "inside" : "outside"}</span>
          <br />
          <span className="text-muted">ball area {fmt(ballArea(P), 3)}</span>
          {para && (
            <span className={Math.abs(gap) < 1e-6 ? "text-ok" : "text-bad"}>
              {" "}· parallelogram law: ‖x+y‖² + ‖x−y‖² − 2‖x‖² − 2‖y‖² = {fmt(gap, 3)}
            </span>
          )}
        </p>
      </div>
      <p className="sr-only">{desc}</p>
    </>
  );
}

const W = 400, H = 220, PAD = 26;
const sx = (t: number, a: number, b: number) => PAD + ((t - a) / (b - a)) * (W - 2 * PAD);
const sy = (v: number, lo: number, hi: number) => H - PAD - ((v - lo) / (hi - lo)) * (H - 2 * PAD);
const curve = (f: (t: number) => number, a: number, b: number, lo: number, hi: number, n = 400) =>
  Array.from({ length: n + 1 }, (_, i) => { const t = a + ((b - a) * i) / n; return `${i ? "L" : "M"}${sx(t, a, b).toFixed(1)},${sy(Math.max(lo, Math.min(hi, f(t))), lo, hi).toFixed(1)}`; }).join("");

function Cauchy({ n0, m0, task }: { n0: number; m0: number; task?: NormBallsProps["task"] }) {
  const [n, setN] = useState(n0);
  const [m, setM] = useState(m0);
  const fn = ramp(n), fm = ramp(m);
  const d2 = rampDistL2(n, m), dS = rampDistSup(n, m);
  const nL = useLink("fn"), mL = useLink("fm"), dL = useLink("diff");
  // the dist2 task compares neighbours f_n, f_2n (else n = m would give 0 for free)
  const value = task?.on === "distSup" ? dS : task?.on === "n" ? n : task?.on === "dist2" && m !== 2 * n ? Infinity : d2;
  const done = useTask(task, value);
  const area = (() => {
    const pts = Array.from({ length: 401 }, (_, i) => i / 400);
    return `M${pts.map((t) => `${sx(t, 0, 1)},${sy(fn(t), -0.15, 1.15)}`).join("L")}L${pts.reverse().map((t) => `${sx(t, 0, 1)},${sy(fm(t), -0.15, 1.15)}`).join("L")}Z`;
  })();
  const desc = `Ramps f_${n} and f_${m}: L² distance ${fmt(d2, 4)}, sup distance ${fmt(dS, 3)}.`;
  return (
    <>
      <TaskBanner task={task} done={done} />
      <svg viewBox={`0 0 ${W} ${H}`} className="mx-auto block w-full max-w-xl" role="img" aria-label={desc}>
        <line x1={PAD} x2={W - PAD} y1={sy(0, -0.15, 1.15)} y2={sy(0, -0.15, 1.15)} stroke="var(--line)" />
        <line x1={PAD} x2={W - PAD} y1={sy(1, -0.15, 1.15)} y2={sy(1, -0.15, 1.15)} stroke="var(--line)" strokeDasharray="2 4" />
        {[0, 0.5, 1].map((t) => <text key={t} x={sx(t, 0, 1)} y={H - 8} fontSize={13} textAnchor="middle" fill="var(--muted)" className="font-mono">{t}</text>)}
        <path d={area} fill="var(--accent)" fillOpacity={dL.on ? 0.55 : 0.3} {...(dL.props as React.SVGProps<SVGPathElement>)} data-link-el="diff" />
        <path d={`M${sx(0, 0, 1)},${sy(0, -0.15, 1.15)}H${sx(0.5, 0, 1)}M${sx(0.5, 0, 1)},${sy(1, -0.15, 1.15)}H${sx(1, 0, 1)}`} stroke="var(--ink)" strokeWidth={1.5} strokeDasharray="4 4" fill="none" />
        <text x={PAD} y={14} fontSize={13} fill="var(--muted)" className="font-mono">dashed: the limit, a jump (not continuous)</text>
        <path d={curve(fn, 0, 1, -0.15, 1.15)} fill="none" stroke="var(--link-1)" strokeWidth={nL.on ? 5 : 2.5} {...(nL.props as React.SVGProps<SVGPathElement>)} data-link-el="fn" />
        <path d={curve(fm, 0, 1, -0.15, 1.15)} fill="none" stroke="var(--link-2)" strokeWidth={mL.on ? 5 : 2.5} {...(mL.props as React.SVGProps<SVGPathElement>)} data-link-el="fm" />
      </svg>
      <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-3">
        <Slider label="n" value={n} min={1} max={60} step={1} onChange={setN} color="var(--link-1)" />
        <Slider label="m" value={m} min={1} max={120} step={1} onChange={setM} color="var(--link-2)" />
        {!task && <Button onClick={() => { setN(30); setM(60); }}>n = 30, m = 60</Button>}
        <p className="w-full font-mono text-sm" aria-live="polite">
          <span style={{ color: "var(--accent)" }}>‖fₙ − fₘ‖₂ = {fmt(d2, 4)}</span>
          <span className="text-muted"> · </span>
          <span style={{ color: "var(--link-4)" }}>‖fₙ − fₘ‖∞ = {fmt(dS, 3)}</span>
          {task?.on === "dist2" && m !== 2 * n && <span className="text-muted"> · set m = 2n = {2 * n}</span>}
        </p>
      </div>
    </>
  );
}

function Fourier({ w0, N0, task }: { w0: WaveName; N0: number; task?: NormBallsProps["task"] }) {
  const [w, setW] = useState<WaveName>(w0);
  const [N, setN] = useState(N0);
  const c = useMemo(() => waveCoeffs(w, 40), [w]);
  const f = useMemo(() => wave(w), [w]);
  const S = useMemo(() => partialSum(c, N), [c, N]);
  const err = Math.sqrt(fourierErrorSq(w, N));
  const fL = useLink("f"), sL = useLink("SN"), cL = useLink("coef"), eL = useLink("error");
  const value = task?.on === "N" ? N : err;
  const done = useTask(task, value);
  const coefs = Array.from({ length: 16 }, (_, k) => (k === 0 ? 0 : Math.hypot(c.a[k], c.b[k])));
  const desc = `${w} wave with ${N} Fourier terms: L² error ${fmt(err, 3)} out of ‖f‖ = ${fmt(Math.sqrt(waveNormSq(w)), 3)}.`;
  const a = -Math.PI, b = Math.PI;
  return (
    <>
      <TaskBanner task={task} done={done} />
      <svg viewBox={`0 0 ${W} ${H}`} className="mx-auto block w-full max-w-xl" role="img" aria-label={desc}>
        <line x1={PAD} x2={W - PAD} y1={sy(0, -1.4, 1.4)} y2={sy(0, -1.4, 1.4)} stroke="var(--line)" />
        {["−π", "0", "π"].map((t, i) => <text key={t} x={sx(a + i * Math.PI, a, b)} y={H - 8} fontSize={13} textAnchor="middle" fill="var(--muted)" className="font-mono">{t}</text>)}
        <path d={curve(f, a + 1e-6, b - 1e-6, -1.4, 1.4)} fill="none" stroke="var(--link-1)" strokeWidth={fL.on ? 5 : 2.2} {...(fL.props as React.SVGProps<SVGPathElement>)} data-link-el="f" />
        <path d={curve(S, a, b, -1.4, 1.4, 600)} fill="none" stroke="var(--accent)" strokeWidth={sL.on ? 5 : 2.5} {...(sL.props as React.SVGProps<SVGPathElement>)} data-link-el="SN" />
      </svg>
      <svg viewBox="0 0 400 93" className="mx-auto mt-1 block w-full max-w-xl" role="img" aria-label={`Coefficient sizes for k = 1 to 15; the first ${N} are used`}>
        <text x={4} y={12} fontSize={13} fill="var(--muted)" className="font-mono">|coefficient k|</text>
        {coefs.slice(1).map((v, i) => {
          const k = i + 1, hgt = Math.min(1, v / Math.max(...coefs)) * 60;
          return (
            <g key={k}>
              <rect x={20 + i * 24} y={78 - hgt} width={16} height={hgt} fill={k <= N ? "var(--link-3)" : "var(--line)"} fillOpacity={cL.on ? 1 : 0.85} {...(cL.props as React.SVGProps<SVGRectElement>)} data-link-el="coef" />
              <text x={28 + i * 24} y={88} fontSize={12} textAnchor="middle" fill="var(--muted)" className="font-mono">{k}</text>
            </g>
          );
        })}
      </svg>
      <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-3">
        <div className="flex flex-wrap gap-2" role="group" aria-label="Function">
          {(["square", "sawtooth", "triangle"] as WaveName[]).map((k) => (
            <Button key={k} pressed={w === k} onClick={() => setW(k)}>{k}</Button>
          ))}
        </div>
        <Slider label="terms N" value={N} min={0} max={40} step={1} onChange={setN} color="var(--accent)" />
        <p className="w-full font-mono text-sm" aria-live="polite">
          <span style={{ color: "var(--link-4)" }} {...(eL.props as React.HTMLAttributes<HTMLSpanElement>)}>‖f − S_N f‖₂ = {fmt(err, 4)}</span>
          <span className="text-muted"> · ‖f‖₂ = {fmt(Math.sqrt(waveNormSq(w)), 4)}</span>
        </p>
      </div>
    </>
  );
}

export const demo: NormBallsProps = { modes: true, parallelogram: true };
