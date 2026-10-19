"use client";
// @visual view
// @height 760
import { useMemo, useRef, useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { ComplexStage, HaloText, ZHandle, boxScale, fmtC, type Box } from "./kit";
import { c, type Complex } from "@/lib/math/complex";
import { cabs, csub, correctedPartialSum, criticalZeros, dirichletPartialSums, eulerProducts, hardyZ, zeta } from "@/lib/math/complexfn";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { useMinFont } from "../analysis/useMinFont";

type Mode = "line" | "strip" | "sums";
const PW = 600;
const PH = 250;

export type ZetaStripProps = {
  /** "line": Z(t) along the critical line with its zeros; "strip": domain colouring of ζ in the critical strip; "sums": partial sums and Euler products at a point s. */
  mode?: Mode;
  /** Height of the window along the critical line (default 50; max 60). */
  T?: number;
  /** Starting t (Im s) of the probe. */
  t?: number;
  /** Starting σ (Re s) for "strip" and "sums". */
  sigma?: number;
  /** Number of terms N for "sums" (default 60). */
  N?: number;
  /** Show the mode buttons (default true). */
  switchable?: boolean;
  title?: string;
  /** `on`: "t" (probe height), "abs" (|ζ(s)| at the probe), "sigma", "N", "zerosBelow" (zeros with 0 < γ ≤ t). */
  task?: TaskSpec & { on?: "t" | "abs" | "sigma" | "N" | "zerosBelow" };
};

/**
 * The Riemann zeta function ζ(s) — computed by Euler–Maclaurin summation (accurate to ~1e-10 here).
 * "line": Hardy's Z(t) = e^{iθ(t)} ζ(½+it), a real function with |Z(t)| = |ζ(½+it)|, plotted for
 * 0 ≤ t ≤ T; its sign changes are the nontrivial zeros ½ + iγ (γ = 14.1347, 21.0220, 25.0109, …).
 * Beside it, the path of ζ(½+iτ) in the plane for τ ≤ t: it passes through 0 at every zero.
 * "strip": domain colouring of ζ with Im s across and Re s up (black dots = zeros on the orange
 * critical line Re s = ½, white blow-up at the pole s = 1; the strip 0 < Re s < 1 is dashed).
 * "sums": at s = σ + it, the partial sums Σ_{n≤N} n^{−s} (blue) and the Euler products
 * Π_{p≤N} (1 − p^{−s})^{−1} (yellow) next to the true ζ(s) (orange). For σ > 1 both close in on
 * ζ(s); for σ ≤ 1 they wander off, while the corrected sum S_N − N^{1−s}/(1−s) (green) still
 * converges for σ > 0.
 * Links: "crit" (5) the critical line / Z(t) curve, "zero" (2) zeros, "pole" (4) the pole at 1,
 * "sum" (1) partial sums, "prod" (3) Euler products.
 */
export function ZetaStrip({ mode: m0 = "line", T: T0 = 50, t: t0 = 14.1, sigma: sig0 = 0.5, N: N0 = 60, switchable = true, title = "The Riemann zeta function", task }: ZetaStripProps) {
  const T = Math.min(60, Math.max(10, T0));
  const [mode, setMode] = useState<Mode>(m0);
  const [t, setT] = useState(t0);
  const [sigma, setSigma] = useState(sig0);
  const [N, setN] = useState(N0);
  const announce = useAnnounce();
  const zeros = useMemo(() => criticalZeros(T), [T]);
  const s = c(mode === "line" ? 0.5 : sigma, t);
  const z = zeta(s);
  const below = zeros.filter((g) => g <= t + 1e-9).length;
  const value = task?.on === "t" ? t : task?.on === "sigma" ? sigma : task?.on === "N" ? N : task?.on === "zerosBelow" ? below : cabs(z);
  const done = useTask(task, value);
  const near = zeros.find((g) => Math.abs(g - t) < 0.08);

  const setTt = (v: number) => {
    const nv = Math.max(0, Math.min(T, v));
    setT(nv);
    const g = zeros.find((q) => Math.abs(q - nv) < 0.05);
    if (g) announce(`Zero: ζ(½ + ${fmt(g, 4)}i) = 0`);
  };

  return (
    <Frame
      title={title}
      desc={`Mode ${mode}. s = ${fmtC(s)}, ζ(s) = ${fmtC(z, 4)}, |ζ(s)| = ${fmt(cabs(z), 4)}. Zeros on the critical line up to t = ${T}: ${zeros.map((g) => fmt(g, 3)).join(", ")}.`}
      controls={
        <>
          {switchable && (
            <div className="flex w-full flex-wrap gap-2" role="group" aria-label="View">
              <Button onClick={() => setMode("line")} pressed={mode === "line"}>Critical line</Button>
              <Button onClick={() => setMode("strip")} pressed={mode === "strip"}>Critical strip</Button>
              <Button onClick={() => setMode("sums")} pressed={mode === "sums"}>Sums & products</Button>
            </div>
          )}
          <Slider label="t = Im s" value={Number(t.toFixed(3))} min={0} max={T} step={0.005} onChange={setTt} format={(v) => fmt(v, 3)} color="var(--accent)" />
          {mode !== "line" && <Slider label="σ = Re s" value={sigma} min={mode === "sums" ? 0.1 : -2} max={mode === "sums" ? 2.5 : 3} step={0.01} onChange={setSigma} format={(v) => fmt(v, 2)} color="var(--link-1)" />}
          {mode === "sums" && <Slider label="N" value={N} min={1} max={400} step={1} onChange={setN} color="var(--link-1)" />}
          <p className="w-full font-mono text-sm tabular-nums" aria-live="polite">
            ζ({fmtC(s, 3)}) = {fmtC(z, 4)} <span className="text-muted">· |ζ| = {fmt(cabs(z), 4)}</span>
            {mode === "line" && near !== undefined && <span className="text-ok"> · zero at γ ≈ {fmt(near, 4)}</span>}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {mode === "line" && <LineView T={T} t={t} setT={setTt} zeros={zeros} />}
      {mode === "strip" && <StripView T={Math.min(T, 40)} s={s} setS={(v) => { setSigma(Math.max(-2, Math.min(3, v.re))); setTt(Math.min(40, v.im)); }} zeros={zeros} />}
      {mode === "sums" && <SumsView s={s} N={N} />}
    </Frame>
  );
}

function LineView({ T, t, setT, zeros }: { T: number; t: number; setT: (v: number) => void; zeros: number[] }) {
  const [abs, setAbs] = useState(false);
  const lk = { crit: useLink("crit"), zero: useLink("zero") };
  const [svg, fs] = useMinFont(PW, 17);
  const samples = useMemo(() => Array.from({ length: 1201 }, (_, k) => {
    const tt = (T * k) / 1200;
    return [tt, hardyZ(tt)] as const;
  }), [T]);
  const yMax = Math.max(2, Math.ceil(Math.max(...samples.map(([, v]) => Math.abs(v)))));
  const yMin = abs ? 0 : -yMax;
  const X = (v: number) => 30 + ((PW - 40) * v) / T;
  const Y = (v: number) => PH - 24 - ((PH - 40) * (v - yMin)) / (yMax - yMin);
  const d = samples.map(([tt, v], k) => `${k ? "L" : "M"}${X(tt).toFixed(1)},${Y(abs ? Math.abs(v) : v).toFixed(1)}`).join("");
  const path = useMemo(() => {
    const pts: Complex[] = [];
    for (let k = 0; k <= 400; k++) pts.push(zeta(c(0.5, (t * k) / 400)));
    return pts;
  }, [t]);
  const pb: Box = { x: [-2, 4], y: [-3, 3] };
  const S = boxScale(pb, 260, 260);
  const zt = zeta(c(0.5, t));
  const ticks = [];
  for (let k = 0; k <= T; k += 10) ticks.push(k);
  const onPtr = (e: React.PointerEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    setT((((e.clientX - r.left) / r.width) * PW - 30) * (T / (PW - 40)));
  };
  return (
    <div className="flex flex-wrap items-start justify-center gap-3">
      <figure className="min-w-0 flex-[2_1_20rem]">
        <svg
          ref={svg}
          viewBox={`0 0 ${PW} ${PH}`}
          className="w-full touch-none select-none rounded-xl border border-line"
          role="group"
          aria-label={`Graph of ${abs ? "|ζ(½+it)|" : "Hardy's Z(t)"} for t from 0 to ${T}; zeros at ${zeros.map((g) => fmt(g, 2)).join(", ")}`}
          onPointerDown={(e) => {
            e.currentTarget.setPointerCapture?.(e.pointerId);
            onPtr(e);
          }}
          onPointerMove={(e) => e.buttons && onPtr(e)}
        >
          <line x1={30} x2={PW - 10} y1={Y(0)} y2={Y(0)} stroke="var(--muted)" />
          {ticks.map((k) => (
            <g key={k}>
              <line x1={X(k)} x2={X(k)} y1={16} y2={PH - 24} stroke="var(--line)" strokeOpacity={0.6} />
              <text x={X(k)} y={PH - 6} fontSize={fs} textAnchor={X(k) > PW - 30 ? "end" : "middle"} fill="var(--muted)" className="font-mono">{k}</text>
            </g>
          ))}
          {[yMin, yMax].map((v) => (
            <text key={v} x={4} y={v === yMax ? Y(v) + fs * 0.8 : Y(v) - 4} fontSize={fs} fill="var(--muted)" className="font-mono">{fmt(v)}</text>
          ))}
          <path d={d} fill="none" stroke="var(--accent)" strokeWidth={lk.crit.on ? 3.5 : 2} {...lk.crit.props} />
          {zeros.map((g) => (
            <circle key={g} cx={X(g)} cy={Y(0)} r={(lk.zero.on ? 1.4 : 1) * Math.max(5, fs * 0.36)} fill="var(--link-2)" stroke="var(--surface)" strokeWidth={2} {...lk.zero.props} />
          ))}
          <line x1={X(t)} x2={X(t)} y1={16} y2={PH - 24} stroke="var(--ink)" strokeDasharray="4 4" />
          <g
            role="slider"
            tabIndex={0}
            aria-label="t along the critical line"
            aria-valuemin={0}
            aria-valuemax={T}
            aria-valuenow={Number(t.toFixed(3))}
            onKeyDown={(e) => {
              const st = e.shiftKey ? 0.5 : 0.01;
              if (e.key === "ArrowRight" || e.key === "ArrowUp") setT(t + st);
              else if (e.key === "ArrowLeft" || e.key === "ArrowDown") setT(t - st);
              else return;
              e.preventDefault();
            }}
            className="cursor-ew-resize outline-none"
          >
            <circle cx={X(t)} cy={Y(abs ? Math.abs(hardyZ(t)) : hardyZ(t))} r={7} fill="var(--ink)" stroke="var(--surface)" strokeWidth={2} />
          </g>
          <text x={PW - 12} y={6 + fs} fontSize={fs + 1} textAnchor="end" fill="var(--accent)">{abs ? "|ζ(½ + it)|" : "Z(t)"}</text>
          <text x={PW - 12} y={PH - 30} fontSize={fs} textAnchor="end" fill="var(--muted)">t →</text>
        </svg>
        <div className="mt-2">
          <Button onClick={() => setAbs(!abs)} pressed={abs}>Show |ζ| instead of Z</Button>
        </div>
      </figure>
      <figure className="w-full max-w-[260px] shrink-0">
        <svg viewBox="0 0 260 260" className="w-full rounded-xl border border-line" role="img" aria-label={`Path of ζ(½ + iτ) for τ from 0 to ${fmt(t, 2)}; now at ${fmtC(zt, 3)}`}>
          <line x1={0} x2={260} y1={S.Y(0)} y2={S.Y(0)} stroke="var(--muted)" strokeOpacity={0.6} />
          <line y1={0} y2={260} x1={S.X(0)} x2={S.X(0)} stroke="var(--muted)" strokeOpacity={0.6} />
          <path d={path.map((p, k) => `${k ? "L" : "M"}${S.X(p.re).toFixed(1)},${S.Y(p.im).toFixed(1)}`).join("")} fill="none" stroke="var(--accent)" strokeWidth={1.6} />
          <circle cx={S.X(0)} cy={S.Y(0)} r={4} fill="var(--link-2)" />
          <circle cx={S.X(zt.re)} cy={S.Y(zt.im)} r={6} fill="var(--ink)" stroke="var(--surface)" strokeWidth={2} />
          <text x={6} y={18} fontSize={17} fill="var(--muted)">ζ(½ + iτ), τ ≤ t</text>
        </svg>
      </figure>
    </div>
  );
}

function StripView({ T, s, setS, zeros }: { T: number; s: Complex; setS: (v: Complex) => void; zeros: number[] }) {
  const lk = { crit: useLink("crit"), zero: useLink("zero"), pole: useLink("pole") };
  const [svgRef, fs] = useMinFont(PW, 17);
  // horizontal axis = t = Im s, vertical axis = σ = Re s
  const box: Box = { x: [0, T], y: [-2, 3] };
  const H = 380;
  const S = boxScale(box, PW, H);
  const f = useMemo(() => (w: Complex) => zeta(c(w.im, w.re)), []);
  const drag = useRef(false);
  const toS = (e: React.PointerEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const w = S.toZ(((e.clientX - r.left) / r.width) * PW, ((e.clientY - r.top) / r.height) * H);
    return c(w.im, w.re);
  };
  return (
    <ComplexStage
      f={f}
      box={box}
      W={PW}
      H={H}
      res={300}
      maxWidth={760}
      svgRef={svgRef}
      label="Domain colouring of ζ(s): Im s runs left to right from 0, Re s runs bottom to top from −2 to 3. Drag the probe or use arrow keys."
      onPointerDown={(e) => {
        drag.current = true;
        e.currentTarget.setPointerCapture?.(e.pointerId);
        setS(toS(e));
      }}
      onPointerMove={(e) => drag.current && e.buttons && setS(toS(e))}
      onPointerUp={() => (drag.current = false)}
    >
      {[0, 1].map((v) => (
        <line key={v} x1={0} x2={PW} y1={S.Y(v)} y2={S.Y(v)} stroke="var(--ink)" strokeDasharray="6 5" strokeWidth={1.5} />
      ))}
      <line x1={0} x2={PW} y1={S.Y(0.5)} y2={S.Y(0.5)} stroke="var(--accent)" strokeWidth={lk.crit.on ? 4 : 2} {...lk.crit.props} />
      {zeros.filter((g) => g <= T).map((g) => (
        <circle key={g} cx={S.X(g)} cy={S.Y(0.5)} r={lk.zero.on ? 8 : 6} fill="none" stroke="var(--link-2)" strokeWidth={2.5} {...lk.zero.props} />
      ))}
      <g {...lk.pole.props}>
        <circle cx={S.X(0) + 4} cy={S.Y(1)} r={lk.pole.on ? 9 : 6} fill="none" stroke="var(--link-4)" strokeWidth={3} />
      </g>
      <HaloText x={8} y={S.Y(1) - 8} fontSize={fs}>Re s = 1 (pole at s = 1)</HaloText>
      <HaloText x={PW - 8} y={S.Y(0.5) - 8} fontSize={fs} textAnchor="end">critical line Re s = ½</HaloText>
      <HaloText x={PW - 8} y={H - 8} fontSize={fs} textAnchor="end">{`Im s → ${T}`}</HaloText>
      <ZHandle at={c(s.im, s.re)} X={S.X} Y={S.Y} label="Probe s (left/right = Im s, up/down = Re s)" r={7} step={0.1} onMove={(w) => setS(c(w.im, w.re))} onDragStart={() => (drag.current = true)} />
    </ComplexStage>
  );
}

function SumsView({ s, N }: { s: Complex; N: number }) {
  const [corrected, setCorrected] = useState(false);
  const lk = { sum: useLink("sum"), prod: useLink("prod"), crit: useLink("crit") };
  const z = zeta(s);
  const sums = useMemo(() => dirichletPartialSums(s, N), [s.re, s.im, N]); // eslint-disable-line react-hooks/exhaustive-deps
  const prods = useMemo(() => eulerProducts(s, Math.max(2, N)).map((e) => e.value), [s.re, s.im, N]); // eslint-disable-line react-hooks/exhaustive-deps
  const corr = useMemo(() => (corrected && s.re < 1 ? Array.from({ length: Math.min(N, 200) }, (_, k) => correctedPartialSum(s, k + 1)) : []), [corrected, s.re, s.im, N]); // eslint-disable-line react-hooks/exhaustive-deps
  // s = 1 is the pole: ζ is infinite there, so centre the view on the partial sums instead
  const pole = !Number.isFinite(z.re) || !Number.isFinite(z.im);
  const ctr = pole ? sums[sums.length - 1] : z;
  // fit the view to the paths (capped: for σ ≤ 1 they wander off)
  const far = Math.max(...sums.map((p) => cabs(csub(p, ctr))), ...prods.map((p) => cabs(csub(p, ctr))), ...corr.map((p) => cabs(csub(p, ctr))));
  const R = Math.min(8, Math.max(0.4, 1.1 * (Number.isFinite(far) ? far : 8)));
  const box: Box = { x: [ctr.re - R, ctr.re + R], y: [ctr.im - R, ctr.im + R] };
  const S = boxScale(box, 360, 360);
  const pl = (pts: Complex[]) => pts.filter((p) => cabs(p) < 1e3).map((p, k) => `${k ? "L" : "M"}${S.X(p.re).toFixed(1)},${S.Y(p.im).toFixed(1)}`).join("");
  const last = sums[sums.length - 1];
  const lastP = prods[prods.length - 1];
  return (
    <div className="flex flex-wrap items-start justify-center gap-4">
      <svg viewBox="0 0 360 360" className="w-full max-w-[400px] rounded-xl border border-line" role="img" aria-label={`Partial sums and Euler products at s = ${fmtC(s, 2)}; ζ(s) = ${fmtC(z, 3)}; S_N = ${fmtC(last, 3)}`}>
        <defs>
          <clipPath id="zs-clip">
            <rect width={360} height={360} />
          </clipPath>
        </defs>
        <g clipPath="url(#zs-clip)">
          {box.y[0] < 0 && box.y[1] > 0 && <line x1={0} x2={360} y1={S.Y(0)} y2={S.Y(0)} stroke="var(--muted)" strokeOpacity={0.5} />}
          {box.x[0] < 0 && box.x[1] > 0 && <line y1={0} y2={360} x1={S.X(0)} x2={S.X(0)} stroke="var(--muted)" strokeOpacity={0.5} />}
          <path d={pl(sums)} fill="none" stroke="var(--link-1)" strokeWidth={lk.sum.on ? 3 : 1.6} {...lk.sum.props} />
          <path d={pl(prods)} fill="none" stroke="var(--link-3)" strokeWidth={lk.prod.on ? 3 : 1.6} {...lk.prod.props} />
          {corr.length > 0 && <path d={pl(corr)} fill="none" stroke="var(--link-2)" strokeWidth={1.8} />}
          <circle cx={S.X(last.re)} cy={S.Y(last.im)} r={5} fill="var(--link-1)" />
          <circle cx={S.X(lastP.re)} cy={S.Y(lastP.im)} r={5} fill="var(--link-3)" />
          {!pole && <circle cx={S.X(z.re)} cy={S.Y(z.im)} r={7} fill="none" stroke="var(--accent)" strokeWidth={3} {...lk.crit.props} />}
        </g>
        <text x={8} y={20} fontSize={17} fill="var(--accent)">○ ζ(s)</text>
      </svg>
      <dl className="min-w-0 flex-1 basis-56 space-y-1 font-mono text-sm tabular-nums">
        <dt className="text-muted">Σ n^(−s), n ≤ {N}</dt>
        <dd style={{ color: "var(--link-1)" }}>{fmtC(last, 4)}</dd>
        <dt className="text-muted">Π (1 − p^(−s))⁻¹, p ≤ {N}</dt>
        <dd style={{ color: "var(--link-3)" }}>{fmtC(lastP, 4)}</dd>
        <dt className="text-muted">ζ(s) (true value)</dt>
        <dd className="text-accent">{fmtC(z, 4)}</dd>
        <dd className="pt-1 font-sans text-muted">{pole ? "s = 1 is the pole: ζ is infinite here, and the sum grows without bound." : s.re > 1 ? "Re s > 1: both close in on ζ(s)." : "Re s ≤ 1: the plain sum and product do not converge here."}</dd>
        {s.re < 1 && (
          <dd>
            <Button onClick={() => setCorrected(!corrected)} pressed={corrected}>
              Corrected sum Sₙ − N^(1−s)/(1−s)
            </Button>
          </dd>
        )}
      </dl>
    </div>
  );
}

export const demo: ZetaStripProps = {};
