"use client";
// @visual view
// @height 760
import { useId, useMemo, useRef, useState } from "react";
import { Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { polyD, svgXY, useSvgUnits } from "./kit";
import { expST, poleResponse, poleStability } from "@/lib/math/fourier";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type LaplaceSpiralsProps = {
  /** Starting pole s = σ + iω as [σ, ω]. Default [−0.3, 3]. Its mirror σ − iω is added automatically. */
  s?: [number, number];
  /** Seconds of time shown (default 8). */
  tMax?: number;
  /** Start the time sweep (default true). */
  autoplay?: boolean;
  title?: string;
  /** on: "sigma" (real part σ), "omega" (imaginary part ω), "stable" (1 when σ < 0, else 0), "halfLife" (seconds for e^{σt} to halve; ∞ if σ ≥ 0). */
  task?: TaskSpec & { on?: "sigma" | "omega" | "stable" | "halfLife" };
};

const SIG: [number, number] = [-2, 1];
const OM: [number, number] = [-7, 7];

/**
 * LaplaceSpirals — e^{st} for a complex number s = σ + iω. Drag the pole in the s-plane (left):
 * σ (horizontal) sets growth or decay, ω (vertical) sets how fast it turns. The middle panel draws
 * e^{st} as a spiral (shrinking if σ < 0, a circle if σ = 0, growing if σ > 0); the strip below is its
 * shadow on the real axis, the impulse response h(t) = e^{σt}cos ωt, whose Laplace transform has
 * its poles exactly at σ ± iω. The pole handle is keyboard-operable (←/→ σ, ↑/↓ ω).
 * Links: "sigma" (1 blue, σ and the e^{σt} envelope), "omega" (2 green, ω and the turning),
 * "spiral" (5 accent, e^{st}), "pole" (4 pink, the poles in the s-plane).
 */
export function LaplaceSpirals({ s: s0 = [-0.3, 3], tMax = 8, autoplay = true, title = "Spirals in the s-plane", task }: LaplaceSpiralsProps) {
  const announce = useAnnounce();
  const uid = useId();
  const [s, setS] = useState<[number, number]>(s0);
  const [t, setT] = useState(autoplay ? 0 : tMax);
  const [playing, setPlaying] = useState(autoplay);
  const dragging = useRef(false);
  const plane = useRef<SVGSVGElement>(null);
  const strip = useRef<SVGSVGElement>(null);
  const fs = Math.max(16, 12 * useSvgUnits(strip)); // strip labels stay ≥ 12 px on phones
  const lSig = useLink("sigma");
  const lOm = useLink("omega");
  const lSp = useLink("spiral");
  const lPole = useLink("pole");
  const [sigma, omega] = s;

  useRaf(playing, (dt) => setT((v) => (v + dt * 1.2 > tMax ? 0 : v + dt * 1.2)));

  // s-plane geometry (300×300)
  const P = 300;
  const sx = (v: number) => 20 + ((v - SIG[0]) / (SIG[1] - SIG[0])) * (P - 40);
  const sy = (v: number) => P - 20 - ((v - OM[0]) / (OM[1] - OM[0])) * (P - 40);
  const inv = (px: number, py: number): [number, number] => {
    const a = SIG[0] + ((px - 20) / (P - 40)) * (SIG[1] - SIG[0]);
    const b = OM[0] + ((P - 20 - py) / (P - 40)) * (OM[1] - OM[0]);
    return [Math.round(Math.max(SIG[0], Math.min(SIG[1], a)) * 20) / 20, Math.round(Math.max(0, Math.min(OM[1], Math.abs(b))) * 10) / 10];
  };
  const say = (v: [number, number]) => announce(`s = ${fmt(v[0])} ${v[1] >= 0 ? "+" : "−"} ${fmt(Math.abs(v[1]))}i: the spiral ${poleStability(v[0])}.`);

  // spiral (300×300), radius 1 → 70 px, clipped
  const SR = 70;
  const spiral = useMemo(() => {
    const pts: [number, number][] = [];
    const n = 900;
    for (let i = 0; i <= n; i++) {
      const tt = (i / n) * tMax;
      const [x, y] = expST(sigma, omega, tt);
      const r = Math.hypot(x, y);
      const k = r > 3 ? 3 / r : 1;
      pts.push([150 + SR * x * k, 150 - SR * y * k]);
      if (r > 3) break;
    }
    return pts;
  }, [sigma, omega, tMax]);
  const upto = Math.min(spiral.length, Math.floor((t / tMax) * 900) + 1);
  const [zx, zy] = expST(sigma, omega, t);

  // response strip (800×170)
  const RW = 800;
  const RH = 170;
  const hMax = Math.max(1.05, Math.min(3, Math.exp(Math.max(0, sigma) * tMax)));
  const rx = (tt: number) => 30 + (tt / tMax) * (RW - 50);
  const ry = (v: number) => RH / 2 - (Math.max(-hMax, Math.min(hMax, v)) / hMax) * (RH / 2 - 14);
  const resp = useMemo(() => {
    const h: [number, number][] = [];
    const e1: [number, number][] = [];
    const e2: [number, number][] = [];
    for (let i = 0; i <= 600; i++) {
      const tt = (i / 600) * tMax;
      h.push([rx(tt), ry(poleResponse(sigma, omega, tt))]);
      e1.push([rx(tt), ry(Math.exp(sigma * tt))]);
      e2.push([rx(tt), ry(-Math.exp(sigma * tt))]);
    }
    return { h, e1: polyD(e1), e2: polyD(e2) };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sigma, omega, tMax, hMax]);

  const halfLife = sigma < 0 ? Math.LN2 / -sigma : Infinity;
  const fate = poleStability(sigma);
  const status = `s = ${fmt(sigma)} ± ${fmt(omega)}i. The spiral ${fate}${sigma < 0 ? `, halving every ${fmt(halfLife, 2)} s` : ""}, turning ${fmt(omega / (2 * Math.PI), 2)} times per second.`;
  const value = !task ? NaN : task.on === "omega" ? omega : task.on === "stable" ? (sigma < 0 ? 1 : 0) : task.on === "halfLife" ? halfLife : sigma;
  const done = useTask(task, value);

  const move = (e: React.PointerEvent) => {
    const [px, py] = svgXY(plane.current!, e);
    const v = inv(px, py);
    setS(v);
    return v;
  };
  const key = (e: React.KeyboardEvent) => {
    const big = e.shiftKey ? 5 : 1;
    const d: Record<string, [number, number]> = { ArrowLeft: [-0.05 * big, 0], ArrowRight: [0.05 * big, 0], ArrowUp: [0, 0.1 * big], ArrowDown: [0, -0.1 * big] };
    const dv = d[e.key];
    if (!dv) return;
    e.preventDefault();
    const v: [number, number] = [Math.round(Math.max(SIG[0], Math.min(SIG[1], sigma + dv[0])) * 100) / 100, Math.round(Math.max(0, Math.min(OM[1], omega + dv[1])) * 100) / 100];
    setS(v);
    say(v);
  };
  const fateColor = sigma < -1e-9 ? "var(--ok)" : sigma > 1e-9 ? "var(--bad)" : "var(--link-3)";

  return (
    <Frame
      title={title}
      desc={status}
      controls={
        <>
          <Slider label="σ" value={sigma} min={SIG[0]} max={SIG[1]} step={0.05} onChange={(v) => setS([v, omega])} format={(v) => fmt(v)} color="var(--link-1)" />
          <Slider label="ω" value={omega} min={0} max={OM[1]} step={0.1} onChange={(v) => setS([sigma, v])} format={(v) => fmt(v)} color="var(--link-2)" />
          <PlayButton
            playing={playing}
            onToggle={() => {
              if (!playing && t >= tMax - 0.01) setT(0);
              setPlaying(!playing);
            }}
          />
          <p className="w-full font-mono text-sm tabular-nums" aria-live="polite">
            <span style={{ color: "var(--accent)" }}>
              s = <span style={{ color: "var(--link-1)" }}>{fmt(sigma)}</span> ± <span style={{ color: "var(--link-2)" }}>{fmt(omega)}</span>i
            </span>
            <span style={{ color: fateColor }}>
              {"  "}→ {fate}
              {sigma < 0 && ` (half-life ${fmt(halfLife, 2)} s)`}
            </span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <svg
          ref={plane}
          viewBox={`0 0 ${P} ${P}`}
          className="w-full touch-none select-none"
          style={{ maxHeight: 340 }}
          role="group"
          aria-label="s-plane: drag the pole"
          onPointerDown={(e) => {
            dragging.current = true;
            (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
            move(e);
          }}
          onPointerMove={(e) => dragging.current && move(e)}
          onPointerUp={(e) => {
            if (dragging.current) say(move(e));
            dragging.current = false;
          }}
        >
          <rect x={20} y={20} width={sx(0) - 20} height={P - 40} fill="var(--ok)" opacity={0.08} />
          <rect x={sx(0)} y={20} width={P - 20 - sx(0)} height={P - 40} fill="var(--bad)" opacity={0.08} />
          <text x={26} y={36} fontSize={12} fill="var(--ok)">
            decay
          </text>
          <text x={P - 24} y={36} fontSize={12} textAnchor="end" fill="var(--bad)">
            grow
          </text>
          <line x1={20} x2={P - 20} y1={sy(0)} y2={sy(0)} stroke="var(--line)" />
          <line x1={sx(0)} x2={sx(0)} y1={20} y2={P - 20} stroke="var(--muted)" />
          <text x={P - 22} y={sy(0) - 6} fontSize={12} textAnchor="end" fill="var(--muted)">
            σ
          </text>
          <text x={sx(0) + 6} y={30} fontSize={12} fill="var(--muted)">
            iω
          </text>
          {[-2, -1, 1].map((v) => (
            <text key={v} x={sx(v)} y={sy(0) + 15} fontSize={11} textAnchor="middle" fill="var(--muted)">
              {v < 0 ? `−${-v}` : v}
            </text>
          ))}
          <line x1={sx(sigma)} x2={sx(sigma)} y1={sy(omega)} y2={sy(-omega)} stroke="var(--link-4)" strokeDasharray="3 4" opacity={0.6} />
          <g {...lPole.props}>
            {[1, -1].map((k) => (
              <g key={k} transform={`translate(${sx(sigma)},${sy(k * omega)})`} opacity={k === 1 ? 1 : 0.6}>
                <line x1={-8} y1={-8} x2={8} y2={8} stroke="var(--link-4)" strokeWidth={lPole.on ? 5 : 3} />
                <line x1={-8} y1={8} x2={8} y2={-8} stroke="var(--link-4)" strokeWidth={lPole.on ? 5 : 3} />
              </g>
            ))}
          </g>
          <g
            role="slider"
            tabIndex={0}
            aria-label="Pole s = σ + iω (left/right: σ, up/down: ω)"
            aria-valuemin={SIG[0]}
            aria-valuemax={SIG[1]}
            aria-valuenow={sigma}
            aria-valuetext={`σ ${fmt(sigma)}, ω ${fmt(omega)}`}
            onKeyDown={key}
            className="cursor-grab outline-none [&:focus-visible>circle]:stroke-[var(--accent)]"
          >
            <circle cx={sx(sigma)} cy={sy(omega)} r={16} fill="transparent" stroke="var(--link-4)" strokeOpacity={0.5} strokeWidth={2} />
          </g>
        </svg>
        <svg viewBox="0 0 300 300" className="w-full" style={{ maxHeight: 340 }} role="img" aria-label={status}>
          <defs>
            <clipPath id={`${uid}-c`}>
              <rect x={0} y={0} width={300} height={300} />
            </clipPath>
          </defs>
          <line x1={10} x2={290} y1={150} y2={150} stroke="var(--line)" />
          <line x1={150} x2={150} y1={10} y2={290} stroke="var(--line)" />
          <circle cx={150} cy={150} r={SR} fill="none" stroke="var(--muted)" strokeDasharray="3 5" opacity={0.6} />
          <text x={10} y={20} fontSize={13} fill="var(--muted)">
            e^(st) in the complex plane
          </text>
          <g clipPath={`url(#${uid}-c)`}>
            <path d={polyD(spiral)} fill="none" stroke="var(--accent)" strokeWidth={1} opacity={0.3} />
            <path d={polyD(spiral.slice(0, upto))} fill="none" stroke="var(--accent)" strokeWidth={lSp.on ? 4.5 : 2.6} {...lSp.props} />
            {Math.hypot(zx, zy) < 3 && (
              <>
                <line x1={150} y1={150} x2={150 + SR * zx} y2={150 - SR * zy} stroke="var(--ink)" strokeWidth={1.5} />
                <line x1={150 + SR * zx} y1={150 - SR * zy} x2={150 + SR * zx} y2={150} stroke="var(--link-1)" strokeDasharray="3 3" />
                <circle cx={150 + SR * zx} cy={150 - SR * zy} r={6} fill="var(--accent)" />
                <circle cx={150 + SR * zx} cy={150} r={4} fill="var(--link-1)" />
              </>
            )}
          </g>
        </svg>
      </div>
      <svg ref={strip} viewBox={`0 0 ${RW} ${RH}`} className="mt-2 w-full" role="img" aria-label={`Impulse response h(t) = e^(${fmt(sigma)}t) cos(${fmt(omega)}t): it ${fate}.`}>
        <line x1={30} x2={RW - 20} y1={RH / 2} y2={RH / 2} stroke="var(--line)" />
        <text x={34} y={fs * 0.8} fontSize={fs} fill="var(--muted)">
          h(t) = real part (shadow) of e^(st)
        </text>
        <path d={resp.e1} fill="none" stroke="var(--link-1)" strokeDasharray="5 5" strokeWidth={lSig.on ? 3.5 : 1.5} {...lSig.props} />
        <path d={resp.e2} fill="none" stroke="var(--link-1)" strokeDasharray="5 5" strokeWidth={lSig.on ? 3.5 : 1.5} />
        <path d={polyD(resp.h)} fill="none" stroke="var(--link-2)" strokeWidth={lOm.on ? 4 : 2.2} {...lOm.props} />
        <circle cx={rx(t)} cy={ry(poleResponse(sigma, omega, t))} r={5} fill="var(--link-1)" />
        {Array.from({ length: Math.floor(tMax / 2) + 1 }, (_, k) => (
          <text key={k} x={rx(2 * k)} y={RH - 2} fontSize={fs} textAnchor={k === 0 ? "start" : "middle"} fill="var(--muted)">
            {2 * k}s
          </text>
        ))}
      </svg>
    </Frame>
  );
}

export const demo: LaplaceSpiralsProps = { s: [-0.3, 3] };
