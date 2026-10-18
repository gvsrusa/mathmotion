"use client";
// @visual view
// @height 600
import { useMemo, useRef, useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { Grid, pathOf, scale, type Box } from "./plot";
import { epsilonDeltaCheck, largestDelta, limitAt, sampleSegments, type EpsDeltaResult, type Pt } from "@/lib/math/limits";
import { useExprFn } from "@/lib/math/useExpr";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLesson, useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

const NAN = () => NaN;
const W = 600;
const H = 340;

export type EpsilonDeltaGameProps = {
  /** y = f(x) in mathjs syntax (ternaries allowed for piecewise functions). */
  expr?: string;
  a?: number;
  /** The claimed limit. Defaults to the true limit; give a wrong value to watch the defender lose. */
  L?: number;
  /** Challenger's ε for each round (largest first). */
  rounds?: number[];
  /** Initial δ. */
  delta?: number;
  /** Half-width of the x-window around a at the widest view. */
  span?: number;
  title?: string;
  task?: TaskSpec & { on?: "wins" | "delta" | "epsilon" };
};

/**
 * The ε–δ game. The challenger draws a band L ± ε (orange); the defender picks a window
 * a ± δ (blue) by dragging the handle or the slider and presses Check. The defender wins if the
 * whole graph over the window (except at x = a itself) stays inside the band — the curve turns
 * green there, red where it escapes. Each win shrinks ε to the next round; the view zooms with ε.
 * Task `on`: "wins" (number of different ε values beaten), "delta" (current δ), "epsilon" (current ε).
 * Links: eps(5) the ε band, delta(1) the δ window, L(3) the line y = L, a(4) the line x = a.
 */
export function EpsilonDeltaGame({
  expr = "x^2/2 + 1",
  a = 1,
  L: Lclaim,
  rounds = [1, 0.5, 0.25, 0.1, 0.05],
  delta: delta0 = 1,
  span = 2,
  title = "The ε–δ game",
  task,
}: EpsilonDeltaGameProps) {
  const f = useExprFn(expr, {}, NAN)!;
  const ready = f !== NAN;
  const lim = useMemo(() => limitAt(f, a), [f, a]);
  const L = Lclaim ?? (lim.exists ? lim.value : Number.isFinite(lim.left) ? lim.left : 0);
  const [eps, setEps] = useState(rounds[0]);
  const [delta, setDelta] = useState(delta0);
  const [won, setWon] = useState<number[]>([]);
  const wins = won.length;
  const [result, setResult] = useState<EpsDeltaResult | null>(null);
  const [hint, setHint] = useState<number | null>(null);
  const svg = useRef<SVGSVGElement>(null);
  const announce = useAnnounce();
  const { react } = useLesson();
  const lk = { eps: useLink("eps"), delta: useLink("delta"), L: useLink("L"), a: useLink("a") };
  const done = useTask(task, task?.on === "delta" ? delta : task?.on === "epsilon" ? eps : wins);

  // view zooms in as ε shrinks (same aspect as the widest view)
  const hy = Math.min(span, Math.max(4 * eps, 0.2));
  const hx = hy;
  const box: Box = { x: [a - hx, a + hx], y: [L - hy, L + hy] };
  const S = scale(box, W, H);
  const maxD = span;

  const curve = useMemo(() => sampleSegments(f, a - hx, a + hx, 900, hy / 2, L - hy, L + hy), [f, a, hx, L, hy]);
  const inWin = useMemo(() => {
    const ok: Pt[][] = [];
    const bad: Pt[][] = [];
    const n = 500;
    let prev: Pt | null = null;
    let prevIn: boolean | null = null;
    for (let i = 1; i < n; i++) {
      const x = a - delta + (2 * delta * i) / n;
      if (Math.abs(x - a) < 1e-12) { prev = null; continue; }
      const y = f(x);
      if (!Number.isFinite(y)) { prev = null; continue; }
      const inside = Math.abs(y - L) < eps;
      const p: Pt = [x, y];
      if (prev && Math.abs(y - prev[1]) < hy / 2 && Math.sign(x - a) === Math.sign(prev[0] - a)) (inside && prevIn ? ok : bad).push([prev, p]);
      prev = p;
      prevIn = inside;
    }
    return { ok, bad };
  }, [f, a, delta, L, eps, hy]);

  const changeDelta = (d: number) => {
    setDelta(Math.min(maxD, Math.max(0.001, d)));
    setResult(null);
  };
  const changeEps = (e: number) => {
    setEps(e);
    setResult(null);
    setHint(null);
  };
  const check = () => {
    const r = epsilonDeltaCheck(f, a, L, eps, delta);
    setResult(r);
    if (r.ok) {
      setWon((w) => (w.some((e) => Math.abs(e - eps) < 1e-9) ? w : [...w, eps]));
      react("cheer", `δ = ${fmt(delta, 3)} beats ε = ${fmt(eps, 3)}!`);
      announce(`Defender wins: every x within ${fmt(delta, 3)} of ${fmt(a)} lands within ${fmt(eps, 3)} of ${fmt(L)}.`);
    } else {
      react("oops", "Something escaped the band.");
      announce(`Challenger wins: at x = ${fmt(r.worstX, 4)} the graph is ${fmt(r.worstGap, 3)} away from L.`);
    }
  };
  const next = rounds.find((r) => r < eps - 1e-12);
  const nextRound = () => next !== undefined && changeEps(next);

  const onPointer = (e: React.PointerEvent) => {
    const r = svg.current!.getBoundingClientRect();
    changeDelta(Math.abs(S.ix(((e.clientX - r.left) / r.width) * W) - a));
  };

  const xa = S.sx(a);
  const dl = S.sx(a - delta);
  const dr = S.sx(a + delta);
  const handleX = Math.min(W - 10, dr);
  const worstY = result && !result.ok ? f(result.worstX) : NaN;
  const lnorm = Number.isFinite(lim.value) && Math.abs(lim.value - L) > 1e-6;

  return (
    <Frame
      title={title}
      desc={`f(x) = ${expr}, a = ${fmt(a)}, claimed limit L = ${fmt(L)}. Challenger's ε = ${fmt(eps, 3)}; defender's δ = ${fmt(delta, 3)}. Rounds won: ${wins}.`}
      controls={
        <>
          <Slider label="ε" value={Number(Math.log10(eps).toFixed(3))} min={-2} max={Math.log10(2)} step={0.01} onChange={(v) => changeEps(10 ** v)} format={(v) => fmt(10 ** v, 3)} color="var(--accent)" />
          <Slider label="δ" value={Number(Math.log10(delta).toFixed(3))} min={-3} max={Math.log10(maxD)} step={0.005} onChange={(v) => changeDelta(10 ** v)} format={(v) => fmt(10 ** v, 3)} color="var(--link-1)" />
          <Button onClick={check}>Check δ</Button>
          {result?.ok && next !== undefined && <Button onClick={nextRound}>Next round: ε = {fmt(next, 3)}</Button>}
          <Button onClick={() => setHint(largestDelta(f, a, L, eps, maxD))} pressed={hint !== null}>
            Hint
          </Button>
          <p className="w-full text-sm" aria-live="polite">
            <span className="font-mono tabular-nums text-accent">wins: {wins}</span>
            <span className="text-muted"> · </span>
            {!ready
              ? "…"
              : result === null
                ? `Challenger: “Keep f(x) within ${fmt(eps, 3)} of ${fmt(L)}.” Pick δ, then Check.`
                : result.ok
                  ? next === undefined
                    ? "Defender wins every round you tried. Shrink ε yourself — can you ever beat δ?"
                    : "Defender wins this round! The whole window stays in the band."
                  : `Challenger wins: at x = ${fmt(result.worstX, 4)}, f(x) is ${result.worstGap === Infinity ? "infinitely far" : fmt(result.worstGap, 3)} away from L (needs < ${fmt(eps, 3)}).`}
          </p>
          {hint !== null && (
            <p className="w-full text-sm text-muted">
              {hint > 0 ? `Largest safe δ ≈ ${fmt(hint, 4)}.` : `No δ works for this ε: the graph never settles near ${fmt(L)}.`}
              {lnorm && ` (The graph actually heads to ${fmt(lim.value, 4)}.)`}
            </p>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg
        ref={svg}
        viewBox={`0 0 ${W} ${H}`}
        className="w-full touch-none select-none rounded-xl border border-line"
        role="group"
        aria-label={`ε band of half-height ${fmt(eps, 3)} around L = ${fmt(L)} and δ window of half-width ${fmt(delta, 3)} around a = ${fmt(a)}`}
        onPointerDown={(e) => {
          (e.target as Element).setPointerCapture?.(e.pointerId);
          onPointer(e);
        }}
        onPointerMove={(e) => e.buttons && onPointer(e)}
      >
        <Grid s={S} fontSize={20} />
        {/* challenger's ε band */}
        <g {...lk.eps.props}>
          <rect x={0} width={W} y={S.sy(L + eps)} height={Math.max(1, S.sy(L - eps) - S.sy(L + eps))} fill="var(--accent)" fillOpacity={lk.eps.on ? 0.3 : 0.15} />
          {[L + eps, L - eps].map((y) => (
            <line key={y} x1={0} x2={W} y1={S.sy(y)} y2={S.sy(y)} stroke="var(--accent)" strokeDasharray="6 4" strokeWidth={lk.eps.on ? 3 : 1.5} />
          ))}
          <text x={W - 6} y={S.sy(L + eps) - 5} textAnchor="end" fontSize={22} fill="var(--accent)">L + ε</text>
          <text x={W - 6} y={S.sy(L - eps) + 20} textAnchor="end" fontSize={22} fill="var(--accent)">L − ε</text>
        </g>
        <line x1={0} x2={W} y1={S.sy(L)} y2={S.sy(L)} stroke="var(--link-3)" strokeWidth={lk.L.on ? 3.5 : 1.2} {...lk.L.props} />
        {/* defender's δ window */}
        <g {...lk.delta.props}>
          <rect x={dl} width={Math.max(1, dr - dl)} y={0} height={H} fill="var(--link-1)" fillOpacity={lk.delta.on ? 0.25 : 0.12} />
          {[dl, dr].map((x, i) => (
            <line key={i} x1={x} x2={x} y1={0} y2={H} stroke="var(--link-1)" strokeWidth={lk.delta.on ? 3 : 1.5} />
          ))}
        </g>
        <line x1={xa} x2={xa} y1={0} y2={H} stroke="var(--link-4)" strokeDasharray="4 4" strokeWidth={lk.a.on ? 3.5 : 1.2} {...lk.a.props} />
        {/* the graph: grey outside the window, green/red inside */}
        <path d={pathOf(curve, S)} fill="none" stroke="var(--muted)" strokeWidth={2.5} />
        <path d={pathOf(inWin.ok, S)} fill="none" stroke="var(--ok)" strokeWidth={4.5} strokeLinecap="round" />
        <path d={pathOf(inWin.bad, S)} fill="none" stroke="var(--bad)" strokeWidth={4.5} strokeLinecap="round" />
        {Number.isFinite(lim.value) && <circle cx={xa} cy={S.sy(lim.value)} r={5.5} fill="var(--surface)" stroke="var(--ink)" strokeWidth={2} />}
        {Number.isFinite(worstY) && (
          <circle cx={S.sx(result!.worstX)} cy={Math.min(H - 8, Math.max(8, S.sy(worstY)))} r={9} fill="none" stroke="var(--bad)" strokeWidth={3} />
        )}
        <text x={W - 6} y={S.sy(L) - 6} textAnchor="end" fontSize={22} fill="var(--link-3)">L = {fmt(L, 3)}</text>
        {/* keyboard / drag handle for δ */}
        <g
          role="slider"
          tabIndex={0}
          aria-label="δ window half-width"
          aria-valuemin={0.001}
          aria-valuemax={maxD}
          aria-valuenow={Number(delta.toFixed(4))}
          aria-valuetext={`δ = ${fmt(delta, 3)}`}
          className="cursor-ew-resize"
          onKeyDown={(e) => {
            if (e.key === "ArrowRight" || e.key === "ArrowUp") changeDelta(delta * 1.1);
            else if (e.key === "ArrowLeft" || e.key === "ArrowDown") changeDelta(delta / 1.1);
            else if (e.key === "Enter") check();
            else return;
            e.preventDefault();
          }}
        >
          <rect x={handleX - 9} y={H - 34} width={18} height={28} rx={6} fill="var(--link-1)" stroke="var(--surface)" strokeWidth={2} />
          <text x={handleX} y={H - 40} textAnchor="middle" fontSize={22} fill="var(--link-1)">δ</text>
        </g>
      </svg>
    </Frame>
  );
}

export const demo: EpsilonDeltaGameProps = {};
