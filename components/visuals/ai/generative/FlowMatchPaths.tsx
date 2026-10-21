"use client";
// @visual view
// @height 700
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, Slider, fmt, useRaf } from "../../shared";
import { Choice } from "../../fourier/kit";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { makeRng } from "@/lib/math/probability";
import { flowEulerStep, integrateFlow, makeMixture, offShape, pathVelocity, straightness, type ShapeName } from "@/lib/ml/generative";
import { Readout, SHAPE_LABELS, drawArrow, drawDots, drawGrid, readPalette, shape, useThemeTick, useWorldCanvas, type View } from "./genKit";

type Mode = "vp" | "ot" | "reflow";
const MODE_IDX: Record<Mode, number> = { vp: 0, ot: 1, reflow: 2 };
const MODE_LABEL: Record<Mode, string> = { vp: "Curvy (diffusion path)", ot: "Straight pairs (flow matching)", reflow: "Reflowed (rectified)" };

export type FlowMatchPathsProps = {
  /** Data shape (default "moons"). */
  shape?: ShapeName;
  /** Shapes offered as buttons (default moons, smiley, swiss, dot). */
  shapes?: ShapeName[];
  /** Starting recipe: "vp" (variance-preserving diffusion path), "ot" (flow matching / rectified flow), "reflow". Default "ot". */
  mode?: Mode;
  /** Euler steps for the ODE (default 20). */
  steps?: number;
  /** Show the training-pair paths on start (default false). */
  pairs?: boolean;
  title?: string;
  /**
   * on: "steps" (Euler steps), "offShape" (mean distance from the last run's samples to the nearest data
   * point; ∞ before a run), "straightness" (mean path length ÷ start-to-end distance of the last run; 1 =
   * straight), "mode" (0 curvy, 1 flow matching, 2 reflowed), "runs" (finished runs).
   */
  task?: TaskSpec & { on?: "steps" | "offShape" | "straightness" | "mode" | "runs" };
};

const VIEW: View = { x0: -3, x1: 3, y0: -2.16, y1: 2.16 };
const DURATION = 1.8;

/**
 * FlowMatchPaths — flow matching and rectified flow, exact. Noise particles (blue, a standard
 * Gaussian) flow to the data (green) along the ODE dx/dτ = u(x, τ), integrated with the number of
 * Euler steps you choose. u is the exact marginal velocity for the chosen probability path:
 * "Curvy" = the variance-preserving diffusion path x_τ = sin(πτ/2)x₁ + cos(πτ/2)x₀; "Straight pairs" =
 * the flow-matching / rectified-flow path x_τ = τx₁ + (1−τ)x₀ (Lipman et al. 2023, Liu et al. 2023);
 * "Reflowed" re-pairs each noise point with where the flow sends it (one reflow), so each journey is
 * a straight line and a single Euler step lands it. "Training pairs" draws the per-pair paths the
 * model is trained on (straight lines or quarter-ellipses) — they cross, which is why the averaged
 * flow bends. "Field" shows u at the current τ. Readouts: off-shape distance, straightness (path
 * length ÷ chord), and a per-recipe scoreboard. Break it: 1 step on the first two recipes lands every
 * particle on the data's mean.
 * Links: "x0" (1 blue, noise), "x1" (2 green, data), "u" (5 accent, paths & field), "pairs" (4 pink,
 * training pairs), "tau" (3 yellow, time τ).
 */
export function FlowMatchPaths({ shape: shape0 = "moons", shapes = ["moons", "smiley", "swiss", "dot"], mode: mode0 = "ot", steps: steps0 = 20, pairs: pairs0 = false, title, task }: FlowMatchPathsProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const themeTick = useThemeTick();
  const { wrap, canvas, w: cw, h: ch, toPx, ctx, inView } = useWorldCanvas(VIEW, 0.72);
  const [src, setSrc] = useState<ShapeName>(shape0);
  const [mode, setMode] = useState<Mode>(mode0);
  const [steps, setSteps] = useState(steps0);
  const [showPairs, setShowPairs] = useState(pairs0);
  const [showField, setShowField] = useState(false);
  const [tau, setTau] = useState(0);
  const [running, setRunning] = useState(!reduced);
  const [last, setLast] = useState<{ off: number; straight: number; runs: number }>({ off: Infinity, straight: 1, runs: 0 });
  const [board, setBoard] = useState<Partial<Record<Mode, { steps: number; off: number; straight: number }>>>({});
  const lX0 = useLink("x0");
  const lX1 = useLink("x1");
  const lU = useLink("u");
  const lPairs = useLink("pairs");
  const lTau = useLink("tau");

  const P = cw < 520 ? 120 : 170;
  const data = useMemo(() => shape(src, 160), [src]);
  const mix = useMemo(() => makeMixture(data, 0.0025), [data]);
  const x0 = useMemo(() => {
    const r = makeRng(17);
    return Float64Array.from({ length: 2 * P }, () => r.normal());
  }, [P]);
  // random training pairs (noise point, data point) for the "training pairs" overlay
  const pairIdx = useMemo(() => {
    const r = makeRng(5);
    return Array.from({ length: 70 }, () => r.int(data.length));
  }, [data]);
  // reflow: pair each noise point with the end of its (fine) flow-matching ODE path
  const reflowEnd = useMemo(() => (mode === "reflow" ? integrateFlow(mix, "ot", x0, 64).xs : null), [mode, mix, x0]);

  // traj[k] = state after k steps; `next` = state after k + 1 (computed one step ahead so heads can glide)
  const sim = useRef({ traj: [] as Float64Array[], next: null as Float64Array | null, k: 0, clock: 0 });

  const restart = useCallback(() => {
    const s = sim.current;
    s.traj = [Float64Array.from(x0)];
    s.next = null;
    s.k = 0;
    s.clock = 0;
  }, [x0]);

  const computeNext = useCallback(() => {
    const s = sim.current;
    const xs = Float64Array.from(s.traj[s.traj.length - 1]);
    if (mode === "reflow" && reflowEnd) {
      const f = (s.k + 1) / steps;
      for (let i = 0; i < xs.length; i++) xs[i] = x0[i] + f * (reflowEnd[i] - x0[i]);
    } else flowEulerStep(mix, mode === "vp" ? "vp" : "ot", xs, s.k / steps, 1 / steps);
    return xs;
  }, [steps, mode, reflowEnd, mix, x0]);

  /** Commit one whole step; true when the run is over. */
  const advance = useCallback(() => {
    const s = sim.current;
    if (s.k >= steps) return true;
    s.traj.push(s.next ?? computeNext());
    s.next = null;
    s.k++;
    return s.k >= steps;
  }, [steps, computeNext]);

  const finish = useCallback(() => {
    const s = sim.current;
    const end = s.traj[s.traj.length - 1];
    const off = offShape(mix, end);
    const st = straightness(s.traj);
    setLast((l) => ({ off, straight: st, runs: l.runs + 1 }));
    setBoard((b) => ({ ...b, [mode]: { steps, off, straight: st } }));
    setTau(1);
    announce(`${MODE_LABEL[mode]} with ${steps} step${steps === 1 ? "" : "s"}: samples land ${fmt(off, 3)} from the data on average; path length is ${fmt(st, 2)} times the straight-line distance.`);
  }, [mix, mode, steps, announce]);

  // any change → restart the run
  useEffect(() => {
    restart();
    if (reduced) {
      while (!advance());
      finish();
    }
  }, [restart, advance, finish, reduced]);
  const [prevKey, setPrevKey] = useState(`${mode}|${steps}|${src}|${P}`);
  if (prevKey !== `${mode}|${steps}|${src}|${P}`) {
    setPrevKey(`${mode}|${steps}|${src}|${P}`);
    setTau(0);
    if (!reduced) setRunning(true);
  }

  const render = useCallback(
    (frac: number) => {
      const g = ctx();
      const el = canvas.current;
      if (!g || !el) return;
      const pal = readPalette(el);
      const s = sim.current;
      g.clearRect(0, 0, cw, ch);
      drawGrid(g, VIEW, toPx, pal, 1);
      drawDots(g, data, toPx, pal.l2, lX1.on ? 3 : 2, lX1.on ? 0.95 : 0.55);
      drawDots(g, x0, toPx, pal.l1, lX0.on ? 3 : 2.2, lX0.on ? 0.95 : 0.6);
      // training pairs
      if (showPairs) {
        g.save();
        g.strokeStyle = pal.l4;
        g.globalAlpha = lPairs.on ? 0.9 : 0.5;
        g.lineWidth = lPairs.on ? 1.6 : 1;
        g.setLineDash([4, 3]);
        for (let j = 0; j < pairIdx.length && 2 * j + 1 < x0.length; j++) {
          const a: [number, number] = [x0[2 * j], x0[2 * j + 1]];
          const b: [number, number] = mode === "reflow" && reflowEnd ? [reflowEnd[2 * j], reflowEnd[2 * j + 1]] : data[pairIdx[j]];
          g.beginPath();
          for (let q = 0; q <= 24; q++) {
            const t = q / 24;
            const ca = mode === "vp" ? Math.sin((Math.PI / 2) * t) : t;
            const cb = mode === "vp" ? Math.cos((Math.PI / 2) * t) : 1 - t;
            const [px, py] = toPx(ca * b[0] + cb * a[0], ca * b[1] + cb * a[1]);
            if (q) g.lineTo(px, py);
            else g.moveTo(px, py);
          }
          g.stroke();
        }
        g.restore();
      }
      const T = s.traj;
      const cur = T[T.length - 1];
      const nxt = s.next;
      // trajectories so far
      g.save();
      g.strokeStyle = pal.accent;
      g.globalAlpha = lU.on ? 0.9 : 0.55;
      g.lineWidth = lU.on ? 1.8 : 1.1;
      g.beginPath();
      for (let i = 0; cur && i < cur.length; i += 2) {
        let [px, py] = toPx(T[0][i], T[0][i + 1]);
        g.moveTo(px, py);
        for (let k = 1; k < T.length; k++) {
          [px, py] = toPx(T[k][i], T[k][i + 1]);
          g.lineTo(px, py);
        }
        // partial segment toward the next state
        if (frac > 0 && nxt) {
          const nx = cur[i] + frac * (nxt[i] - cur[i]);
          const ny = cur[i + 1] + frac * (nxt[i + 1] - cur[i + 1]);
          const [qx, qy] = toPx(nx, ny);
          g.lineTo(qx, qy);
        }
      }
      g.stroke();
      g.restore();
      // velocity field at the current time
      const tNow = Math.min(0.999, (s.k + frac) / Math.max(1, steps));
      if (showField && mode !== "reflow") {
        const o = new Float64Array(5);
        const nx = cw < 520 ? 12 : 17, ny = Math.round(nx * 0.72);
        g.save();
        g.globalAlpha = 0.8;
        for (let i = 0; i < nx; i++)
          for (let j = 0; j < ny; j++) {
            const x = VIEW.x0 + ((i + 0.5) / nx) * (VIEW.x1 - VIEW.x0);
            const y = VIEW.y0 + ((j + 0.5) / ny) * (VIEW.y1 - VIEW.y0);
            pathVelocity(mix, mode === "vp" ? "vp" : "ot", x, y, tNow, o);
            const L = Math.hypot(o[0], o[1]) || 1;
            const len = Math.min(0.7 * ((VIEW.x1 - VIEW.x0) / nx), 0.12 * L + 0.05);
            drawArrow(g, toPx(x, y), toPx(x + (o[0] / L) * len, y + (o[1] / L) * len), pal.accent, 1.4, 5);
          }
        g.restore();
      }
      // particle heads
      if (cur) {
        const heads = new Float64Array(cur.length);
        for (let i = 0; i < heads.length; i++) heads[i] = nxt ? cur[i] + frac * (nxt[i] - cur[i]) : cur[i];
        drawDots(g, heads, toPx, pal.ink, 2.4, 0.95);
      }
    },
    [ctx, canvas, cw, ch, toPx, data, x0, showPairs, showField, pairIdx, mode, reflowEnd, mix, steps, lX0.on, lX1.on, lU.on, lPairs.on],
  );

  useRaf(running && inView, (dt) => {
    const s = sim.current;
    s.clock += dt;
    const per = DURATION / steps;
    if (!s.next && s.k < steps) s.next = computeNext();
    const frac = Math.min(1, (s.clock - s.k * per) / per);
    if (frac >= 1 && advance()) {
      setRunning(false);
      finish();
      render(0);
      return;
    }
    setTau(Math.min(1, s.clock / DURATION));
    render(frac >= 1 ? 0 : frac);
  });

  useEffect(() => {
    if (!running) render(0);
  }, [render, running, themeTick]);

  const value =
    task?.on === "steps" ? steps : task?.on === "offShape" ? last.off : task?.on === "straightness" ? last.straight : task?.on === "mode" ? MODE_IDX[mode] : task?.on === "runs" ? last.runs : NaN;
  const done = useTask(task, value);

  return (
    <Frame
      title={title ?? "Flow matching: from noise to data along a flow"}
      desc={`${MODE_LABEL[mode]}, ${steps} Euler step${steps === 1 ? "" : "s"}, data: ${SHAPE_LABELS[src]}. ${last.runs ? `Last run: off-shape ${fmt(last.off, 3)}, straightness ${fmt(last.straight, 2)}.` : ""}`}
      controls={
        <>
          <Choice label="Recipe" value={mode} options={(Object.keys(MODE_LABEL) as Mode[]).map((m) => ({ id: m, label: MODE_LABEL[m] }))} onChange={setMode} />
          <Slider label="Euler steps" value={steps} min={1} max={60} step={1} onChange={setSteps} />
          <div className="flex flex-wrap gap-2">
            <Button
              onClick={() => {
                restart();
                setTau(0);
                if (reduced) {
                  while (!advance());
                  finish();
                  render(0);
                } else setRunning(true);
              }}
            >
              ▶ Run again
            </Button>
            <Button onClick={() => setShowPairs((v) => !v)} pressed={showPairs}>
              Training pairs
            </Button>
            <Button onClick={() => setShowField((v) => !v)} pressed={showField}>
              ➚ Field
            </Button>
          </div>
          <Choice label="Data" value={src} options={shapes.map((s) => ({ id: s, label: SHAPE_LABELS[s] }))} onChange={setSrc} />
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div ref={wrap} className="relative w-full select-none">
        <canvas ref={canvas} aria-hidden className="block w-full rounded-lg" style={{ height: ch }} />
        <span {...lTau.props} className={`absolute left-2 top-2 rounded bg-surface/80 px-2 py-0.5 font-mono text-xs ${lTau.on ? "text-ink" : "text-muted"}`}>
          τ = <span style={{ color: "var(--link-3)" }}>{fmt(tau, 2)}</span> · {steps} step{steps === 1 ? "" : "s"}
        </span>
      </div>
      <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs">
        {[
          { l: lX0, c: "var(--link-1)", t: "noise x₀" },
          { l: lX1, c: "var(--link-2)", t: "data x₁" },
          { l: lU, c: "var(--accent)", t: "flow paths / field u" },
          ...(showPairs ? [{ l: lPairs, c: "var(--link-4)", t: "training pairs" }] : []),
        ].map(({ l, c, t }) => (
          <span key={t} {...l.props} className={`inline-flex items-center gap-1.5 ${l.on ? "font-semibold" : ""}`}>
            <span aria-hidden className="inline-block h-2.5 w-2.5 rounded-full" style={{ background: c }} />
            <span className="text-muted">{t}</span>
          </span>
        ))}
      </div>
      <div className="mt-2 flex flex-wrap gap-2">
        <Readout label="off the shape" value={Number.isFinite(last.off) ? fmt(last.off, 3) : "—"} />
        <Readout label="path ÷ straight line" value={last.runs ? fmt(last.straight, 2) : "—"} />
        <Readout label="velocity look-ups" value={String(steps)} />
      </div>
      <div className="mt-2 overflow-x-auto" tabIndex={0} aria-label="Scoreboard for each recipe">
        <table className="w-full min-w-[320px] text-left text-xs">
          <thead className="text-muted">
            <tr>
              <th className="py-1 pr-2 font-normal">recipe</th>
              <th className="py-1 pr-2 font-normal">steps</th>
              <th className="py-1 pr-2 font-normal">off the shape</th>
              <th className="py-1 font-normal">path ÷ line</th>
            </tr>
          </thead>
          <tbody className="font-mono tabular-nums">
            {(Object.keys(MODE_LABEL) as Mode[]).map((m) => (
              <tr key={m} className={m === mode ? "text-accent" : ""}>
                <td className="py-0.5 pr-2 font-sans">{MODE_LABEL[m]}</td>
                <td className="pr-2">{board[m]?.steps ?? "—"}</td>
                <td className="pr-2">{board[m] ? fmt(board[m]!.off, 3) : "—"}</td>
                <td>{board[m] ? fmt(board[m]!.straight, 2) : "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Frame>
  );
}

export const demo: FlowMatchPathsProps = { shape: "moons", pairs: true };
