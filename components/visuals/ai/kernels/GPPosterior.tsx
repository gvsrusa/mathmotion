"use client";
// @visual view
// @height 720
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { Mascot } from "../../Mascot";
import { useLink } from "@/components/lesson/LessonContext";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { makeRng, randn } from "@/lib/ml/nn";
import { gpFitEll, gpPosterior, gpSample, safeCholesky, type GPKernel } from "@/lib/ml/kernels";
import { Pills } from "../aiKit";
import { Readout, clamp, svgXY } from "./parts";

type Obs = { x: number; y: number };

export type GPPosteriorProps = {
  /** starting observations (x ∈ [−1, 1], y ∈ [−2.5, 2.5]) */
  points?: Obs[];
  /** kernel rbf | matern32 | periodic (default "rbf") and whether to show the kernel switch (default true) */
  kernel?: GPKernel;
  kernels?: boolean;
  /** length-scale ℓ (default 0.3; slider log-scale 0.03–3) */
  ell?: number;
  /** observation noise standard deviation σₙ (default 0.05) */
  noise?: number;
  /** number of dancing posterior samples (0–5, default 3) */
  samples?: number;
  /** a hidden function: clicks "peek" at its true value instead of placing y yourself. "hill" | "wiggle" | "none" (default) */
  truth?: "hill" | "wiggle" | "none";
  /** show the ℓ / noise sliders and the fit button (default true) */
  knobs?: boolean;
  title?: string;
  /** on: "points", "maxSd" (largest posterior sd on the chart), "ell", "lml" (log marginal likelihood), "found" (|best peek − true max| for truth="hill") */
  task?: TaskSpec & { on?: "points" | "maxSd" | "ell" | "lml" | "found" };
};

const W = 400;
const Hh = 250;
const Q = 101;
const XS = Array.from({ length: Q }, (_, i) => -1 + (2 * i) / (Q - 1));
const YMAX = 2.6;
const sx = (x: number) => 16 + ((x + 1) / 2) * (W - 32);
const sy = (y: number) => Hh / 2 - (y / YMAX) * (Hh / 2 - 10);
const ix = (px: number) => clamp(((px - 16) / (W - 32)) * 2 - 1, -1, 1);
const iy = (py: number) => clamp(((Hh / 2 - py) / (Hh / 2 - 10)) * YMAX, -YMAX + 0.1, YMAX - 0.1);
const TRUTH = {
  hill: (x: number) => 1.6 * Math.exp(-((x - 0.43) ** 2) / 0.03) - 0.5 * Math.exp(-((x + 0.5) ** 2) / 0.08) + 0.3 * Math.sin(4 * x),
  wiggle: (x: number) => Math.sin(5 * x) + 0.4 * Math.cos(11 * x),
};
const TRUE_MAX = (() => {
  let best = -Infinity;
  for (let i = 0; i <= 2000; i++) best = Math.max(best, TRUTH.hill(-1 + i / 1000));
  return best;
})();

const path = (ys: number[]) => ys.map((v, i) => `${i ? "L" : "M"}${sx(XS[i]).toFixed(1)},${sy(clamp(v, -YMAX * 1.3, YMAX * 1.3)).toFixed(1)}`).join("");

/**
 * GPPosterior — Gaussian-process regression you can poke. Click the chart to add an observation (drag one to
 * move it, click it again with Erase to remove); the posterior mean (orange) and the ±2σ band (blue) update
 * exactly, and up to five posterior sample functions (green) dance smoothly, every one of them pinned near
 * the data, by rotating their N(0, I) seeds. Sliders: length-scale ℓ (log) and noise σₙ; kernel RBF /
 * Matérn-3/2 / periodic; "Fit ℓ" picks ℓ by maximum marginal likelihood; "Most unsure" adds a point where
 * σ is largest. With `truth`, clicks peek at a hidden function instead (a find-the-treasure game).
 * Links: "mean" (5 accent), "band" (1 blue), "samples" (2 green), "ell" (3 yellow), "data" (4 pink).
 */
export function GPPosterior({
  points: given, kernel: k0 = "rbf", kernels = true, ell: ell0 = 0.3, noise: noise0 = 0.05, samples = 3, truth = "none", knobs = true, title = "Grow a posterior", task,
}: GPPosteriorProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const initial = useMemo(() => given ?? (truth !== "none" ? [] : [{ x: -0.6, y: 0.8 }, { x: 0.1, y: -0.4 }, { x: 0.55, y: 1.1 }]), [given, truth]);
  const [obs, setObs] = useState<Obs[]>(initial);
  const [kind, setKind] = useState<GPKernel>(k0);
  const [logEll, setLogEll] = useState(Math.log10(ell0));
  const [sn, setSn] = useState(noise0);
  const [erase, setErase] = useState(false);
  const [dance, setDance] = useState(true);
  const [reveal, setReveal] = useState(false);
  const [phase, setPhase] = useState(0.7);
  const [cursor, setCursor] = useState<number | null>(null);
  const ell = 10 ** logEll;
  const p = useMemo(() => ({ kernel: kind, ell, sf2: 1, sn2: sn * sn, period: 1 }), [kind, ell, sn]);
  const post = useMemo(() => gpPosterior(obs.map((o) => o.x), obs.map((o) => o.y), XS, p), [obs, p]);
  const Lpost = useMemo(() => safeCholesky(post.cov, 1e-9).L, [post]);
  const seeds = useMemo(() => {
    const r = makeRng(17);
    return Array.from({ length: 5 }, () => [Array.from({ length: Q }, () => randn(r)), Array.from({ length: Q }, () => randn(r))]);
  }, []);
  useRaf(dance && samples > 0, (dt) => setPhase((v) => v + dt * 0.9));
  const sampleCurves = useMemo(
    () =>
      seeds.slice(0, samples).map(([u, v], s) => {
        const a = phase + s * 2.1;
        const z = u.map((ui, i) => Math.cos(a) * ui + Math.sin(a) * v[i]);
        return gpSample(post.mean, Lpost, z);
      }),
    [seeds, samples, phase, post.mean, Lpost],
  );
  const sd = post.variance.map(Math.sqrt);
  const maxSd = Math.max(...sd);
  const fTruth = truth !== "none" ? TRUTH[truth] : null;
  const bestPeek = obs.length ? Math.max(...obs.map((o) => o.y)) : -Infinity;
  const found = truth === "hill" ? Math.abs(TRUE_MAX - bestPeek) : NaN;

  const value = task?.on === "points" ? obs.length : task?.on === "ell" ? ell : task?.on === "lml" ? post.lml : task?.on === "found" ? found : maxSd;
  const done = useTask(task, value);
  const lMean = useLink("mean");
  const lBand = useLink("band");
  const lS = useLink("samples");
  const lEll = useLink("ell");
  const lD = useLink("data");

  const svg = useRef<SVGSVGElement>(null);
  const drag = useRef<number | null>(null);
  const addAt = (x: number, yv: number) => {
    const yy = fTruth ? fTruth(x) + sn * randn(Math.random) : yv;
    setObs((o) => [...o, { x, y: yy }]);
    announce(fTruth ? `Peeked at x ${fmt(x)}: value ${fmt(yy)}.` : `Observation at ${fmt(x)}, ${fmt(yy)}. ${obs.length + 1} points.`);
  };
  const near = (x: number, yv: number) => obs.findIndex((o) => Math.abs(sx(o.x) - sx(x)) < 14 && Math.abs(sy(o.y) - sy(yv)) < 14);
  const onDown = (e: React.PointerEvent) => {
    const [px, py] = svgXY(e, svg.current, W, Hh);
    const x = ix(px);
    const yv = iy(py);
    const i = near(x, yv);
    if (erase) {
      if (i >= 0) setObs((o) => o.filter((_, j) => j !== i));
      return;
    }
    if (i >= 0 && !fTruth) {
      drag.current = i;
      (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
    } else addAt(x, yv);
  };
  const onMove = (e: React.PointerEvent) => {
    if (drag.current === null) return;
    const [px, py] = svgXY(e, svg.current, W, Hh);
    const i = drag.current;
    setObs((o) => o.map((q, j) => (j === i ? { x: ix(px), y: iy(py) } : q)));
  };
  const onKey = (e: React.KeyboardEvent) => {
    const c = cursor ?? 0;
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      setCursor(clamp(c + (e.key === "ArrowLeft" ? -1 : 1) * (e.shiftKey ? 0.2 : 0.05), -1, 1));
    } else if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      addAt(c, post.mean[Math.round(((c + 1) / 2) * (Q - 1))] + 0.6);
    } else if (e.key === "Delete" || e.key === "Backspace") {
      e.preventDefault();
      setObs((o) => o.slice(0, -1));
    }
  };
  const mostUnsure = () => {
    const i = sd.indexOf(maxSd);
    addAt(XS[i], fTruth ? 0 : post.mean[i]);
  };

  const band = `${path(post.mean.map((m, i) => m + 2 * sd[i]))} ${post.mean
    .map((m, i) => [i, m - 2 * sd[i]] as const)
    .reverse()
    .map(([i, v]) => `L${sx(XS[i]).toFixed(1)},${sy(clamp(v, -YMAX * 1.3, YMAX * 1.3)).toFixed(1)}`)
    .join("")}Z`;

  const dot =
    truth === "hill"
      ? obs.length === 0
        ? { pose: "wave" as const, say: "I hid a treasure hill somewhere on this line. Each click peeks at its height. Find the top in as few peeks as you can!" }
        : found < 0.05
          ? { pose: "cheer" as const, say: `Found the top in ${obs.length} peeks! Blue tells you where you still know nothing.` }
          : { pose: "point" as const, say: "Peek where the blue band is wide AND the orange line is high. That's how Bayesian optimisation hunts." }
      : obs.length === 0
        ? { pose: "think" as const, say: "No data yet: these green wiggles are the prior, every function the kernel thinks is likely." }
        : ell < 0.07
          ? { pose: "oops" as const, say: "Tiny ℓ: the curve forgets each point almost at once and falls back to zero in between." }
          : ell > 1.5
            ? { pose: "oops" as const, say: "Huge ℓ: the curve is too stiff to bend through all the points." }
            : { pose: "point" as const, say: "Every green curve passes near the dots. Far away, they spread out again: honest uncertainty." };

  const desc = `Gaussian process with ${kind} kernel, length-scale ${fmt(ell, 3)}, noise ${fmt(sn, 2)}. ${obs.length} observations. Largest posterior standard deviation ${fmt(maxSd, 2)}. Log marginal likelihood ${fmt(post.lml, 2)}.`;

  return (
    <Frame
      title={title}
      desc={desc}
      controls={
        <>
          {knobs && (
            <span {...lEll.props} className="contents">
              <Slider label="ℓ length" value={logEll} min={-1.5} max={0.5} step={0.02} onChange={setLogEll} format={(v) => fmt(10 ** v, 10 ** v < 0.1 ? 3 : 2)} color="var(--link-3)" />
            </span>
          )}
          {knobs && <Slider label="noise σₙ" value={sn} min={0.01} max={0.8} step={0.01} onChange={setSn} format={(v) => fmt(v, 2)} />}
          {knobs && kernels && (
            <Pills
              label="Kernel"
              value={kind}
              options={[
                { v: "rbf", label: "RBF" },
                { v: "matern32", label: "Matérn ³⁄₂" },
                { v: "periodic", label: "Periodic" },
              ]}
              onChange={setKind}
            />
          )}
          {samples > 0 && <PlayButton playing={dance && !reduced} onToggle={() => setDance((d) => !d)} />}
          <Button onClick={mostUnsure}>＋ Most unsure spot</Button>
          {knobs && obs.length > 1 && (
            <Button
              onClick={() => {
                const e = gpFitEll(obs.map((o) => o.x), obs.map((o) => o.y), { kernel: kind, sf2: 1, sn2: sn * sn });
                setLogEll(Math.log10(e));
                announce(`Best length-scale by marginal likelihood: ${fmt(e, 3)}.`);
              }}
            >
              Fit ℓ
            </Button>
          )}
          <Button onClick={() => setErase((v) => !v)} pressed={erase}>
            Erase
          </Button>
          {fTruth && (
            <Button onClick={() => setReveal((v) => !v)} pressed={reveal}>
              Reveal hidden curve
            </Button>
          )}
          <Button onClick={() => setObs(initial)}>Reset</Button>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div
        role="group"
        tabIndex={0}
        aria-label={`Chart. ${obs.length} observations. Left and right arrows move a cursor, Enter adds a point at the cursor, Delete removes the last point.`}
        onKeyDown={onKey}
        onFocus={() => setCursor((c) => c ?? 0)}
        className="rounded-lg outline-offset-2"
      >
        <svg
          ref={svg}
          viewBox={`0 0 ${W} ${Hh}`}
          className={`w-full touch-none select-none rounded-lg border border-line ${erase ? "cursor-not-allowed" : "cursor-crosshair"}`}
          aria-hidden
          onPointerDown={onDown}
          onPointerMove={onMove}
          onPointerUp={() => (drag.current = null)}
          onPointerCancel={() => (drag.current = null)}
        >
          {[-2, -1, 0, 1, 2].map((v) => (
            <line key={v} x1={16} x2={W - 16} y1={sy(v)} y2={sy(v)} stroke="var(--ink)" strokeOpacity={v === 0 ? 0.2 : 0.07} />
          ))}
          <path d={band} fill="var(--link-1)" opacity={lBand.on ? 0.35 : 0.2} {...lBand.props} />
          {fTruth && reveal && <path d={path(XS.map(fTruth))} fill="none" stroke="var(--muted)" strokeWidth={2} strokeDasharray="5 5" />}
          <g {...lS.props}>
            {sampleCurves.map((c, i) => (
              <path key={i} d={path(c)} fill="none" stroke="var(--link-2)" strokeWidth={lS.on ? 2.5 : 1.4} opacity={0.75} />
            ))}
          </g>
          <path d={path(post.mean)} fill="none" stroke="var(--accent)" strokeWidth={lMean.on ? 5 : 3} {...lMean.props} />
          <g {...lD.props}>
            {obs.map((o, i) => (
              <g key={i}>
                <line x1={sx(o.x)} x2={sx(o.x)} y1={sy(o.y - 2 * sn)} y2={sy(o.y + 2 * sn)} stroke="var(--link-4)" strokeWidth={2} />
                <circle cx={sx(o.x)} cy={sy(o.y)} r={lD.on ? 8 : 6} fill="var(--link-4)" stroke="var(--surface)" strokeWidth={2} />
              </g>
            ))}
          </g>
          {cursor !== null && <line x1={sx(cursor)} x2={sx(cursor)} y1={6} y2={Hh - 6} stroke="var(--ink)" strokeDasharray="3 4" />}
        </svg>
      </div>
      <div className="mt-3 grid grid-cols-2 gap-1.5 text-sm sm:grid-cols-4">
        <Readout label={fTruth ? "peeks" : "observations"} value={String(obs.length)} color="var(--link-4)" />
        <Readout label="largest σ" value={fmt(maxSd, 2)} color="var(--link-1)" linkProps={lBand.props} on={lBand.on} />
        <Readout label="ℓ" value={fmt(ell, 3)} color="var(--link-3)" linkProps={lEll.props} on={lEll.on} />
        {truth === "hill" ? (
          <Readout label="best height found" value={Number.isFinite(bestPeek) ? fmt(bestPeek, 2) : "—"} color="var(--accent)" />
        ) : (
          <Readout label="log p(y | ℓ, σₙ)" value={obs.length ? fmt(post.lml, 2) : "—"} color="var(--ink)" />
        )}
      </div>
      <div className="mt-2">
        <Mascot pose={dot.pose} say={dot.say} size={48} />
      </div>
    </Frame>
  );
}

export const demo: GPPosteriorProps = { ell: 0.3 };
