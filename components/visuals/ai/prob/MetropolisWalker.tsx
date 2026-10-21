"use client";
// @visual view
// @height 860
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { DotSprite, hexRGB, pc, useCanvasColors } from "./parts";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { makeRng } from "@/lib/math/probability";
import { TARGETS, hmcStep, mhStep, type MHMove } from "@/lib/ml/prob";

type TargetId = keyof typeof TARGETS;
type Method = "mh" | "hmc";

export type MetropolisWalkerProps = {
  /** "hills" (two separated bumps), "banana" (curved ridge) or "ridge" (narrow, tilted, correlation 0.95). */
  target?: TargetId;
  /** "mh" = random-walk Metropolis (default) or "hmc" = Hamiltonian Monte Carlo. */
  method?: Method;
  /** Show the HMC toggle (default true). */
  hmcToggle?: boolean;
  /** Metropolis proposal step size σ (default 0.5). */
  step?: number;
  seed?: number;
  title?: string;
  /** on: "steps" = moves tried; "accept" = acceptance rate; "crossings" = times the walker crossed x = 0 (two hills);
   *  "meanErr" = distance from the sample mean to the true mean (NaN before 200 steps); "step" = step-size slider. */
  task?: TaskSpec & { on?: "steps" | "accept" | "crossings" | "meanErr" | "step" };
};

const W = 480;
const H = 360;
const GX = 160;
const GY = 120;
const MAXS = 60000;
const BINS = 32;

type Chain = { x: [number, number]; n: number; tried: number; acc: number; cross: number; last: MHMove | null; trail: [number, number][]; hist: number[]; sx: number; sy: number };
const snapOf = (c: Chain) => ({ x: c.x, n: c.n, tried: c.tried, acc: c.acc, cross: c.cross, last: c.last, trail: c.trail.slice(), hist: c.hist.slice(), sx: c.sx, sy: c.sy });

/**
 * MetropolisWalker — Dot explores a hidden landscape (a 2-D posterior shown as glowing hills) using only "is the
 * new spot higher or lower than here?" Each move proposes a random hop (dashed arrow): uphill hops are always
 * taken, downhill ones only sometimes (red arrow = rejected, Dot stays and that spot is counted again). Every
 * visited spot drops a sample dot; below, the histogram of the samples' x-values converges to the true curve.
 * Tap the landscape to drop Dot anywhere. The step slider shows the trade-off: tiny steps crawl, huge steps are
 * all rejected, and on "two hills" small steps never find the second hill. The HMC toggle gives Dot momentum: it
 * glides along leapfrog arcs (curve) and crosses between hills. Links: "target" (1 blue, the landscape/posterior),
 * "proposal" (4 pink, the proposed hop), "accept" (2 green, acceptance rate), "samples" (5 accent, the sample
 * dots and histogram).
 */
export function MetropolisWalker({ target: t0 = "hills", method: m0 = "mh", hmcToggle = true, step: s0 = 0.5, seed = 3, title = "Dot explores a hidden landscape", task }: MetropolisWalkerProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const colors = useCanvasColors();
  const [tid, setTid] = useState<TargetId>(t0);
  const [method, setMethod] = useState<Method>(m0);
  const [sigma, setSigma] = useState(s0);
  const [eps, setEps] = useState(0.2);
  const [leap, setLeap] = useState(15);
  const [playing, setPlaying] = useState(false);
  const [fast, setFast] = useState(false);
  const lTarget = useLink("target");
  const lProp = useLink("proposal");
  const lAcc = useLink("accept");
  const lSamp = useLink("samples");
  const T = TARGETS[tid];
  const [x0, x1, y0, y1] = T.view;
  const px = (x: number) => ((x - x0) / (x1 - x0)) * W;
  const py = (y: number) => H - ((y - y0) / (y1 - y0)) * H;

  // mutable chain state (mutated in events / frame loop only)
  const chain = useRef({ x: [...T.start] as [number, number], xs: new Float32Array(MAXS * 2), n: 0, tried: 0, acc: 0, cross: 0, last: null as MHMove | null, trail: [] as [number, number][], drawn: 0, rng: makeRng(seed), hist: new Array<number>(32).fill(0), sx: 0, sy: 0 });
  const [snap, setSnap] = useState(() => snapOf({ x: [...T.start], n: 0, tried: 0, acc: 0, cross: 0, last: null, trail: [], hist: new Array<number>(BINS).fill(0), sx: 0, sy: 0 }));
  const bg = useRef<HTMLCanvasElement>(null);
  const dots = useRef<HTMLCanvasElement>(null);
  const clock = useRef(0);

  const reset = useCallback(
    (start?: [number, number]) => {
      const c = chain.current;
      c.x = start ?? [...TARGETS[tid].start];
      c.n = 0;
      c.tried = 0;
      c.acc = 0;
      c.cross = 0;
      c.last = null;
      c.trail = [c.x];
      c.drawn = 0;
      c.hist.fill(0);
      c.sx = 0;
      c.sy = 0;
      dots.current?.getContext("2d")?.clearRect(0, 0, W, H);
      setSnap(snapOf(c));
    },
    [tid],
  );

  // landscape heat-map
  useEffect(() => {
    const cv = bg.current;
    const ctx = cv?.getContext("2d");
    if (!cv || !ctx) return;
    const img = ctx.createImageData(GX, GY);
    const vals = new Float64Array(GX * GY);
    let mx = -Infinity;
    for (let j = 0; j < GY; j++)
      for (let i = 0; i < GX; i++) {
        const v = T.logp(x0 + ((i + 0.5) / GX) * (x1 - x0), y1 - ((j + 0.5) / GY) * (y1 - y0));
        vals[j * GX + i] = v;
        mx = Math.max(mx, v);
      }
    const a = hexRGB(colors.surface);
    const b = hexRGB(colors.l1);
    for (let k = 0; k < vals.length; k++) {
      const v = Math.exp(vals[k] - mx);
      const band = Math.floor(v * 7) / 7; // terraces read as contour lines
      const s = 0.9 * (0.65 * Math.sqrt(v) + 0.35 * band);
      for (let c = 0; c < 3; c++) img.data[4 * k + c] = a[c] + (b[c] - a[c]) * Math.min(1, s);
      img.data[4 * k + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, [T, x0, x1, y0, y1, colors]);

  // switching target or method restarts the chain
  useEffect(() => {
    reset(); // a new landscape or method starts a fresh chain
  }, [tid, method, reset]);

  const drawDots = () => {
    const c = chain.current;
    const ctx = dots.current?.getContext("2d");
    if (!ctx) return;
    ctx.fillStyle = colors.accent;
    ctx.globalAlpha = 0.35;
    for (let k = c.drawn; k < c.n; k++) ctx.fillRect(px(c.xs[2 * k]) - 1.5, py(c.xs[2 * k + 1]) - 1.5, 3, 3);
    c.drawn = c.n;
  };

  const doSteps = (k: number) => {
    const c = chain.current;
    for (let s = 0; s < k; s++) {
      const m = method === "mh" ? mhStep(T, c.x, sigma, c.rng) : hmcStep(T, c.x, eps, leap, c.rng);
      c.tried++;
      if (m.accepted) {
        if (Math.sign(m.to[0]) !== Math.sign(c.x[0])) c.cross++;
        c.x = m.to;
        c.acc++;
      }
      if (c.n < MAXS) {
        c.xs[2 * c.n] = c.x[0];
        c.xs[2 * c.n + 1] = c.x[1];
        c.n++;
        c.sx += c.x[0];
        c.sy += c.x[1];
        const b = Math.floor(((c.x[0] - x0) / (x1 - x0)) * BINS);
        if (b >= 0 && b < BINS) c.hist[b]++;
      }
      c.last = m;
      c.trail.push(c.x);
      if (c.trail.length > 40) c.trail.shift();
    }
    drawDots();
    setSnap(snapOf(c));
  };

  useRaf(playing, (dt) => {
    if (fast) return doSteps(method === "mh" ? 250 : 25);
    clock.current += dt;
    if (clock.current > (method === "mh" ? 0.18 : 0.45)) {
      clock.current = 0;
      doSteps(1);
    }
  });

  // repaint dots on theme change
  useEffect(() => {
    const c = chain.current;
    c.drawn = 0;
    dots.current?.getContext("2d")?.clearRect(0, 0, W, H);
    drawDots();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [colors]);

  const { x: cx, last, trail, tried: steps, cross: crossings, n: nSamples, hist } = snap;
  const accRate = snap.tried ? snap.acc / snap.tried : NaN;
  const mx = snap.n ? snap.sx / snap.n : 0;
  const my = snap.n ? snap.sy / snap.n : 0;
  const meanErr = snap.n >= 200 ? Math.hypot(mx - T.mean[0], my - T.mean[1]) : NaN;
  const truth = useMemo(() => {
    const out = new Array<number>(BINS).fill(0);
    for (let b = 0; b < BINS; b++)
      for (let q = 0; q < 4; q++)
        for (let j = 0; j < 80; j++) out[b] += Math.exp(T.logp(x0 + ((b + (q + 0.5) / 4) / BINS) * (x1 - x0), y0 + ((j + 0.5) / 80) * (y1 - y0)));
    const z = out.reduce((s, v) => s + v, 0);
    return out.map((v) => v / z);
  }, [T, x0, x1, y0, y1]);
  const hmax = Math.max(...truth, ...hist.map((h) => h / (nSamples || 1))) * 1.1;

  const value = task?.on === "steps" ? steps : task?.on === "accept" ? accRate : task?.on === "crossings" ? crossings : task?.on === "meanErr" ? meanErr : task?.on === "step" ? sigma : NaN;
  const done = useTask(task, value);

  const teleport = (e: React.MouseEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const x = x0 + ((e.clientX - r.left) / r.width) * (x1 - x0);
    const y = y1 - ((e.clientY - r.top) / r.height) * (y1 - y0);
    reset([x, y]);
    announce(`Dot dropped at ${fmt(x, 1)}, ${fmt(y, 1)}. Samples cleared.`);
  };

  const hopPath = last ? (last.path ?? [last.from, last.to]) : null;

  return (
    <Frame
      title={title}
      desc={`${T.label} landscape, ${method === "mh" ? `Metropolis with step ${fmt(sigma)}` : `Hamiltonian Monte Carlo, ${leap} leapfrog steps of ${fmt(eps)}`}. ${steps} moves tried, ${pc(accRate)} accepted, ${crossings} crossings of the middle. Sample mean (${fmt(mx)}, ${fmt(my)}); true mean (${fmt(T.mean[0])}, ${fmt(T.mean[1])}).`}
      controls={
        <>
          <PlayButton playing={playing} onToggle={() => setPlaying(!playing)} />
          <Button onClick={() => doSteps(1)}>one hop</Button>
          <Button pressed={fast} onClick={() => setFast(!fast)}>{fast ? "✓ fast-forward" : "fast-forward"}</Button>
          <Button onClick={() => doSteps(method === "mh" ? 2000 : 200)}>+{method === "mh" ? "2000" : "200"} at once</Button>
          <Button onClick={() => reset()}>↺ reset</Button>
          <div className="flex flex-wrap gap-2" role="group" aria-label="Landscape">
            {(Object.keys(TARGETS) as TargetId[]).map((k) => (
              <Button key={k} pressed={tid === k} onClick={() => { setTid(k); announce(`${TARGETS[k].label} landscape.`); }}>{TARGETS[k].label}</Button>
            ))}
          </div>
          {hmcToggle && (
            <div className="flex flex-wrap gap-2" role="group" aria-label="Method">
              <Button pressed={method === "mh"} onClick={() => setMethod("mh")}>Metropolis (random hops)</Button>
              <Button pressed={method === "hmc"} onClick={() => setMethod("hmc")}>HMC (slide with momentum)</Button>
            </div>
          )}
          {method === "mh" ? (
            <Slider label="step size σ" value={sigma} min={0.05} max={4} step={0.05} format={(v) => fmt(v)} color="var(--link-4)" onChange={(v) => { setSigma(v); }} />
          ) : (
            <>
              <Slider label="leapfrog ε" value={eps} min={0.02} max={0.6} step={0.02} format={(v) => fmt(v)} color="var(--link-4)" onChange={setEps} />
              <Slider label="steps L" value={leap} min={1} max={40} step={1} color="var(--link-4)" onChange={setLeap} />
            </>
          )}
          <p className="w-full font-mono text-sm tabular-nums" aria-live="off">
            <span>{steps} moves · </span>
            <span {...lAcc.props} style={{ color: "var(--link-2)", fontWeight: lAcc.on ? 700 : undefined }}>accepted {pc(accRate)}</span>
            {tid === "hills" && <span> · crossed the middle {crossings}×</span>}
            <span {...lSamp.props} style={{ color: "var(--accent)" }}> · sample mean {nSamples ? `(${fmt(mx, 2)}, ${fmt(my, 2)})` : "—"} vs true ({fmt(T.mean[0], 2)}, {fmt(T.mean[1], 2)})</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="relative w-full max-w-2xl" style={{ aspectRatio: `${W} / ${H}` }}>
        <canvas ref={bg} width={GX} height={GY} aria-hidden className="absolute inset-0 h-full w-full rounded-lg" style={{ imageRendering: "auto", outline: lTarget.on ? "3px solid var(--link-1)" : undefined }} {...lTarget.props} />
        <canvas ref={dots} width={W} height={H} aria-hidden className="absolute inset-0 h-full w-full" />
        <svg viewBox={`0 0 ${W} ${H}`} className="absolute inset-0 h-full w-full cursor-crosshair" aria-hidden onClick={teleport}>
          <polyline points={trail.map((p) => `${px(p[0])},${py(p[1])}`).join(" ")} fill="none" stroke="var(--ink)" strokeOpacity={0.45} strokeWidth={1.5} />
          {hopPath && last && (
            <g {...lProp.props}>
              <polyline points={hopPath.map((p) => `${px(p[0])},${py(p[1])}`).join(" ")} fill="none" stroke={last.accepted ? "var(--link-2)" : "var(--bad)"} strokeWidth={lProp.on ? 4 : 2.5} strokeDasharray={last.path ? undefined : "5 4"} />
              <circle cx={px(last.to[0])} cy={py(last.to[1])} r={6} fill="none" stroke={last.accepted ? "var(--link-2)" : "var(--bad)"} strokeWidth={2.5} />
            </g>
          )}
          <DotSprite x={px(cx[0])} y={py(cx[1]) - 18} r={8} mood={last && !last.accepted ? "oops" : "happy"} />
        </svg>
      </div>
      <svg viewBox="0 0 480 104" className="mt-2 w-full max-w-2xl" aria-hidden {...lSamp.props}>
        <text x={4} y={18} fontSize={18} fill="var(--muted)">crumbs left to right (bars) vs the truth (line)</text>
        {hist.map((h, b) => {
          const hh = ((h / (nSamples || 1)) / hmax) * 70;
          return <rect key={b} x={(b * 480) / BINS + 1} y={100 - hh} width={480 / BINS - 2} height={hh} fill="var(--accent)" fillOpacity={lSamp.on ? 0.9 : 0.6} />;
        })}
        <polyline points={truth.map((v, b) => `${((b + 0.5) * 480) / BINS},${100 - (v / hmax) * 70}`).join(" ")} fill="none" stroke="var(--link-1)" strokeWidth={2.5} />
      </svg>
      {reduced && <p className="text-sm text-muted">Reduced motion: use “one hop” and “at once” to move Dot.</p>}
    </Frame>
  );
}

export const demo: MetropolisWalkerProps = { target: "hills" };
