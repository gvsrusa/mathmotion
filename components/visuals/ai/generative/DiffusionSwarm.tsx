"use client";
// @visual view
// @height 640
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, Slider, fmt, useRaf } from "../../shared";
import { Choice } from "../../fourier/kit";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { makeRng } from "@/lib/math/probability";
import { alphaBar, copyRate, ddimStep, makeMixture, noiseTo, offShape, posterior, resampleDrawing, sampleMixture, type Mixture, type Pt, type ShapeName } from "@/lib/ml/generative";
import { LegendChip, Readout, SHAPE_LABELS, drawArrow, drawCloud, drawDots, drawGrid, readPalette, shape, useThemeTick, useWorldCanvas, type View } from "./genKit";

type Source = ShapeName | "draw";
type Sampler = "ddpm" | "ddim";

export type DiffusionSwarmProps = {
  /** Starting data set (default "swiss"); "draw" starts with an empty canvas to draw on. */
  shape?: Source;
  /** Shapes offered as buttons (default swiss, smiley, dot, heart). */
  shapes?: ShapeName[];
  /** Offer the "Draw your own" button (default true). */
  draw?: boolean;
  /** Hook mode: loops noise → denoise through the shapes until the learner touches a control. */
  autoplay?: boolean;
  /** Sampler: "ddpm" (stochastic, Ho et al. 2020) or "ddim" (deterministic, the probability-flow ODE). Default "ddpm". */
  sampler?: Sampler;
  /** Number of denoising steps (default 50). */
  steps?: number;
  /** Show the "score arrows" toggle (default true). */
  arrows?: boolean;
  /** Show the "few exact training points" toggle that reveals memorisation (default false). */
  memorize?: boolean;
  /** Hide the sampler/steps controls (default false). */
  compact?: boolean;
  title?: string;
  /**
   * on: "t" (noise level 0–1 now), "steps" (denoising steps chosen), "offShape" (mean distance from the
   * last run's samples to the nearest data point; ∞ before a run), "copies" (share of last run's samples
   * within 0.02 of a training point), "runs" (completed denoising runs), "drawn" (points in your drawing).
   */
  task?: TaskSpec & { on?: "t" | "steps" | "offShape" | "copies" | "runs" | "drawn" };
};

const VIEW: View = { x0: -3, x1: 3, y0: -2.16, y1: 2.16 };
const HEROES = 4;

/**
 * DiffusionSwarm — a diffusion model running exactly, live. A swarm of particles is a sample of the
 * data (swiss roll, smiley, Dot, heart, or a shape you draw). Scrub the noise level t (or press
 * "Add noise") to run the forward process x_t = √ᾱ x₀ + √(1−ᾱ) ε with a cosine schedule; press
 * "Denoise" to run the reverse process from wherever t is. Because the data is a set of points
 * blurred by a tiny Gaussian, the ideal denoiser E[x₀|x_t] and the score ∇log p_t are exact (no
 * trained network), so DDPM (stochastic) and DDIM (deterministic probability-flow) steps are the
 * real algorithms. Arrows toggle shows the score field at the current t. Four orange "hero"
 * particles leave trails. "Few exact points" swaps the data for 40 unblurred training points: the
 * perfect denoiser then reproduces training points (memorisation). Reduced motion: every action
 * jumps to its end state; "Step" advances one reverse step.
 * Links: "data" (2 green, training points), "xt" (5 accent, the swarm x_t), "score" (1 blue,
 * arrows), "abar" (3 yellow, signal kept √ᾱ).
 */
export function DiffusionSwarm({
  shape: shape0 = "swiss",
  shapes = ["swiss", "smiley", "dot", "heart"],
  draw = true,
  autoplay = false,
  sampler: sampler0 = "ddpm",
  steps: steps0 = 50,
  arrows: arrowsToggle = true,
  memorize = false,
  compact = false,
  title,
  task,
}: DiffusionSwarmProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const themeTick = useThemeTick();
  const { wrap, canvas, w: cw, h: ch, toPx, toWorld, ctx, inView } = useWorldCanvas(VIEW, 0.72);
  const [src, setSrc] = useState<Source>(shape0);
  const [strokes, setStrokes] = useState<Pt[][]>([]);
  const [exact, setExact] = useState(false);
  const [sampler, setSampler] = useState<Sampler>(sampler0);
  const [steps, setSteps] = useState(steps0);
  const [showArrows, setShowArrows] = useState(false);
  const [t, setT] = useState(0);
  const [phase, setPhase] = useState<"idle" | "forward" | "reverse">("idle");
  const [demo, setDemo] = useState(autoplay);
  const [stats, setStats] = useState<{ off: number; copies: number; runs: number }>({ off: Infinity, copies: 0, runs: 0 });
  const lData = useLink("data");
  const lXt = useLink("xt");
  const lScore = useLink("score");
  const lAbar = useLink("abar");

  const P = cw < 520 ? 700 : 1100;

  // data set
  const data: Pt[] = useMemo(() => {
    if (src === "draw") return resampleDrawing(strokes, 300);
    return exact ? shape(src, 40) : shape(src, 240);
  }, [src, strokes, exact]);
  const mix: Mixture | null = useMemo(() => (data.length ? makeMixture(data, exact ? 1e-6 : 0.0016) : null), [data, exact]);

  // particle state lives in refs (mutated every frame)
  const sim = useRef({
    x0: new Float64Array(0) as Float64Array,
    eps: new Float64Array(0) as Float64Array,
    xs: new Float64Array(0) as Float64Array,
    rng: makeRng(11),
    t: 0,
    k: 0, // reverse: current step index (t = k / S)
    trails: [] as Pt[][],
    demoShape: 0,
    demoFresh: true,
  });

  const freshParticles = useCallback(
    (m: Mixture | null, seed: number) => {
      const s = sim.current;
      s.rng = makeRng(seed);
      s.x0 = m ? sampleMixture(m, P, s.rng) : new Float64Array(0);
      s.eps = new Float64Array(s.x0.length);
      for (let i = 0; i < s.eps.length; i++) s.eps[i] = s.rng.normal();
      s.xs = Float64Array.from(s.x0);
      s.t = 0;
      s.trails = Array.from({ length: HEROES }, () => []);
    },
    [P],
  );

  // new data → new particles at t = 0
  const [prevMix, setPrevMix] = useState(mix);
  if (prevMix !== mix) {
    setPrevMix(mix);
    setT(0);
    setPhase("idle");
  }
  useEffect(() => freshParticles(mix, 11), [mix, freshParticles]);

  const stopDemo = () => setDemo(false);

  const render = useCallback(() => {
    const g = ctx();
    const el = canvas.current;
    if (!g || !el) return;
    const pal = readPalette(el);
    const s = sim.current;
    g.clearRect(0, 0, cw, ch);
    drawGrid(g, VIEW, toPx, pal, 1);
    // training data
    drawDots(g, data, toPx, pal.l2, lData.on ? 2.6 : exact ? 3 : 1.5, lData.on ? 0.95 : exact ? 0.8 : 0.45);
    // score arrows at the current noise level
    if (showArrows && mix) {
      const ab = alphaBar(s.t);
      const a = Math.sqrt(ab), b = Math.sqrt(1 - ab);
      const o = new Float64Array(5);
      const nx = cw < 520 ? 13 : 19, ny = Math.round(nx * 0.72);
      g.save();
      g.globalAlpha = lScore.on ? 1 : 0.7;
      for (let i = 0; i < nx; i++)
        for (let j = 0; j < ny; j++) {
          const x = VIEW.x0 + ((i + 0.5) / nx) * (VIEW.x1 - VIEW.x0);
          const y = VIEW.y0 + ((j + 0.5) / ny) * (VIEW.y1 - VIEW.y0);
          posterior(mix, x, y, a, b, o);
          // direction of the score (aD − x), drawn with a capped length
          const dx = a * o[0] - x, dy = a * o[1] - y;
          const L = Math.hypot(dx, dy) || 1;
          const len = Math.min(0.75 * ((VIEW.x1 - VIEW.x0) / nx), L * 0.6 + 0.08);
          drawArrow(g, toPx(x, y), toPx(x + (dx / L) * len, y + (dy / L) * len), pal.l1, lScore.on ? 2.2 : 1.5, 5);
        }
      g.restore();
    }
    // the swarm
    drawCloud(g, s.xs, toPx, lXt.on ? pal.accent : pal.ink, cw < 520 ? 2 : 2.3, 0.85);
    // hero trails: older segments fade
    g.save();
    g.strokeStyle = pal.accent;
    g.lineWidth = 1.3;
    g.lineJoin = "round";
    for (const tr of s.trails) {
      for (let i = 1; i < tr.length; i++) {
        g.globalAlpha = 0.15 + 0.75 * (i / tr.length) ** 2;
        const [ax, ay] = toPx(tr[i - 1][0], tr[i - 1][1]);
        const [bx, by] = toPx(tr[i][0], tr[i][1]);
        g.beginPath();
        g.moveTo(ax, ay);
        g.lineTo(bx, by);
        g.stroke();
      }
    }
    g.restore();
    const heroes: number[] = [];
    for (let h = 0; h < HEROES && 2 * h + 1 < s.xs.length; h++) heroes.push(s.xs[2 * h], s.xs[2 * h + 1]);
    drawDots(g, heroes, toPx, pal.accent, 4.5, 1);
    // user strokes in draw mode
    if (src === "draw") {
      g.save();
      g.strokeStyle = pal.accent;
      g.globalAlpha = 0.5;
      g.lineWidth = 2;
      for (const L of strokes) {
        g.beginPath();
        L.forEach((p, i) => {
          const [px, py] = toPx(p[0], p[1]);
          if (i) g.lineTo(px, py);
          else g.moveTo(px, py);
        });
        g.stroke();
      }
      g.restore();
      if (!strokes.length) {
        g.fillStyle = pal.muted;
        g.font = "15px ui-sans-serif, system-ui";
        g.textAlign = "center";
        g.fillText("Draw a shape here with your finger or mouse", cw / 2, ch / 2);
      }
    }
  }, [ctx, canvas, toPx, cw, ch, data, exact, mix, showArrows, src, strokes, lData.on, lScore.on, lXt.on]);

  // repaint on any visible change
  useEffect(() => render(), [render, t, themeTick, phase]);

  const pushTrails = () => {
    const s = sim.current;
    for (let h = 0; h < HEROES && 2 * h + 1 < s.xs.length; h++) s.trails[h].push([s.xs[2 * h], s.xs[2 * h + 1]]);
  };

  const setNoise = (v: number) => {
    const s = sim.current;
    s.t = v;
    noiseTo(s.x0, s.eps, v, s.xs);
    setT(v);
  };

  const finishReverse = useCallback(() => {
    const s = sim.current;
    s.t = 0;
    setT(0);
    setPhase("idle");
    if (!mix) return;
    const off = offShape(mix, s.xs);
    const copies = copyRate(mix, s.xs, 0.02);
    setStats((st) => ({ off, copies, runs: st.runs + 1 }));
    // the new samples become the clean data for the next "Add noise"
    s.x0 = Float64Array.from(s.xs);
    for (let i = 0; i < s.eps.length; i++) s.eps[i] = s.rng.normal();
    announce(`Denoised: samples land on average ${fmt(off, 3)} from the data${exact ? `, ${Math.round(copies * 100)}% are copies of training points` : ""}.`);
  }, [announce, exact, mix]);

  const reverseStep = useCallback(() => {
    const s = sim.current;
    if (!mix || s.k <= 0) return true;
    const eta = sampler === "ddpm" ? 1 : 0;
    ddimStep(mix, s.xs, s.k / steps, (s.k - 1) / steps, eta, s.rng);
    s.k--;
    s.t = s.k / steps;
    pushTrails();
    return s.k <= 0;
  }, [mix, sampler, steps]);

  const startReverse = useCallback(
    (fromT?: number) => {
      const s = sim.current;
      if (!mix) return;
      const t0 = fromT ?? s.t;
      s.k = Math.max(1, Math.round(t0 * steps));
      // snap the current state onto the step grid's time
      s.t = s.k / steps;
      s.trails = Array.from({ length: HEROES }, () => []);
      pushTrails();
      if (reduced) {
        while (!reverseStep());
        finishReverse();
        return;
      }
      setPhase("reverse");
    },
    [mix, steps, reduced, reverseStep, finishReverse],
  );

  const startForward = () => {
    const s = sim.current;
    s.trails = Array.from({ length: HEROES }, () => []);
    if (reduced) {
      setNoise(1);
      return;
    }
    setPhase("forward");
  };

  // animation loop
  const clock = useRef(0);
  useRaf((phase !== "idle" || demo) && inView, (dt) => {
    const s = sim.current;
    if (phase === "forward") {
      const v = Math.min(1, s.t + dt / 1.6);
      setNoise(v);
      pushTrails();
      if (v >= 1) {
        setPhase("idle");
        announce("Pure noise: the shape is gone.");
        if (demo) clock.current = 0;
      }
    } else if (phase === "reverse") {
      // spread the steps over ~2.4 s (at least one step per frame)
      const per = Math.max(1, Math.round((steps / 2.4) * dt));
      let done = false;
      for (let i = 0; i < per && !done; i++) done = reverseStep();
      setT(s.t);
      if (done) {
        finishReverse();
        clock.current = 0;
      }
    } else if (demo) {
      clock.current += dt;
      if (clock.current > 1.2) {
        clock.current = 0;
        if (s.t >= 1) startReverse(1);
        else if (s.demoFresh) {
          s.demoFresh = false;
          startForward();
        } else {
          // next shape; it gets noised on the next beat
          s.demoShape = (s.demoShape + 1) % shapes.length;
          setSrc(shapes[s.demoShape]);
          s.demoFresh = true;
        }
      }
    }
  });

  // drawing
  const drawing = useRef<Pt[] | null>(null);
  const onDown = (e: React.PointerEvent) => {
    if (src !== "draw") return;
    stopDemo();
    (e.target as Element).setPointerCapture?.(e.pointerId);
    drawing.current = [toWorld(e.clientX, e.clientY)];
  };
  const onMove = (e: React.PointerEvent) => {
    const L = drawing.current;
    if (!L) return;
    const p = toWorld(e.clientX, e.clientY);
    const q = L[L.length - 1];
    if (Math.hypot(p[0] - q[0], p[1] - q[1]) > 0.03) {
      L.push(p);
      // live preview of the stroke
      const g = ctx();
      const el = canvas.current;
      if (g && el) {
        const pal = readPalette(el);
        g.strokeStyle = pal.accent;
        g.lineWidth = 2;
        g.beginPath();
        const [ax, ay] = toPx(q[0], q[1]);
        const [bx, by] = toPx(p[0], p[1]);
        g.moveTo(ax, ay);
        g.lineTo(bx, by);
        g.stroke();
      }
    }
  };
  const onUp = () => {
    const L = drawing.current;
    drawing.current = null;
    if (L) setStrokes((s) => [...s, L]);
  };

  const ab = alphaBar(t);
  const value =
    task?.on === "t" ? t : task?.on === "steps" ? steps : task?.on === "offShape" ? stats.off : task?.on === "copies" ? stats.copies : task?.on === "runs" ? stats.runs : task?.on === "drawn" ? (src === "draw" ? data.length : 0) : NaN;
  const done = useTask(task, value);
  const busy = phase !== "idle";

  const sourceOptions = [...shapes.map((s) => ({ id: s as Source, label: SHAPE_LABELS[s] })), ...(draw ? [{ id: "draw" as Source, label: "✎ Draw your own" }] : [])];

  return (
    <Frame
      title={title ?? "Diffusion: noise a shape, then un-noise it"}
      desc={`${src === "draw" ? `Your drawing, ${data.length} points` : SHAPE_LABELS[src]}. Noise level t = ${fmt(t, 2)}; ${Math.round(Math.sqrt(ab) * 100)}% of the signal kept. ${busy ? (phase === "reverse" ? "Denoising." : "Adding noise.") : ""} ${stats.runs ? `Last run: samples ${fmt(stats.off, 3)} from the data on average.` : ""}`}
      controls={
        <>
          <Choice
            label="Data"
            value={src}
            options={sourceOptions}
            onChange={(v) => {
              stopDemo();
              setSrc(v);
            }}
          />
          <div className="flex flex-wrap gap-2">
            <Button
              onClick={() => {
                stopDemo();
                startForward();
              }}
            >
              ☁ Add noise
            </Button>
            <Button
              onClick={() => {
                stopDemo();
                if (sim.current.t <= 0.001) setNoise(1);
                startReverse(sim.current.t);
              }}
            >
              ✦ Denoise
            </Button>
            <Button
              onClick={() => {
                stopDemo();
                const s = sim.current;
                if (phase !== "reverse") {
                  if (s.t <= 0.001) setNoise(1);
                  s.k = Math.max(1, Math.round(s.t * steps));
                  s.t = s.k / steps;
                }
                setPhase("idle");
                const fin = reverseStep();
                setT(s.t);
                if (fin) finishReverse();
                render();
              }}
            >
              Step ›
            </Button>
            {src === "draw" && (
              <Button
                onClick={() => {
                  setStrokes([]);
                }}
              >
                Clear drawing
              </Button>
            )}
            {arrowsToggle && (
              <Button onClick={() => setShowArrows((v) => !v)} pressed={showArrows}>
                ➚ Score arrows
              </Button>
            )}
            {memorize && (
              <Button
                onClick={() => {
                  stopDemo();
                  setExact((v) => !v);
                }}
                pressed={exact}
              >
                Few exact points
              </Button>
            )}
          </div>
          <Slider
            label="Noise t"
            value={t}
            min={0}
            max={1}
            step={0.01}
            format={(v) => fmt(v, 2)}
            onChange={(v) => {
              stopDemo();
              setPhase("idle");
              sim.current.trails = Array.from({ length: HEROES }, () => []);
              setNoise(v);
            }}
          />
          {!compact && (
            <>
              <Choice
                label="Sampler"
                value={sampler}
                options={[
                  { id: "ddpm", label: "DDPM (random)" },
                  { id: "ddim", label: "DDIM (no dice)" },
                ]}
                onChange={(v) => {
                  stopDemo();
                  setSampler(v);
                }}
              />
              <Slider
                label="Steps"
                value={steps}
                min={1}
                max={200}
                step={1}
                onChange={(v) => {
                  stopDemo();
                  setSteps(v);
                }}
              />
            </>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div ref={wrap} className="relative w-full select-none">
        <canvas
          ref={canvas}
          aria-hidden
          className={`block w-full rounded-lg ${src === "draw" ? "cursor-crosshair touch-none" : ""}`}
          style={{ height: ch }}
          onPointerDown={onDown}
          onPointerMove={onMove}
          onPointerUp={onUp}
          onPointerCancel={onUp}
        />
      </div>
      <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1">
        <LegendChip color="var(--link-2)" label="data x₀" linkProps={lData.props} on={lData.on} />
        <LegendChip color="var(--accent)" label="swarm xₜ" linkProps={lXt.props} on={lXt.on} />
        {showArrows && <LegendChip color="var(--link-1)" label="score ∇log pₜ" linkProps={lScore.props} on={lScore.on} />}
        <span {...lAbar.props} className={`flex min-w-0 flex-1 basis-56 items-center gap-2 text-xs ${lAbar.on ? "font-semibold" : ""}`}>
          <span className="shrink-0 text-muted">signal</span>
          <span className="relative flex h-2.5 flex-1 overflow-hidden rounded-full border border-line" aria-hidden>
            <span style={{ width: `${Math.sqrt(ab) * 100}%`, background: "var(--link-3)" }} />
            <span style={{ flex: 1, background: "var(--link-1)", opacity: 0.6 }} />
          </span>
          <span className="shrink-0 text-muted">noise</span>
        </span>
      </div>
      <div className="mt-2 flex flex-wrap gap-2">
        <Readout label="noise level t" value={fmt(t, 2)} />
        <Readout label="signal kept √ᾱ" value={fmt(Math.sqrt(ab), 2)} color="var(--link-3)" />
        <Readout label="steps" value={String(steps)} />
        <Readout label="off the shape" value={Number.isFinite(stats.off) ? fmt(stats.off, 3) : "—"} />
        {memorize && <Readout label="copies of training points" value={stats.runs ? `${Math.round(stats.copies * 100)}%` : "—"} />}
      </div>
    </Frame>
  );
}

export const demo: DiffusionSwarmProps = { shape: "swiss", memorize: true };
