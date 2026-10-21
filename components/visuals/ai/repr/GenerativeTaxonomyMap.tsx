"use client";
// @visual view
// @height 860
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { makeRng, randn, type Rng } from "@/lib/ml/nn";
import {
  TARGETS, gmmFromStrokes, gmmLogPdf, gmmMarginalX, gmmPushforward, gmmSampleAR, langevinStep, reverseStep, sigmaLadder, type GMM, type V2,
} from "@/lib/ml/repr";
import { useThemeRGB, Pills } from "../aiKit";

export type Family = "ar" | "flow" | "latent" | "diffusion" | "energy" | "gan";

export type GenerativeTaxonomyMapProps = {
  title?: string;
  /** starting family (default "diffusion") */
  family?: Family;
  /** starting target: heart | spiral | moons | two (default heart) */
  target?: "heart" | "spiral" | "moons" | "two";
  /** samples per run (default 260) */
  count?: number;
  /** let the learner draw a target on the canvas (default true) */
  draw?: boolean;
  /** show the taxonomy tree (default true; false = just the family pills) */
  tree?: boolean;
  seed?: number;
  /** on: "visited" (number of families tried) | "drawn" (shapes drawn) | "steps" (sampling steps of the current family) */
  task?: TaskSpec & { on?: "visited" | "drawn" | "steps" };
};

const INFO: Record<Family, { name: string; kid: string; exact: string; steps: string; latent: string }> = {
  ar: { name: "Autoregressive", kid: "Make the picture one piece at a time: first pick left-right (from the blue curve at the bottom), then pick up-down given that choice.", exact: "exact", steps: "one per piece", latent: "none" },
  flow: { name: "Flow", kid: "Start with a fuzzy ball and smoothly stretch the whole sheet (see the grid bend) until the ball becomes the shape. No dice after the start.", exact: "exact", steps: "one smooth warp", latent: "same size as data" },
  latent: { name: "VAE / latent", kid: "Roll a hidden dial (the green bar) that says WHERE on the shape to go, then the decoder puts a dot there with a little wobble.", exact: "lower bound", steps: "1", latent: "small code" },
  diffusion: { name: "Diffusion", kid: "Start from pure static and remove a little noise at a time. Each step nudges every dot towards the shape, with a small random jiggle.", exact: "lower bound", steps: "many (60 here)", latent: "noisy copies" },
  energy: { name: "Energy", kid: "The shape is a valley on a bumpy map. Dots roll downhill while being shaken, and slowly settle into the valleys. Some get stuck!", exact: "up to a constant", steps: "very many", latent: "none" },
  gan: { name: "GAN", kid: "A forger turns random noise into dots in ONE jump. A detective tried to tell fakes from real; here the forger is already trained (by hand).", exact: "none", steps: "1", latent: "noise code" },
};
const ORDER: Family[] = ["ar", "flow", "latent", "diffusion", "energy", "gan"];
const S = 400;
const E = 1.35;
const cx = (x: number) => ((x + E) / (2 * E)) * S;
const cy = (y: number) => S - ((y + E) / (2 * E)) * S;

type Particle = { p: V2; from: V2; age: number; z?: number };
type Sim = { parts: Particle[]; grid: V2[][]; t: number; step: number; made: number; rng: Rng; arCur: { x1: number; x2: number } | null; hold: number };

const SIGS = sigmaLadder(60, 1.1, 0.01);

/**
 * GenerativeTaxonomyMap — the family tree of generative models, each one running for real on the same 2D target
 * (a mixture of small Gaussians along a shape you pick or DRAW on the canvas). Tap a leaf: autoregressive
 * (exact x₁ then x₂ | x₁), flow (the probability-flow ODE — a deterministic, invertible warp; the grid shows it),
 * VAE/latent (a hidden code decoded plus noise), diffusion (reverse SDE from noise, 60 steps), energy-based
 * (Langevin walkers on −log p, which mix slowly) and GAN (a one-step pushforward; the generator here is built by
 * hand, not trained). Scores come from the exact density, so every sampler is mathematically correct.
 * Badges: what each family gives you (likelihood, sampling cost, latent code).
 * Links: "data" (1 blue, target density), "samples" (5 accent), "warp" (4 pink, flow grid / diffusion trails),
 * "latent" (2 green, codes), "noise" (3 yellow, the starting noise).
 */
export function GenerativeTaxonomyMap({ title = "The generative model zoo", family: f0 = "diffusion", target: t0 = "heart", count = 260, draw = true, tree = true, seed = 3, task }: GenerativeTaxonomyMapProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const rgb = useThemeRGB();
  const [family, setFamily] = useState<Family>(f0);
  const [target, setTarget] = useState<string>(t0);
  const [drawn, setDrawn] = useState<V2[][]>([]);
  const [nDrawn, setNDrawn] = useState(0);
  const [visited, setVisited] = useState<Set<Family>>(new Set([f0]));
  const [playing, setPlaying] = useState(!reduced);
  const [steps, setSteps] = useState(0);
  const cv = useRef<HTMLCanvasElement>(null);
  const bg = useRef<HTMLCanvasElement | null>(null);
  const sim = useRef<Sim | null>(null);
  const pen = useRef<V2[] | null>(null);
  const dL = useLink("data");
  const sL = useLink("samples");
  const wL = useLink("warp");
  const lL = useLink("latent");
  const nL = useLink("noise");
  const strokes = target === "drawn" && drawn.length ? drawn : TARGETS[target in TARGETS ? target : "heart"];
  const g: GMM = useMemo(() => gmmFromStrokes(strokes, 44, 0.055), [strokes]);
  const done = useTask(task, { visited: visited.size, drawn: nDrawn, steps }[task?.on ?? "visited"]);

  // density background (offscreen, 100×100)
  useEffect(() => {
    const n = 100;
    const off = document.createElement("canvas");
    off.width = n;
    off.height = n;
    const ctx = off.getContext("2d")!;
    const img = ctx.createImageData(n, n);
    const vals: number[] = [];
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) vals.push(Math.exp(gmmLogPdf(g, -E + ((i + 0.5) / n) * 2 * E, E - ((j + 0.5) / n) * 2 * E)));
    const mx = Math.max(...vals);
    const b = rgb["--surface"];
    const c = rgb["--link-1"];
    const strength = family === "energy" ? 0.75 : 0.42;
    vals.forEach((v, k) => {
      const t = Math.sqrt(v / mx) * strength;
      img.data[4 * k] = b[0] + (c[0] - b[0]) * t;
      img.data[4 * k + 1] = b[1] + (c[1] - b[1]) * t;
      img.data[4 * k + 2] = b[2] + (c[2] - b[2]) * t;
      img.data[4 * k + 3] = 255;
    });
    ctx.putImageData(img, 0, 0);
    bg.current = off;
  }, [g, rgb, family]);

  const reset = () => {
    const rng = makeRng(seed + Math.floor(Math.random() * 1000));
    const parts: Particle[] = [];
    let grid: V2[][] = [];
    if (family === "flow" || family === "diffusion") {
      for (let i = 0; i < count; i++) { const p: V2 = [SIGS[0] * randn(rng), SIGS[0] * randn(rng)]; parts.push({ p, from: p, age: 0 }); }
      if (family === "flow") {
        const L = 2 * SIGS[0];
        grid = [];
        for (let a = -3; a <= 3; a++) {
          grid.push(Array.from({ length: 25 }, (_, i) => [(a / 3) * L, -L + (i / 24) * 2 * L] as V2));
          grid.push(Array.from({ length: 25 }, (_, i) => [-L + (i / 24) * 2 * L, (a / 3) * L] as V2));
        }
      }
    } else if (family === "energy") {
      for (let i = 0; i < count; i++) { const p: V2 = [(rng() * 2 - 1) * 1.2, (rng() * 2 - 1) * 1.2]; parts.push({ p, from: p, age: 0 }); }
    } else if (family === "gan") {
      for (let i = 0; i < count; i++) { const z: V2 = [randn(rng), randn(rng)]; const z3 = randn(rng); const p: V2 = [z[0] * 0.3 - 0.9, z[1] * 0.3 - 0.9]; parts.push({ p, from: p, age: 0, z: z3 }); (parts[i] as Particle & { to?: V2 }).to = gmmPushforward(g, z[0], z[1], z3); }
    }
    sim.current = { parts, grid, t: 0, step: 0, made: 0, rng, arCur: null, hold: 0 };
    setSteps(0);
  };

  const advance = (dt: number) => {
    const s = sim.current;
    if (!s) return;
    s.t += dt;
    if (family === "flow" || family === "diffusion") {
      if (s.step < SIGS.length - 1) {
        const k = s.step;
        const stoch = family === "diffusion";
        s.parts.forEach((q) => { q.from = q.p; q.p = reverseStep(g, q.p, SIGS[k], SIGS[k + 1], stoch ? s.rng : null); });
        if (!stoch) s.grid = s.grid.map((line) => line.map((p) => reverseStep(g, p, SIGS[k], SIGS[k + 1], null)));
        s.step++;
      } else if ((s.hold += dt) > 2.2) reset();
    } else if (family === "energy") {
      for (let r = 0; r < 3; r++) s.parts.forEach((q) => { q.from = q.p; q.p = langevinStep(g, q.p, 0.0006, s.rng); });
      s.step += 3;
      if (s.step > 1500) reset();
    } else if (family === "gan") {
      s.step = s.t > 0.4 ? 1 : 0;
      const k = Math.max(0, Math.min(1, (s.t - 0.4) / 0.7));
      const e = k * k * (3 - 2 * k);
      s.parts.forEach((q) => { const to = (q as Particle & { to: V2 }).to; q.p = [q.from[0] + (to[0] - q.from[0]) * e, q.from[1] + (to[1] - q.from[1]) * e]; });
      if (s.t > 3.5) reset();
    } else {
      // ar and latent: slow first samples, then fast
      const slow = s.made < 5;
      const want = slow ? (s.t > 0.75 ? 1 : 0) : 4;
      for (let w = 0; w < want && s.made < count; w++) {
        if (family === "ar") {
          const r = gmmSampleAR(g, s.rng);
          s.arCur = { x1: r.x1, x2: r.x2 };
          s.parts.push({ p: [r.x1, r.x2], from: [r.x1, -E], age: 0 });
        } else {
          const z1 = randn(s.rng);
          const p = gmmPushforward(g, z1, randn(s.rng), randn(s.rng));
          s.parts.push({ p, from: [(Math.max(-3, Math.min(3, z1)) / 3) * E * 0.9, -E + 0.12], age: 0, z: z1 });
        }
        s.made++;
        s.step++;
        if (slow) s.t = 0;
      }
      if (s.made >= count && (s.hold += dt) > 2.5) reset();
    }
    s.parts.forEach((q) => (q.age += dt));
  };
  const fastForward = () => {
    const s = sim.current;
    if (!s) return;
    if (family === "flow" || family === "diffusion") while (s.step < SIGS.length - 1) advance(0);
    else if (family === "energy") for (let i = 0; i < 300; i++) advance(0);
    else if (family === "gan") advance(2);
    else { s.made = 5; for (let i = 0; i < 80; i++) advance(0.016); s.parts.forEach((q) => (q.age = 9)); }
    setSteps(s.step);
  };

  const paint = () => {
    const c = cv.current;
    const ctx = c?.getContext("2d");
    const s = sim.current;
    if (!c || !ctx || !s) return;
    const col = (k: keyof typeof rgb, a = 1) => `rgba(${rgb[k][0]},${rgb[k][1]},${rgb[k][2]},${a})`;
    ctx.fillStyle = col("--surface");
    ctx.fillRect(0, 0, S, S);
    if (bg.current) { ctx.imageSmoothingEnabled = true; ctx.drawImage(bg.current, 0, 0, S, S); }
    // flow grid
    if (family === "flow") {
      ctx.strokeStyle = col("--link-4", 0.55);
      ctx.lineWidth = 1;
      for (const line of s.grid) { ctx.beginPath(); line.forEach((p, i) => (i ? ctx.lineTo(cx(p[0]), cy(p[1])) : ctx.moveTo(cx(p[0]), cy(p[1])))); ctx.stroke(); }
    }
    if (family === "ar") {
      // marginal p(x1) along the bottom
      ctx.strokeStyle = col("--link-1", 0.9);
      ctx.lineWidth = 2;
      ctx.beginPath();
      let mx = 0;
      const vals = Array.from({ length: 101 }, (_, i) => { const v = gmmMarginalX(g, -E + (i / 100) * 2 * E); mx = Math.max(mx, v); return v; });
      vals.forEach((v, i) => { const X = (i / 100) * S; const Y = S - 4 - (v / mx) * 50; if (i) ctx.lineTo(X, Y); else ctx.moveTo(X, Y); });
      ctx.stroke();
      if (s.arCur && s.made <= 6) {
        const x = cx(s.arCur.x1);
        ctx.strokeStyle = col("--accent", 0.8);
        ctx.setLineDash([4, 3]);
        ctx.beginPath(); ctx.moveTo(x, S); ctx.lineTo(x, 0); ctx.stroke();
        ctx.setLineDash([]);
        // conditional p(x2 | x1) drawn sideways along the line
        const v = g.s * g.s;
        const w = g.means.map(([a]) => Math.exp(-((s.arCur!.x1 - a) ** 2) / (2 * v)));
        const tot = w.reduce((a, b) => a + b, 0) || 1;
        ctx.strokeStyle = col("--accent");
        ctx.beginPath();
        let cm = 0;
        const cond = Array.from({ length: 121 }, (_, i) => { const y = -E + (i / 120) * 2 * E; const d = g.means.reduce((acc, m, k) => acc + (w[k] / tot) * Math.exp(-((y - m[1]) ** 2) / (2 * v)), 0); cm = Math.max(cm, d); return [y, d]; });
        cond.forEach(([y, d], i) => { const X = x + (d / cm) * 40; const Y = cy(y); if (i) ctx.lineTo(X, Y); else ctx.moveTo(X, Y); });
        ctx.stroke();
      }
    }
    if (family === "latent") {
      ctx.fillStyle = col("--link-2", 0.25);
      ctx.fillRect(cx(-E * 0.9), cy(-E + 0.12) - 5, cx(E * 0.9) - cx(-E * 0.9), 10);
      ctx.fillStyle = col("--link-2");
      ctx.font = "12px ui-sans-serif, system-ui";
      ctx.fillText("hidden code z", cx(-E * 0.9), cy(-E + 0.12) - 9);
    }
    // particles
    for (const q of s.parts) {
      let p = q.p;
      if ((family === "ar" || family === "latent") && q.age < 0.5) {
        const k = q.age / 0.5;
        p = [q.from[0] + (q.p[0] - q.from[0]) * k, q.from[1] + (q.p[1] - q.from[1]) * k];
        if (family === "latent") { ctx.fillStyle = col("--link-2"); ctx.beginPath(); ctx.arc(cx(q.from[0]), cy(q.from[1]), 4, 0, 7); ctx.fill(); }
      }
      if (family === "diffusion" || family === "energy") {
        ctx.strokeStyle = col("--link-4", 0.45);
        ctx.beginPath(); ctx.moveTo(cx(q.from[0]), cy(q.from[1])); ctx.lineTo(cx(p[0]), cy(p[1])); ctx.stroke();
      }
      const early = (family === "flow" || family === "diffusion") && s.step < 6;
      ctx.fillStyle = early ? col("--link-3") : col("--accent");
      ctx.beginPath(); ctx.arc(cx(p[0]), cy(p[1]), 2.6, 0, 7); ctx.fill();
    }
    // the learner's pen stroke
    if (pen.current && pen.current.length > 1) {
      ctx.strokeStyle = col("--ink");
      ctx.lineWidth = 3;
      ctx.beginPath();
      pen.current.forEach((p, i) => (i ? ctx.lineTo(cx(p[0]), cy(p[1])) : ctx.moveTo(cx(p[0]), cy(p[1]))));
      ctx.stroke();
    }
  };

  // restart whenever the family or target changes
  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- the simulation lives outside React; reset() also zeroes the step readout
    reset();
    if (reduced) fastForward();
    paint();
    // eslint-disable-next-line react-hooks/exhaustive-deps -- reset/paint read the latest props through closures
  }, [family, g, reduced]);

  useRaf(playing, (dt) => {
    advance(dt);
    paint();
    const st = sim.current?.step ?? 0;
    if (st !== steps) setSteps(st);
  });
  // repaint once on theme change / when paused
  useEffect(() => { paint(); });

  const pick = (f: Family) => {
    setFamily(f);
    setVisited((v) => new Set(v).add(f));
    announce(`${INFO[f].name}: ${INFO[f].kid}`);
  };
  const toPlane = (e: React.PointerEvent): V2 => {
    const r = cv.current!.getBoundingClientRect();
    return [((e.clientX - r.left) / r.width) * 2 * E - E, E - ((e.clientY - r.top) / r.height) * 2 * E];
  };
  const info = INFO[family];
  // tree layout
  const LX = ORDER.map((_, i) => 36 + i * 65.6);
  const leafY = 108;

  return (
    <Frame
      title={title}
      desc={`${info.name} is generating samples of the ${target === "drawn" ? "shape you drew" : target}. Likelihood: ${info.exact}. Sampling steps: ${info.steps}. ${steps} steps so far.`}
      controls={
        <>
          <PlayButton playing={playing} onToggle={() => setPlaying(!playing)} />
          <Button onClick={() => { reset(); if (reduced) fastForward(); paint(); }}>↻ Again</Button>
          <Pills label="shape" value={target} options={[{ v: "heart", label: "heart" }, { v: "spiral", label: "spiral" }, { v: "moons", label: "moons" }, { v: "two", label: "a 2" }, ...(drawn.length ? [{ v: "drawn", label: "my drawing" }] : [])]} onChange={(t) => setTarget(t)} />
          {!tree && <Pills label="family" value={family} options={ORDER.map((f) => ({ v: f, label: INFO[f].name }))} onChange={pick} />}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {tree && (
        <svg viewBox="0 0 400 140" className="mb-2 w-full" role="group" aria-label="Family tree of generative models. Each leaf is a button.">
          <g stroke="var(--line)" strokeWidth={1.5} fill="none" aria-hidden>
            <path d={`M200,22 V34 M120,34 H${LX[5]} M120,34 V48 M${LX[5]},34 V100`} />
            <path d={`M120,64 V72 M${(LX[0] + LX[1]) / 2},72 H${LX[3]} M${(LX[0] + LX[1]) / 2},72 V75 M${LX[3]},72 V75`} />
            <path d={`M${LX[0]},88 H${LX[1]} M${LX[0]},88 V100 M${LX[1]},88 V100 M${LX[2]},88 H${LX[4]} M${LX[2]},88 V100 M${LX[3]},88 V100 M${LX[4]},88 V100`} />
          </g>
          <text x={200} y={16} textAnchor="middle" fontSize={13} fontWeight={700} fill="var(--ink)">generative models</text>
          <text x={120} y={60} textAnchor="middle" fontSize={12} fill="var(--link-1)">write down p(x)</text>
          <text x={LX[5] - 4} y={60} textAnchor="end" fontSize={12} fill="var(--muted)">only make samples</text>
          <text x={(LX[0] + LX[1]) / 2} y={84} textAnchor="middle" fontSize={11} fill="var(--muted)">exact</text>
          <text x={LX[3]} y={84} textAnchor="middle" fontSize={11} fill="var(--muted)">approximate</text>
          {ORDER.map((f, i) => {
            const on = f === family;
            const lines = f === "ar" ? ["Auto-", "regressive"] : f === "latent" ? ["VAE"] : [INFO[f].name];
            return (
              <g key={f} role="button" tabIndex={0} aria-pressed={on} aria-label={`${lines.join("")}${f === "latent" ? " (latent variable)" : ""}`} onClick={() => pick(f)} onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(f); } }} style={{ cursor: "pointer" }}>
                <rect x={LX[i] - 31} y={leafY - 8} width={62} height={36} rx={8} fill={on ? "var(--accent)" : "var(--surface-2)"} stroke={on ? "var(--accent)" : visited.has(f) ? "var(--ink)" : "var(--line)"} strokeWidth={1.5} />
                {lines.map((t, k) => <text key={k} x={LX[i]} y={leafY + (lines.length === 1 ? 14 : 7 + k * 13)} textAnchor="middle" fontSize={lines.length === 1 ? 12 : 10.5} fontWeight={600} fill={on ? "var(--surface)" : "var(--ink)"}>{t}</text>)}
              </g>
            );
          })}
        </svg>
      )}
      <div className="grid items-start gap-3 sm:grid-cols-[minmax(0,1fr)_minmax(0,13rem)]">
        <div className="relative mx-auto w-full max-w-md" {...sL.props}>
          <canvas ref={cv} width={S} height={S} aria-hidden className={`w-full touch-none rounded-xl border border-line ${draw ? "cursor-crosshair" : ""}`}
            onPointerDown={(e) => { if (!draw) return; cv.current!.setPointerCapture(e.pointerId); pen.current = [toPlane(e)]; }}
            onPointerMove={(e) => { if (pen.current) { pen.current.push(toPlane(e)); if (!playing) paint(); } }}
            onPointerUp={() => {
              const st = pen.current;
              pen.current = null;
              if (st && st.length > 4) {
                setDrawn([st]);
                setTarget("drawn");
                setNDrawn((k) => k + 1);
                announce(`New shape drawn. ${info.name} now makes it.`);
              }
            }}
          />
          {draw && <p className="mt-1 text-xs text-muted">✏️ Draw any shape on the canvas: every model learns it instantly.</p>}
        </div>
        <div className="space-y-2 text-sm">
          <p className="font-semibold" style={{ color: "var(--accent)" }}>{info.name}</p>
          <p>{info.kid}</p>
          <dl className="grid grid-cols-[auto_1fr] gap-x-2 gap-y-1 text-xs">
            <dt className="text-muted" {...dL.props}>likelihood p(x)</dt><dd className="font-mono">{info.exact}</dd>
            <dt className="text-muted" {...wL.props}>steps per sample</dt><dd className="font-mono">{info.steps}</dd>
            <dt className="text-muted" {...lL.props}>hidden code</dt><dd className="font-mono">{info.latent}</dd>
            <dt className="text-muted" {...nL.props}>steps run</dt><dd className="font-mono tabular-nums">{fmt(steps, 0)}</dd>
          </dl>
        </div>
      </div>
    </Frame>
  );
}

export const demo: GenerativeTaxonomyMapProps = {};
