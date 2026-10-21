"use client";
// @visual view
// @height 660
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { Choice } from "../../fourier/kit";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { makeRng } from "@/lib/math/probability";
import { langevinStep, makeMixture, noiseLevels, posterior, shares, tv, type Pt } from "@/lib/ml/generative";
import { Readout, drawArrow, drawCloud, readPalette, rgbOf, useThemeTick, useWorldCanvas, type View } from "./genKit";

type Well = { c: Pt; s: number };
type Mode = "plain" | "anneal";

export type LangevinSwarmProps = {
  /** Starting landscape: "two" (two far-apart valleys, default), "three" (narrow, wide and medium valleys), "one". */
  preset?: "two" | "three" | "one";
  /** Sampler: "plain" Langevin (default) or "anneal" (annealed Langevin, Song & Ermon 2019). */
  mode?: Mode;
  /** Offer the plain/annealed switch (default true). */
  annealToggle?: boolean;
  /** Start running on mount (default true). */
  autoplay?: boolean;
  /** Initial step size η (default 0.01). */
  step?: number;
  /** Initial temperature T (default 1). */
  temp?: number;
  title?: string;
  /**
   * on: "wells" (number of valleys), "balance" (total-variation gap between the swarm's share in each
   * valley and the true share, 0 = perfect), "temp" (temperature), "step" (step size), "spread" (mean
   * distance of particles from their valley's centre), "drops" (times the swarm was dropped).
   */
  task?: TaskSpec & { on?: "wells" | "balance" | "temp" | "step" | "spread" | "drops" };
};

const VIEW: View = { x0: -3, x1: 3, y0: -2.1, y1: 2.1 };
const PRESETS: Record<"two" | "three" | "one", Well[]> = {
  two: [
    { c: [-1.8, 0.2], s: 0.35 },
    { c: [1.8, -0.2], s: 0.35 },
  ],
  three: [
    { c: [-1.8, 0.4], s: 0.22 },
    { c: [1.5, 0.7], s: 0.5 },
    { c: [0.1, -1.1], s: 0.35 },
  ],
  one: [{ c: [0.3, 0], s: 0.6 }],
};
const RES_X = 150;

/**
 * LangevinSwarm — an energy landscape E(x) = −log p(x) (valleys = likely places) and a swarm of
 * particles following Langevin dynamics x ← x + η∇log p(x) + √(2ηT)·z: a push downhill plus a random
 * kick. p is a mixture of Gaussian valleys, so ∇log p is exact. Tap empty ground to dig a new valley,
 * drag a valley to move it; the Width slider reshapes the selected valley. Keyboard: focus the map,
 * arrows move the selected valley, N adds one, Delete removes it, Tab-able buttons do the rest.
 * "Drop swarm" releases every particle from the first valley. Annealed mode first blurs the landscape
 * (noise level σ from 2.5 down to 0.02) so particles can cross between valleys, then sharpens it.
 * Bars under the map compare the swarm's share in each valley with the true share (equal weights).
 * Break it: T = 0 collapses the swarm onto valley floors; a big η makes it explode.
 * Links: "energy" (1 blue, landscape), "grad" (5 accent, downhill push), "noise" (4 pink, random kick),
 * "eta" (3 yellow, step-size readout).
 */
export function LangevinSwarm({ preset = "two", mode: mode0 = "plain", annealToggle = true, autoplay = true, step: step0 = 0.01, temp: temp0 = 1, title, task }: LangevinSwarmProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const themeTick = useThemeTick();
  const { wrap, canvas, w: cw, h: ch, toPx, toWorld, ctx, inView } = useWorldCanvas(VIEW, 0.7);
  const [wells, setWells] = useState<Well[]>(PRESETS[preset]);
  const [sel, setSel] = useState(0);
  const [mode, setMode] = useState<Mode>(mode0);
  const [eta, setEta] = useState(step0);
  const [temp, setTemp] = useState(temp0);
  const [playing, setPlaying] = useState(autoplay);
  const [sigma, setSigma] = useState(0);
  const [drops, setDrops] = useState(0);
  const [share, setShare] = useState<number[]>([]);
  const [spread, setSpread] = useState(0);
  const lE = useLink("energy");
  const lG = useLink("grad");
  const lN = useLink("noise");
  const lEta = useLink("eta");

  const P = cw < 520 ? 450 : 700;
  const mix = useMemo(() => makeMixture(wells.map((w) => w.c), wells.map((w) => w.s * w.s)), [wells]);
  const truth = useMemo(() => wells.map(() => 1 / wells.length), [wells]);

  const sim = useRef({ xs: new Float64Array(0) as Float64Array, rng: makeRng(5), level: -1, levelFrames: 0, levels: [] as number[], frame: 0, kicks: [] as Pt[] });
  const landscape = useRef<{ img: HTMLCanvasElement | null; key: string }>({ img: null, key: "" });

  const drop = useCallback(
    (m: Mode) => {
      const s = sim.current;
      const c = wells[0]?.c ?? [0, 0];
      s.xs = new Float64Array(2 * P);
      for (let i = 0; i < s.xs.length; i += 2) {
        s.xs[i] = c[0] + 0.08 * s.rng.normal();
        s.xs[i + 1] = c[1] + 0.08 * s.rng.normal();
      }
      s.levels = m === "anneal" ? noiseLevels(2.5, 0.02, 12) : [];
      s.level = m === "anneal" ? 0 : -1;
      s.levelFrames = 0;
      if (reduced) {
        // jump to the end state
        const minVar = Math.min(...wells.map((w) => w.s * w.s));
        for (const sg of s.levels) for (let k = 0; k < 60; k++) langevinStep(mix, s.xs, 0.08 * (sg * sg + minVar), temp, sg, s.rng);
        for (let k = 0; k < 400; k++) langevinStep(mix, s.xs, Math.min(eta, 0.05), temp, 0, s.rng);
        s.level = -1;
      }
    },
    [P, wells, reduced, mix, temp, eta],
  );

  // (re)drop when the particle count changes (first measure)
  useEffect(() => drop(mode0), [P]); // eslint-disable-line react-hooks/exhaustive-deps

  const render = useCallback(
    (sg: number) => {
      const g = ctx();
      const el = canvas.current;
      if (!g || !el) return;
      const pal = readPalette(el);
      // energy landscape of the σ-blurred density, cached per (wells, σ, theme)
      const key = `${wells.map((w) => `${w.c[0]},${w.c[1]},${w.s}`).join("|")}|${sg.toFixed(3)}|${themeTick}|${lE.on}`;
      const L = landscape.current;
      if (L.key !== key) {
        const rx = RES_X, ry = Math.round(RES_X * 0.7);
        const off = L.img ?? document.createElement("canvas");
        off.width = rx;
        off.height = ry;
        const og = off.getContext("2d");
        if (og) {
          const im = og.createImageData(rx, ry);
          const E = new Float64Array(rx * ry);
          const o = new Float64Array(5);
          let emin = Infinity;
          for (let j = 0; j < ry; j++)
            for (let i = 0; i < rx; i++) {
              const x = VIEW.x0 + ((i + 0.5) / rx) * (VIEW.x1 - VIEW.x0);
              const y = VIEW.y1 - ((j + 0.5) / ry) * (VIEW.y1 - VIEW.y0);
              const e = -posterior(mix, x, y, 1, sg, o)[4];
              E[j * rx + i] = e;
              if (e < emin) emin = e;
            }
          const [sr, sgc, sb] = rgbOf(pal.surface);
          const [cr, cg, cb] = rgbOf(pal.l1);
          const [lr, lg, lb] = rgbOf(pal.muted);
          for (let k = 0; k < E.length; k++) {
            const d = E[k] - emin;
            const glow = Math.exp(-d / 3) * (lE.on ? 0.75 : 0.5);
            // soft contour bands every 1.5 nats (smooth, so no aliasing)
            const line = d < 12 ? 0.3 * ((1 + Math.cos((2 * Math.PI * d) / 1.5)) / 2) ** 10 : 0;
            im.data[4 * k] = sr + (cr - sr) * glow + (lr - sr) * line;
            im.data[4 * k + 1] = sgc + (cg - sgc) * glow + (lg - sgc) * line;
            im.data[4 * k + 2] = sb + (cb - sb) * glow + (lb - sb) * line;
            im.data[4 * k + 3] = 255;
          }
          og.putImageData(im, 0, 0);
        }
        L.img = off;
        L.key = key;
      }
      g.imageSmoothingEnabled = true;
      if (L.img) g.drawImage(L.img, 0, 0, cw, ch);
      // valley markers
      wells.forEach((w, i) => {
        const [px, py] = toPx(w.c[0], w.c[1]);
        g.strokeStyle = i === sel ? pal.ink : pal.muted;
        g.lineWidth = i === sel ? 1.5 : 1;
        g.setLineDash(i === sel ? [] : [3, 3]);
        g.beginPath();
        g.arc(px, py, Math.max(6, w.s * (cw / (VIEW.x1 - VIEW.x0))), 0, 2 * Math.PI);
        g.stroke();
        g.setLineDash([]);
      });
      const s = sim.current;
      drawCloud(g, s.xs, toPx, pal.ink, cw < 520 ? 2.2 : 2.6, 0.9);
      // three hero particles show the two forces
      const o = new Float64Array(5);
      for (let h = 0; h < 3 && 2 * h + 1 < s.xs.length; h++) {
        const x = s.xs[2 * h], y = s.xs[2 * h + 1];
        posterior(mix, x, y, 1, sg, o);
        const gl = Math.hypot(o[2], o[3]) || 1;
        const len = Math.min(0.55, 0.12 * gl);
        const a = toPx(x, y);
        drawArrow(g, a, toPx(x + (o[2] / gl) * len, y + (o[3] / gl) * len), pal.accent, lG.on ? 3 : 2, 6);
        const k = s.kicks[h];
        if (k && temp > 0) drawArrow(g, a, toPx(x + k[0] * 0.35, y + k[1] * 0.35), pal.l4, lN.on ? 3 : 2, 6);
        g.fillStyle = pal.accent;
        g.beginPath();
        g.arc(a[0], a[1], 4, 0, 2 * Math.PI);
        g.fill();
      }
    },
    [ctx, canvas, cw, ch, toPx, mix, wells, sel, themeTick, lE.on, lG.on, lN.on, temp],
  );

  const measure = useCallback(() => {
    const s = sim.current;
    if (!s.xs.length) return;
    const sh = shares(mix, s.xs);
    setShare(sh);
    let d = 0;
    for (let i = 0; i < s.xs.length; i += 2) {
      let best = Infinity;
      for (const w of wells) best = Math.min(best, Math.hypot(s.xs[i] - w.c[0], s.xs[i + 1] - w.c[1]));
      d += best;
    }
    setSpread(d / (s.xs.length / 2));
  }, [mix, wells]);

  useEffect(() => {
    render(sigma);
    measure();
  }, [render, measure, sigma]);

  useRaf(playing && inView, () => {
    const s = sim.current;
    let sg = 0;
    let stepEta = eta;
    if (s.level >= 0 && s.level < s.levels.length) {
      sg = s.levels[s.level];
      const minVar = Math.min(...wells.map((w) => w.s * w.s));
      stepEta = 0.08 * (sg * sg + minVar);
      s.levelFrames++;
      if (s.levelFrames > 16) {
        s.level++;
        s.levelFrames = 0;
        if (s.level >= s.levels.length) {
          s.level = -1;
          announce("Annealing finished: the landscape is sharp again.");
        }
      }
    }
    for (let k = 0; k < 3; k++) langevinStep(mix, s.xs, stepEta, temp, sg, s.rng);
    // keep exploded particles on screen so the failure is visible
    for (let i = 0; i < s.xs.length; i += 2) {
      if (!Number.isFinite(s.xs[i]) || !Number.isFinite(s.xs[i + 1])) {
        s.xs[i] = 0;
        s.xs[i + 1] = 0;
      }
      s.xs[i] = Math.max(VIEW.x0, Math.min(VIEW.x1, s.xs[i]));
      s.xs[i + 1] = Math.max(VIEW.y0, Math.min(VIEW.y1, s.xs[i + 1]));
    }
    s.kicks = [0, 1, 2].map(() => [s.rng.normal(), s.rng.normal()] as Pt);
    s.frame++;
    if (sg !== sigma) setSigma(sg);
    render(sg);
    if (s.frame % 10 === 0) measure();
  });

  // pointer: tap empty ground → new valley; drag a valley → move it
  const dragging = useRef<number | null>(null);
  const hit = (p: Pt) => wells.findIndex((w) => Math.hypot(w.c[0] - p[0], w.c[1] - p[1]) < Math.max(0.25, w.s));
  const onDown = (e: React.PointerEvent) => {
    const p = toWorld(e.clientX, e.clientY);
    const i = hit(p);
    (e.target as Element).setPointerCapture?.(e.pointerId);
    if (i >= 0) {
      dragging.current = i;
      setSel(i);
    } else if (wells.length < 6) {
      setWells((ws) => [...ws, { c: p, s: 0.35 }]);
      setSel(wells.length);
      dragging.current = wells.length;
      announce(`Valley ${wells.length + 1} dug.`);
    }
  };
  const onMove = (e: React.PointerEvent) => {
    const i = dragging.current;
    if (i === null) return;
    const p = toWorld(e.clientX, e.clientY);
    setWells((ws) => ws.map((w, k) => (k === i ? { ...w, c: [Math.max(VIEW.x0 + 0.2, Math.min(VIEW.x1 - 0.2, p[0])), Math.max(VIEW.y0 + 0.2, Math.min(VIEW.y1 - 0.2, p[1]))] } : w)));
  };
  const onUp = () => {
    dragging.current = null;
  };
  const addWell = () => {
    if (wells.length >= 6) return;
    setWells((ws) => [...ws, { c: [0, 0], s: 0.35 }]);
    setSel(wells.length);
  };
  const removeWell = () => {
    if (wells.length <= 1) return;
    setWells((ws) => ws.filter((_, k) => k !== sel));
    setSel(0);
  };
  const onKey = (e: React.KeyboardEvent) => {
    const d = e.shiftKey ? 0.4 : 0.1;
    const mv: Record<string, Pt> = { ArrowLeft: [-d, 0], ArrowRight: [d, 0], ArrowUp: [0, d], ArrowDown: [0, -d] };
    if (mv[e.key]) {
      e.preventDefault();
      setWells((ws) => ws.map((w, k) => (k === sel ? { ...w, c: [w.c[0] + mv[e.key][0], w.c[1] + mv[e.key][1]] } : w)));
    } else if (e.key === "n" || e.key === "N" || e.key === "+") addWell();
    else if (e.key === "Delete" || e.key === "Backspace") removeWell();
  };

  const balance = share.length === truth.length ? tv(share, truth) : 1;
  const value =
    task?.on === "wells" ? wells.length : task?.on === "balance" ? balance : task?.on === "temp" ? temp : task?.on === "step" ? eta : task?.on === "spread" ? spread : task?.on === "drops" ? drops : NaN;
  const done = useTask(task, value);
  const colors = ["var(--link-1)", "var(--link-2)", "var(--link-4)", "var(--link-3)", "var(--accent)", "var(--muted)"];

  return (
    <Frame
      title={title ?? "Langevin dynamics: roll downhill, plus a random kick"}
      desc={`${wells.length} valleys. Step size ${fmt(eta, 3)}, temperature ${fmt(temp, 2)}. Swarm shares: ${share.map((v) => `${Math.round(v * 100)}%`).join(", ")}; true share ${Math.round(100 / wells.length)}% each. ${sigma > 0 ? `Blur σ = ${fmt(sigma, 2)}.` : ""}`}
      controls={
        <>
          <div className="flex flex-wrap gap-2">
            <PlayButton playing={playing} onToggle={() => setPlaying((p) => !p)} />
            <Button
              onClick={() => {
                drop(mode);
                setDrops((d) => d + 1);
                setPlaying(true);
                announce(mode === "anneal" ? "Swarm dropped; annealing from a blurry landscape." : "Swarm dropped in the first valley.");
              }}
            >
              ⇣ Drop swarm
            </Button>
            <Button onClick={addWell}>＋ Valley</Button>
            <Button onClick={removeWell}>－ Valley</Button>
          </div>
          {annealToggle && (
            <Choice
              label="Sampler"
              value={mode}
              options={[
                { id: "plain", label: "Plain Langevin" },
                { id: "anneal", label: "Annealed (blur first)" },
              ]}
              onChange={(m) => {
                setMode(m);
                drop(m);
                setDrops((d) => d + 1);
                setPlaying(true);
              }}
            />
          )}
          <span {...lEta.props} className="contents">
            <Slider label="Step η" value={eta} min={0.002} max={0.3} step={0.002} format={(v) => fmt(v, 3)} onChange={setEta} color="var(--link-3)" />
          </span>
          <Slider label="Temperature T" value={temp} min={0} max={3} step={0.05} format={(v) => fmt(v, 2)} onChange={setTemp} />
          <Slider
            label={`Width of valley ${sel + 1}`}
            value={wells[sel]?.s ?? 0.35}
            min={0.12}
            max={0.9}
            step={0.01}
            format={(v) => fmt(v, 2)}
            onChange={(v) => setWells((ws) => ws.map((w, k) => (k === sel ? { ...w, s: v } : w)))}
          />
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div
        ref={wrap}
        role="group"
        tabIndex={0}
        aria-label="Energy landscape. Arrow keys move the selected valley, N adds a valley, Delete removes it."
        onKeyDown={onKey}
        className="relative w-full touch-none select-none rounded-lg focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent"
      >
        <canvas ref={canvas} aria-hidden className="block w-full cursor-pointer rounded-lg" style={{ height: ch }} onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} onPointerCancel={onUp} />
        {sigma > 0 && (
          <span className="pointer-events-none absolute left-2 top-2 rounded bg-surface/80 px-2 py-0.5 font-mono text-xs text-muted">blur σ = {fmt(sigma, 2)}</span>
        )}
      </div>
      <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs">
        <span {...lE.props} className={`inline-flex items-center gap-1.5 ${lE.on ? "font-semibold" : ""}`}>
          <span aria-hidden className="inline-block h-2.5 w-4 rounded-sm" style={{ background: "var(--link-1)", opacity: 0.6 }} />
          <span className="text-muted">valleys = low energy E</span>
        </span>
        <span {...lG.props} className={`inline-flex items-center gap-1.5 ${lG.on ? "font-semibold" : ""}`}>
          <span aria-hidden style={{ color: "var(--accent)" }}>➜</span>
          <span className="text-muted">downhill push −η∇E</span>
        </span>
        <span {...lN.props} className={`inline-flex items-center gap-1.5 ${lN.on ? "font-semibold" : ""}`}>
          <span aria-hidden style={{ color: "var(--link-4)" }}>➜</span>
          <span className="text-muted">random kick √(2ηT)·z</span>
        </span>
      </div>
      <div className="mt-2 grid gap-1" aria-label="Share of the swarm in each valley">
        {wells.map((w, i) => (
          <div key={i} className="flex items-center gap-2 text-xs">
            <button type="button" onClick={() => setSel(i)} aria-pressed={i === sel} className="min-h-6 w-20 shrink-0 rounded border border-line px-1 text-left aria-pressed:border-accent aria-pressed:text-accent">
              valley {i + 1}
            </button>
            <span className="relative h-3 flex-1 rounded-full border border-line" aria-hidden>
              <span className="absolute inset-y-0 left-0 rounded-full" style={{ width: `${(share[i] ?? 0) * 100}%`, background: colors[i % colors.length] }} />
              <span className="absolute inset-y-[-3px] w-0.5 bg-ink" style={{ left: `${truth[i] * 100}%` }} />
            </span>
            <span className="w-24 shrink-0 text-right font-mono tabular-nums">
              {Math.round((share[i] ?? 0) * 100)}% <span className="text-muted">/ {Math.round(truth[i] * 100)}%</span>
            </span>
          </div>
        ))}
      </div>
      <div className="mt-2 flex flex-wrap gap-2">
        <Readout label="balance gap (0 = perfect)" value={fmt(balance, 2)} color={balance < 0.1 ? "var(--ok)" : undefined} />
        <Readout label="spread from valley centres" value={fmt(spread, 2)} />
        <Readout label="step η" value={fmt(eta, 3)} color="var(--link-3)" />
      </div>
    </Frame>
  );
}

export const demo: LangevinSwarmProps = { preset: "two" };
