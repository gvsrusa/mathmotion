"use client";
// @visual view
// @height 780
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { makeRng } from "@/lib/ml/nn";
import { FVSBN, binarize, independentBits, makeDoodles } from "@/lib/ml/repr";
import { PixelSheet } from "./pix";

export type PixelByPixelProps = {
  title?: string;
  /** doodle kinds the model learns (default 0, 1, 7, ring, plus) */
  kinds?: string[];
  /** training steps (full-batch Adam) before it is ready (default 160) */
  trainSteps?: number;
  /** starting temperature (default 1) */
  temperature?: number;
  /** starting number of prompt rows you draw yourself (default 0) */
  prompt?: number;
  seed?: number;
  /** start drawing a picture by itself once trained and on screen (default false) */
  autoplay?: boolean;
  /**
   * on: "samples" (pictures finished) | "temperature" | "bits" (−log₂ p of the last finished picture) |
   * "prompt" (prompt rows) | "repeats" (identical pictures in the gallery)
   */
  task?: TaskSpec & { on?: "samples" | "temperature" | "bits" | "prompt" | "repeats" };
};

const N = 10;
const NP = N * N;
/** One trained model per (kinds, seed), shared by every PixelByPixel on the page: the first one trains it. */
const CACHE = new Map<string, { model: FVSBN; steps: number; bits: number }>();

/**
 * PixelByPixel — an autoregressive model drawing 10×10 black-and-white doodles one pixel at a time, in reading
 * order. It is a fully visible sigmoid belief network trained right here on 300 doodles (watch the bits per picture
 * fall from 100 toward ~20). For each pixel it looks at every pixel already drawn (blue context) and says how
 * likely ink is (the orange gauge); a weighted coin decides. The running total −log₂ p is the picture's exact
 * "surprise" in bits. Draw the top rows yourself (prompt rows) and it finishes your drawing. Temperature 0 always
 * takes the likelier option (every picture identical); high temperature turns into static.
 * Links: "prob" (5 accent, p(xᵢ = 1 | x<ᵢ)), "context" (1 blue, pixels already drawn), "pixel" (2 green, current
 * pixel), "bits" (4 pink, log-likelihood), "prompt" (3 yellow, your rows).
 */
export function PixelByPixel({ title = "Drawing one pixel at a time", kinds = ["0", "1", "7", "ring", "plus"], trainSteps = 160, temperature: T0 = 1, prompt: pr0 = 0, seed = 1, autoplay = false, task }: PixelByPixelProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const kindKey = kinds.join(",");
  const data = useMemo(() => makeDoodles({ size: N, perKind: 60, kinds: kindKey.split(","), seed }).X.map(binarize), [kindKey, seed]);
  const base = useMemo(() => independentBits(data), [data]);
  const key = `${kindKey}|${seed}`;
  const shared = useMemo(() => {
    let c = CACHE.get(key);
    if (!c) CACHE.set(key, (c = { model: new FVSBN(NP), steps: 0, bits: NP }));
    return c;
  }, [key]);
  const model = shared.model;
  const [trained, setTrained] = useState(shared.steps);
  const [bits, setBits] = useState(shared.bits);
  const [T, setT] = useState(T0);
  const [rows, setRows] = useState(pr0);
  const [img, setImg] = useState<Uint8Array>(() => new Uint8Array(NP));
  const [cursor, setCursor] = useState(pr0 * N);
  const [running, setRunning] = useState(false);
  const [speed, setSpeed] = useState(12);
  const [logp, setLogp] = useState(0);
  const [gallery, setGallery] = useState<{ x: Uint8Array; bits: number }[]>([]);
  const [count, setCount] = useState(0);
  const acc = useRef(0);
  const rng = useRef(makeRng(seed * 13 + 1));
  const ready = trained >= trainSteps;
  const pL = useLink("prob");
  const cL = useLink("context");
  const xL = useLink("pixel");
  const bL = useLink("bits");
  const rL = useLink("prompt");

  // train in small chunks (≈ 5 ms each) so the page stays responsive; shows the learning curve live
  useEffect(() => {
    if (ready) return;
    let alive = true;
    let id = 0;
    const tick = () => {
      if (!alive) return;
      const t0 = performance.now();
      while (shared.steps < trainSteps && performance.now() - t0 < 7) { shared.bits = model.trainStep(data, 0.05, 1e-3); shared.steps++; }
      setTrained(shared.steps);
      setBits(shared.bits);
      id = window.setTimeout(tick, 16);
    };
    id = window.setTimeout(tick, 30);
    return () => { alive = false; clearTimeout(id); };
  }, [ready, model, data, shared, trainSteps]);
  useEffect(() => { if (ready) announce("The model has learned. Press Draw."); }, [ready, announce]);

  const p = ready && cursor < NP ? model.prob(img, cursor, T) : NaN;
  const finish = (x: Uint8Array, lp: number) => {
    setGallery((g) => [{ x, bits: -lp }, ...g].slice(0, 8));
    setCount((c) => c + 1);
    setRunning(false);
    announce(`Finished a picture. Surprise ${fmt(-lp, 1)} bits.`);
  };
  /** draw one more pixel; returns false when done */
  const stepOnce = (x: Uint8Array, at: number, lp: number) => {
    const q = model.prob(x, at, T);
    const v = rng.current() < q ? 1 : 0;
    x[at] = v;
    const pl = model.prob(x, at, 1); // likelihood is measured with the trained model (T = 1)
    return lp + Math.log2(Math.max(1e-12, v ? pl : 1 - pl));
  };
  const start = () => {
    const x = new Uint8Array(NP);
    for (let i = 0; i < rows * N; i++) x[i] = img[i];
    let lp = 0;
    for (let i = 0; i < rows * N; i++) { const q = model.prob(x, i, 1); lp += Math.log2(Math.max(1e-12, x[i] ? q : 1 - q)); }
    if (reduced) {
      for (let i = rows * N; i < NP; i++) lp = stepOnce(x, i, lp);
      setImg(x); setCursor(NP); setLogp(lp); finish(x, lp);
      return;
    }
    setImg(x); setCursor(rows * N); setLogp(lp); setRunning(true);
  };
  const box = useRef<HTMLDivElement>(null);
  const auto = useRef(autoplay);
  useEffect(() => {
    if (!ready || !auto.current || reduced || !box.current) return;
    const io = new IntersectionObserver(([e]) => {
      if (e.isIntersecting && auto.current) { auto.current = false; start(); }
    }, { threshold: 0.4 });
    io.observe(box.current);
    return () => io.disconnect();
  });
  useRaf(running, (dt) => {
    acc.current += dt * speed;
    if (acc.current < 1) return;
    const x = img.slice();
    let c = cursor;
    let lp = logp;
    while (acc.current >= 1 && c < NP) { lp = stepOnce(x, c, lp); c++; acc.current -= 1; }
    setImg(x); setCursor(c); setLogp(lp);
    if (c >= NP) finish(x, lp);
  });
  const oneStep = () => {
    if (!ready) return;
    let x = img;
    let c = cursor;
    let lp = logp;
    if (c >= NP || c < rows * N) { x = new Uint8Array(NP); for (let i = 0; i < rows * N; i++) x[i] = img[i]; c = rows * N; lp = 0; }
    x = x.slice();
    lp = stepOnce(x, c, lp);
    setImg(x); setCursor(c + 1); setLogp(lp);
    announce(`Pixel ${c + 1}: chance of ink was ${fmt(model.prob(x, c, T) * 100, 0)} percent; drew ${x[c] ? "ink" : "blank"}.`);
    if (c + 1 >= NP) finish(x, lp);
  };
  const togglePixel = (i: number) => {
    if (running || i >= rows * N) return;
    const x = img.slice();
    x[i] = x[i] ? 0 : 1;
    for (let k = rows * N; k < NP; k++) x[k] = 0;
    setImg(x); setCursor(rows * N);
  };
  const repeats = gallery.length - new Set(gallery.map((g) => g.x.join(""))).size;
  const tv = { samples: count, temperature: T, bits: gallery[0]?.bits ?? NaN, prompt: rows, repeats };
  const done = useTask(task, tv[task?.on ?? "samples"]);
  const galleryData = useMemo(() => { const a = new Float32Array(8 * NP); gallery.forEach((g, q) => a.set(g.x, q * NP)); return a; }, [gallery]);
  const C = 34;

  return (
    <Frame
      title={title}
      desc={ready ? `Pixel ${Math.min(cursor + 1, NP)} of ${NP}. ${Number.isFinite(p) ? `Chance of ink ${fmt(p * 100, 0)} percent.` : ""} Surprise so far ${fmt(-logp, 1)} bits. Temperature ${fmt(T)}.` : `Learning: ${fmt(bits, 1)} bits per picture after ${trained} steps.`}
      controls={
        <>
          <Button onClick={() => (running ? setRunning(false) : start())}>{running ? "❚❚ Stop" : "✏️ Draw a picture"}</Button>
          <Button onClick={oneStep}>One pixel ▸</Button>
          <Slider label="temperature" value={T} min={0} max={2.5} step={0.05} onChange={setT} format={(v) => fmt(v)} color="var(--accent)" />
          <Slider label="your rows" value={rows} min={0} max={7} step={1} onChange={(v) => { setRows(v); setCursor(v * N); setRunning(false); }} color="var(--link-3)" />
          <Slider label="speed" value={speed} min={2} max={60} step={1} onChange={setSpeed} format={(v) => `${v}/s`} />
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {!ready && (
        <div className="mb-2 rounded-lg border border-line px-3 py-2 text-sm" aria-live="polite">
          Learning from 300 doodles… surprise per picture <span className="font-mono" style={{ color: "var(--link-4)" }}>{fmt(bits, 1)} bits</span>
          <div className="mt-1 h-2 w-full overflow-hidden rounded bg-surface-2"><div className="h-full" style={{ width: `${(100 * trained) / trainSteps}%`, background: "var(--accent)" }} /></div>
        </div>
      )}
      <div ref={box} className="grid items-start gap-4 sm:grid-cols-[minmax(0,1fr)_minmax(0,13rem)]">
        <svg viewBox={`0 0 ${N * C} ${N * C}`} className="mx-auto w-full max-w-sm rounded-xl border border-line bg-surface-2" role="group" aria-label={`Canvas, ${N} by ${N} pixels. The top ${rows} rows are yours: use the pixel buttons to toggle them.`}>
          {Array.from({ length: NP }, (_, i) => {
            const r = Math.floor(i / N);
            const c = i % N;
            const mine = i < rows * N;
            const drawnYet = i < cursor;
            const cur = i === cursor && ready && cursor < NP;
            const fill = drawnYet || mine ? (img[i] ? "var(--ink)" : "var(--surface)") : "transparent";
            return (
              <g key={i} {...(cur ? xL.props : drawnYet ? cL.props : {})}>
                <rect x={c * C + 1} y={r * C + 1} width={C - 2} height={C - 2} rx={4} fill={fill} stroke={cur ? "var(--link-2)" : mine ? "var(--link-3)" : drawnYet && cL.on ? "var(--link-1)" : "var(--line)"} strokeWidth={cur ? 3 : mine ? 1.6 : 1}
                  {...(mine && !running ? { role: "button", tabIndex: 0, "aria-label": `Row ${r + 1}, column ${c + 1}: ${img[i] ? "ink" : "blank"}`, "aria-pressed": !!img[i], onClick: () => togglePixel(i), onKeyDown: (e: React.KeyboardEvent) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); togglePixel(i); } }, style: { cursor: "pointer" } } : {})} />
                {cur && Number.isFinite(p) && (
                  <g {...pL.props}>
                    <rect x={c * C + 6} y={r * C + 6 + (C - 12) * (1 - p)} width={C - 12} height={(C - 12) * p} fill="var(--accent)" opacity={0.85} />
                  </g>
                )}
              </g>
            );
          })}
          {rows > 0 && <line x1={0} x2={N * C} y1={rows * C} y2={rows * C} stroke="var(--link-3)" strokeWidth={3} strokeDasharray="6 4" {...rL.props} />}
        </svg>
        <div className="space-y-2 text-sm">
          <div {...pL.props}>
            <p className="text-xs text-muted">chance the next pixel is ink</p>
            <p className="font-mono text-2xl tabular-nums" style={{ color: "var(--accent)" }}>{Number.isFinite(p) ? `${fmt(p * 100, 0)}%` : "—"}</p>
          </div>
          <div {...bL.props}>
            <p className="text-xs text-muted">surprise so far (−log₂ p)</p>
            <p className="font-mono tabular-nums" style={{ color: "var(--link-4)" }}>{fmt(-logp, 1)} bits</p>
          </div>
          <p className="text-xs text-muted">model: {fmt(bits, 1)} bits per picture · coin-per-pixel guess: {fmt(base, 1)} bits · {NP} steps per picture</p>
          {gallery.length > 0 && (
            <div>
              <p className="mb-1 text-xs text-muted">finished (newest first){repeats ? ` · ${repeats} repeat${repeats === 1 ? "" : "s"}` : ""}</p>
              <PixelSheet data={galleryData} n={N} count={8} cols={4} gap={1} className="w-full rounded-md" label={`Gallery of ${gallery.length} finished pictures.`} />
            </div>
          )}
        </div>
      </div>
    </Frame>
  );
}

export const demo: PixelByPixelProps = {};
