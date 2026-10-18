"use client";
// Canvas + Web Worker plumbing for FractalExplorer (not a visual: no `// @visual` line).
// - useThemeRGB: the site's CSS colour variables as RGB, re-read when the theme changes.
// - useFractalCanvas: progressive rendering in a worker (main-thread fallback), palette recolouring without recompute.
import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { FRACTAL_CHUNK, FRACTAL_PASSES, fractalRows, type FractalChunk, type FractalSpec } from "@/lib/math/chaos";

export type RGB = [number, number, number];
const VARS = ["--surface", "--ink", "--muted", "--accent", "--link-1", "--link-2", "--link-3", "--link-4"] as const;
export type ThemeRGB = Record<(typeof VARS)[number], RGB>;
const DARK: ThemeRGB = {
  "--surface": [11, 11, 11],
  "--ink": [255, 255, 255],
  "--muted": [163, 163, 163],
  "--accent": [255, 122, 0],
  "--link-1": [86, 180, 233],
  "--link-2": [0, 158, 115],
  "--link-3": [240, 228, 66],
  "--link-4": [204, 121, 167],
};

function toRGB(ctx: CanvasRenderingContext2D, css: string, fallback: RGB): RGB {
  ctx.fillStyle = "#000";
  ctx.fillStyle = css.trim() || "#000";
  ctx.fillRect(0, 0, 1, 1);
  const d = ctx.getImageData(0, 0, 1, 1).data;
  return css.trim() ? [d[0], d[1], d[2]] : fallback;
}

// a tiny external store: the theme "version" bumps when <html> attributes or the colour-scheme change
let themeVersion = 0;
function subscribeTheme(cb: () => void) {
  const bump = () => {
    themeVersion++;
    cb();
  };
  const mo = new MutationObserver(bump);
  mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme", "class", "style"] });
  const mq = matchMedia("(prefers-color-scheme: dark)");
  mq.addEventListener("change", bump);
  return () => {
    mo.disconnect();
    mq.removeEventListener("change", bump);
  };
}
const getThemeVersion = () => themeVersion;

/** CSS colour variables as RGB triples (dark-theme defaults on the server). */
export function useThemeRGB(): ThemeRGB {
  const v = useSyncExternalStore(subscribeTheme, getThemeVersion, () => -1);
  const [rgb, setRgb] = useState<{ v: number; c: ThemeRGB }>({ v: -2, c: DARK });
  useEffect(() => {
    if (rgb.v === v || v < 0) return;
    const cs = getComputedStyle(document.documentElement);
    const ctx = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
    if (!ctx) return;
    const c = Object.fromEntries(VARS.map((k) => [k, toRGB(ctx, cs.getPropertyValue(k), DARK[k])])) as ThemeRGB;
    // eslint-disable-next-line react-hooks/set-state-in-effect -- reading computed styles is a DOM side effect
    setRgb({ v, c });
  }, [v, rgb.v]);
  return rgb.c;
}

export type PaletteName = "ember" | "ocean" | "bands" | "mono";
export const PALETTES: Record<PaletteName, string> = { ember: "Ember", ocean: "Ocean", bands: "Bands", mono: "Ink" };

const mix = (a: RGB, b: RGB, t: number): RGB => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
function ramp(stops: RGB[], t: number): RGB {
  const u = Math.min(0.9999, Math.max(0, t)) * (stops.length - 1);
  const i = Math.floor(u);
  return mix(stops[i], stops[i + 1], u - i);
}

/** 256-entry colour table + the colour for points inside the set. */
export function makeLut(p: PaletteName, c: ThemeRGB) {
  const S = c["--surface"];
  const stops: Record<PaletteName, RGB[]> = {
    ember: [S, mix(S, c["--accent"], 0.35), c["--accent"], mix(c["--accent"], c["--ink"], 0.6)],
    ocean: [S, mix(S, c["--link-1"], 0.45), c["--link-1"], mix(c["--link-1"], c["--ink"], 0.6)],
    bands: [c["--link-1"], c["--link-2"], c["--link-3"], c["--accent"], c["--link-4"], c["--link-1"]],
    mono: [S, c["--muted"], c["--ink"]],
  };
  const lut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const [r, g, b] = ramp(stops[p], i / 255);
    lut[3 * i] = r;
    lut[3 * i + 1] = g;
    lut[3 * i + 2] = b;
  }
  return { lut, inside: p === "bands" ? S : c["--ink"], cyclic: p === "bands" };
}
export type Lut = ReturnType<typeof makeLut>;

function paint(img: ImageData, vals: Float32Array, y0: number, y1: number, lut: Lut, maxIter: number) {
  const d = img.data;
  const w = img.width;
  const L = Math.log(1 + maxIter);
  for (let i = y0 * w; i < y1 * w; i++) {
    const v = vals[i];
    let r: number, g: number, b: number;
    if (v < 0) [r, g, b] = lut.inside;
    else {
      const t = lut.cyclic ? (v / 18) % 1 : (Math.log(1 + v) / L) ** 2;
      const k = 3 * Math.min(255, Math.max(0, Math.floor(t * 255)));
      r = lut.lut[k];
      g = lut.lut[k + 1];
      b = lut.lut[k + 2];
    }
    d[4 * i] = r;
    d[4 * i + 1] = g;
    d[4 * i + 2] = b;
    d[4 * i + 3] = 255;
  }
}

function makeWorker(): Worker | null {
  // `typeof window` is inlined per build target, so the server bundle drops the worker URL entirely
  if (typeof window === "undefined" || typeof Worker === "undefined") return null;
  try {
    return new Worker(new URL("./fractal.worker.ts", import.meta.url));
  } catch {
    return null;
  }
}

/**
 * Renders `spec` into the canvas progressively. Uses a Web Worker when available, else computes the same
 * chunks on the main thread between frames. Returns the fraction of the final pass completed (0–1).
 */
export function useFractalCanvas(canvas: React.RefObject<HTMLCanvasElement | null>, spec: FractalSpec, lut: Lut) {
  const vals = useRef<Float32Array | null>(null);
  const img = useRef<ImageData | null>(null);
  const lutRef = useRef(lut);
  const worker = useRef<Worker | null | undefined>(undefined);
  const job = useRef(0);
  const [progress, setProgress] = useState(0);
  const [workerFailed, setWorkerFailed] = useState(false);

  // the worker lives as long as the component
  useEffect(() => {
    worker.current = makeWorker();
    return () => {
      worker.current?.terminate();
      worker.current = null;
    };
  }, []);

  const { kind, cx, cy, scale, w, h, maxIter } = spec;
  const [c0, c1] = spec.c;
  useEffect(() => {
    // the <canvas> carries width/height = spec.w × spec.h
    const ctx = canvas.current?.getContext("2d");
    if (!ctx) return;
    if (!img.current || img.current.width !== w || img.current.height !== h) {
      img.current = ctx.createImageData(w, h);
      vals.current = new Float32Array(w * h).fill(-1);
    }
    const s: FractalSpec = { kind, cx, cy, scale, w, h, maxIter, c: [c0, c1] };
    const id = ++job.current;
    const total = Math.ceil(h / FRACTAL_CHUNK);
    let done = 0;
    const onChunk = (m: FractalChunk) => {
      if (m.id !== job.current || !vals.current || !img.current) return;
      vals.current.set(m.data, m.y0 * w);
      paint(img.current, vals.current, m.y0, m.y1, lutRef.current, maxIter);
      ctx.putImageData(img.current, 0, 0, 0, m.y0, w, m.y1 - m.y0);
      if (m.step === 1) done++;
      setProgress(done / total);
    };
    const wk = worker.current;
    if (wk) {
      const listener = (e: MessageEvent<FractalChunk>) => onChunk(e.data);
      const fail = () => {
        // worker failed to load (e.g. blocked): fall back for good
        wk.terminate();
        worker.current = null;
        setWorkerFailed(true);
      };
      wk.addEventListener("message", listener);
      wk.addEventListener("error", fail);
      wk.postMessage({ id, spec: s });
      return () => {
        wk.removeEventListener("message", listener);
        wk.removeEventListener("error", fail);
      };
    }
    // main-thread fallback: one chunk per frame
    let raf = 0;
    const chunks: [number, number][] = FRACTAL_PASSES.flatMap((step) => Array.from({ length: total }, (_, i) => [step, i * FRACTAL_CHUNK] as [number, number]));
    const next = () => {
      const c = chunks.shift();
      if (!c || id !== job.current) return;
      const y1 = Math.min(h, c[1] + FRACTAL_CHUNK);
      onChunk({ id, y0: c[1], y1, step: c[0], data: fractalRows(s, c[1], y1, c[0]) });
      raf = requestAnimationFrame(next);
    };
    raf = requestAnimationFrame(next);
    return () => cancelAnimationFrame(raf);
  }, [canvas, kind, cx, cy, scale, w, h, maxIter, c0, c1, workerFailed]);

  // recolour without recomputing
  useEffect(() => {
    lutRef.current = lut;
    const ctx = canvas.current?.getContext("2d");
    if (!ctx || !img.current || !vals.current) return;
    paint(img.current, vals.current, 0, img.current.height, lut, maxIter);
    ctx.putImageData(img.current, 0, 0);
  }, [canvas, lut, maxIter]);

  return progress;
}
