"use client";
// Shared pieces for the L12 "making deep nets work" visuals (not a visual itself: no `// @visual` line).
// - heatColor: a log-magnitude → colour ramp (surface → accent, red when exploding) for gradient strips
// - sup / fmtPow: "10⁻⁸"-style labels
// - PixelTile: a tiny grey image (Float32Array in [0, 1]) painted in the theme's ink on a canvas
// - ValueMap: an n×n scalar map (e.g. a loss landscape slice) painted low = accent, high = surface
// - useWorkLoop: a requestAnimationFrame loop that does at most `budgetMs` of work per frame
import { useEffect, useRef, useState } from "react";
import { useReducedMotion } from "@/components/ui/Providers";
import { useThemeRGB, type RGB } from "../aiKit";

const SUP: Record<string, string> = { "-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹" };
export const sup = (n: number) => String(n).split("").map((c) => SUP[c] ?? c).join("");
/** 3.2e-7 → "10⁻⁷" (rounded exponent); 0 → "0". */
export const fmtPow = (v: number) => (v > 0 && Number.isFinite(v) ? `10${sup(Math.round(Math.log10(v)))}` : v === 0 ? "0" : "∞");

/**
 * Colour for a magnitude v on a log scale: v ≤ 10^lo is the plain surface, 10^hi is full accent, anything above
 * 10^(hi + 1.5) is var(--bad) ("exploding"). Uses CSS color-mix so it follows the theme.
 */
export function heatColor(v: number, lo = -10, hi = 0): string {
  if (!Number.isFinite(v) || v > 10 ** (hi + 1.5)) return "var(--bad)";
  const t = v <= 0 ? 0 : Math.max(0, Math.min(1, (Math.log10(v) - lo) / (hi - lo)));
  return `color-mix(in srgb, var(--accent) ${Math.round(6 + t * 94)}%, var(--surface))`;
}

const mix = (a: RGB, b: RGB, t: number): [number, number, number] => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

/** A size×size grey image drawn in ink on the surface colour; `tint` swaps ink for accent. */
export function PixelTile({ img, size = 12, className, tint = false, label }: { img: Float32Array | null; size?: number; className?: string; tint?: boolean; label?: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const rgb = useThemeRGB();
  useEffect(() => {
    const ctx = ref.current?.getContext("2d");
    if (!ctx) return;
    const im = ctx.createImageData(size, size);
    const fg = tint ? rgb["--accent"] : rgb["--ink"];
    for (let i = 0; i < size * size; i++) {
      const c = mix(rgb["--surface"], fg, img ? Math.max(0, Math.min(1, img[i])) : 0);
      im.data[4 * i] = c[0];
      im.data[4 * i + 1] = c[1];
      im.data[4 * i + 2] = c[2];
      im.data[4 * i + 3] = 255;
    }
    ctx.putImageData(im, 0, 0);
  }, [img, size, rgb, tint]);
  return <canvas ref={ref} width={size} height={size} className={className} style={{ imageRendering: "pixelated" }} role={label ? "img" : undefined} aria-label={label} aria-hidden={label ? undefined : true} />;
}

/** n×n values (row 0 = top) painted on a canvas: the lowest value is full accent, the highest is the surface (log scale). */
export function ValueMap({ values, n, className }: { values: ArrayLike<number> | null; n: number; className?: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const rgb = useThemeRGB();
  useEffect(() => {
    const ctx = ref.current?.getContext("2d");
    if (!ctx) return;
    const im = ctx.createImageData(n, n);
    let lo = Infinity;
    let hi = -Infinity;
    if (values)
      for (let i = 0; i < values.length; i++) {
        const v = values[i];
        if (!Number.isFinite(v) || v < 0) continue;
        const l = Math.log10(v + 1e-3);
        lo = Math.min(lo, l);
        hi = Math.max(hi, l);
      }
    for (let i = 0; i < n * n; i++) {
      const v = values?.[i];
      let c: [number, number, number] = [...rgb["--surface"]] as [number, number, number];
      if (v !== undefined && Number.isFinite(v) && v >= 0 && hi > lo) {
        const t = (Math.log10(v + 1e-3) - lo) / (hi - lo);
        c = t < 0.5 ? mix(rgb["--accent"], rgb["--link-3"], t * 2) : mix(rgb["--link-3"], rgb["--surface"], (t - 0.5) * 2);
      } else if (v !== undefined && Number.isFinite(v)) c = mix(rgb["--surface"], rgb["--muted"], 0.2);
      im.data[4 * i] = c[0];
      im.data[4 * i + 1] = c[1];
      im.data[4 * i + 2] = c[2];
      im.data[4 * i + 3] = 255;
    }
    ctx.putImageData(im, 0, 0);
  }, [values, n, rgb]);
  return <canvas ref={ref} width={n} height={n} className={className} aria-hidden style={{ imageRendering: "auto" }} />;
}

/**
 * Runs `work()` up to `maxPerFrame` times per requestAnimationFrame while `running`, spending at most `budgetMs` per frame,
 * then calls `frame()` once (to publish state). `work` returns false to stop early. Disabled under reduced motion
 * (callers offer a Step button that jumps ahead instead).
 */
export function useWorkLoop(running: boolean, work: () => boolean | void, frame: () => void, maxPerFrame = 1, budgetMs = 7) {
  const reduced = useReducedMotion();
  const w = useRef(work);
  const f = useRef(frame);
  useEffect(() => {
    w.current = work;
    f.current = frame;
  });
  useEffect(() => {
    if (!running || reduced) return;
    let raf = 0;
    const loop = () => {
      const t0 = performance.now();
      let go = true;
      let k = 0;
      do go = w.current() !== false;
      while (go && ++k < maxPerFrame && performance.now() - t0 < budgetMs);
      f.current();
      if (go) raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [running, reduced, budgetMs, maxPerFrame]);
}

/** Width of an element in CSS pixels (ResizeObserver), so an SVG can use 1 unit = 1 px and keep labels readable on phones. */
export function useWidth<T extends HTMLElement>(fallback = 640): [React.RefObject<T | null>, number] {
  const ref = useRef<T>(null);
  const [w, setW] = useState(fallback);
  useEffect(() => {
    const el = ref.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(([e]) => setW(Math.max(260, Math.round(e.contentRect.width))));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, w];
}
