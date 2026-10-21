"use client";
// Shared canvas helpers for the generative-model visuals (not a visual itself: no @visual line).
import { useCallback, useEffect, useRef, useState } from "react";
import { shapePoints, type Pt, type ShapeName } from "@/lib/ml/generative";

/** World rectangle shown by a canvas. */
export type View = { x0: number; x1: number; y0: number; y1: number };

/** Theme colours read from CSS variables (canvas cannot use var()). */
export type Palette = Record<"ink" | "muted" | "line" | "surface" | "accent" | "l1" | "l2" | "l3" | "l4" | "ok" | "bad", string>;

export function readPalette(el: Element): Palette {
  const cs = getComputedStyle(el);
  const g = (v: string, f: string) => cs.getPropertyValue(v).trim() || f;
  return {
    ink: g("--ink", "#fff"),
    muted: g("--muted", "#999"),
    line: g("--line", "#333"),
    surface: g("--surface", "#0b0b0b"),
    accent: g("--accent", "#ff7a00"),
    l1: g("--link-1", "#56b4e9"),
    l2: g("--link-2", "#009e73"),
    l3: g("--link-3", "#f0e442"),
    l4: g("--link-4", "#cc79a7"),
    ok: g("--ok", "#009e73"),
    bad: g("--bad", "#d55e00"),
  };
}

/**
 * A responsive canvas with a fixed world view. `aspect` = height / width.
 * Returns refs plus helpers mapping world ↔ CSS pixels; `ctx()` resizes the backing store for the
 * device pixel ratio and returns a context already scaled to CSS pixels.
 */
export function useWorldCanvas(view: View, aspect: number) {
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [w, setW] = useState(640);
  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const measure = () => setW(Math.max(200, el.clientWidth));
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  // pause animations while the canvas is off screen
  const [inView, setInView] = useState(true);
  useEffect(() => {
    const el = wrap.current;
    if (!el || typeof IntersectionObserver === "undefined") return;
    const io = new IntersectionObserver((es) => setInView(es.some((e) => e.isIntersecting)), { rootMargin: "120px" });
    io.observe(el);
    return () => io.disconnect();
  }, []);
  const h = Math.round(w * aspect);
  const toPx = useCallback((x: number, y: number): Pt => [((x - view.x0) / (view.x1 - view.x0)) * w, h - ((y - view.y0) / (view.y1 - view.y0)) * h], [view, w, h]);
  const toWorld = useCallback(
    (clientX: number, clientY: number): Pt => {
      const r = canvas.current?.getBoundingClientRect();
      if (!r) return [0, 0];
      return [view.x0 + ((clientX - r.left) / r.width) * (view.x1 - view.x0), view.y1 - ((clientY - r.top) / r.height) * (view.y1 - view.y0)];
    },
    [view],
  );
  const ctx = useCallback(() => {
    const c = canvas.current;
    if (!c) return null;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const W = Math.round(w * dpr), H = Math.round(h * dpr);
    if (c.width !== W || c.height !== H) {
      c.width = W;
      c.height = H;
    }
    const g = c.getContext("2d");
    if (!g) return null;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    return g;
  }, [w, h]);
  return { wrap, canvas, w, h, toPx, toWorld, ctx, inView, scale: w / (view.x1 - view.x0) };
}

/** Faint background grid every `step` world units, axes a little stronger. */
export function drawGrid(g: CanvasRenderingContext2D, view: View, toPx: (x: number, y: number) => Pt, pal: Palette, step = 1) {
  g.save();
  g.strokeStyle = pal.line;
  g.lineWidth = 1;
  g.beginPath();
  for (let x = Math.ceil(view.x0 / step) * step; x <= view.x1; x += step) {
    const [px] = toPx(x, 0);
    g.moveTo(Math.round(px) + 0.5, 0);
    g.lineTo(Math.round(px) + 0.5, 4000);
  }
  for (let y = Math.ceil(view.y0 / step) * step; y <= view.y1; y += step) {
    const [, py] = toPx(0, y);
    g.moveTo(0, Math.round(py) + 0.5);
    g.lineTo(4000, Math.round(py) + 0.5);
  }
  g.stroke();
  g.restore();
}

/** Draw many points (interleaved x,y) as small squares in one path. */
export function drawCloud(g: CanvasRenderingContext2D, xs: ArrayLike<number>, toPx: (x: number, y: number) => Pt, color: string, size = 2.2, alpha = 1) {
  g.save();
  g.fillStyle = color;
  g.globalAlpha = alpha;
  g.beginPath();
  const hs = size / 2;
  for (let i = 0; i < xs.length; i += 2) {
    const [px, py] = toPx(xs[i], xs[i + 1]);
    if (!Number.isFinite(px + py)) continue;
    g.rect(px - hs, py - hs, size, size);
  }
  g.fill();
  g.restore();
}

/** Draw points as round dots (for small sets). */
export function drawDots(g: CanvasRenderingContext2D, pts: readonly Pt[] | ArrayLike<number>, toPx: (x: number, y: number) => Pt, color: string, r = 2.5, alpha = 1) {
  g.save();
  g.fillStyle = color;
  g.globalAlpha = alpha;
  g.beginPath();
  const flat = !Array.isArray(pts) || typeof (pts as unknown[])[0] === "number";
  const n = flat ? (pts as ArrayLike<number>).length / 2 : (pts as Pt[]).length;
  for (let i = 0; i < n; i++) {
    const x = flat ? (pts as ArrayLike<number>)[2 * i] : (pts as Pt[])[i][0];
    const y = flat ? (pts as ArrayLike<number>)[2 * i + 1] : (pts as Pt[])[i][1];
    const [px, py] = toPx(x, y);
    g.moveTo(px + r, py);
    g.arc(px, py, r, 0, 2 * Math.PI);
  }
  g.fill();
  g.restore();
}

/** Arrow from world point a in direction d (world units), in pixels. */
export function drawArrow(g: CanvasRenderingContext2D, a: Pt, b: Pt, color: string, width = 1.4, head = 4) {
  const dx = b[0] - a[0], dy = b[1] - a[1];
  const L = Math.hypot(dx, dy);
  if (L < 0.5) return;
  const ux = dx / L, uy = dy / L;
  g.strokeStyle = color;
  g.fillStyle = color;
  g.lineWidth = width;
  g.beginPath();
  g.moveTo(a[0], a[1]);
  g.lineTo(b[0] - ux * head * 0.8, b[1] - uy * head * 0.8);
  g.stroke();
  g.beginPath();
  g.moveTo(b[0], b[1]);
  g.lineTo(b[0] - ux * head - uy * head * 0.6, b[1] - uy * head + ux * head * 0.6);
  g.lineTo(b[0] - ux * head + uy * head * 0.6, b[1] - uy * head - ux * head * 0.6);
  g.closePath();
  g.fill();
}

export const SHAPE_LABELS: Record<ShapeName, string> = {
  swiss: "Swiss roll",
  smiley: "Smiley",
  dot: "Dot",
  heart: "Heart",
  moons: "Two moons",
  ring: "Ring",
  two: "Two islands",
  eight: "8 blobs",
};

/** Cached shape points. */
const cache = new Map<string, Pt[]>();
export function shape(name: ShapeName, n: number): Pt[] {
  const k = `${name}:${n}`;
  if (!cache.has(k)) cache.set(k, shapePoints(name, n));
  return cache.get(k)!;
}

/** A colour-linked legend chip: hover/focus it to highlight the matching part of a visual. */
export function LegendChip({ color, label, linkProps, on, square }: { color: string; label: string; linkProps: object; on: boolean; square?: boolean }) {
  return (
    <span {...linkProps} className={`inline-flex items-center gap-1.5 rounded-md px-1.5 py-0.5 text-xs ${on ? "ring-1 ring-accent" : ""}`}>
      <span aria-hidden className={square ? "inline-block h-2.5 w-2.5" : "inline-block h-2.5 w-2.5 rounded-full"} style={{ background: color }} />
      <span className="text-muted">{label}</span>
    </span>
  );
}

/** Read-out tile: big number + small label. */
export function Readout({ label, value, color, wide }: { label: string; value: string; color?: string; wide?: boolean }) {
  return (
    <div className={`flex min-w-0 flex-col rounded-lg border border-line px-2 py-1 ${wide ? "basis-full sm:basis-auto" : ""}`}>
      <span className="text-[11px] leading-tight text-muted">{label}</span>
      <span className="font-mono text-sm tabular-nums" style={{ color }}>
        {value}
      </span>
    </div>
  );
}

/** Horizontal meter 0..1. */
export function Meter({ label, value, color }: { label: string; value: number; color: string }) {
  const v = Math.max(0, Math.min(1, value));
  return (
    <div className="flex min-w-0 flex-1 basis-40 items-center gap-2 text-xs">
      <span className="w-24 shrink-0 text-muted">{label}</span>
      <span className="relative h-2.5 flex-1 overflow-hidden rounded-full border border-line" role="meter" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(v * 100)}>
        <span className="absolute inset-y-0 left-0 rounded-full" style={{ width: `${v * 100}%`, background: color }} />
      </span>
      <span className="w-10 shrink-0 text-right font-mono tabular-nums">{Math.round(v * 100)}%</span>
    </div>
  );
}

/** Repaint when the theme flips (data-theme / class on <html>), since canvas colours are baked. */
export function useThemeTick() {
  const [tick, setTick] = useState(0);
  useEffect(() => {
    if (typeof MutationObserver === "undefined") return;
    const mo = new MutationObserver(() => setTick((t) => t + 1));
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ["class", "data-theme", "style"] });
    return () => mo.disconnect();
  }, []);
  return tick;
}

/** "#rrggbb" / "#rgb" / "rgb(r, g, b)" → [r, g, b] (for ImageData). */
export function rgbOf(c: string): [number, number, number] {
  const s = c.trim();
  if (s.startsWith("#")) {
    const h = s.length === 4 ? s.slice(1).split("").map((d) => d + d).join("") : s.slice(1, 7);
    return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
  }
  const m = s.match(/[\d.]+/g);
  return m && m.length >= 3 ? [Number(m[0]), Number(m[1]), Number(m[2])] : [128, 128, 128];
}
