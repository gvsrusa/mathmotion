"use client";
// Shared helpers for the multivariable visuals (Surface3D, VectorField, GridWarp).
// Not a visual itself (no `// @visual` line), so it is not auto-registered.
import { useSyncExternalStore } from "react";
import { Slider, fmt } from "../shared";
import type { Range } from "@/lib/math/multivar";

/**
 * A slider-controlled symbol inside an expression string, e.g.
 * `{ name: "a", min: -2, max: 2, value: 1, step: 0.1, label: "a" }`.
 */
export type Param = { name: string; min: number; max: number; value: number; step?: number; label?: string };

/** Three.js canvases stay dark in both themes, so they use the dark palette as hex. */
export const HEX = { 1: "#56b4e9", 2: "#009e73", 3: "#f0e442", 4: "#cc79a7", 5: "#ff7a00", ink: "#ffffff", muted: "#8a8a8a", line: "#2a2a2a" } as const;

const STOPS: [number, number, number][] = [
  [0.16, 0.33, 0.66],
  [0.34, 0.71, 0.91],
  [0.85, 0.85, 0.85],
  [1.0, 0.63, 0.25],
  [1.0, 0.42, 0.0],
];
/** Height colour ramp (blue → grey → orange) for t ∈ [0, 1]; returns RGB in 0..1. */
export function heat(t: number): [number, number, number] {
  const u = Math.min(1, Math.max(0, Number.isFinite(t) ? t : 0)) * (STOPS.length - 1);
  const i = Math.min(STOPS.length - 2, Math.floor(u));
  const f = u - i;
  const a = STOPS[i];
  const b = STOPS[i + 1];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}

const noSub = () => () => {};
let glCache: boolean | undefined;
function detectGL() {
  if (glCache === undefined) {
    try {
      const c = document.createElement("canvas");
      glCache = !!(c.getContext("webgl2") || c.getContext("webgl"));
    } catch {
      glCache = false;
    }
  }
  return glCache;
}
/** null on the server / first render, then whether WebGL is usable. */
export function useWebGL(): boolean | null {
  return useSyncExternalStore(noSub, detectGL, () => null);
}

/** True on touch-first devices (used to keep page scrolling free until the learner opts into rotating). */
export function useCoarsePointer() {
  return useSyncExternalStore(noSub, () => matchMedia("(pointer: coarse)").matches, () => false);
}

/** Linear map between math coordinates and an SVG box (y flipped). */
export function svgScale(x: Range, y: Range, W: number, H: number, pad = 0) {
  const sx = (W - 2 * pad) / (x[1] - x[0]);
  const sy = (H - 2 * pad) / (y[1] - y[0]);
  return {
    X: (v: number) => pad + (v - x[0]) * sx,
    Y: (v: number) => H - pad - (v - y[0]) * sy,
    invX: (px: number) => x[0] + (px - pad) / sx,
    invY: (py: number) => y[0] + (H - pad - py) / sy,
    sx,
    sy,
  };
}

/** Pointer position inside an SVG in viewBox units. */
export function svgPoint(svg: SVGSVGElement, e: { clientX: number; clientY: number }) {
  const r = svg.getBoundingClientRect();
  const vb = svg.viewBox.baseVal;
  return [((e.clientX - r.left) / r.width) * vb.width + vb.x, ((e.clientY - r.top) / r.height) * vb.height + vb.y] as const;
}

/** SVG arrow (shaft + two-line head) from (x1,y1) to (x2,y2) in pixels. */
export function Arrow({ x1, y1, x2, y2, color, width = 2, head = 7, ...rest }: { x1: number; y1: number; x2: number; y2: number; color: string; width?: number; head?: number } & React.SVGProps<SVGGElement>) {
  const a = Math.atan2(y2 - y1, x2 - x1);
  const len = Math.hypot(x2 - x1, y2 - y1);
  const h = Math.min(head, len * 0.6);
  const p = (s: number) => `${x2 - h * Math.cos(a + s)},${y2 - h * Math.sin(a + s)}`;
  return (
    <g {...rest}>
      <line x1={x1} y1={y1} x2={x2} y2={y2} stroke={color} strokeWidth={width} strokeLinecap="round" />
      {len > 1 && <polyline points={`${p(0.45)} ${x2},${y2} ${p(-0.45)}`} fill="none" stroke={color} strokeWidth={width} strokeLinecap="round" strokeLinejoin="round" />}
    </g>
  );
}

/** One slider per Param. */
export function ParamSliders({ params, values, onChange }: { params: Param[]; values: Record<string, number>; onChange: (name: string, v: number) => void }) {
  return (
    <>
      {params.map((p) => (
        <Slider key={p.name} label={p.label ?? p.name} value={values[p.name] ?? p.value} min={p.min} max={p.max} step={p.step ?? (p.max - p.min) / 100} onChange={(v) => onChange(p.name, v)} format={(v) => fmt(v)} />
      ))}
    </>
  );
}

/** Keyboard handler for a 2D draggable handle: arrows move by `step` (Shift = ×5). */
export function arrowKeys(step: number, move: (dx: number, dy: number) => void) {
  return (e: React.KeyboardEvent) => {
    const s = e.shiftKey ? step * 5 : step;
    const d: Record<string, [number, number]> = { ArrowLeft: [-s, 0], ArrowRight: [s, 0], ArrowUp: [0, s], ArrowDown: [0, -s] };
    const v = d[e.key];
    if (!v) return;
    e.preventDefault();
    move(v[0], v[1]);
  };
}

export const clamp = (v: number, [a, b]: Range) => Math.min(b, Math.max(a, v));
export const round = (v: number, step: number) => Math.round(v / step) * step;
