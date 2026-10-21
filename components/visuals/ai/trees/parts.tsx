"use client";
// Shared pieces for the tree & clustering visuals (not a visual: no `// @visual` line).
import type { TreeDataName } from "@/lib/ml/trees";

export { Stat, Legend, Axes, lin, pts as polyPts, pct, clamp } from "../foundations/parts";

export const TREE_DATA_LABELS: Record<TreeDataName, string> = {
  boxes: "Rooms", steps: "Stairs", circle: "Circle", xor: "XOR", spiral: "Spiral", moons: "Moons", gauss: "Two blobs", blobs: "Three blobs", linear: "Slant", rings: "Rings",
};

/** Pointer position → plane coordinates in [−1, 1]² for an element that shows the 400×400 plane box. */
export function planeFromEvent(e: React.PointerEvent, el: Element): [number, number] {
  const r = el.getBoundingClientRect();
  const c = (v: number) => Math.max(-1, Math.min(1, v));
  return [c(((e.clientX - r.left) / r.width) * 2 - 1), c(1 - ((e.clientY - r.top) / r.height) * 2)];
}

/** Arrow-key nudge for a 2D cursor in [−1, 1]² (Shift = bigger steps). Returns null if the key is not an arrow. */
export function arrowNudge(e: React.KeyboardEvent, p: [number, number], step = 0.05): [number, number] | null {
  const s = e.shiftKey ? step * 4 : step;
  const d: Record<string, [number, number]> = { ArrowLeft: [-s, 0], ArrowRight: [s, 0], ArrowUp: [0, s], ArrowDown: [0, -s] };
  if (!d[e.key]) return null;
  e.preventDefault();
  const c = (v: number) => Math.max(-1, Math.min(1, v));
  return [c(p[0] + d[e.key][0]), c(p[1] + d[e.key][1])];
}

/** Mix the RGB colours of classes by weights (for soft responsibilities) → css rgb(). */
export function mixRGB(cols: [number, number, number][], w: readonly number[]): string {
  let r = 0;
  let g = 0;
  let b = 0;
  let s = 0;
  w.forEach((v, k) => {
    const c = cols[k % cols.length];
    r += c[0] * v;
    g += c[1] * v;
    b += c[2] * v;
    s += v;
  });
  s = s || 1;
  return `rgb(${Math.round(r / s)},${Math.round(g / s)},${Math.round(b / s)})`;
}
