"use client";
// Shared pieces for the kernels / probabilistic-supervised visuals (not a visual itself: no @visual marker).
import { fmt } from "../../shared";

export const clamp = (v: number, a: number, b: number) => Math.min(b, Math.max(a, v));

/** Okabe–Ito hex colours for three.js canvases (which stay dark): blue, orange, green, yellow, pink. */
export const HEX = { blue: "#56b4e9", orange: "#ff8a1f", green: "#2bd19a", yellow: "#f0e442", pink: "#e58cc4", ink: "#f2f2f2", grid: "#3a3a3a" };

type P = [number, number];

/** Clip a convex polygon to the half-plane a·x + b·y + c ≥ 0 (Sutherland–Hodgman). */
export function clipHalf(poly: P[], a: number, b: number, c: number): P[] {
  const out: P[] = [];
  const val = (p: P) => a * p[0] + b * p[1] + c;
  for (let i = 0; i < poly.length; i++) {
    const p = poly[i];
    const q = poly[(i + 1) % poly.length];
    const vp = val(p);
    const vq = val(q);
    if (vp >= 0) out.push(p);
    if (vp >= 0 !== vq >= 0) {
      const t = vp / (vp - vq);
      out.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]);
    }
  }
  return out;
}

export const BOX: P[] = [
  [-1, -1],
  [1, -1],
  [1, 1],
  [-1, 1],
];

/** Segment of the line w·x + b = level inside [−1, 1]², or null. */
export function lineInBox(w: readonly number[], b: number, level = 0): [P, P] | null {
  const [w1, w2] = w;
  if (Math.hypot(w1, w2) < 1e-9) return null;
  const pts: P[] = [];
  const c = level - b;
  for (const x of [-1, 1]) if (Math.abs(w2) > 1e-12) {
    const y = (c - w1 * x) / w2;
    if (y >= -1 - 1e-9 && y <= 1 + 1e-9) pts.push([x, y]);
  }
  for (const y of [-1, 1]) if (Math.abs(w1) > 1e-12) {
    const x = (c - w2 * y) / w1;
    if (x >= -1 - 1e-9 && x <= 1 + 1e-9) pts.push([x, y]);
  }
  if (pts.length < 2) return null;
  // farthest pair (corners can produce duplicates)
  let best: [P, P] = [pts[0], pts[1]];
  let bd = -1;
  for (let i = 0; i < pts.length; i++)
    for (let j = i + 1; j < pts.length; j++) {
      const d = Math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]);
      if (d > bd) {
        bd = d;
        best = [pts[i], pts[j]];
      }
    }
  return bd > 1e-6 ? best : null;
}

/** Log-scale slider mapping: s ∈ [lo, hi] (exponent of 10) ↔ value. */
export const pow10 = (s: number) => 10 ** s;
export const fmtSig = (v: number) => (v >= 100 ? fmt(v, 0) : v >= 10 ? fmt(v, 1) : v >= 1 ? fmt(v, 2) : fmt(v, 3));

/** Small readout card. */
export function Readout({ label, value, color, linkProps, on }: { label: string; value: string; color?: string; linkProps?: object; on?: boolean }) {
  return (
    <div className="min-w-0 rounded-lg border px-2 py-1" style={{ borderColor: on ? color : "var(--line)" }} {...linkProps}>
      <div className="truncate text-[11px] text-muted">{label}</div>
      <div className="font-mono tabular-nums" style={{ color }}>
        {value}
      </div>
    </div>
  );
}

/** Pointer position in SVG viewBox units. */
export function svgXY(e: { clientX: number; clientY: number }, svg: SVGSVGElement | null, vbW: number, vbH: number): [number, number] {
  if (!svg) return [0, 0];
  const r = svg.getBoundingClientRect();
  return [((e.clientX - r.left) / r.width) * vbW, ((e.clientY - r.top) / r.height) * vbH];
}

/** WebGL availability (and a cheap "is this a capable device" check), false on failure. */
export function hasWebGL() {
  try {
    const c = document.createElement("canvas");
    return !!(c.getContext("webgl2") || c.getContext("webgl"));
  } catch {
    return false;
  }
}
