// lib/ml/sketches.ts — procedurally generated "hand-drawn" doodles for the DrawToCNN model, and the rasteriser
// that turns strokes (from code or from a learner's finger) into the 28×28 image the network sees.
//
// Every training image is drawn by code: shape templates, then wobble, jitter, random rotation, stretch and stroke
// width. No external datasets or images. The same `rasterize` is used for training (scripts/ml/train-cnn.mjs) and in
// the browser, so a learner's drawing is preprocessed exactly like the training data (fit the bounding box into a
// 20×20 square, centre it in 28×28, as MNIST does).
//
// Import-free on purpose (the trainer imports it with Node's type stripping). Coordinates are y-down, like a canvas.

export type P2 = [number, number];
export type Stroke = P2[];
type Rng = () => number;

export const SKETCH_CLASSES = ["circle", "square", "triangle", "star", "heart", "house", "arrow", "lightning", "cross", "moon"] as const;
export type SketchClass = (typeof SKETCH_CLASSES)[number];
export const SKETCH_LABELS: Record<SketchClass, string> = {
  circle: "Circle",
  square: "Square",
  triangle: "Triangle",
  star: "Star",
  heart: "Heart",
  house: "House",
  arrow: "Arrow",
  lightning: "Lightning",
  cross: "Cross",
  moon: "Moon",
};

function mulberry(seed: number): Rng {
  let a = seed >>> 0 || 0x9e3779b9;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const U = (r: Rng, a: number, b: number) => a + (b - a) * r();
const arc = (cx: number, cy: number, rx: number, ry: number, a0: number, a1: number, n = 24): Stroke =>
  Array.from({ length: n + 1 }, (_, i) => {
    const t = a0 + ((a1 - a0) * i) / n;
    return [cx + rx * Math.cos(t), cy + ry * Math.sin(t)] as P2;
  });
const jit = (p: P2, r: Rng, a: number): P2 => [p[0] + U(r, -a, a), p[1] + U(r, -a, a)];
const close = (s: Stroke): Stroke => [...s, s[0]];
const rot = (p: P2, a: number): P2 => [p[0] * Math.cos(a) - p[1] * Math.sin(a), p[0] * Math.sin(a) + p[1] * Math.cos(a)];

/** The shape templates, in roughly [−1, 1]² (y down). `r` adds per-drawing variation; `clean` = canonical icon. */
const TEMPLATES: Record<SketchClass, (r: Rng, clean: boolean) => Stroke[]> = {
  circle: (r, c) => {
    const a0 = c ? -Math.PI / 2 : U(r, 0, 2 * Math.PI);
    const ex = c ? 0 : U(r, -0.15, 0.35);
    return [arc(0, 0, 1, c ? 1 : U(r, 0.85, 1.1), a0, a0 + 2 * Math.PI + ex, 40)];
  },
  square: (r, c) => {
    const j = c ? 0 : 0.08;
    const q: Stroke = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map((p) => jit(p as P2, r, j));
    if (c || r() < 0.6) return [close(q)];
    return [[q[0], q[1], q[2]], [q[2], q[3], q[0]]];
  },
  triangle: (r, c) => {
    const j = c ? 0 : 0.1;
    const top: P2 = [c ? 0 : U(r, -0.35, 0.35), -1];
    const q: Stroke = [top, [1, 0.85], [-1, 0.85]].map((p) => jit(p as P2, r, j));
    return [close(q)];
  },
  star: (r, c) => {
    const pts = (k: number, rad: number, off: number) => rot([0, -rad], off + (k * 2 * Math.PI) / 5);
    if (!c && r() < 0.5) {
      // one-stroke pentagram (how most people draw a star)
      const s: Stroke = [0, 2, 4, 1, 3, 0].map((k) => jit(pts(k, 1, 0), r, 0.08));
      return [s];
    }
    const inner = c ? 0.42 : U(r, 0.34, 0.52);
    const s: Stroke = [];
    for (let k = 0; k < 5; k++) {
      s.push(jit(pts(k, 1, 0), r, c ? 0 : 0.06));
      s.push(jit(rot([0, -inner], ((k + 0.5) * 2 * Math.PI) / 5), r, c ? 0 : 0.05));
    }
    return [close(s)];
  },
  heart: (r, c) => {
    const n = 40;
    const pt = (t: number): P2 => {
      const x = 16 * Math.sin(t) ** 3;
      const y = -(13 * Math.cos(t) - 5 * Math.cos(2 * t) - 2 * Math.cos(3 * t) - Math.cos(4 * t));
      return [x / 16, (y + 2) / 15];
    };
    const full = Array.from({ length: n + 1 }, (_, i) => pt((2 * Math.PI * i) / n));
    if (c || r() < 0.55) return [full];
    // two halves from the top dip to the bottom point
    const L = Array.from({ length: n / 2 + 1 }, (_, i) => pt(-(Math.PI * i) / (n / 2)));
    const R = Array.from({ length: n / 2 + 1 }, (_, i) => pt((Math.PI * i) / (n / 2)));
    return [L.map((p) => jit(p, r, 0.03)), R.map((p) => jit(p, r, 0.03))];
  },
  house: (r, c) => {
    const j = c ? 0 : 0.06;
    const eave = c ? -0.15 : U(r, -0.3, 0);
    const peak = c ? -1 : U(r, -1.1, -0.85);
    const ov = c ? 0.15 : U(r, 0, 0.2);
    const body: Stroke = close(([[-0.8, eave], [0.8, eave], [0.8, 1], [-0.8, 1]] as P2[]).map((p) => jit(p, r, j)));
    const roof: Stroke = ([[-0.8 - ov, eave], [0, peak], [0.8 + ov, eave]] as P2[]).map((p) => jit(p, r, j));
    const out = [body, roof];
    if (c || r() < 0.6) {
      const dx = c ? 0 : U(r, -0.4, 0.4);
      out.push(([[dx - 0.2, 1], [dx - 0.2, 0.45], [dx + 0.2, 0.45], [dx + 0.2, 1]] as P2[]).map((p) => jit(p, r, j * 0.5)));
    }
    return out;
  },
  arrow: (r, c) => {
    const hl = c ? 0.55 : U(r, 0.35, 0.7);
    const ha = c ? 0.6 : U(r, 0.45, 0.85);
    const tip: P2 = [1, 0];
    const shaft: Stroke = [[-1, c ? 0 : U(r, -0.05, 0.05)], tip];
    const a: P2 = [1 - hl * Math.cos(ha), -hl * Math.sin(ha)];
    const b: P2 = [1 - hl * Math.cos(ha), hl * Math.sin(ha)];
    const head: Stroke[] = c || r() < 0.5 ? [[a, tip, b]] : [[a, tip], [b, tip]];
    const dir = c ? 0 : (Math.floor(r() * 4) * Math.PI) / 2;
    return [shaft, ...head].map((s) => s.map((p) => rot(jit(p, r, c ? 0 : 0.04), dir)));
  },
  lightning: (r, c) => {
    const j = c ? 0 : 0.08;
    if (!c && r() < 0.35) {
      // outlined bolt
      const s: Stroke = ([[0.2, -1], [-0.45, 0.1], [0, 0.1], [-0.2, 1], [0.45, -0.15], [0, -0.15], [0.35, -1]] as P2[]).map((p) => jit(p, r, j * 0.6));
      return [close(s)];
    }
    const zig: Stroke = ([[0.45, -1], [-0.35, 0.05], [0.35, -0.05], [-0.45, 1]] as P2[]).map((p) => jit(p, r, j));
    if (!c && r() < 0.4) zig.push(jit([-0.15, 0.75], r, 0.05)); // a little hook at the end
    return [zig];
  },
  cross: (r, c) => {
    const tilt = c ? 0 : (r() < 0.5 ? Math.PI / 4 : 0) + U(r, -0.2, 0.2);
    const a = (c ? 1 : U(r, 0.75, 1)) as number;
    const s1: Stroke = [[0, -1], [0, 1]];
    const s2: Stroke = [[-a, c ? 0 : U(r, -0.25, 0.15)], [a, c ? 0 : U(r, -0.25, 0.15)]];
    return [s1, s2].map((s) => s.map((p) => rot(jit(p, r, c ? 0 : 0.06), tilt)));
  },
  moon: (r, c) => {
    const half = c ? 0.75 : U(r, 0.55, 0.95); // half-angle of the gap on the right
    const L = c ? -0.35 : U(r, -0.55, -0.1); // leftmost point of the inner arc (thickness)
    const ex = Math.cos(half);
    const ey = Math.sin(half);
    const cx = (ex * ex + ey * ey - L * L) / (2 * (ex - L));
    const ri = cx - L;
    const outer = arc(0, 0, 1, 1, half, 2 * Math.PI - half, 30);
    const a0 = Math.atan2(-ey, ex - cx);
    const a1 = Math.atan2(ey, ex - cx);
    // inner arc from the bottom tip back to the top tip, through its leftmost point (angle π)
    const inner = arc(cx, 0, ri, ri, a0 + 2 * Math.PI, a1, 24);
    const s = [...outer, ...inner.slice(1)];
    const spin = c ? 0 : U(r, -0.7, 0.7) + (r() < 0.5 ? Math.PI : 0);
    return [s.map((p) => rot(p, spin))];
  },
};

/** Resample a stroke so consecutive points are at most `step` apart. */
function resample(s: Stroke, step: number): Stroke {
  if (s.length < 2) return s.slice();
  const out: Stroke = [s[0]];
  for (let i = 1; i < s.length; i++) {
    const [x0, y0] = s[i - 1];
    const [x1, y1] = s[i];
    const n = Math.max(1, Math.ceil(Math.hypot(x1 - x0, y1 - y0) / step));
    for (let k = 1; k <= n; k++) out.push([x0 + ((x1 - x0) * k) / n, y0 + ((y1 - y0) * k) / n]);
  }
  return out;
}

/** Make it look hand-drawn: smooth wobble along each stroke, then a random rotation, stretch and shear. */
function handDrawn(strokes: Stroke[], r: Rng): Stroke[] {
  const wob = U(r, 0.01, 0.07);
  const ang = 0.4 * U(r, -1, 1); // up to ±23°
  const sx = U(r, 0.75, 1.25);
  const sy = U(r, 0.75, 1.25);
  const sh = U(r, -0.22, 0.22);
  const sloppy = U(r, 0, 0.12);
  const out: Stroke[] = strokes.map((s0) => {
    let s = resample(s0, 0.08);
    // sloppy ends: trim or overshoot the first/last few points a little
    if (s.length > 6 && r() < 0.5) s = s.slice(Math.floor(r() * 3), s.length - Math.floor(r() * 3));
    else if (s.length > 2 && r() < 0.4) {
      const [a, b] = [s[s.length - 2], s[s.length - 1]];
      s.push([b[0] + (b[0] - a[0]) * sloppy * 10, b[1] + (b[1] - a[1]) * sloppy * 10]);
    }
    const f1 = U(r, 2, 6);
    const f2 = U(r, 5, 11);
    const ph1 = U(r, 0, 6.3);
    const ph2 = U(r, 0, 6.3);
    let len = 0;
    return s.map((p, i) => {
      if (i > 0) len += Math.hypot(p[0] - s[i - 1][0], p[1] - s[i - 1][1]);
      const nx = wob * (Math.sin(f1 * len + ph1) + 0.5 * Math.sin(f2 * len + ph2));
      const ny = wob * (Math.cos(f1 * len + ph2) + 0.5 * Math.cos(f2 * len + ph1));
      const q: P2 = [(p[0] + nx) * sx + sh * (p[1] + ny), (p[1] + ny) * sy];
      return rot(q, ang);
    });
  });
  // now and then a stray mark, as when a finger slips
  if (r() < 0.12) {
    const c: P2 = [U(r, -1, 1), U(r, -1, 1)];
    const a = U(r, 0, 6.3);
    const l = U(r, 0.05, 0.3);
    out.push([c, [c[0] + l * Math.cos(a), c[1] + l * Math.sin(a)]]);
  }
  return out;
}

/** Strokes for one drawing of class `cls`. Same (cls, seed) → same drawing. `clean` gives the canonical icon. */
export function sketchStrokes(cls: SketchClass, seed: number, clean = false): Stroke[] {
  const r = mulberry(seed * 2654435761 + SKETCH_CLASSES.indexOf(cls) * 97 + 1);
  const raw = TEMPLATES[cls](r, clean);
  return clean ? raw : handDrawn(raw, r);
}

/** Pen width (output pixels) used for a given seed: 1.5–3.5 px, as people draw with varying pressure and zoom. */
export const sketchWidth = (seed: number) => 1.5 + 2 * mulberry(seed * 7919 + 13)();

export type RasterOptions = { size?: number; box?: number; width?: number };
/**
 * Rasterise strokes into a size×size grey image (ink = 1, paper = 0), anti-aliased. The strokes' bounding box is scaled
 * (keeping its aspect ratio) to fit a box×box square and centred, so where and how big you draw does not matter.
 * Returns null when there is no ink.
 */
export function rasterize(strokes: Stroke[], { size = 28, box = 20, width = 2.4 }: RasterOptions = {}): Float32Array | null {
  let x0 = Infinity;
  let y0 = Infinity;
  let x1 = -Infinity;
  let y1 = -Infinity;
  for (const s of strokes)
    for (const [x, y] of s) {
      x0 = Math.min(x0, x);
      y0 = Math.min(y0, y);
      x1 = Math.max(x1, x);
      y1 = Math.max(y1, y);
    }
  if (!Number.isFinite(x0)) return null;
  const span = Math.max(x1 - x0, y1 - y0);
  const sc = span > 1e-9 ? box / span : 1;
  const ox = size / 2 - ((x0 + x1) / 2) * sc;
  const oy = size / 2 - ((y0 + y1) / 2) * sc;
  const img = new Float32Array(size * size);
  const hw = width / 2;
  const seg = (ax: number, ay: number, bx: number, by: number) => {
    const minX = Math.max(0, Math.floor(Math.min(ax, bx) - hw - 1));
    const maxX = Math.min(size - 1, Math.ceil(Math.max(ax, bx) + hw + 1));
    const minY = Math.max(0, Math.floor(Math.min(ay, by) - hw - 1));
    const maxY = Math.min(size - 1, Math.ceil(Math.max(ay, by) + hw + 1));
    const dx = bx - ax;
    const dy = by - ay;
    const L2 = dx * dx + dy * dy;
    for (let py = minY; py <= maxY; py++)
      for (let px = minX; px <= maxX; px++) {
        const cx = px + 0.5;
        const cy = py + 0.5;
        const t = L2 > 0 ? Math.max(0, Math.min(1, ((cx - ax) * dx + (cy - ay) * dy) / L2)) : 0;
        const d = Math.hypot(cx - ax - t * dx, cy - ay - t * dy);
        const v = Math.max(0, Math.min(1, hw + 0.5 - d));
        const k = py * size + px;
        if (v > img[k]) img[k] = v;
      }
  };
  for (const s of strokes) {
    const pts = s.map(([x, y]) => [x * sc + ox, y * sc + oy]);
    if (pts.length === 1) seg(pts[0][0], pts[0][1], pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length; i++) seg(pts[i - 1][0], pts[i - 1][1], pts[i][0], pts[i][1]);
  }
  return img;
}

/** One training/test example: a 28×28 image and its class index. */
export function sketchExample(index: number, seed: number): { x: Float32Array; y: number } {
  const y = index % SKETCH_CLASSES.length;
  const s = seed * 1000003 + index;
  return { x: rasterize(sketchStrokes(SKETCH_CLASSES[y], s), { width: sketchWidth(s) })!, y };
}

/** Image transforms for "break it" experiments: shift by (dx, dy) pixels and rotate by `deg` about the centre (bilinear). */
export function transformImage(img: Float32Array, n: number, deg = 0, dx = 0, dy = 0): Float32Array {
  const out = new Float32Array(n * n);
  const a = (-deg * Math.PI) / 180;
  const c = Math.cos(a);
  const s = Math.sin(a);
  const m = n / 2;
  const at = (x: number, y: number) => (x >= 0 && y >= 0 && x < n && y < n ? img[y * n + x] : 0);
  for (let y = 0; y < n; y++)
    for (let x = 0; x < n; x++) {
      const u = x + 0.5 - m - dx;
      const v = y + 0.5 - m - dy;
      const sx = c * u - s * v + m - 0.5;
      const sy = s * u + c * v + m - 0.5;
      const x0 = Math.floor(sx);
      const y0 = Math.floor(sy);
      const fx = sx - x0;
      const fy = sy - y0;
      out[y * n + x] = (1 - fy) * ((1 - fx) * at(x0, y0) + fx * at(x0 + 1, y0)) + fy * ((1 - fx) * at(x0, y0 + 1) + fx * at(x0 + 1, y0 + 1));
    }
  return out;
}
