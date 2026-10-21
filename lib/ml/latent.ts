// lib/ml/latent.ts — toy "decoders" from a 2D latent code z = (z₁, z₂) to a picture, for the LatentGrid kit
// (VAEs, autoencoders, embeddings). They are smooth hand-made generators standing in for a trained decoder, so a
// lesson can show what a well-organised latent space looks like without shipping weights. Output: SVG polylines
// in a 0–100 box.

export type DecoderSpec =
  /** polygon → star: z₁ sets the number of sides (3 → 8, blended smoothly), z₂ the spikiness */
  | { kind: "shape" }
  /** handwriting: bilinear morph between four digit strokes at the corners of the plane (default 0, 1, 7, 6) */
  | { kind: "digit"; corners?: [number, number, number, number] }
  /** a face: z₁ = mood (frown → smile), z₂ = eye size */
  | { kind: "face" }
  /** a wave: z₁ = frequency, z₂ = amplitude (with sign = phase flip) */
  | { kind: "wave" };

export type Decoded = { paths: [number, number][][]; closed: boolean[] };

const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

/** Single-stroke digit templates in a unit box (y down), roughly as a person writes them. */
export const DIGITS: [number, number][][] = [
  Array.from({ length: 25 }, (_, i) => { const a = (i / 24) * 2 * Math.PI - Math.PI / 2; return [0.5 + 0.27 * Math.cos(a), 0.5 + 0.38 * Math.sin(a)]; }),
  [[0.38, 0.27], [0.55, 0.1], [0.55, 0.9]],
  [[0.25, 0.3], [0.35, 0.13], [0.6, 0.1], [0.75, 0.25], [0.7, 0.45], [0.25, 0.9], [0.78, 0.9]],
  [[0.25, 0.15], [0.68, 0.12], [0.73, 0.32], [0.45, 0.48], [0.75, 0.62], [0.72, 0.85], [0.25, 0.88]],
  [[0.65, 0.9], [0.65, 0.1], [0.2, 0.65], [0.82, 0.65]],
  [[0.75, 0.1], [0.32, 0.1], [0.28, 0.45], [0.6, 0.4], [0.76, 0.62], [0.65, 0.86], [0.25, 0.88]],
  [[0.7, 0.1], [0.42, 0.2], [0.27, 0.55], [0.35, 0.86], [0.62, 0.88], [0.73, 0.66], [0.55, 0.5], [0.3, 0.6]],
  [[0.22, 0.12], [0.78, 0.12], [0.42, 0.9]],
  Array.from({ length: 33 }, (_, i) => { const t = (i / 32) * 2 * Math.PI; return [0.5 + 0.22 * Math.sin(2 * t), 0.5 - 0.38 * Math.cos(t)]; }),
  [[0.72, 0.42], [0.47, 0.52], [0.28, 0.35], [0.4, 0.12], [0.65, 0.13], [0.73, 0.35], [0.66, 0.9]],
];

/** Resample a polyline to n points evenly spaced by arc length. */
export function resample(pts: readonly [number, number][], n: number): [number, number][] {
  const d = [0];
  for (let i = 1; i < pts.length; i++) d.push(d[i - 1] + Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]));
  const L = d[d.length - 1] || 1;
  const out: [number, number][] = [];
  let j = 1;
  for (let k = 0; k < n; k++) {
    const s = (k / (n - 1)) * L;
    while (j < pts.length - 1 && d[j] < s) j++;
    const t = (s - d[j - 1]) / (d[j] - d[j - 1] || 1);
    out.push([lerp(pts[j - 1][0], pts[j][0], t), lerp(pts[j - 1][1], pts[j][1], t)]);
  }
  return out;
}

const DIGIT_N = 48;
const resampled = DIGITS.map((d) => resample(d, DIGIT_N));

/**
 * Decode z (each coordinate roughly in [−extent, extent]) to a drawing in a 0–100 box.
 */
export function decode(spec: DecoderSpec, z1: number, z2: number, extent = 2): Decoded {
  const u = Math.max(0, Math.min(1, (z1 + extent) / (2 * extent)));
  const v = Math.max(0, Math.min(1, (z2 + extent) / (2 * extent)));
  switch (spec.kind) {
    case "shape": {
      const sides = lerp(3, 8, u);
      const lo = Math.floor(sides);
      const fr = sides - lo;
      const spike = lerp(-0.1, 0.55, v);
      const pts: [number, number][] = [];
      for (let i = 0; i <= 96; i++) {
        const a = (i / 96) * 2 * Math.PI - Math.PI / 2;
        // blend two integer-sided "superpolygons" so the outline stays closed for every z
        const poly = (k: number) => Math.cos(Math.PI / k) / Math.cos(((a + Math.PI / 2) % ((2 * Math.PI) / k)) - Math.PI / k);
        const base = lerp(poly(lo), poly(lo + 1), fr);
        const wob = lerp(Math.cos(lo * (a + Math.PI / 2)), Math.cos((lo + 1) * (a + Math.PI / 2)), fr); // 1 at the corners
        const r = 34 * base * (1 - spike * 0.5 * (1 - wob));
        pts.push([50 + r * Math.cos(a), 52 + r * Math.sin(a)]);
      }
      return { paths: [pts], closed: [true] };
    }
    case "digit": {
      const c = spec.corners ?? [0, 1, 7, 6];
      // corners: [bottom-left, bottom-right, top-left, top-right] in latent coordinates (z₂ up)
      const [a, b, cc, d] = c.map((k) => resampled[((k % 10) + 10) % 10]);
      const pts = a.map((_, i) => {
        const p = (q: [number, number][]) => q[i];
        const bot = [lerp(p(a)[0], p(b)[0], u), lerp(p(a)[1], p(b)[1], u)];
        const top = [lerp(p(cc)[0], p(d)[0], u), lerp(p(cc)[1], p(d)[1], u)];
        return [8 + 84 * lerp(bot[0], top[0], v), 6 + 88 * lerp(bot[1], top[1], v)] as [number, number];
      });
      return { paths: [pts], closed: [false] };
    }
    case "face": {
      const mood = lerp(-1, 1, u);
      const eye = lerp(2, 9, v);
      const head = Array.from({ length: 49 }, (_, i) => { const t = (i / 48) * 2 * Math.PI; return [50 + 38 * Math.cos(t), 50 + 38 * Math.sin(t)] as [number, number]; });
      const mouth = Array.from({ length: 17 }, (_, i) => { const x = lerp(-18, 18, i / 16); return [50 + x, 62 + mood * 9 * (1 - (x / 18) ** 2)] as [number, number]; });
      const eyeL = Array.from({ length: 17 }, (_, i) => { const t = (i / 16) * 2 * Math.PI; return [36 + eye * Math.cos(t), 40 + eye * 0.9 * Math.sin(t)] as [number, number]; });
      const eyeR = eyeL.map(([x, y]) => [x + 28, y] as [number, number]);
      return { paths: [head, mouth, eyeL, eyeR], closed: [true, false, true, true] };
    }
    case "wave": {
      const f = lerp(0.5, 4, u);
      const amp = lerp(-30, 30, v);
      const pts = Array.from({ length: 65 }, (_, i) => { const x = i / 64; return [6 + 88 * x, 50 - amp * Math.sin(2 * Math.PI * f * x)] as [number, number]; });
      return { paths: [pts], closed: [false] };
    }
  }
}

export const toPath = (pts: readonly [number, number][], closed = false) =>
  pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`).join("") + (closed ? "Z" : "");

/** Mean distance between two decodings with the same structure (used to check smoothness). */
export function decodedDistance(a: Decoded, b: Decoded): number {
  let s = 0;
  let n = 0;
  a.paths.forEach((p, k) => p.forEach(([x, y], i) => {
    const q = b.paths[k]?.[i];
    if (!q) return;
    s += Math.hypot(x - q[0], y - q[1]);
    n++;
  }));
  return n ? s / n : Infinity;
}
