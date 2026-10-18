// Pure geometry helpers for the L3 geometry visuals (circles, solids, transformations,
// tilings, constructions, coordinate geometry, conics). No React, no DOM.

export type V2 = [number, number];
export type V3 = [number, number, number];

const TAU = Math.PI * 2;
export const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
export const lerpV = (a: V2, b: V2, t: number): V2 => [lerp(a[0], b[0], t), lerp(a[1], b[1], t)];
export const dist = (a: V2, b: V2) => Math.hypot(b[0] - a[0], b[1] - a[1]);

/** Shortest-way angle interpolation. */
export function lerpAngle(a: number, b: number, t: number) {
  let d = (b - a) % TAU;
  if (d > Math.PI) d -= TAU;
  if (d < -Math.PI) d += TAU;
  return a + d * t;
}

/* ---------------- circles & π ---------------- */

export const circumference = (d: number) => Math.PI * d;
export const circleArea = (r: number) => Math.PI * r * r;

/** Archimedes: perimeters of the regular n-gon inscribed in / circumscribed about a circle of diameter 1. */
export function archimedesBounds(n: number) {
  return { lower: n * Math.sin(Math.PI / n), upper: n * Math.tan(Math.PI / n) };
}

/** Pose of a rigid sector: apex position and the direction (radians) of its middle radius. */
export type SectorPose = { apex: V2; dir: number };

/**
 * Circle cut into n (even) equal sectors, rearranged into a near-parallelogram.
 * t = 0: the circle (apex at the centre, sector k points at angle (k+½)·2π/n).
 * t = 1: sectors alternate "point down" (apex on top at y = r) and "point up" (apex at y = 0),
 * side by side; the strip is ≈ πr wide and r tall. Coordinates: y up, circle centre at origin.
 */
export function sectorPose(k: number, n: number, r: number, t: number): SectorPose {
  const w = TAU / n;
  const s = r * w; // arc length of one sector
  const from: SectorPose = { apex: [0, 0], dir: (k + 0.5) * w };
  // top-half sectors (arcs up) become "point up" wedges, bottom-half ones "point down" —
  // each turns by at most 90° and keeps its left/right order.
  const down = k >= n / 2;
  const j = down ? k - n / 2 : n / 2 - 1 - k;
  const x0 = -(Math.PI * r) / 2 - s / 4; // centre the strip on x = 0
  const to: SectorPose = down
    ? { apex: [x0 + j * s + s / 2, r / 2], dir: -Math.PI / 2 }
    : { apex: [x0 + j * s + s, -r / 2], dir: Math.PI / 2 };
  return { apex: lerpV(from.apex, to.apex, t), dir: lerpAngle(from.dir, to.dir, t) };
}

/** Outline points of sector k (apex, then the arc) at morph time t. */
export function sectorOutline(k: number, n: number, r: number, t: number, arcSteps = 8): V2[] {
  const { apex, dir } = sectorPose(k, n, r, t);
  const half = Math.PI / n;
  const pts: V2[] = [apex];
  for (let i = 0; i <= arcSteps; i++) {
    const a = dir - half + (2 * half * i) / arcSteps;
    pts.push([apex[0] + r * Math.cos(a), apex[1] + r * Math.sin(a)]);
  }
  return pts;
}

/* ---------------- Cavalieri / volume ---------------- */

export type SolidKind = "cylinder" | "cone" | "prism" | "pyramid";

/** Cross-section area at height h (0 ≤ h ≤ H) for a solid of base size R (radius, or square side). */
export function sectionArea(kind: SolidKind, R: number, H: number, h: number) {
  const f = kind === "cone" || kind === "pyramid" ? 1 - h / H : 1;
  return kind === "cylinder" || kind === "cone" ? Math.PI * (R * f) ** 2 : (R * f) ** 2;
}

/** Exact volume: base × height (× ⅓ for pointed solids). */
export function solidVolume(kind: SolidKind, R: number, H: number) {
  const base = sectionArea(kind, R, H, 0);
  return kind === "cone" || kind === "pyramid" ? (base * H) / 3 : base * H;
}

/** Volume of n flat coins (midpoint slices) approximating the solid; shear does not change it. */
export function coinStackVolume(kind: SolidKind, R: number, H: number, n: number) {
  const dh = H / n;
  let v = 0;
  for (let i = 0; i < n; i++) v += sectionArea(kind, R, H, (i + 0.5) * dh) * dh;
  return v;
}

/* ---------------- polyhedra ---------------- */

export type Poly = { name: string; verts: V3[]; faces: number[][]; edges: [number, number][] };

const sub3 = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot3 = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross3 = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm3 = (a: V3): V3 => {
  const l = Math.hypot(...a) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
};
const centroid3 = (ps: V3[]): V3 => {
  const c: V3 = [0, 0, 0];
  for (const p of ps) for (let i = 0; i < 3; i++) c[i] += p[i] / ps.length;
  return c;
};

/** Faces and edges of the convex hull of a small point set (brute force, n ≤ ~30). */
export function convexHull(verts: V3[], name = "solid"): Poly {
  const n = verts.length;
  const eps = 1e-6;
  const seen = new Set<string>();
  const faces: number[][] = [];
  const c = centroid3(verts);
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++)
      for (let k = j + 1; k < n; k++) {
        let nrm = cross3(sub3(verts[j], verts[i]), sub3(verts[k], verts[i]));
        if (Math.hypot(...nrm) < eps) continue;
        nrm = norm3(nrm);
        if (dot3(nrm, sub3(c, verts[i])) > 0) nrm = [-nrm[0], -nrm[1], -nrm[2]];
        const d = verts.map((p) => dot3(nrm, sub3(p, verts[i])));
        if (d.some((x) => x > eps)) continue;
        const on = d.map((x, idx) => (Math.abs(x) <= eps ? idx : -1)).filter((x) => x >= 0);
        const key = on.join(",");
        if (seen.has(key)) continue;
        seen.add(key);
        // order counter-clockwise seen from outside
        const fc = centroid3(on.map((q) => verts[q]));
        const u = norm3(sub3(verts[on[0]], fc));
        const w = cross3(nrm, u);
        on.sort((a, b) => {
          const pa = sub3(verts[a], fc);
          const pb = sub3(verts[b], fc);
          return Math.atan2(dot3(pa, w), dot3(pa, u)) - Math.atan2(dot3(pb, w), dot3(pb, u));
        });
        faces.push(on);
      }
  const es = new Set<string>();
  const edges: [number, number][] = [];
  for (const f of faces)
    for (let i = 0; i < f.length; i++) {
      const a = f[i];
      const b = f[(i + 1) % f.length];
      const key = a < b ? `${a}-${b}` : `${b}-${a}`;
      if (!es.has(key)) {
        es.add(key);
        edges.push(a < b ? [a, b] : [b, a]);
      }
    }
  return { name, verts, faces, edges };
}

const PHI = (1 + Math.sqrt(5)) / 2;
function prismVerts(m: number, h = 1.1): V3[] {
  const v: V3[] = [];
  for (const z of [-h / 2, h / 2]) for (let i = 0; i < m; i++) v.push([Math.cos((TAU * i) / m), Math.sin((TAU * i) / m), z]);
  return v;
}

export const SOLIDS = {
  tetrahedron: () => [[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]] as V3[],
  cube: () => [-1, 1].flatMap((x) => [-1, 1].flatMap((y) => [-1, 1].map((z) => [x, y, z] as V3))),
  octahedron: () => [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]] as V3[],
  dodecahedron: () => [
    ...[-1, 1].flatMap((x) => [-1, 1].flatMap((y) => [-1, 1].map((z) => [x, y, z] as V3))),
    ...[-1, 1].flatMap((a) => [-1, 1].flatMap((b) => [[0, a / PHI, b * PHI], [a / PHI, b * PHI, 0], [b * PHI, 0, a / PHI]] as V3[])),
  ],
  icosahedron: () => [-1, 1].flatMap((a) => [-1, 1].flatMap((b) => [[0, a, b * PHI], [a, b * PHI, 0], [b * PHI, 0, a]] as V3[])),
  "triangular prism": () => prismVerts(3),
  "square pyramid": () => [[1, 1, -0.6], [1, -1, -0.6], [-1, 1, -0.6], [-1, -1, -0.6], [0, 0, 1]] as V3[],
  "pentagonal prism": () => prismVerts(5),
  "hexagonal prism": () => prismVerts(6),
} as const;
export type SolidName = keyof typeof SOLIDS;
export const SOLID_NAMES = Object.keys(SOLIDS) as SolidName[];

/** A named solid, scaled to circumradius 1. */
export function solid(name: SolidName): Poly {
  const raw = SOLIDS[name]();
  const c = centroid3(raw);
  const shifted = raw.map((p) => sub3(p, c));
  const R = Math.max(...shifted.map((p) => Math.hypot(...p)));
  return convexHull(
    shifted.map((p) => [p[0] / R, p[1] / R, p[2] / R] as V3),
    name,
  );
}

export const eulerChar = (p: Poly) => p.verts.length - p.edges.length + p.faces.length;

/** Rotate a point by yaw (about y) then pitch (about x). */
export function rotate3(p: V3, yaw: number, pitch: number): V3 {
  const [x, y, z] = p;
  const x1 = x * Math.cos(yaw) + z * Math.sin(yaw);
  const z1 = -x * Math.sin(yaw) + z * Math.cos(yaw);
  const y2 = y * Math.cos(pitch) - z1 * Math.sin(pitch);
  const z2 = y * Math.sin(pitch) + z1 * Math.cos(pitch);
  return [x1, y2, z2];
}

/** Outward unit normal of face f. */
export function faceNormal(p: Poly, f: number[]): V3 {
  const a = p.verts[f[0]];
  const nrm = norm3(cross3(sub3(p.verts[f[1]], a), sub3(p.verts[f[2]], a)));
  return dot3(nrm, a) < 0 ? [-nrm[0], -nrm[1], -nrm[2]] : nrm;
}

/**
 * Schlegel diagram: look at the solid through face `fi` from just outside it and flatten.
 * Returns 2D points (fit to radius ≈ 1); face fi becomes the outer boundary, every other face
 * a region inside — a planar graph with the same V, E and F. `ref` fixes the in-plane x direction.
 */
export function schlegel(p: Poly, fi: number, ref?: V3): V2[] {
  const f = p.faces[fi];
  const nrm = faceNormal(p, f);
  const fc = centroid3(f.map((i) => p.verts[i]));
  // eye height: above face fi but still below every other face plane (so only fi is "seen")
  let tMax = 1;
  p.faces.forEach((g, gi) => {
    if (gi === fi) return;
    const ng = faceNormal(p, g);
    const c = dot3(ng, nrm);
    if (c > 1e-9) tMax = Math.min(tMax, -dot3(ng, sub3(fc, p.verts[g[0]])) / c);
  });
  const h = 0.6 * tMax;
  const eye: V3 = [fc[0] + nrm[0] * h, fc[1] + nrm[1] * h, fc[2] + nrm[2] * h];
  // in-plane axes: u along `ref` (projected into the face plane) or towards the first vertex
  const u = ref ? norm3(sub3(ref, [nrm[0] * dot3(ref, nrm), nrm[1] * dot3(ref, nrm), nrm[2] * dot3(ref, nrm)])) : norm3(sub3(p.verts[f[0]], fc));
  const w = cross3(nrm, u);
  const proj = p.verts.map((v) => {
    const d = sub3(v, eye);
    const depth = -dot3(d, nrm); // > 0 for every vertex (all lie behind the eye)
    return [dot3(d, u) / depth, dot3(d, w) / depth] as V2;
  });
  const R = Math.max(...proj.map((q) => Math.hypot(q[0], q[1])));
  return proj.map((q) => [q[0] / R, q[1] / R]);
}

/* ---------------- transformations ---------------- */

export type Transform =
  | { type: "translate"; dx: number; dy: number }
  | { type: "rotate"; deg: number; cx?: number; cy?: number }
  | { type: "reflect"; axis: "x" | "y" | "y=x" | "y=-x" }
  | { type: "dilate"; k: number; cx?: number; cy?: number };

export function applyTransform(T: Transform, [x, y]: V2): V2 {
  switch (T.type) {
    case "translate":
      return [x + T.dx, y + T.dy];
    case "rotate": {
      const a = (T.deg * Math.PI) / 180;
      const cx = T.cx ?? 0;
      const cy = T.cy ?? 0;
      const [dx, dy] = [x - cx, y - cy];
      return [cx + dx * Math.cos(a) - dy * Math.sin(a), cy + dx * Math.sin(a) + dy * Math.cos(a)];
    }
    case "reflect":
      return T.axis === "x" ? [x, -y] : T.axis === "y" ? [-x, y] : T.axis === "y=x" ? [y, x] : [-y, -x];
    case "dilate": {
      const cx = T.cx ?? 0;
      const cy = T.cy ?? 0;
      return [cx + T.k * (x - cx), cy + T.k * (y - cy)];
    }
  }
}

export const applyAll = (Ts: Transform[], pts: V2[]) => pts.map((p) => Ts.reduce((q, T) => applyTransform(T, q), p));

/** Largest distance between corresponding vertices (0 = shapes coincide). */
export const mismatch = (a: V2[], b: V2[]) => Math.max(...a.map((p, i) => dist(p, b[i])));

/** Signed area (shoelace). Negative ⇒ orientation flipped (a reflection happened). */
export function signedArea(pts: V2[]) {
  let s = 0;
  for (let i = 0; i < pts.length; i++) {
    const [x1, y1] = pts[i];
    const [x2, y2] = pts[(i + 1) % pts.length];
    s += x1 * y2 - x2 * y1;
  }
  return s / 2;
}

/* ---------------- tessellations ---------------- */

export const interiorAngle = (n: number) => (180 * (n - 2)) / n;
/** Degrees left over when as many regular n-gons as fit are packed around a point. */
export function vertexFit(n: number) {
  const a = interiorAngle(n);
  const count = Math.floor(360 / a + 1e-9);
  return { angle: a, count, gap: 360 - count * a, exact: Math.abs(360 - count * a) < 1e-9 };
}

/** Regular n-gon with side s, first edge from (x, y) heading at angle h (radians). */
export function regularPolygon(n: number, s: number, x = 0, y = 0, h = 0): V2[] {
  const pts: V2[] = [];
  let [px, py, ang] = [x, y, h];
  const turn = TAU / n;
  for (let i = 0; i < n; i++) {
    pts.push([px, py]);
    px += s * Math.cos(ang);
    py += s * Math.sin(ang);
    ang += turn;
  }
  return pts;
}

/* ---------------- coordinate geometry ---------------- */

export const midpoint = (a: V2, b: V2): V2 => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];

/* ---------------- conic sections ---------------- */

export type ConicType = "circle" | "ellipse" | "parabola" | "hyperbola";

/** Cone half-angle α (from the axis) cut by a plane tilted β from horizontal (degrees). e = sin β / cos α. */
export function conicEccentricity(alphaDeg: number, betaDeg: number) {
  const r = Math.PI / 180;
  return Math.sin(betaDeg * r) / Math.cos(alphaDeg * r);
}

export function conicType(alphaDeg: number, betaDeg: number, eps = 0.5): ConicType {
  if (Math.abs(betaDeg) < 1e-9) return "circle";
  const crit = 90 - alphaDeg;
  if (Math.abs(betaDeg - crit) <= eps) return "parabola";
  return betaDeg < crit ? "ellipse" : "hyperbola";
}

/**
 * Intersection of the double cone x² + y² = (z tan α)², |z| ≤ H, with the plane z = z0 + y tan β.
 * Returns polylines in 3D (z = cone axis) and the same curves in in-plane coordinates (u, v):
 * u = x, v = signed distance along the plane's tilt direction.
 */
export function coneSection(alphaDeg: number, betaDeg: number, z0: number, H: number, steps = 360) {
  const k = Math.tan((alphaDeg * Math.PI) / 180);
  const b = (betaDeg * Math.PI) / 180;
  const tb = Math.tan(b);
  const curves3: V3[][] = [];
  let cur: V3[] = [];
  const flush = () => {
    if (cur.length > 1) curves3.push(cur);
    cur = [];
  };
  for (let i = 0; i <= steps; i++) {
    const th = (TAU * i) / steps;
    const den = 1 - k * Math.sin(th) * tb;
    const s = Math.abs(den) < 1e-9 ? Infinity : z0 / den; // generator (k cos θ, k sin θ, 1)·s
    if (!Number.isFinite(s) || Math.abs(s) > H) {
      flush();
      continue;
    }
    cur.push([k * Math.cos(th) * s, k * Math.sin(th) * s, s]);
  }
  flush();
  // join wrap-around piece (θ = 2π continues θ = 0)
  if (curves3.length > 1) {
    const first = curves3[0];
    const last = curves3[curves3.length - 1];
    const a = first[0];
    const z = last[last.length - 1];
    if (Math.hypot(a[0] - z[0], a[1] - z[1], a[2] - z[2]) < 1e-6) {
      curves3[0] = [...last, ...first.slice(1)];
      curves3.pop();
    }
  }
  const curves2 = curves3.map((c) => c.map(([x, y, z]) => [x, Math.hypot(y, z - z0) * Math.sign(y || z - z0)] as V2));
  return { curves3, curves2 };
}
