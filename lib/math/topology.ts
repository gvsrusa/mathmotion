// Topology: winding numbers, homotopies of loops, preimages of open sets, parametric surfaces
// (torus ↔ mug, Möbius strip, Klein bottle), square gluing diagrams and knot-diagram crossings.
// Pure functions only — used by components/visuals/topology/* and tested in tests/unit/topology.test.ts.

export type P2 = [number, number];
export type P3 = [number, number, number];

/* ───────────────────────── winding number & loops ───────────────────────── */

/** Winding number of a closed polyline around point c (total signed angle / 2π, rounded). */
export function windingNumber(loop: P2[], c: P2): number {
  return Math.round(windingAngle(loop, c) / (2 * Math.PI));
}
/** Total signed angle swept around c by the closed polyline (radians). */
export function windingAngle(loop: P2[], c: P2): number {
  let total = 0;
  for (let i = 0; i < loop.length; i++) {
    const a = loop[i];
    const b = loop[(i + 1) % loop.length];
    const t1 = Math.atan2(a[1] - c[1], a[0] - c[0]);
    const t2 = Math.atan2(b[1] - c[1], b[0] - c[0]);
    let d = t2 - t1;
    while (d > Math.PI) d -= 2 * Math.PI;
    while (d < -Math.PI) d += 2 * Math.PI;
    total += d;
  }
  return total;
}

/** Circle loop (k turns, k may be negative) of radius r about centre. */
export function circleLoop(centre: P2, r: number, k = 1, n = 120): P2[] {
  return Array.from({ length: n }, (_, i) => {
    const t = (2 * Math.PI * k * i) / n;
    return [centre[0] + r * Math.cos(t), centre[1] + r * Math.sin(t)];
  });
}

/**
 * Straight-line homotopy towards the base point b at time s ∈ [0, 1], in the plane minus the
 * puncture (centre `hole`, radius `rh`): a point whose path would cross the hole stops on its rim.
 * Returns the deformed loop and whether some point got stuck.
 */
export function shrinkLoop(loop: P2[], b: P2, s: number, hole?: { c: P2; r: number }): { pts: P2[]; stuck: boolean } {
  let stuck = false;
  const pts = loop.map((p) => {
    const q: P2 = [p[0] + (b[0] - p[0]) * s, p[1] + (b[1] - p[1]) * s];
    if (!hole) return q;
    // first time t ∈ [0, s] at which p + t(b − p) enters the hole disc
    const d: P2 = [b[0] - p[0], b[1] - p[1]];
    const f: P2 = [p[0] - hole.c[0], p[1] - hole.c[1]];
    const A = d[0] * d[0] + d[1] * d[1];
    const B = 2 * (f[0] * d[0] + f[1] * d[1]);
    const Cc = f[0] * f[0] + f[1] * f[1] - hole.r * hole.r;
    const disc = B * B - 4 * A * Cc;
    if (A === 0 || disc < 0) return q;
    const t = (-B - Math.sqrt(disc)) / (2 * A);
    if (t >= 0 && t <= s) {
      stuck = true;
      return [p[0] + d[0] * t, p[1] + d[1] * t] as P2;
    }
    return q;
  });
  return { pts, stuck };
}

/** Class aᵐbⁿ of the straight loop on the flat torus wrapping m times around (a) and n times along (b). */
export function torusLoop(m: number, n: number, steps = 240): P2[] {
  // points in [0,1)² with t ↦ (m t, n t) mod 1
  return Array.from({ length: steps + 1 }, (_, i) => {
    const t = i / steps;
    return [m * t, n * t];
  });
}
/** Split a lifted torus path into segments inside the unit square (cut where it wraps). */
export function wrapSegments(path: P2[]): P2[][] {
  const segs: P2[][] = [];
  let cur: P2[] = [];
  const fl = (p: P2) => [Math.floor(p[0] + 1e-9), Math.floor(p[1] + 1e-9)];
  let cell = fl(path[0]);
  for (const p of path) {
    const c = fl(p);
    if (c[0] !== cell[0] || c[1] !== cell[1]) {
      if (cur.length > 1) segs.push(cur);
      cur = [[p[0] - cell[0], p[1] - cell[1]]];
      cell = c;
    }
    cur.push([p[0] - cell[0], p[1] - cell[1]]);
  }
  if (cur.length > 1) segs.push(cur);
  return segs;
}

/* ───────────────────────── open sets & continuity ───────────────────────── */

export type Interval = { a: number; b: number; aClosed: boolean; bClosed: boolean };
export type RealPreset = { id: string; label: string; f: (x: number) => number; jumps: number[]; tex: string };

/** Presets for the 1-D rubber line: two continuous maps and one with a tear at 0. */
export const REAL_PRESETS: RealPreset[] = [
  { id: "stretch", label: "Stretch", f: (x) => x / 2 + Math.sin(x) / 2, jumps: [], tex: "f(x) = \\tfrac{x}{2} + \\tfrac12\\sin x" },
  { id: "fold", label: "Fold", f: (x) => 2 - (x * x) / 4, jumps: [], tex: "f(x) = 2 - \\tfrac{x^2}{4}" },
  { id: "tear", label: "Tear", f: (x) => (x < 0 ? x / 3 : x / 3 + 1), jumps: [0], tex: "f(x) = \\tfrac{x}{3} + [x \\ge 0]" },
];

/**
 * Preimage f⁻¹((c − r, c + r)) inside [lo, hi], as a union of intervals. Endpoints are found by
 * bisection; an endpoint is closed when it is a jump point whose value lands inside the open target.
 */
export function preimage(f: (x: number) => number, jumps: number[], c: number, r: number, lo: number, hi: number, n = 1200): Interval[] {
  const inside = (x: number) => Math.abs(f(x) - c) < r;
  const xs = Array.from({ length: n + 1 }, (_, i) => lo + ((hi - lo) * i) / n);
  for (const j of jumps) if (j > lo && j < hi) xs.push(j, j - 1e-12, j + 1e-12);
  xs.sort((a, b) => a - b);
  const edge = (x0: number, x1: number) => {
    // inside(x0) ≠ inside(x1): bisect; snap to a jump point if one lies in between
    const jj = jumps.find((j) => j >= x0 && j <= x1);
    if (jj !== undefined) return jj;
    let a = x0;
    let b = x1;
    const ia = inside(a);
    for (let k = 0; k < 60; k++) {
      const m = (a + b) / 2;
      if (inside(m) === ia) a = m;
      else b = m;
    }
    return (a + b) / 2;
  };
  const out: Interval[] = [];
  let start: number | null = inside(xs[0]) ? xs[0] : null;
  for (let i = 1; i < xs.length; i++) {
    const was = inside(xs[i - 1]);
    const is = inside(xs[i]);
    if (!was && is) start = edge(xs[i - 1], xs[i]);
    if (was && !is && start !== null) {
      out.push({ a: start, b: edge(xs[i - 1], xs[i]), aClosed: false, bClosed: false });
      start = null;
    }
  }
  if (start !== null) out.push({ a: start, b: hi, aClosed: false, bClosed: false });
  // merge touching pieces, then mark closed endpoints (jump points that are themselves in the preimage)
  const merged: Interval[] = [];
  for (const iv of out) {
    const last = merged[merged.length - 1];
    if (last && Math.abs(last.b - iv.a) < 1e-9) last.b = iv.b;
    else merged.push({ ...iv });
  }
  for (const iv of merged) {
    iv.aClosed = iv.a > lo && jumps.some((j) => Math.abs(j - iv.a) < 1e-9) && inside(iv.a);
    iv.bClosed = iv.b < hi && jumps.some((j) => Math.abs(j - iv.b) < 1e-9) && inside(iv.b);
  }
  return merged.filter((iv) => iv.b - iv.a > 1e-9);
}
/** A union of intervals (inside an open window) is open iff no endpoint is included. */
export const isOpenUnion = (ivs: Interval[]) => ivs.every((iv) => !iv.aClosed && !iv.bClosed);

/** 2-D rubber sheet maps on the square [−1, 1]²: a smooth stretch/twist, and a tear along x = 0. */
export type SheetMap = "stretch" | "twist" | "tear";
export function sheetMap(kind: SheetMap, p: P2, amount = 1): P2 {
  const [x, y] = p;
  if (kind === "stretch") return [x + 0.35 * amount * x * (1 - y * y), y + 0.25 * amount * Math.sin(Math.PI * x) * (1 - y * y) * 0.6];
  if (kind === "twist") {
    const r = Math.hypot(x, y);
    const a = amount * 1.2 * Math.max(0, 1 - r);
    return [x * Math.cos(a) - y * Math.sin(a), x * Math.sin(a) + y * Math.cos(a)];
  }
  // tear: the right half (x ≥ 0) slides up by 0.6·amount
  return [x + (x >= 0 ? 0.25 * amount : -0.25 * amount), y + (x >= 0 ? 0.5 * amount : 0)];
}
/** Is the sheet map continuous at p? (Only the tear fails, along the cut x = 0.) */
export const sheetContinuousAt = (kind: SheetMap, p: P2, amount = 1) => kind !== "tear" || amount === 0 || Math.abs(p[0]) > 1e-9;

/* ───────────────────────── parametric surfaces ───────────────────────── */

export type Surface = (u: number, v: number) => P3;
const TAU = Math.PI * 2;

/** Torus with ring radius R (in the x–y plane, centred at cx) and tube radius r; u around the ring, v around the tube. */
export const torus = (R = 1.3, r = 0.45, cx = 0): Surface => (u, v) => [cx + (R + r * Math.cos(v)) * Math.cos(u), (R + r * Math.cos(v)) * Math.sin(u), r * Math.sin(v)];

/** Fraction of the u-loop that is the mug handle (the rest sweeps over the cup). */
export const HANDLE_FRACTION = 0.42;

// cup profile (radius ρ, height y) as a closed curve from the outer bottom centre over the rim to the inner bottom centre
function cupProfile(s: number): [number, number] {
  const R0 = 1;
  const H = 1.9;
  const w = 0.2;
  const rim = [0, 1, 2, 3, 4].map((k) => [R0 - w / 2 + (w / 2) * Math.cos((k * Math.PI) / 4), H / 2 + (w / 2) * Math.sin((k * Math.PI) / 4)] as [number, number]);
  const pts: [number, number][] = [
    [0, -H / 2], [R0 - 0.1, -H / 2], [R0, -H / 2 + 0.1], [R0, H / 2 - 0.25], ...rim,
    [R0 - w, H / 2 - 0.25], [R0 - w, -H / 2 + w + 0.1], [R0 - w - 0.1, -H / 2 + w], [0, -H / 2 + w],
  ];
  // arc-length-ish piecewise linear sampling, smoothed by a Catmull–Rom pass
  const seg = pts.length - 1;
  const t = Math.min(seg - 1e-9, Math.max(0, s * seg));
  const i = Math.floor(t);
  const f = t - i;
  const P = (k: number) => pts[Math.max(0, Math.min(seg, k))];
  const [p0, p1, p2, p3] = [P(i - 1), P(i), P(i + 1), P(i + 2)];
  const cr = (a: number, b: number, c: number, d: number) => 0.5 * (2 * b + (-a + c) * f + (2 * a - 5 * b + 4 * c - d) * f * f + (-a + 3 * b - 3 * c + d) * f * f * f);
  return [Math.max(0, cr(p0[0], p1[0], p2[0], p3[0])), cr(p0[1], p1[1], p2[1], p3[1])];
}
const cupPoint = (s: number, phi: number): P3 => {
  const [rho, y] = cupProfile(s);
  return [rho * Math.cos(phi) - 0.55, y, rho * Math.sin(phi)];
};

// the cup surface is a sphere (s, φ); bipolar coordinates around the two handle feet turn sphere − 2 discs into an annulus
const A1 = 2.85 / 12; // profile parameter of the upper handle foot (outer wall)
const A2 = 2.2 / 12; // lower foot
const toSphere = (s: number, phi: number): P3 => [Math.sin(Math.PI * s) * Math.cos(phi), -Math.cos(Math.PI * s), Math.sin(Math.PI * s) * Math.sin(phi)];
const stereo = (q: P3): P2 => [q[0] / (1 - q[1] + 1e-12), q[2] / (1 - q[1] + 1e-12)];
const unstereo = (w: P2): P3 => {
  const d = 1 + w[0] * w[0] + w[1] * w[1];
  return [(2 * w[0]) / d, (w[0] * w[0] + w[1] * w[1] - 1) / d, (2 * w[1]) / d];
};
const fromSphere = (q: P3): [number, number] => [Math.acos(Math.max(-1, Math.min(1, -q[1]))) / Math.PI, Math.atan2(q[2], q[0])];
const F1 = stereo(toSphere(A1, 0));
const F2 = stereo(toSphere(A2, 0));
const LMAX = 2.6; // |log| cut-off: the handle feet are the discs |log m| > LMAX

/** Point on the cup at annulus coordinates λ ∈ [−LMAX, LMAX] (foot 2 → foot 1) and angle v. */
function cupAnnulus(lambda: number, v: number): P3 {
  // m = e^{λ + iv};  w = (F1 − F2·m)/(1 − m) sends m = 0 → F1 and m = ∞ → F2
  // half-turn shear so that the angle origin points away from the other foot at both ends (matches the handle tube)
  const shear = (Math.PI * (LMAX - lambda)) / (2 * LMAX);
  // the far side of the cup (m ≈ 1, i.e. vv ≈ 0 near λ = 0) is squeezed into a tiny patch of the (λ, v) grid:
  // warp v monotonically so that more grid lines land there (identity at the feet, so the seams still match)
  const a = 0.9 * Math.max(0, 1 - (lambda / LMAX) ** 2);
  const c = -shear;
  const vv = v - a * Math.sin(v - c) + shear;
  const em = Math.exp(-lambda);
  const m: P2 = [em * Math.cos(vv), em * Math.sin(vv)];
  const num: P2 = [F1[0] - (F2[0] * m[0] - F2[1] * m[1]), F1[1] - (F2[0] * m[1] + F2[1] * m[0])];
  const den: P2 = [1 - m[0], -m[1]];
  const dd = den[0] * den[0] + den[1] * den[1];
  const w: P2 = [(num[0] * den[0] + num[1] * den[1]) / dd, (num[1] * den[0] - num[0] * den[1]) / dd];
  const [s, phi] = fromSphere(unstereo(w));
  return cupPoint(s, phi);
}

/**
 * The coffee mug as an image of the torus: u ∈ [0, 2π·HANDLE_FRACTION] runs along the handle tube,
 * the rest of the u-loop sweeps across the cup in bipolar coordinates around the handle's feet.
 */
export const mug: Surface = (u, v) => {
  const U = ((u % TAU) + TAU) % TAU;
  const h = HANDLE_FRACTION * TAU;
  const end1 = cupAnnulus(LMAX, v);
  const end2 = cupAnnulus(-LMAX, v);
  if (U <= h) {
    // handle: a C-shaped tube from foot 1 (top) out to the right and down to foot 2
    const t = U / h; // 0 at the top foot, 1 at the bottom foot
    const [, y1] = cupProfile(A1);
    const [, y2] = cupProfile(A2);
    const cy = (y1 + y2) / 2;
    const ry = (y1 - y2) / 2 + 0.05;
    const ang = Math.PI / 2 - Math.PI * t;
    const cx = 0.45 - 0.05;
    const core: P3 = [cx + 0.62 * Math.cos(ang), cy + ry * Math.sin(ang), 0];
    const tang: P2 = [-0.62 * Math.sin(ang), ry * Math.cos(ang)];
    const tl = Math.hypot(tang[0], tang[1]);
    const nrm: P2 = [tang[1] / tl, -tang[0] / tl];
    const rt = 0.12;
    const tube: P3 = [core[0] + rt * (nrm[0] * Math.cos(v)), core[1] + rt * (nrm[1] * Math.cos(v)), rt * Math.sin(v)];
    // blend into the foot loops near the ends so the surface is seamless
    const b1 = Math.max(0, 1 - t / 0.12);
    const b2 = Math.max(0, 1 - (1 - t) / 0.12);
    const e = b1 > 0 ? end1 : end2;
    const b = Math.max(b1, b2);
    const sm = b * b * (3 - 2 * b);
    return [tube[0] + (e[0] - tube[0]) * sm, tube[1] + (e[1] - tube[1]) * sm, tube[2] + (e[2] - tube[2]) * sm];
  }
  // cup part: λ from foot 2 (just after the handle) round to foot 1
  // sinh spacing: the far side of the cup (λ ≈ 0) covers most of its area, so give it more rows
  const t = (U - h) / (TAU - h);
  const K = 3.2;
  return cupAnnulus((LMAX * Math.sinh(K * (2 * t - 1))) / Math.sinh(K), v);
};

/** The torus to morph from: the handle range of u is the right half of the ring, the cup range the left half. */
export const morphTorus: Surface = (u, v) => {
  const h = HANDLE_FRACTION * TAU;
  const U = ((u % TAU) + TAU) % TAU;
  const ang = U <= h ? Math.PI / 2 - (Math.PI * U) / h : -Math.PI / 2 - (Math.PI * (U - h)) / (TAU - h);
  const R = 1.05;
  const r = 0.42;
  return [(R + r * Math.cos(v)) * Math.cos(ang), (R + r * Math.cos(v)) * Math.sin(ang), r * Math.sin(v)];
};

/** Lerp two surfaces: t = 0 → A, t = 1 → B. */
export const lerpSurface = (A: Surface, B: Surface, t: number): Surface => (u, v) => {
  const a = A(u, v);
  const b = B(u, v);
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
};

/** Möbius strip: centre circle radius 1, half-width w; u ∈ [0, 2π), s ∈ [−1, 1]. */
export const mobius = (w = 0.45): Surface => (u, s) => {
  const r = 1 + s * w * Math.cos(u / 2);
  return [r * Math.cos(u), r * Math.sin(u), s * w * Math.sin(u / 2)];
};
/** Unit normal of the Möbius strip along its centre line (s = 0); n(u + 2π) = −n(u). */
export const mobiusNormal = (u: number): P3 => {
  // ∂/∂u at s=0 = (−sin u, cos u, 0); ∂/∂s = (cos(u/2) cos u, cos(u/2) sin u, sin(u/2))
  const a: P3 = [-Math.sin(u), Math.cos(u), 0];
  const b: P3 = [Math.cos(u / 2) * Math.cos(u), Math.cos(u / 2) * Math.sin(u), Math.sin(u / 2)];
  const n: P3 = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const l = Math.hypot(...n);
  return [n[0] / l, n[1] / l, n[2] / l];
};

/** Classic Klein bottle immersion ("bottle" shape), u, v ∈ [0, 2π), scaled to about ±1.6. */
export const klein: Surface = (u, v) => {
  const r = 4 * (1 - Math.cos(u) / 2);
  let x: number;
  let y: number;
  if (u < Math.PI) {
    x = 6 * Math.cos(u) * (1 + Math.sin(u)) + r * Math.cos(u) * Math.cos(v);
    y = 16 * Math.sin(u) + r * Math.sin(u) * Math.cos(v);
  } else {
    x = 6 * Math.cos(u) * (1 + Math.sin(u)) + r * Math.cos(v + Math.PI);
    y = 16 * Math.sin(u);
  }
  const z = r * Math.sin(v);
  return [x / 10, -y / 10 + 0.3, z / 10];
};

/** Sample a surface on an (nu+1) × (nv+1) grid (rows along u). */
export function sampleSurface(S: Surface, nu: number, nv: number, u0 = 0, u1 = TAU, v0 = 0, v1 = TAU): P3[][] {
  return Array.from({ length: nu + 1 }, (_, i) =>
    Array.from({ length: nv + 1 }, (_, j) => S(u0 + ((u1 - u0) * i) / nu, v0 + ((v1 - v0) * j) / nv)),
  );
}

/** Orthographic projection after yaw (about y) and pitch (about x): returns screen [x, y] and depth. */
export function project(p: P3, yaw: number, pitch: number): [number, number, number] {
  const [x, y, z] = p;
  const x1 = x * Math.cos(yaw) + z * Math.sin(yaw);
  const z1 = -x * Math.sin(yaw) + z * Math.cos(yaw);
  const y2 = y * Math.cos(pitch) - z1 * Math.sin(pitch);
  const z2 = y * Math.sin(pitch) + z1 * Math.cos(pitch);
  return [x1, y2, z2];
}

/** Euler characteristic χ = 2 − 2g of a closed orientable surface of genus g. */
export const eulerChar = (genus: number) => 2 - 2 * genus;

/* ───────────────────────── gluing diagrams ───────────────────────── */

/**
 * Edge identifications of the unit square. Each pair glues opposite edges either "same" direction
 * (a translation, as on a torus) or "flip" (with a reflection, as on a Möbius strip); "none" = boundary.
 * `sphere` glues adjacent edges and is handled as a special case.
 */
export type Gluing = { id: "torus" | "mobius" | "klein" | "rp2" | "cylinder"; lr: "same" | "flip" | "none"; tb: "same" | "flip" | "none"; label: string; orientable: boolean; chi: number };
export const GLUINGS: Gluing[] = [
  { id: "cylinder", lr: "same", tb: "none", label: "Cylinder", orientable: true, chi: 0 },
  { id: "mobius", lr: "flip", tb: "none", label: "Möbius strip", orientable: false, chi: 0 },
  { id: "torus", lr: "same", tb: "same", label: "Torus", orientable: true, chi: 0 },
  { id: "klein", lr: "flip", tb: "same", label: "Klein bottle", orientable: false, chi: 0 },
  { id: "rp2", lr: "flip", tb: "flip", label: "Projective plane ℝP²", orientable: false, chi: 1 },
];

/**
 * Move a walker at p ∈ [0,1]² by d through the glued square. Returns the new position and whether its
 * left/right (mirror) orientation flipped; `blocked` when it hit a free boundary edge.
 */
export function glueStep(g: Gluing, p: P2, d: P2): { p: P2; flipped: boolean; blocked: boolean } {
  let [x, y] = [p[0] + d[0], p[1] + d[1]];
  let flipped = false;
  let blocked = false;
  if (x < 0 || x > 1) {
    if (g.lr === "none") {
      x = Math.min(1, Math.max(0, x));
      blocked = true;
    } else {
      x = x < 0 ? x + 1 : x - 1;
      if (g.lr === "flip") {
        y = 1 - y;
        flipped = !flipped;
      }
    }
  }
  if (y < 0 || y > 1) {
    if (g.tb === "none") {
      y = Math.min(1, Math.max(0, y));
      blocked = true;
    } else {
      y = y < 0 ? y + 1 : y - 1;
      if (g.tb === "flip") {
        x = 1 - x;
        flipped = !flipped;
      }
    }
  }
  return { p: [x, y], flipped, blocked };
}

/* ───────────────────────── knot diagrams ───────────────────────── */

export type Curve3 = (t: number) => P3;

/** Torus knot T(p, q) drawn on a torus around the z-axis, projected to the x–y plane. */
export const torusKnot = (p: number, q: number): Curve3 => (t) => {
  const r = 2 + Math.cos(q * t);
  return [r * Math.cos(p * t), r * Math.sin(p * t), -Math.sin(q * t)];
};
export const figureEight: Curve3 = (t) => [(2 + Math.cos(2 * t)) * Math.cos(3 * t), (2 + Math.cos(2 * t)) * Math.sin(3 * t), Math.sin(4 * t)];
export const unknotCircle: Curve3 = (t) => [2.2 * Math.cos(t), 2.2 * Math.sin(t), 0];
/** An unknot drawn with 1 crossing: a limaçon whose inner loop is a Reidemeister-I kink. */
export const tangledUnknot: Curve3 = (t) => {
  const r = 0.9 + 1.7 * Math.cos(t);
  return [r * Math.cos(t) - 0.9, r * Math.sin(t), Math.sin(t)];
};

export type Crossing = {
  /** index of the over strand sample-segment and under segment */
  overSeg: number;
  underSeg: number;
  /** parameter positions (in segment units) along the curve */
  overT: number;
  underT: number;
  at: P2;
  /** sign (+1 right-handed, −1 left-handed) */
  sign: number;
};

/** Sample a closed curve as n points (projection to x–y, keeping z). */
export const sampleCurve = (c: Curve3, n = 600): P3[] => Array.from({ length: n }, (_, i) => c((TAU * i) / n));

/** All crossings of a closed polyline's x–y projection (z decides over/under). */
export function findCrossings(pts: P3[], closed = true): Crossing[] {
  const n = pts.length;
  const m = closed ? n : n - 1;
  const out: Crossing[] = [];
  for (let i = 0; i < m; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % n];
    for (let j = i + 2; j < m; j++) {
      if (closed && i === 0 && j === m - 1) continue;
      const c = pts[j];
      const d = pts[(j + 1) % n];
      const r: P2 = [b[0] - a[0], b[1] - a[1]];
      const s: P2 = [d[0] - c[0], d[1] - c[1]];
      const den = r[0] * s[1] - r[1] * s[0];
      if (Math.abs(den) < 1e-12) continue;
      const t = ((c[0] - a[0]) * s[1] - (c[1] - a[1]) * s[0]) / den;
      const u = ((c[0] - a[0]) * r[1] - (c[1] - a[1]) * r[0]) / den;
      if (t < 0 || t >= 1 || u < 0 || u >= 1) continue;
      const za = a[2] + (b[2] - a[2]) * t;
      const zc = c[2] + (d[2] - c[2]) * u;
      const iOver = za > zc;
      const at: P2 = [a[0] + r[0] * t, a[1] + r[1] * t];
      const over = iOver ? r : s;
      const under = iOver ? s : r;
      const sign = Math.sign(over[0] * under[1] - over[1] * under[0]) || 1;
      out.push(iOver ? { overSeg: i, underSeg: j, overT: i + t, underT: j + u, at, sign: -sign } : { overSeg: j, underSeg: i, overT: j + u, underT: i + t, at, sign: -sign });
    }
  }
  return out;
}

/**
 * Split a closed knot diagram into arcs (maximal over-passing pieces between under-crossings).
 * Returns arcs as ranges of curve parameter [from, to) in segment units (to may exceed n: wraps),
 * and, for each crossing, the arc indices [over, underIn, underOut].
 */
export function knotArcs(pts: P3[], crossings: Crossing[]): { arcs: [number, number][]; at: [number, number, number][] } {
  const n = pts.length;
  const unders = crossings.map((c) => c.underT).sort((a, b) => a - b);
  if (!unders.length) return { arcs: [[0, n]], at: [] };
  const arcs: [number, number][] = unders.map((u, i) => [u, i + 1 < unders.length ? unders[i + 1] : unders[0] + n]);
  const arcOf = (t: number) => {
    for (let i = 0; i < arcs.length; i++) {
      const [a, b] = arcs[i];
      const tt = t < a ? t + n : t;
      if (tt > a + 1e-9 && tt < b - 1e-9) return i;
    }
    return 0;
  };
  const at = crossings.map((c) => {
    const k = unders.findIndex((u) => Math.abs(u - c.underT) < 1e-12);
    const inArc = (k - 1 + arcs.length) % arcs.length; // arc ending here
    return [arcOf(c.overT), inArc, k] as [number, number, number];
  });
  return { arcs, at };
}

/** A colouring (one of 0, 1, 2 per arc) is a valid tricolouring if each crossing is all-same or all-different. */
export function crossingOk(col: number[], at: [number, number, number][], i: number) {
  const [a, b, c] = at[i].map((k) => col[k]);
  return (a === b && b === c) || (a !== b && b !== c && a !== c);
}
export const isTricolouring = (col: number[], at: [number, number, number][]) => at.every((_, i) => crossingOk(col, at, i));
/** Number of valid colourings with 3 colours (3 trivial ones always exist). Brute force (arcs ≤ 10). */
export function countTricolourings(nArcs: number, at: [number, number, number][]): number {
  let count = 0;
  const col = new Array(nArcs).fill(0);
  const total = 3 ** nArcs;
  for (let code = 0; code < total; code++) {
    let c = code;
    for (let i = 0; i < nArcs; i++) {
      col[i] = c % 3;
      c = Math.floor(c / 3);
    }
    if (isTricolouring(col, at)) count++;
  }
  return count;
}
/** Writhe = sum of crossing signs. */
export const writhe = (cs: Crossing[]) => cs.reduce((s, c) => s + c.sign, 0);

/* ───────────────────────── Reidemeister moves ───────────────────────── */

/** Crossings among several open strands (each a polyline with z): for each strand, the under-crossing positions (segment units) and all crossing points. */
export function strandCrossings(strands: P3[][]): { unders: number[][]; points: P2[] } {
  const unders: number[][] = strands.map(() => []);
  const points: P2[] = [];
  const segs: { s: number; i: number; a: P3; b: P3 }[] = [];
  strands.forEach((st, s) => st.slice(0, -1).forEach((a, i) => segs.push({ s, i, a, b: st[i + 1] })));
  for (let x = 0; x < segs.length; x++)
    for (let y = x + 1; y < segs.length; y++) {
      const P = segs[x];
      const Q = segs[y];
      if (P.s === Q.s && Math.abs(P.i - Q.i) < 2) continue;
      const r: P2 = [P.b[0] - P.a[0], P.b[1] - P.a[1]];
      const q: P2 = [Q.b[0] - Q.a[0], Q.b[1] - Q.a[1]];
      const den = r[0] * q[1] - r[1] * q[0];
      if (Math.abs(den) < 1e-12) continue;
      const t = ((Q.a[0] - P.a[0]) * q[1] - (Q.a[1] - P.a[1]) * q[0]) / den;
      const u = ((Q.a[0] - P.a[0]) * r[1] - (Q.a[1] - P.a[1]) * r[0]) / den;
      if (t < 0 || t >= 1 || u < 0 || u >= 1) continue;
      const zp = P.a[2] + (P.b[2] - P.a[2]) * t;
      const zq = Q.a[2] + (Q.b[2] - Q.a[2]) * u;
      if (zp < zq) unders[P.s].push(P.i + t);
      else unders[Q.s].push(Q.i + u);
      points.push([P.a[0] + r[0] * t, P.a[1] + r[1] * t]);
    }
  return { unders, points };
}

const samples = (n: number, f: (t: number) => P3) => Array.from({ length: n + 1 }, (_, i) => f(i / n));
/** Strands of the three Reidemeister moves at stage s ∈ [0, 1] (R1 adds a kink, R2 slides one strand under another, R3 slides a strand over a crossing). */
export function reidemeister(kind: 1 | 2 | 3, s: number, n = 160): P3[][] {
  if (kind === 1)
    return [
      samples(n, (t) => {
        const tau = t - 0.5;
        return [(4 * tau - 1.5 * s * Math.sin(2 * Math.PI * tau)) * 0.9, s * 1.1 * ((1 + Math.cos(2 * Math.PI * tau)) / 2) - 0.4, tau];
      }),
    ];
  if (kind === 2)
    return [
      samples(n, (t) => {
        const x = -2 + 4 * t;
        return [x, 0.7 - 1.4 * s * Math.exp(-x * x), 1];
      }),
      samples(n, (t) => {
        const x = -2 + 4 * t;
        return [x, -0.7 + 1.4 * s * Math.exp(-x * x), 0];
      }),
    ];
  return [
    samples(n, (t) => [-2 + 4 * t, 0.9 - 1.8 * s, 2]),
    samples(n, (t) => [-2 + 4 * t, 0.6 * (-2 + 4 * t), 1]),
    samples(n, (t) => [-2 + 4 * t, -0.6 * (-2 + 4 * t), 0]),
  ];
}
