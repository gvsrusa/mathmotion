// Pure trigonometry helpers for the trig visuals (TangentCircle, IdentityTriangle, TriangleSolver, PolarPlot).
export type Pt = [number, number];

const dist = (p: Pt, q: Pt) => Math.hypot(p[0] - q[0], p[1] - q[1]);
const clamp1 = (v: number) => Math.max(-1, Math.min(1, v));

/** tan θ, or ±Infinity at odd multiples of π/2 (within 1e-9). */
export function tangent(theta: number): number {
  const c = Math.cos(theta);
  if (Math.abs(c) < 1e-9) return Math.sin(theta) > 0 ? Infinity : -Infinity;
  return Math.sin(theta) / c;
}

/** Angle-sum identities, computed from the parts (used to label the geometric proof). */
export function angleSum(alpha: number, beta: number) {
  const sa = Math.sin(alpha), ca = Math.cos(alpha), sb = Math.sin(beta), cb = Math.cos(beta);
  return {
    sinSum: sa * cb + ca * sb,
    cosSum: ca * cb - sa * sb,
    /** the four pieces of the rectangle proof */
    parts: { sa_cb: sa * cb, ca_sb: ca * sb, ca_cb: ca * cb, sa_sb: sa * sb },
  };
}

export type Triangle = {
  /** side lengths opposite A, B, C */
  a: number;
  b: number;
  c: number;
  /** interior angles in radians */
  A: number;
  B: number;
  C: number;
  area: number;
  /** circumradius R; law of sines: a / sin A = 2R */
  R: number;
};

/** All sides, angles, area and circumradius from three vertices (law of cosines for the angles). */
export function triangleFromPoints(pA: Pt, pB: Pt, pC: Pt): Triangle {
  const a = dist(pB, pC), b = dist(pA, pC), c = dist(pA, pB);
  return triangleFromSides(a, b, c);
}

/** SSS → angles via the law of cosines. Returns NaN angles if the sides violate the triangle inequality. */
export function triangleFromSides(a: number, b: number, c: number): Triangle {
  const A = Math.acos(clamp1((b * b + c * c - a * a) / (2 * b * c)));
  const B = Math.acos(clamp1((a * a + c * c - b * b) / (2 * a * c)));
  const C = Math.PI - A - B;
  const s = (a + b + c) / 2;
  const area = Math.sqrt(Math.max(0, s * (s - a) * (s - b) * (s - c)));
  const R = area > 1e-12 ? (a * b * c) / (4 * area) : Infinity;
  if (a + b <= c || a + c <= b || b + c <= a) return { a, b, c, A: NaN, B: NaN, C: NaN, area: 0, R: Infinity };
  return { a, b, c, A, B, C, area, R };
}

/** Law of cosines: the side opposite angle C, given the two sides a, b around it. */
export function lawOfCosinesSide(a: number, b: number, C: number): number {
  return Math.sqrt(Math.max(0, a * a + b * b - 2 * a * b * Math.cos(C)));
}

/**
 * The ambiguous SSA case: given angle A, the side b next to it and the side a opposite it,
 * return every possible length of the third side c (0, 1 or 2 solutions).
 * From a² = b² + c² − 2bc cos A  ⇒  c = b cos A ± √(a² − b² sin² A).
 */
export function ssaSolutions(A: number, b: number, a: number): number[] {
  const h = b * Math.sin(A); // height from C to the line AB
  const disc = a * a - h * h;
  const eps = 1e-9 * Math.max(1, a * a);
  if (disc < -eps) return [];
  const base = b * Math.cos(A);
  // tangent case: the swinging side just touches the base line → exactly one (right) triangle
  if (disc <= eps) return base > 1e-9 ? [base] : [];
  const root = Math.sqrt(disc);
  return [base - root, base + root].filter((c) => c > 1e-9);
}

/** Polar (r, θ) → Cartesian. Negative r points the opposite way, as usual. */
export function polarToCartesian(r: number, theta: number): Pt {
  return [r * Math.cos(theta), r * Math.sin(theta)];
}

/** Cartesian → polar with θ in [0, 2π). */
export function cartesianToPolar(x: number, y: number): { r: number; theta: number } {
  const t = Math.atan2(y, x);
  return { r: Math.hypot(x, y), theta: t < 0 ? t + 2 * Math.PI : t };
}

/** Sample r = f(θ) on [0, θmax] into Cartesian points (non-finite r breaks the path with null). */
export function samplePolar(f: (theta: number) => number, thetaMax: number, n = 600): (Pt | null)[] {
  const out: (Pt | null)[] = [];
  for (let i = 0; i <= n; i++) {
    const t = (i / n) * thetaMax;
    const r = f(t);
    out.push(Number.isFinite(r) ? polarToCartesian(r, t) : null);
  }
  return out;
}
