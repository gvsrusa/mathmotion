// Differential geometry: plane & space curves (curvature, Frenet frame), parametric surfaces
// (fundamental forms, Gaussian & mean curvature), charts on the circle/sphere, geodesics and
// parallel transport on the unit sphere. Pure functions; visuals call these.
// References: do Carmo, Differential Geometry of Curves and Surfaces (2nd ed., 2016);
// Needham, Visual Differential Geometry and Forms (2021); Lee, Introduction to Smooth Manifolds.

export type V2 = [number, number];
export type V3 = [number, number, number];

// ---------- vector helpers ----------
export const add3 = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const sub3 = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const scale3 = (a: V3, k: number): V3 => [a[0] * k, a[1] * k, a[2] * k];
export const dot3 = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const len3 = (a: V3) => Math.hypot(a[0], a[1], a[2]);
export const unit3 = (a: V3): V3 => {
  const n = len3(a);
  return n < 1e-14 ? [0, 0, 0] : scale3(a, 1 / n);
};

// ---------- plane curves ----------
/** A plane curve with exact first and second derivatives. */
export type PlaneCurve = { r: (t: number) => V2; d1: (t: number) => V2; d2: (t: number) => V2; t: [number, number] };
export type PlaneCurveName = "circle" | "parabola" | "ellipse" | "cycloid" | "sine";

/** Preset plane curves. `a` is a size parameter (circle radius, ellipse semi-axis, parabola width). */
export function planeCurve(name: PlaneCurveName, a = 1): PlaneCurve {
  switch (name) {
    case "circle":
      return { r: (t) => [a * Math.cos(t), a * Math.sin(t)], d1: (t) => [-a * Math.sin(t), a * Math.cos(t)], d2: (t) => [-a * Math.cos(t), -a * Math.sin(t)], t: [0, 2 * Math.PI] };
    case "parabola": // y = x²/(2a): curvature 1/a at the vertex
      return { r: (t) => [t, (t * t) / (2 * a)], d1: (t) => [1, t / a], d2: () => [0, 1 / a], t: [-2.5, 2.5] };
    case "ellipse": // semi-axes 2a and a
      return { r: (t) => [2 * a * Math.cos(t), a * Math.sin(t)], d1: (t) => [-2 * a * Math.sin(t), a * Math.cos(t)], d2: (t) => [-2 * a * Math.cos(t), -a * Math.sin(t)], t: [0, 2 * Math.PI] };
    case "cycloid": // rolling circle of radius a
      return { r: (t) => [a * (t - Math.sin(t)), a * (1 - Math.cos(t))], d1: (t) => [a * (1 - Math.cos(t)), a * Math.sin(t)], d2: (t) => [a * Math.sin(t), a * Math.cos(t)], t: [0.05, 2 * Math.PI - 0.05] };
    case "sine":
      return { r: (t) => [t, a * Math.sin(t)], d1: (t) => [1, a * Math.cos(t)], d2: (t) => [0, -a * Math.sin(t)], t: [-Math.PI, Math.PI] };
  }
}

/** Signed curvature κ = (x′y″ − y′x″)/(x′² + y′²)^{3/2} (positive = turning left). */
export function signedCurvature(d1: V2, d2: V2): number {
  const s = Math.hypot(d1[0], d1[1]);
  return (d1[0] * d2[1] - d1[1] * d2[0]) / (s * s * s);
}

/** Point, unit tangent T, unit normal N (T turned +90°), signed κ and osculating centre at t. */
export function planeFrame(c: PlaneCurve, t: number) {
  const p = c.r(t);
  const d1 = c.d1(t);
  const s = Math.hypot(d1[0], d1[1]);
  const T: V2 = [d1[0] / s, d1[1] / s];
  const N: V2 = [-T[1], T[0]];
  const k = signedCurvature(d1, c.d2(t));
  const center: V2 | null = Math.abs(k) < 1e-9 ? null : [p[0] + N[0] / k, p[1] + N[1] / k];
  return { p, T, N, k, speed: s, center, radius: Math.abs(k) < 1e-9 ? Infinity : 1 / Math.abs(k) };
}

/** Numerical curvature from positions only (central differences) — used in tests as a cross-check. */
export function curvatureFD(r: (t: number) => V2, t: number, h = 1e-3): number {
  const a = r(t - h), b = r(t), c = r(t + h);
  const d1: V2 = [(c[0] - a[0]) / (2 * h), (c[1] - a[1]) / (2 * h)];
  const d2: V2 = [(c[0] - 2 * b[0] + a[0]) / (h * h), (c[1] - 2 * b[1] + a[1]) / (h * h)];
  return signedCurvature(d1, d2);
}

// ---------- space curves ----------
/** Helix (a cos t, a sin t, b t). */
export const helix = (a: number, b: number) => ({
  r: (t: number): V3 => [a * Math.cos(t), a * Math.sin(t), b * t],
  d1: (t: number): V3 => [-a * Math.sin(t), a * Math.cos(t), b],
  d2: (t: number): V3 => [-a * Math.cos(t), -a * Math.sin(t), 0],
  d3: (t: number): V3 => [a * Math.sin(t), -a * Math.cos(t), 0],
});

/** Frenet–Serret frame: κ = |r′×r″|/|r′|³, τ = (r′×r″)·r‴/|r′×r″|². */
export function frenet(d1: V3, d2: V3, d3: V3) {
  const c = cross(d1, d2);
  const s = len3(d1);
  const cc = len3(c);
  const T = unit3(d1);
  const B = unit3(c);
  const N = cross(B, T);
  return { T, N, B, kappa: cc / (s * s * s), tau: cc < 1e-14 ? 0 : dot3(c, d3) / (cc * cc) };
}

// ---------- parametric surfaces ----------
export type SurfaceName = "sphere" | "cylinder" | "saddle" | "torus" | "helicoid" | "catenoid" | "plane" | "paraboloid";
export type Surface = { X: (u: number, v: number) => V3; u: [number, number]; v: [number, number]; label: string };

/** Preset parametric surfaces. `a` = size (sphere radius R, cylinder radius, torus tube r with R = 2.2a…). */
export function surface(name: SurfaceName, a = 1): Surface {
  const { cos, sin, cosh, PI } = Math;
  switch (name) {
    case "sphere": // u = colatitude, v = longitude
      return { X: (u, v) => [a * sin(u) * cos(v), a * sin(u) * sin(v), a * cos(u)], u: [0.02, PI - 0.02], v: [0, 2 * PI], label: "Sphere" };
    case "cylinder":
      return { X: (u, v) => [a * cos(v), a * sin(v), u], u: [-1.5, 1.5], v: [0, 2 * PI], label: "Cylinder" };
    case "saddle": // z = (x² − y²)/(2a)
      return { X: (u, v) => [u, v, (u * u - v * v) / (2 * a)], u: [-1.4, 1.4], v: [-1.4, 1.4], label: "Saddle" };
    case "paraboloid":
      return { X: (u, v) => [u, v, (u * u + v * v) / (2 * a)], u: [-1.4, 1.4], v: [-1.4, 1.4], label: "Bowl" };
    case "plane":
      return { X: (u, v) => [u, v, 0], u: [-1.4, 1.4], v: [-1.4, 1.4], label: "Plane" };
    case "torus": { // tube radius r = 0.55a around a circle of radius R = 1.3a; u = around the tube
      const r = 0.55 * a, R = 1.3 * a;
      return { X: (u, v) => [(R + r * cos(u)) * cos(v), (R + r * cos(u)) * sin(v), r * sin(u)], u: [0, 2 * PI], v: [0, 2 * PI], label: "Torus" };
    }
    case "helicoid": // (u cos v, u sin v, c v), c = 0.3a
      return { X: (u, v) => [u * cos(v), u * sin(v), 0.3 * a * (v - PI)], u: [-1.3, 1.3], v: [0, 2 * PI], label: "Helicoid" };
    case "catenoid": { // (c cosh(u/c) cos v, c cosh(u/c) sin v, u), c = 0.6a
      const c = 0.6 * a;
      return { X: (u, v) => [c * cosh(u / c) * cos(v), c * cosh(u / c) * sin(v), u], u: [-1.1 * a, 1.1 * a], v: [0, 2 * PI], label: "Catenoid" };
    }
  }
}

/** First fundamental form (E, F, G), second (L, M, N), unit normal n, Gaussian K and mean H at (u, v). */
export function surfaceCurvature(X: Surface["X"], u: number, v: number, h = 1e-3) {
  const p = X(u, v);
  const xu = scale3(sub3(X(u + h, v), X(u - h, v)), 1 / (2 * h));
  const xv = scale3(sub3(X(u, v + h), X(u, v - h)), 1 / (2 * h));
  const xuu = scale3(add3(sub3(X(u + h, v), scale3(p, 2)), X(u - h, v)), 1 / (h * h));
  const xvv = scale3(add3(sub3(X(u, v + h), scale3(p, 2)), X(u, v - h)), 1 / (h * h));
  const xuv = scale3(add3(sub3(X(u + h, v + h), X(u + h, v - h)), sub3(X(u - h, v - h), X(u - h, v + h))), 1 / (4 * h * h));
  const n = unit3(cross(xu, xv));
  const E = dot3(xu, xu), F = dot3(xu, xv), G = dot3(xv, xv);
  const L = dot3(xuu, n), M = dot3(xuv, n), N = dot3(xvv, n);
  const W = E * G - F * F;
  const K = (L * N - M * M) / W;
  const H = (E * N - 2 * F * M + G * L) / (2 * W);
  const disc = Math.sqrt(Math.max(0, H * H - K));
  return { p, n, E, F, G, L, M, N, K, H, k1: H + disc, k2: H - disc };
}

/** Exact Gaussian curvature of the presets (for tests and labels). */
export function exactK(name: SurfaceName, a: number, u: number): number {
  switch (name) {
    case "sphere": return 1 / (a * a);
    case "cylinder": case "plane": return 0;
    case "saddle": { const s = 1 / a; return -(s * s) / (1 + s * s * u * u) ** 2; } // at v = 0 only
    case "paraboloid": { const s = 1 / a; return (s * s) / (1 + s * s * u * u) ** 2; } // at v = 0 only
    case "torus": { const r = 0.55 * a, R = 1.3 * a; return Math.cos(u) / (r * (R + r * Math.cos(u))); }
    case "helicoid": { const c = 0.3 * a; return -(c * c) / (c * c + u * u) ** 2; }
    case "catenoid": { const c = 0.6 * a; return -1 / (c * c * Math.cosh(u / c) ** 4); }
  }
}

// ---------- charts ----------
/** Stereographic chart of the unit circle from the north pole (0, 1): t = x/(1 − y). */
export const stereoN = (p: V2) => p[0] / (1 - p[1]);
/** …and from the south pole (0, −1): s = x/(1 + y). */
export const stereoS = (p: V2) => p[0] / (1 + p[1]);
/** Inverse of the north chart: t ↦ (2t, t² − 1)/(t² + 1). */
export const stereoNInv = (t: number): V2 => [(2 * t) / (t * t + 1), (t * t - 1) / (t * t + 1)];
/** Transition map s ∘ t⁻¹ on the overlap (t ≠ 0): s = 1/t. */
export const transitionNS = (t: number) => 1 / t;

/** Stereographic projection of the unit sphere from N = (0,0,1): (x, y)/(1 − z). */
export const stereo3N = (p: V3): V2 => [p[0] / (1 - p[2]), p[1] / (1 - p[2])];
export const stereo3S = (p: V3): V2 => [p[0] / (1 + p[2]), p[1] / (1 + p[2])];
export const stereo3NInv = (w: V2): V3 => {
  const q = w[0] * w[0] + w[1] * w[1];
  return [(2 * w[0]) / (q + 1), (2 * w[1]) / (q + 1), (q - 1) / (q + 1)];
};
/** Sphere transition: w ↦ w/|w|² (inversion in the unit circle). */
export const transition3 = (w: V2): V2 => {
  const q = w[0] * w[0] + w[1] * w[1];
  return [w[0] / q, w[1] / q];
};

// ---------- the unit sphere: geodesics & parallel transport ----------
/** Point on the unit sphere from latitude/longitude in radians. */
export const fromLatLon = (lat: number, lon: number): V3 => [Math.cos(lat) * Math.cos(lon), Math.cos(lat) * Math.sin(lon), Math.sin(lat)];
export const toLatLon = (p: V3): V2 => [Math.asin(Math.max(-1, Math.min(1, p[2]))), Math.atan2(p[1], p[0])];

/** Great-circle (central) angle between two unit vectors. */
export const centralAngle = (a: V3, b: V3) => Math.atan2(len3(cross(a, b)), dot3(a, b));

/** Great-circle distance in km between (lat, lon) in degrees (haversine; Earth radius 6371 km). */
export function haversineKm(lat1: number, lon1: number, lat2: number, lon2: number, R = 6371) {
  const r = Math.PI / 180;
  const dφ = (lat2 - lat1) * r, dλ = (lon2 - lon1) * r;
  const h = Math.sin(dφ / 2) ** 2 + Math.cos(lat1 * r) * Math.cos(lat2 * r) * Math.sin(dλ / 2) ** 2;
  return 2 * R * Math.asin(Math.sqrt(h));
}

/** Point a fraction s of the way along the minor great-circle arc from a to b (slerp). */
export function slerp(a: V3, b: V3, s: number): V3 {
  const w = centralAngle(a, b);
  if (w < 1e-9) return a;
  const k1 = Math.sin((1 - s) * w) / Math.sin(w), k2 = Math.sin(s * w) / Math.sin(w);
  return add3(scale3(a, k1), scale3(b, k2));
}

/** Project v onto the tangent plane of the unit sphere at p. */
export const tangentPart = (p: V3, v: V3): V3 => sub3(v, scale3(p, dot3(v, p)));

/**
 * Discrete Levi-Civita parallel transport of a tangent vector along a polyline on the unit sphere:
 * at each step rotate the vector by the rotation taking p_i to p_{i+1} about p_i × p_{i+1}
 * (exact along great-circle steps; converges for any curve as steps shrink).
 */
export function transport(path: V3[], v0: V3): V3[] {
  const out: V3[] = [tangentPart(path[0], v0)];
  for (let i = 1; i < path.length; i++) {
    const a = path[i - 1], b = path[i];
    const axis = cross(a, b);
    const s = len3(axis);
    const v = out[i - 1];
    if (s < 1e-14) { out.push(v); continue; }
    out.push(rotateAbout(v, scale3(axis, 1 / s), Math.atan2(s, dot3(a, b))));
  }
  return out;
}

/** Rodrigues: rotate v about unit axis k by angle θ. */
export function rotateAbout(v: V3, k: V3, th: number): V3 {
  const c = Math.cos(th), s = Math.sin(th);
  return add3(add3(scale3(v, c), scale3(cross(k, v), s)), scale3(k, dot3(k, v) * (1 - c)));
}

/** Signed angle from u to w about the normal n (both tangent at the same point). */
export const signedAngle = (u: V3, w: V3, n: V3) => Math.atan2(dot3(cross(u, w), n), dot3(u, w));

/** Circle of latitude at colatitude θ₀ (as a closed polyline, counter-clockwise seen from above). */
export function latitudeLoop(colat: number, steps = 720): V3[] {
  return Array.from({ length: steps + 1 }, (_, i) => {
    const phi = (2 * Math.PI * i) / steps;
    return [Math.sin(colat) * Math.cos(phi), Math.sin(colat) * Math.sin(phi), Math.cos(colat)] as V3;
  });
}

/** Geodesic triangle N → (equator, lon 0) → (equator, lon α) → N as a polyline. */
export function lune(alpha: number, stepsPerSide = 240): V3[] {
  const N: V3 = [0, 0, 1], A: V3 = [1, 0, 0], B: V3 = [Math.cos(alpha), Math.sin(alpha), 0];
  const pts: V3[] = [];
  for (const [p, q] of [[N, A], [A, B], [B, N]] as [V3, V3][])
    for (let i = pts.length ? 1 : 0; i <= stepsPerSide; i++) pts.push(slerp(p, q, i / stepsPerSide));
  return pts;
}

/** Holonomy angle after transporting around a closed loop (radians, signed about the outward normal). */
export function holonomy(path: V3[], v0?: V3): number {
  const p = path[0];
  const start = unit3(tangentPart(p, v0 ?? (Math.abs(p[2]) > 0.9 ? [1, 0, 0] : [0, 0, 1])));
  const vs = transport(path, start);
  return signedAngle(start, vs[vs.length - 1], p);
}

/** Wrap an angle to (−π, π]. */
export const wrapPi = (a: number) => {
  const t = ((a + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
  return t === -Math.PI ? Math.PI : t;
};
