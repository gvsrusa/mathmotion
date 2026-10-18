// Pure vector helpers for VectorAdd and DotCross.
export type V2 = [number, number];
export type V3 = [number, number, number];

export const add = (u: V2, v: V2): V2 => [u[0] + v[0], u[1] + v[1]];
export const scale = (k: number, u: V2): V2 => [k * u[0], k * u[1]];
export const len = (u: number[]) => Math.hypot(...u);
export const dot = (u: number[], v: number[]) => u.reduce((s, x, i) => s + x * v[i], 0);

/** Angle between two non-zero vectors, in [0, π]. NaN if either is zero. */
export function angleBetween(u: number[], v: number[]): number {
  const d = len(u) * len(v);
  if (d === 0) return NaN;
  return Math.acos(Math.max(-1, Math.min(1, dot(u, v) / d)));
}

/** Scalar projection of v onto u (signed length of v's shadow on u). */
export const scalarProj = (v: V2, u: V2) => dot(u, v) / len(u);

/** Vector projection of v onto u. */
export function proj(v: V2, u: V2): V2 {
  const uu = dot(u, u);
  return uu === 0 ? [0, 0] : scale(dot(u, v) / uu, u);
}

export const cross = (u: V3, v: V3): V3 => [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];

/** z-component of the 2D cross product = signed parallelogram area. */
export const cross2 = (u: V2, v: V2) => u[0] * v[1] - u[1] * v[0];

/** Direction angle of a 2D vector in degrees, in [0, 360). */
export function headingDeg(u: V2): number {
  const d = (Math.atan2(u[1], u[0]) * 180) / Math.PI;
  return d < 0 ? d + 360 : d;
}
