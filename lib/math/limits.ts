import type { Fn } from "./calculus";

export type Side = -1 | 1;
export type Pt = [number, number];

const HS = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7];
const snap = (v: number) => (Math.abs(v) < 1e-9 ? 0 : Math.round(v * 1e6) / 1e6);

/**
 * Numerical one-sided limit of f at a (side −1 = from the left, +1 = from the right).
 * Evaluates f(a ± h) for h = 10⁻²…10⁻⁷. Returns the settled value, ±Infinity if the values
 * blow up with one sign, or NaN if they keep wandering (e.g. sin(1/x) at 0).
 */
export function oneSidedLimit(f: Fn, a: number, side: Side): number {
  const vs = HS.map((h) => f(a + side * h));
  const tail = vs.slice(-3);
  const big = tail.every((v) => Math.abs(v) > 1e4 || v === Infinity || v === -Infinity);
  if (big) {
    const s = Math.sign(tail[0]);
    if (tail.every((v) => Math.sign(v) === s) && Math.abs(tail[2]) >= Math.abs(tail[0])) return s * Infinity;
    return NaN;
  }
  if (!tail.every(Number.isFinite)) return NaN;
  const spread = Math.max(...tail) - Math.min(...tail);
  return spread <= 1e-3 * (1 + Math.abs(tail[2])) ? snap(tail[2]) : NaN;
}

export type LimitInfo = { left: number; right: number; exists: boolean; value: number };

/** Both one-sided limits; `exists` when they are finite and agree. */
export function limitAt(f: Fn, a: number): LimitInfo {
  const left = oneSidedLimit(f, a, -1);
  const right = oneSidedLimit(f, a, 1);
  const exists = Number.isFinite(left) && Number.isFinite(right) && Math.abs(left - right) < 1e-4;
  return { left, right, exists, value: exists ? snap((left + right) / 2) : NaN };
}

export type EpsDeltaResult = { ok: boolean; worstX: number; worstGap: number };

/**
 * Does every sampled x with 0 < |x − a| < δ satisfy |f(x) − L| < ε?
 * Samples a uniform grid on both sides plus points crowding towards a. Points where f is
 * undefined (NaN) are outside the domain and skipped.
 */
export function epsilonDeltaCheck(f: Fn, a: number, L: number, eps: number, delta: number, n = 600): EpsDeltaResult {
  let worstX = NaN;
  let worstGap = 0;
  const ts: number[] = [];
  for (let i = 1; i <= n; i++) ts.push(i / (n + 1));
  for (let k = 3; k <= 9; k++) ts.push(10 ** -k);
  for (const t of ts)
    for (const s of [-1, 1]) {
      const x = a + s * delta * t;
      const y = f(x);
      if (Number.isNaN(y)) continue;
      const gap = Math.abs(y - L);
      if (gap > worstGap || (gap === Infinity && !(worstGap === Infinity))) {
        worstGap = gap;
        worstX = x;
      }
    }
  return { ok: worstGap < eps, worstX, worstGap };
}

export const epsilonDeltaHolds = (f: Fn, a: number, L: number, eps: number, delta: number) =>
  epsilonDeltaCheck(f, a, L, eps, delta).ok;

/** Largest δ ≤ max that wins against ε (bisection; 0 when no δ works). */
export function largestDelta(f: Fn, a: number, L: number, eps: number, max = 1): number {
  if (epsilonDeltaHolds(f, a, L, eps, max)) return max;
  if (!epsilonDeltaHolds(f, a, L, eps, max * 1e-6)) return 0;
  let lo = max * 1e-6;
  let hi = max;
  for (let i = 0; i < 40; i++) {
    const mid = (lo + hi) / 2;
    if (epsilonDeltaHolds(f, a, L, eps, mid)) lo = mid;
    else hi = mid;
  }
  return lo;
}

export type Discontinuity = "continuous" | "removable" | "jump" | "infinite" | "oscillating";

/** Classify f at a, where fa is f(a) (NaN = undefined there). */
export function classify(f: Fn, a: number, fa: number): Discontinuity {
  const { left, right } = limitAt(f, a);
  const inf = (v: number) => v === Infinity || v === -Infinity;
  if (inf(left) || inf(right)) return "infinite";
  if (Number.isNaN(left) || Number.isNaN(right)) return "oscillating";
  if (Math.abs(left - right) > 1e-4) return "jump";
  return Number.isFinite(fa) && Math.abs(fa - left) < 1e-6 ? "continuous" : "removable";
}

/**
 * Sample y = f(x) on [x0, x1] into polylines, breaking where f is undefined, leaves
 * [yMin, yMax] by a wide margin, or jumps by more than maxJump between neighbours.
 */
export function sampleSegments(f: Fn, x0: number, x1: number, n: number, maxJump: number, yMin = -Infinity, yMax = Infinity): Pt[][] {
  const out: Pt[][] = [];
  let cur: Pt[] = [];
  const pad = Number.isFinite(yMax - yMin) ? (yMax - yMin) * 2 : Infinity;
  for (let i = 0; i <= n; i++) {
    const x = x0 + ((x1 - x0) * i) / n;
    const y = f(x);
    const prev = cur[cur.length - 1];
    const ok = Number.isFinite(y) && y > yMin - pad && y < yMax + pad;
    if (!ok || (prev && Math.abs(y - prev[1]) > maxJump)) {
      if (cur.length > 1) out.push(cur);
      cur = [];
    }
    if (ok) cur.push([x, y]);
  }
  if (cur.length > 1) out.push(cur);
  return out;
}

export type PenCase = { kind: Discontinuity; label: string; tex: string; f: Fn; a: number; fa: number; lifts: number };

/** Gallery for ContinuityPen: five behaviours at x = 1 on the window x ∈ [−2, 4], y ∈ [−3, 3]. */
export const PEN_CASES: PenCase[] = [
  { kind: "continuous", label: "Continuous", tex: "f(x) = 1.5\\sin x", f: (x) => 1.5 * Math.sin(x), a: 1, fa: 1.5 * Math.sin(1), lifts: 0 },
  {
    kind: "removable",
    label: "Removable",
    tex: "f(x) = 0.8x - 1 + 0.3\\sin 2x,\\ x \\ne 1;\\ f(1) = 1.8",
    f: (x) => (x === 1 ? NaN : 0.8 * x - 1 + 0.3 * Math.sin(2 * x)),
    a: 1,
    fa: 1.8,
    lifts: 2,
  },
  { kind: "jump", label: "Jump", tex: "f(x) = \\tfrac{x}{2} - 1.5\\ (x<1),\\ \\tfrac{x}{2} + 0.5\\ (x \\ge 1)", f: (x) => (x < 1 ? x / 2 - 1.5 : x / 2 + 0.5), a: 1, fa: 1, lifts: 1 },
  { kind: "infinite", label: "Infinite", tex: "f(x) = \\frac{1}{x-1}", f: (x) => 1 / (x - 1), a: 1, fa: NaN, lifts: 1 },
  { kind: "oscillating", label: "Oscillating", tex: "f(x) = \\sin\\frac{1}{x-1}", f: (x) => Math.sin(1 / (x - 1)), a: 1, fa: NaN, lifts: 1 },
];
