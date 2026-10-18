// Real-analysis numerics for the L8 lessons: completeness, compactness, uniform convergence,
// Lebesgue integration. Pure functions (no React), tested in tests/unit/analysis.test.ts.

export type Interval = [number, number];

/* ───────────────────────── completeness ───────────────────────── */

/**
 * Bisection nest for √target (target > 1) starting from [1, target]: each step keeps the half
 * [a, m] or [m, b] whose endpoints still satisfy a² < target ≤ b². Returns steps+1 intervals.
 */
export function bisectSqrt(target = 2, steps = 10, start: Interval = [1, 2]): Interval[] {
  const out: Interval[] = [start];
  let [a, b] = start;
  for (let k = 0; k < steps; k++) {
    const m = (a + b) / 2;
    if (m * m < target) a = m;
    else b = m;
    out.push([a, b]);
  }
  return out;
}

export type Frac = [bigint, bigint];

/** Babylonian (Newton) iterates for √2 as exact fractions p/q: 1, 3/2, 17/12, 577/408, … */
export function babylonian(n: number, target = 2n): Frac[] {
  const out: Frac[] = [[1n, 1n]];
  for (let k = 1; k < n; k++) {
    const [p, q] = out[k - 1];
    // x' = (x + t/x)/2 = (p² + t q²) / (2 p q)
    let P = p * p + target * q * q;
    let Q = 2n * p * q;
    const g = gcd(P, Q);
    P /= g;
    Q /= g;
    out.push([P, Q]);
  }
  return out;
}

export function gcd(a: bigint, b: bigint): bigint {
  a = a < 0n ? -a : a;
  b = b < 0n ? -b : b;
  while (b) [a, b] = [b, a % b];
  return a;
}

export const fracValue = ([p, q]: Frac) => Number(p) / Number(q);

/** Is p/q a perfect rational square root of `target` (p² = target·q²)? Never true for target = 2. */
export const isExactRoot = ([p, q]: Frac, target = 2n) => p * p === target * q * q;

/** Largest gap |a_m − a_n| among terms from index N on (the Cauchy "tail spread"). */
export function tailSpread(xs: number[], N: number): number {
  const tail = xs.slice(N);
  if (tail.length < 2) return 0;
  return Math.max(...tail) - Math.min(...tail);
}

/** Decimal truncations of √2: 1, 1.4, 1.41, 1.414, … (each one rational, the limit is not). */
export function decimalTruncations(n: number, x = Math.SQRT2): number[] {
  return Array.from({ length: n }, (_, k) => Math.floor(x * 10 ** k) / 10 ** k);
}

/**
 * S = { q ∈ ℚ : q > 0, q² < 2 } (or any {x: x² < target}). Is b an upper bound? If not, return a
 * witness element of S above b; if b is an upper bound but not the least, return a smaller bound.
 */
export function supCheck(b: number, target = 2): { upper: boolean; witness: number | null; smaller: number | null } {
  const s = Math.sqrt(target);
  if (b < s) {
    // a rational in (b, √t): a decimal truncation of √t with enough digits
    let d = 1;
    let w = Math.floor(s * d) / d;
    while (w <= b && d < 1e12) {
      d *= 10;
      w = Math.floor(s * d) / d;
    }
    return { upper: false, witness: w, smaller: null };
  }
  if (b - s < 1e-12) return { upper: true, witness: null, smaller: null };
  return { upper: true, witness: null, smaller: (b + s) / 2 };
}

/* ───────────────────────── compactness ───────────────────────── */

export type CoverKind = "shrink" | "local";

/**
 * Members of two infinite open covers (as intervals, open endpoints).
 * "shrink": U_n = (1/(n+1), 1.1) for n = 1, 2, … — covers (0, 1) but every finite subfamily
 *   misses (0, 1/(N+1)].
 * "local": every point x > 0 gets (x/2, 3x/2) — again covers (0, 1).
 * For the closed interval [0, 1] a cover must also contain 0, so both add U₀ = (−ε, ε).
 * Returns the first `count` members (for display).
 */
export function coverMembers(kind: CoverKind, count: number, closed: boolean, eps: number): Interval[] {
  const out: Interval[] = [];
  if (closed) out.push([-eps, eps]);
  if (kind === "shrink") for (let n = 1; out.length < count; n++) out.push([1 / (n + 1), 1.1]);
  else
    for (let k = 0; out.length < count; k++) {
      // centres spread geometrically towards 0 so the picture shows the pile-up
      const x = 1.05 * 0.8 ** k;
      out.push([x / 2, (3 * x) / 2]);
    }
  return out;
}

/**
 * The part of [lo, hi] (closed) or (lo, hi) (open) NOT covered by a family of open intervals,
 * as a list of gaps [g₀, g₁] (a gap may be a single point, e.g. a shared open endpoint).
 */
export function uncovered(intervals: Interval[], lo: number, hi: number, closed = true): Interval[] {
  const iv = intervals.filter(([a, b]) => b > a).sort((p, q) => p[0] - q[0]);
  const gaps: Interval[] = [];
  let x = lo; // everything below x is covered
  let needX = closed; // must the point x itself still be covered?
  let done = false;
  for (const [a, b] of iv) {
    if (b <= x) continue;
    if (a < x) {
      x = b; // (a, b) covers x and everything up to b (but not b)
      needX = true;
    } else {
      if (a > x || needX) gaps.push([x, Math.min(a, hi)]);
      if (a >= hi) {
        done = true;
        break;
      }
      x = b;
      needX = true;
    }
    if (x > hi) {
      done = true;
      break;
    }
  }
  if (!done) {
    if (x < hi) gaps.push([x, hi]);
    else if (closed && needX) gaps.push([hi, hi]);
  }
  return gaps;
}

export const gapLength = (gaps: Interval[]) => gaps.reduce((s, [a, b]) => s + (b - a), 0);

/**
 * Heine–Borel greedy extraction for the two covers on [0, 1] (closed) or (0, 1) (open).
 * Closed: start with U₀ ∋ 0, then repeatedly take the member containing the current frontier p
 * that reaches farthest right, until p > 1. Open: there is no member containing 0, so the best a
 * finite family can do is start at some point and march left; we report how far each step gets.
 * Returns the chosen members (at most `maxSteps`) and whether they cover the whole set.
 */
export function greedySubcover(kind: CoverKind, closed: boolean, eps: number, maxSteps = 60): { chosen: Interval[]; covers: boolean } {
  const chosen: Interval[] = [];
  if (closed) {
    let p = eps; // U₀ = (−ε, ε) covers [0, ε)
    chosen.push([-eps, eps]);
    while (p <= 1 && chosen.length < maxSteps) {
      if (kind === "shrink") {
        // members (1/(n+1), 1.1) containing p need 1/(n+1) < p; any one reaches 1.1
        const n = Math.max(1, Math.floor(1 / p)); // 1/(n+1) < p
        chosen.push([1 / (n + 1), 1.1]);
        p = 1.1;
      } else {
        // members (x/2, 3x/2) ∋ p ⇔ 2p/3 < x < 2p; choose x just below 2p: reaches ≈ 3p
        const x = 2 * p * 0.995;
        chosen.push([x / 2, (3 * x) / 2]);
        p = (3 * x) / 2;
      }
    }
    return { chosen, covers: p > 1 };
  }
  // open (0, 1): march from the right end towards 0
  let q = 1; // [q, 1) handled
  for (let k = 0; k < maxSteps; k++) {
    if (kind === "shrink") {
      const n = k + 1;
      chosen.push([1 / (n + 1), 1.1]);
      q = 1 / (n + 1);
    } else {
      const x = (2 * q) / 3 / 0.995; // member reaching down to just under q/3
      chosen.push([x / 2, (3 * x) / 2]);
      q = x / 2;
    }
  }
  return { chosen, covers: false };
}

/* ─────────────────────── uniform convergence ─────────────────────── */

export type SeqPreset = "pow" | "powc" | "bump" | "sinn" | "taylor";
export type SeqFamily = {
  /** f_n(x) */
  fn: (n: number, x: number) => number;
  /** the pointwise limit f(x) */
  f: (x: number) => number;
  domain: Interval;
  /** exact sup_x |f_n − f| when known */
  sup?: (n: number) => number;
  uniform: boolean;
  label: string;
  limitLabel: string;
};

const fact = (k: number) => {
  let p = 1;
  for (let i = 2; i <= k; i++) p *= i;
  return p;
};

export const SEQUENCES: Record<SeqPreset, SeqFamily> = {
  pow: { fn: (n, x) => x ** n, f: (x) => (x < 1 ? 0 : 1), domain: [0, 1], sup: () => 1, uniform: false, label: "xⁿ on [0, 1]", limitLabel: "0 for x < 1, 1 at x = 1" },
  powc: { fn: (n, x) => x ** n, f: () => 0, domain: [0, 0.9], sup: (n) => 0.9 ** n, uniform: true, label: "xⁿ on [0, 0.9]", limitLabel: "0" },
  bump: { fn: (n, x) => n * x * Math.exp(-n * x), f: () => 0, domain: [0, 3], sup: () => Math.exp(-1), uniform: false, label: "n·x·e^(−nx) on [0, 3]", limitLabel: "0" },
  sinn: { fn: (n, x) => Math.sin(n * x) / n, f: () => 0, domain: [0, 2 * Math.PI], sup: (n) => 1 / n, uniform: true, label: "sin(nx)/n on [0, 2π]", limitLabel: "0" },
  taylor: {
    fn: (n, x) => {
      let s = 0;
      for (let k = 0; k <= n; k++) s += x ** k / fact(k);
      return s;
    },
    f: Math.exp,
    domain: [-2, 2],
    uniform: true,
    label: "Σₖ≤ₙ xᵏ/k! on [−2, 2]",
    limitLabel: "eˣ",
  },
};

/** sup over the domain of |f_n − f| by dense sampling (plus the exact value when known). */
export function supDistance(fam: SeqFamily, n: number, samples = 2001): { sup: number; at: number } {
  const [a, b] = fam.domain;
  let sup = 0;
  let at = a;
  for (let i = 0; i < samples; i++) {
    const x = a + ((b - a) * i) / (samples - 1);
    const d = Math.abs(fam.fn(n, x) - fam.f(x));
    if (d > sup) {
      sup = d;
      at = x;
    }
  }
  if (fam.sup) {
    const s = fam.sup(n);
    if (s > sup) {
      // approached but not attained (xⁿ just below x = 1)
      sup = s;
      if (fam === SEQUENCES.pow) at = 0.99 ** (1 / n); // where xⁿ reaches 0.99
    }
  }
  return { sup, at };
}

/** First n ≤ maxN with sup|f_m − f| < ε for every m ≥ n up to maxN (null = never on that range). */
export function firstUniformN(fam: SeqFamily, eps: number, maxN = 60): number | null {
  let N: number | null = null;
  for (let n = maxN; n >= 1; n--) {
    if (supDistance(fam, n, 801).sup < eps) N = n;
    else break;
  }
  return N;
}

/* ───────────────────────── Lebesgue ───────────────────────── */

/** Composite Simpson's rule with n (even) panels. */
export function simpson(f: (x: number) => number, a: number, b: number, n = 2000): number {
  if (n % 2) n++;
  const h = (b - a) / n;
  let s = f(a) + f(b);
  for (let i = 1; i < n; i++) s += f(a + i * h) * (i % 2 ? 4 : 2);
  return (s * h) / 3;
}

/** Riemann sum with n vertical strips; `mode` picks the sample point (left, mid, lower, upper). */
export function riemannSum(f: (x: number) => number, a: number, b: number, n: number, mode: "left" | "mid" | "lower" | "upper" = "mid"): number {
  const h = (b - a) / n;
  let s = 0;
  for (let i = 0; i < n; i++) {
    const x0 = a + i * h;
    if (mode === "left") s += f(x0);
    else if (mode === "mid") s += f(x0 + h / 2);
    else {
      let lo = Infinity;
      let hi = -Infinity;
      for (let j = 0; j <= 40; j++) {
        const v = f(x0 + (h * j) / 40);
        lo = Math.min(lo, v);
        hi = Math.max(hi, v);
      }
      s += mode === "lower" ? lo : hi;
    }
  }
  return s * h;
}

/**
 * The superlevel set E_y = { x ∈ [a, b] : f(x) > y } as a union of intervals (found by sampling
 * with `samples` points and refining each crossing by bisection), and its measure.
 */
export function superlevel(f: (x: number) => number, a: number, b: number, y: number, samples = 1200): { pieces: Interval[]; measure: number } {
  const pieces: Interval[] = [];
  const cross = (x0: number, x1: number) => {
    // f(x0) > y xor f(x1) > y: bisect
    const in0 = f(x0) > y;
    for (let k = 0; k < 40; k++) {
      const m = (x0 + x1) / 2;
      if (f(m) > y === in0) x0 = m;
      else x1 = m;
    }
    return (x0 + x1) / 2;
  };
  let prevX = a;
  let prevIn = f(a) > y;
  let start = prevIn ? a : NaN;
  for (let i = 1; i <= samples; i++) {
    const x = a + ((b - a) * i) / samples;
    const inside = f(x) > y;
    if (inside !== prevIn) {
      const c = cross(prevX, x);
      if (inside) start = c;
      else pieces.push([start, c]);
    }
    prevX = x;
    prevIn = inside;
  }
  if (prevIn) pieces.push([start, b]);
  return { pieces, measure: pieces.reduce((s, [p, q]) => s + (q - p), 0) };
}

/**
 * Lebesgue (layer-cake) sum for f ≥ 0 with m horizontal layers of height Δy = top/m:
 * Σ_k Δy · μ{ f > y_k }, with y_k = k·Δy (k = 1..m: a lower sum; k = 0..m−1: an upper sum).
 */
export function lebesgueSum(f: (x: number) => number, a: number, b: number, m: number, top: number, kind: "lower" | "upper" = "lower"): number {
  const dy = top / m;
  let s = 0;
  for (let k = kind === "lower" ? 1 : 0; k <= (kind === "lower" ? m : m - 1); k++) s += dy * superlevel(f, a, b, k * dy).measure;
  return s;
}

/** The first n rationals of [0, 1] in the order 0, 1, 1/2, 1/3, 2/3, 1/4, 3/4, … (lowest terms). */
export function enumerateRationals(n: number): Frac[] {
  const out: Frac[] = [[0n, 1n], [1n, 1n]];
  for (let q = 2n; out.length < n; q++)
    for (let p = 1n; p < q && out.length < n; p++) if (gcd(p, q) === 1n) out.push([p, q]);
  return out.slice(0, n);
}

/** Total length of the cover of the first n rationals by intervals of length ε/2^(k+1): < ε. */
export const rationalCoverLength = (eps: number, n: number) => eps * (1 - 2 ** -n);
