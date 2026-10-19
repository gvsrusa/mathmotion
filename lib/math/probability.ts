// Pure probability & statistics core for the ProbabilitySim family.
// Everything random goes through a seeded PRNG so runs are reproducible.

// ---------- seeded PRNG ----------

export type Rng = {
  /** uniform in [0, 1) */
  next: () => number;
  /** integer in [0, n) */
  int: (n: number) => number;
  /** standard normal (Box–Muller, cached pair) */
  normal: () => number;
  /** true with probability p */
  bernoulli: (p: number) => boolean;
};

/** Mulberry32: tiny, fast 32-bit PRNG. Same seed → same stream. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function makeRng(seed: number): Rng {
  const next = mulberry32(seed);
  let spare: number | null = null;
  return {
    next,
    int: (n) => Math.floor(next() * n),
    bernoulli: (p) => next() < p,
    normal: () => {
      if (spare !== null) {
        const s = spare;
        spare = null;
        return s;
      }
      let u = 0;
      while (u === 0) u = next();
      const v = next();
      const r = Math.sqrt(-2 * Math.log(u));
      spare = r * Math.sin(2 * Math.PI * v);
      return r * Math.cos(2 * Math.PI * v);
    },
  };
}

// ---------- discrete ----------

export function choose(n: number, k: number): number {
  if (k < 0 || k > n) return 0;
  k = Math.min(k, n - k);
  let r = 1;
  for (let i = 1; i <= k; i++) r = (r * (n - k + i)) / i;
  return Math.round(r);
}

export function binomialPmf(n: number, k: number, p: number): number {
  if (k < 0 || k > n) return 0;
  if (p === 0) return k === 0 ? 1 : 0;
  if (p === 1) return k === n ? 1 : 0;
  // log-space for stability at large n
  return Math.exp(logChoose(n, k) + k * Math.log(p) + (n - k) * Math.log(1 - p));
}

function logChoose(n: number, k: number) {
  return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1);
}

/** ln Γ(x), Lanczos approximation (g = 7, n = 9), |rel err| < 1e-14 for x > 0. */
export function lgamma(x: number): number {
  const g = 7;
  const c = [
    0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059,
    12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
  ];
  if (x < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - lgamma(1 - x);
  x -= 1;
  let a = c[0];
  const t = x + g + 0.5;
  for (let i = 1; i < 9; i++) a += c[i] / (x + i);
  return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
}

// ---------- normal ----------

export function normalPdf(x: number, mu = 0, sigma = 1): number {
  const z = (x - mu) / sigma;
  return Math.exp(-0.5 * z * z) / (sigma * Math.sqrt(2 * Math.PI));
}

/** erf: Maclaurin series for |x| < 2.5, erfc continued fraction beyond (≈1e-15 accuracy). */
export function erf(x: number): number {
  const s = Math.sign(x);
  const ax = Math.abs(x);
  if (ax < 2.5) {
    // Maclaurin series: erf x = 2/√π Σ (−1)^n x^{2n+1} / (n!(2n+1)); converges fast here
    let term = ax;
    let sum = ax;
    for (let n = 1; n < 60; n++) {
      term *= (-ax * ax) / n;
      const add = term / (2 * n + 1);
      sum += add;
      if (Math.abs(add) < 1e-17) break;
    }
    return (s * 2 * sum) / Math.sqrt(Math.PI);
  }
  // continued fraction for erfc (Lentz), accurate for x ≥ 2.5
  return s * (1 - erfcCF(ax));
}

function erfcCF(x: number): number {
  // erfc x = exp(−x²)/√π · 1/(x + 1/2/(x + 1/(x + 3/2/(x + 2/(x + …)))))
  let f = x;
  for (let k = 60; k >= 1; k--) f = x + k / 2 / f;
  return Math.exp(-x * x) / Math.sqrt(Math.PI) / f;
}

export function normalCdf(x: number, mu = 0, sigma = 1): number {
  const z = (x - mu) / (sigma * Math.SQRT2);
  if (z < -2.5) return 0.5 * erfcCF(-z);
  return 0.5 * (1 + erf(z));
}

/** Inverse standard-normal CDF (Acklam's algorithm + one Newton step). */
export function normalInv(p: number): number {
  if (p <= 0) return -Infinity;
  if (p >= 1) return Infinity;
  const a = [-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.357751867269, -30.66479806614716, 2.506628277459239];
  const b = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572];
  const c = [-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
  const d = [0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416];
  const pl = 0.02425;
  let x: number;
  if (p < pl) {
    const q = Math.sqrt(-2 * Math.log(p));
    x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  } else if (p <= 1 - pl) {
    const q = p - 0.5;
    const r = q * q;
    x = ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
  } else {
    const q = Math.sqrt(-2 * Math.log(1 - p));
    x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }
  const e = normalCdf(x) - p;
  return x - e * Math.sqrt(2 * Math.PI) * Math.exp((x * x) / 2);
}

/** Two-sided z critical value: P(|Z| ≤ z) = conf. conf 0.95 → 1.95996. */
export const zCritical = (conf: number) => normalInv(1 - (1 - conf) / 2);

// ---------- Student t ----------

/** Regularized incomplete beta I_x(a, b) (Numerical Recipes continued fraction). */
export function incBeta(x: number, a: number, b: number): number {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const lnBt = lgamma(a + b) - lgamma(a) - lgamma(b) + a * Math.log(x) + b * Math.log(1 - x);
  if (x < (a + 1) / (a + b + 2)) return (Math.exp(lnBt) * betaCF(x, a, b)) / a;
  return 1 - (Math.exp(lnBt) * betaCF(1 - x, b, a)) / b;
}

function betaCF(x: number, a: number, b: number) {
  const TINY = 1e-300;
  let c = 1;
  let d = 1 - ((a + b) * x) / (a + 1);
  if (Math.abs(d) < TINY) d = TINY;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= 300; m++) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((a + m2 - 1) * (a + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < TINY) d = TINY;
    c = 1 + aa / c;
    if (Math.abs(c) < TINY) c = TINY;
    d = 1 / d;
    h *= d * c;
    aa = (-(a + m) * (a + b + m) * x) / ((a + m2) * (a + m2 + 1));
    d = 1 + aa * d;
    if (Math.abs(d) < TINY) d = TINY;
    c = 1 + aa / c;
    if (Math.abs(c) < TINY) c = TINY;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < 1e-15) break;
  }
  return h;
}

export function tPdf(t: number, df: number): number {
  return Math.exp(lgamma((df + 1) / 2) - lgamma(df / 2) - 0.5 * Math.log(df * Math.PI) - ((df + 1) / 2) * Math.log(1 + (t * t) / df));
}

export function tCdf(t: number, df: number): number {
  const x = df / (df + t * t);
  const tail = 0.5 * incBeta(x, df / 2, 0.5);
  return t >= 0 ? 1 - tail : tail;
}

/** Inverse t CDF by bisection on tCdf (monotone). */
export function tInv(p: number, df: number): number {
  if (p <= 0) return -Infinity;
  if (p >= 1) return Infinity;
  let lo = -1e3;
  let hi = 1e3;
  for (let i = 0; i < 200; i++) {
    const mid = (lo + hi) / 2;
    if (tCdf(mid, df) < p) lo = mid;
    else hi = mid;
    if (hi - lo < 1e-12) break;
  }
  return (lo + hi) / 2;
}

/** Two-sided t critical value with df degrees of freedom. conf 0.95, df 10 → 2.228. */
export const tCritical = (conf: number, df: number) => tInv(1 - (1 - conf) / 2, df);

// ---------- descriptive ----------

export function mean(xs: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < xs.length; i++) s += xs[i];
  return xs.length ? s / xs.length : NaN;
}

/** Sample variance (divides by n − 1). */
export function variance(xs: ArrayLike<number>): number {
  const n = xs.length;
  if (n < 2) return NaN;
  const m = mean(xs);
  let s = 0;
  for (let i = 0; i < n; i++) s += (xs[i] - m) ** 2;
  return s / (n - 1);
}

export const sd = (xs: ArrayLike<number>) => Math.sqrt(variance(xs));

/** Count values into `bins` equal bins over [lo, hi); out-of-range values are clamped to the edge bins. */
export function histogram(xs: ArrayLike<number>, lo: number, hi: number, bins: number): number[] {
  const out = new Array(bins).fill(0);
  const w = (hi - lo) / bins;
  for (let i = 0; i < xs.length; i++) {
    const b = Math.min(bins - 1, Math.max(0, Math.floor((xs[i] - lo) / w)));
    out[b]++;
  }
  return out;
}

// ---------- confidence intervals & tests ----------

export type Interval = { lo: number; hi: number; center: number; half: number };

/** CI for a mean. Known σ → z interval; otherwise t interval with the sample sd. */
export function meanCI(xs: ArrayLike<number>, conf: number, sigma?: number): Interval {
  const n = xs.length;
  const m = mean(xs);
  const half = sigma !== undefined ? (zCritical(conf) * sigma) / Math.sqrt(n) : (tCritical(conf, n - 1) * sd(xs)) / Math.sqrt(n);
  return { lo: m - half, hi: m + half, center: m, half };
}

/** p-value of a z statistic. tail: "right" P(Z ≥ z), "left" P(Z ≤ z), "two" P(|Z| ≥ |z|). */
export function pValue(z: number, tail: "left" | "right" | "two" = "two"): number {
  if (tail === "right") return 1 - normalCdf(z);
  if (tail === "left") return normalCdf(z);
  return 2 * (1 - normalCdf(Math.abs(z)));
}

// ---------- regression ----------

export type Fit = { slope: number; intercept: number; r: number; r2: number; sse: number; residuals: number[] };

/** Ordinary least squares y = slope·x + intercept. */
export function leastSquares(pts: readonly (readonly [number, number])[]): Fit {
  const n = pts.length;
  let sx = 0, sy = 0;
  for (const [x, y] of pts) {
    sx += x;
    sy += y;
  }
  const mx = sx / n;
  const my = sy / n;
  let sxx = 0, sxy = 0, syy = 0;
  for (const [x, y] of pts) {
    sxx += (x - mx) ** 2;
    sxy += (x - mx) * (y - my);
    syy += (y - my) ** 2;
  }
  const slope = sxx === 0 ? 0 : sxy / sxx;
  const intercept = my - slope * mx;
  const r = sxx === 0 || syy === 0 ? 0 : sxy / Math.sqrt(sxx * syy);
  const residuals = pts.map(([x, y]) => y - (slope * x + intercept));
  const sse = residuals.reduce((s, e) => s + e * e, 0);
  return { slope, intercept, r, r2: r * r, sse, residuals };
}

// ---------- experiments ----------

/** One Monty Hall game. Returns true if the player wins the car. */
export function montyHallGame(rng: Rng, doSwitch: boolean, doors = 3): boolean {
  const car = rng.int(doors);
  const pick = rng.int(doors);
  // The host, who knows where the car is, opens every door except yours and one other, never showing the car.
  // The door he leaves closed is the car if you missed it; otherwise one of the other doors, chosen at random.
  let keep = car;
  if (pick === car) {
    keep = rng.int(doors - 1);
    if (keep >= pick) keep++;
  }
  return (doSwitch ? keep : pick) === car;
}

/** One Galton-board ball: number of right bounces in `rows` pegs (Binomial(rows, p)). */
export function galtonBall(rng: Rng, rows: number, p = 0.5): number {
  let k = 0;
  for (let i = 0; i < rows; i++) if (rng.next() < p) k++;
  return k;
}

/** Bayes: P(H | E) from prior P(H), P(E | H) and P(E | not H). */
export function posterior(prior: number, sens: number, falsePos: number): number {
  const num = prior * sens;
  const den = num + (1 - prior) * falsePos;
  return den === 0 ? 0 : num / den;
}

// ---------- populations (for CLT / sampling) ----------

export type PopulationId = "uniform" | "exponential" | "bimodal" | "die" | "skewed";
export type Population = { id: PopulationId; label: string; mean: number; sd: number; range: [number, number]; draw: (rng: Rng) => number; pdf: (x: number) => number };

export const POPULATIONS: Record<PopulationId, Population> = {
  uniform: {
    id: "uniform", label: "flat", mean: 5, sd: 10 / Math.sqrt(12), range: [0, 10],
    draw: (r) => r.next() * 10, pdf: (x) => (x >= 0 && x <= 10 ? 0.1 : 0),
  },
  exponential: {
    id: "exponential", label: "skewed (waiting times)", mean: 2, sd: 2, range: [0, 10],
    draw: (r) => -2 * Math.log(1 - r.next()), pdf: (x) => (x < 0 ? 0 : 0.5 * Math.exp(-x / 2)),
  },
  bimodal: {
    // ½ N(2.5, 0.6²) + ½ N(7.5, 0.6²): two humps
    id: "bimodal", label: "two humps", mean: 5, sd: Math.sqrt(0.36 + 6.25), range: [0, 10],
    draw: (r) => (r.next() < 0.5 ? 2.5 : 7.5) + 0.6 * r.normal(),
    pdf: (x) => 0.5 * normalPdf(x, 2.5, 0.6) + 0.5 * normalPdf(x, 7.5, 0.6),
  },
  die: {
    id: "die", label: "one die", mean: 3.5, sd: Math.sqrt(35 / 12), range: [0.5, 6.5],
    draw: (r) => 1 + r.int(6), pdf: (x) => (Math.abs(x - Math.round(x)) < 0.5 && x >= 0.5 && x < 6.5 ? 1 / 6 : 0),
  },
  skewed: {
    // U-shaped arcsine-like: Beta(0.5,0.5) scaled to [0,10]
    id: "skewed", label: "U-shaped", mean: 5, sd: 10 * Math.sqrt(1 / 8), range: [0, 10],
    draw: (r) => 10 * Math.sin((Math.PI / 2) * r.next()) ** 2,
    pdf: (x) => (x <= 0 || x >= 10 ? 0 : 1 / (Math.PI * Math.sqrt(x * (10 - x)))),
  },
};
