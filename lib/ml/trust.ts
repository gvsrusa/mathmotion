// Pure maths for the "trust, evaluation & search heuristics" lessons (L10 local-search, L12 hyperparameter-search,
// L15 fairness, calibration-uncertainty, evals-benchmarks, recommender-systems). No React. All randomness is seeded
// (mulberry32 via makeRng) so every visual replays identically.
import { makeRng, normalCdf, normalInv, normalPdf, type Rng } from "@/lib/math/probability";

export const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));
export const logit = (p: number) => Math.log(p / (1 - p));
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

// ============================================================================================
// Fairness: one score, two groups, per-group thresholds
// ============================================================================================

export type Applicant = { score: number; y: 0 | 1 };
export type GroupSpec = {
  /** people in the group (default 100, so counts read as percentages) */
  n?: number;
  /** base rate: share who are truly qualified (y = 1) */
  base: number;
  /** gap between the qualified and unqualified mean log-odds (default 2.4) */
  sep?: number;
  /** spread of the log-odds inside each class (default 1) */
  noise?: number;
};

/**
 * A deterministic group: qualified scores are σ(sep/2 + noise·z), unqualified σ(−sep/2 + noise·z), with z on evenly
 * spaced normal quantiles (no sampling noise, so two groups with the same spec are identical). Sorted by score.
 */
export function makeGroup({ n = 100, base, sep = 2.4, noise = 1 }: GroupSpec): Applicant[] {
  const nPos = Math.round(n * base);
  const out: Applicant[] = [];
  const add = (k: number, y: 0 | 1, mu: number) => {
    for (let i = 0; i < k; i++) out.push({ score: sigmoid(mu + noise * normalInv((i + 0.5) / k)), y });
  };
  add(nPos, 1, sep / 2);
  add(n - nPos, 0, -sep / 2);
  return out.sort((a, b) => a.score - b.score);
}

export type Rates = {
  n: number;
  /** base rate P(y = 1) */
  base: number;
  tp: number;
  fp: number;
  fn: number;
  tn: number;
  /** selection rate P(ŷ = 1) — demographic parity compares this */
  sel: number;
  /** true-positive rate P(ŷ = 1 | y = 1) — equal opportunity compares this */
  tpr: number;
  /** false-positive rate P(ŷ = 1 | y = 0) */
  fpr: number;
  /** precision P(y = 1 | ŷ = 1) — predictive parity compares this; NaN when nobody is selected */
  ppv: number;
};

/** Confusion counts and rates when everyone with score ≥ t is selected. */
export function groupRates(g: readonly Applicant[], t: number): Rates {
  let tp = 0, fp = 0, fn = 0, tn = 0;
  for (const a of g) {
    const pick = a.score >= t;
    if (a.y === 1) {
      if (pick) tp++;
      else fn++;
    } else if (pick) fp++;
    else tn++;
  }
  const n = g.length;
  const pos = tp + fn;
  const neg = fp + tn;
  return {
    n, tp, fp, fn, tn,
    base: pos / n,
    sel: (tp + fp) / n,
    tpr: pos ? tp / pos : NaN,
    fpr: neg ? fp / neg : NaN,
    ppv: tp + fp ? tp / (tp + fp) : NaN,
  };
}

export type Criterion = "parity" | "opportunity" | "precision";
export const CRITERIA: Criterion[] = ["parity", "opportunity", "precision"];
export const criterionValue = (r: Rates, c: Criterion) => (c === "parity" ? r.sel : c === "opportunity" ? r.tpr : r.ppv);

/** |value_A − value_B| for each criterion (Infinity when undefined, e.g. precision with nobody picked). */
export function fairnessGaps(a: Rates, b: Rates): Record<Criterion, number> {
  const gap = (c: Criterion) => {
    const d = Math.abs(criterionValue(a, c) - criterionValue(b, c));
    return Number.isFinite(d) ? d : Infinity;
  };
  return { parity: gap("parity"), opportunity: gap("opportunity"), precision: gap("precision") };
}

/** The group-B threshold on a 0.01 grid that best matches group A's value of criterion c (ties → nearest tA). */
export function matchThreshold(a: readonly Applicant[], tA: number, b: readonly Applicant[], c: Criterion, step = 0.01): number {
  const target = criterionValue(groupRates(a, tA), c);
  let best = tA;
  let bestGap = Infinity;
  for (let k = 0; k <= Math.round(1 / step); k++) {
    const t = +(k * step).toFixed(6);
    const v = criterionValue(groupRates(b, t), c);
    const gap = Number.isFinite(v - target) ? Math.abs(v - target) : Infinity;
    if (gap < bestGap - 1e-12 || (Math.abs(gap - bestGap) <= 1e-12 && Math.abs(t - tA) < Math.abs(best - tA))) {
      best = t;
      bestGap = gap;
    }
  }
  return best;
}

/** Chouldechova (2017): FPR = p/(1−p) · (1−PPV)/PPV · TPR, an identity for any classifier on a group with base rate p. */
export const chouldechovaFpr = (p: number, ppv: number, tpr: number) => (p / (1 - p)) * ((1 - ppv) / ppv) * tpr;

/**
 * Greedy beeswarm: given x positions (any order) and a dot diameter, returns a stack level for each dot so that dots
 * on the same level are at least `diam` apart. Lowest free level wins, so the swarm reads like a histogram.
 */
export function beeswarm(xs: readonly number[], diam: number): number[] {
  const order = xs.map((x, i) => [x, i] as const).sort((p, q) => p[0] - q[0]);
  const last: number[] = [];
  const level = new Array<number>(xs.length);
  for (const [x, i] of order) {
    let k = 0;
    while (k < last.length && x - last[k] < diam) k++;
    last[k] = x;
    level[i] = k;
  }
  return level;
}

// ============================================================================================
// Calibration: reliability diagrams, ECE, temperature scaling, ensembles
// ============================================================================================

export type Forecast = { p: number; y: 0 | 1; spread?: number };
export type Bin = { lo: number; hi: number; n: number; conf: number; acc: number; spread: number };

/** Equal-width reliability bins on [0, 1]: conf = mean forecast, acc = observed frequency of y = 1. */
export function reliabilityBins(fs: readonly Forecast[], bins = 10): Bin[] {
  const out: Bin[] = Array.from({ length: bins }, (_, b) => ({ lo: b / bins, hi: (b + 1) / bins, n: 0, conf: 0, acc: 0, spread: 0 }));
  for (const f of fs) {
    const b = out[Math.min(bins - 1, Math.floor(f.p * bins))];
    b.n++;
    b.conf += f.p;
    b.acc += f.y;
    b.spread += f.spread ?? 0;
  }
  for (const b of out) if (b.n) { b.conf /= b.n; b.acc /= b.n; b.spread /= b.n; }
  return out;
}

/** Expected calibration error: Σ_b (n_b / N)·|acc_b − conf_b|. */
export function ece(fs: readonly Forecast[], bins = 10): number {
  const N = fs.length || 1;
  return reliabilityBins(fs, bins).reduce((s, b) => s + (b.n / N) * Math.abs(b.acc - b.conf), 0);
}

/** Mean negative log-likelihood (log loss), probabilities clipped to [1e-12, 1 − 1e-12]. */
export function nll(fs: readonly Forecast[]): number {
  let s = 0;
  for (const f of fs) {
    const p = clamp(f.p, 1e-12, 1 - 1e-12);
    s -= f.y ? Math.log(p) : Math.log(1 - p);
  }
  return s / (fs.length || 1);
}

/** Brier score: mean (p − y)². */
export const brier = (fs: readonly Forecast[]) => fs.reduce((s, f) => s + (f.p - f.y) ** 2, 0) / (fs.length || 1);

export const scaled = (logits: readonly number[], ys: readonly (0 | 1)[], T: number): Forecast[] =>
  logits.map((z, i) => ({ p: sigmoid(z / T), y: ys[i] }));

/**
 * Temperature scaling (Guo et al. 2017): the T > 0 minimising validation NLL of σ(z / T), by golden-section search on
 * log T over [lo, hi] (NLL is convex in 1/T). Returns T and the bracket midpoints visited (for animation).
 */
export function fitTemperature(logits: readonly number[], ys: readonly (0 | 1)[], lo = 0.1, hi = 10, iters = 40): { T: number; path: number[] } {
  const f = (lt: number) => nll(scaled(logits, ys, Math.exp(lt)));
  const g = (Math.sqrt(5) - 1) / 2;
  let a = Math.log(lo), b = Math.log(hi);
  let c = b - g * (b - a), d = a + g * (b - a);
  let fc = f(c), fd = f(d);
  const path: number[] = [];
  for (let k = 0; k < iters; k++) {
    if (fc < fd) { b = d; d = c; fd = fc; c = b - g * (b - a); fc = f(c); }
    else { a = c; c = d; fc = fd; d = a + g * (b - a); fd = f(d); }
    path.push(Math.exp((a + b) / 2));
  }
  return { T: Math.exp((a + b) / 2), path };
}

export type CalibrationData = {
  ys: (0 | 1)[];
  /** one model's logits */
  logits: number[];
  /** M ensemble members' logits, members[m][i] */
  members: number[][];
};

/**
 * Synthetic forecasting world: x ~ N(0,1); the truth is P(y=1|x) = σ(1.5x / (1 + shift)); a model that learned the
 * pattern but is `overconf` times too sure outputs logit overconf·1.5x + noise. Members of the ensemble are
 * independent noisy copies (their disagreement is the "spread"). shift > 0 weakens the true signal at test time.
 */
export function makeCalibrationData({ n = 1500, seed = 7, overconf = 2.5, shift = 0, members = 5, noise = 0.3, memberNoise = 1.2 }: {
  n?: number; seed?: number; overconf?: number; shift?: number; members?: number; noise?: number; memberNoise?: number;
} = {}): CalibrationData {
  const rng = makeRng(seed);
  const ys: (0 | 1)[] = [];
  const logits: number[] = [];
  const mem: number[][] = Array.from({ length: members }, () => []);
  for (let i = 0; i < n; i++) {
    const x = rng.normal();
    ys.push(rng.next() < sigmoid((1.5 * x) / (1 + shift)) ? 1 : 0);
    logits.push(overconf * 1.5 * x + noise * rng.normal());
    for (let m = 0; m < members; m++) mem[m].push(overconf * 1.5 * x + memberNoise * rng.normal());
  }
  return { ys, logits, members: mem };
}

/** Deep-ensemble style average of member probabilities (each member optionally temperature-scaled); spread = their SD. */
export function ensembleForecasts(d: CalibrationData, T = 1): Forecast[] {
  return d.ys.map((y, i) => {
    const ps = d.members.map((m) => sigmoid(m[i] / T));
    const mu = ps.reduce((s, p) => s + p, 0) / ps.length;
    const sd = Math.sqrt(ps.reduce((s, p) => s + (p - mu) ** 2, 0) / ps.length);
    return { p: mu, y, spread: sd };
  });
}

// ============================================================================================
// Evals & benchmarks: contamination, confidence intervals, saturation
// ============================================================================================

/** Expected score on a test with a share `leak` of questions seen in training: leak·memory + (1 − leak)·skill. */
export const expectedScore = (skill: number, leak: number, memory = 1) => leak * memory + (1 - leak) * skill;

/** Wilson score interval for k successes in n trials (z = 1.96 → 95%). */
export function wilson(k: number, n: number, z = 1.96): [number, number] {
  if (!n) return [0, 1];
  const p = k / n;
  const d = 1 + (z * z) / n;
  const c = (p + (z * z) / (2 * n)) / d;
  const h = (z * Math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))) / d;
  return [Math.max(0, c - h), Math.min(1, c + h)];
}

/** Standard error of an accuracy p measured on n questions: √(p(1 − p)/n). */
export const accuracySE = (p: number, n: number) => Math.sqrt((p * (1 - p)) / n);

export type ExamRun = { leaked: boolean[]; correct: boolean[]; fresh: boolean[]; score: number; freshScore: number };

/**
 * One simulated exam. Each question i has fixed random draws (from `seed`), so moving a slider changes the outcome
 * only where it must. Leaked questions are the first round(n·leak) of a fixed shuffle (more leak ⊇ less leak).
 * A leaked question is answered from memory (right with probability `memory`) unless `rephrase` is on, in which case
 * memory no longer matches and it is answered with real skill. `fresh` is the same exam rewritten so none of it was
 * seen: every question is answered with real skill (same luck per question), so with no leak the two scores agree.
 */
export function simulateExam({ n = 100, skill, leak, memory = 1, rephrase = false, seed = 1 }: {
  n?: number; skill: number; leak: number; memory?: number; rephrase?: boolean; seed?: number;
}): ExamRun {
  const rng = makeRng(seed);
  const u = Array.from({ length: n }, () => rng.next());
  const v = Array.from({ length: n }, () => rng.next());
  const perm = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = rng.int(i + 1);
    [perm[i], perm[j]] = [perm[j], perm[i]];
  }
  const leaked = new Array<boolean>(n).fill(false);
  for (let k = 0; k < Math.round(n * leak); k++) leaked[perm[k]] = true;
  const correct = leaked.map((l, i) => (l && !rephrase ? v[i] < memory : u[i] < skill));
  const fresh = u.map((x) => x < skill);
  const score = correct.filter(Boolean).length / n;
  const freshScore = fresh.filter(Boolean).length / n;
  return { leaked, correct, fresh, score, freshScore };
}

export type SaturationCurve = { name: string; launch: number; mid: number; tau: number; start: number };

/** ILLUSTRATIVE benchmark lifecycles (made-up numbers, shape after Kiela et al. 2021, fig. 1): each launches hard,
 *  then climbs a logistic towards and past the human baseline (1.0), each faster than the last. */
export const SATURATION: SaturationCurve[] = [
  { name: "Handwriting test", launch: 1998, mid: 2008, tau: 3.2, start: 0.35 },
  { name: "Photo test", launch: 2009, mid: 2014.5, tau: 1.4, start: 0.2 },
  { name: "Reading test", launch: 2016, mid: 2018, tau: 0.7, start: 0.25 },
  { name: "Language-skills test", launch: 2018, mid: 2019.2, tau: 0.35, start: 0.3 },
  { name: "Grade-school maths", launch: 2021, mid: 2022.3, tau: 0.3, start: 0.1 },
];

/** Normalised score (human baseline = 1) of an illustrative curve in a given year, or NaN before launch. */
export function saturationScore(c: SaturationCurve, year: number): number {
  if (year < c.launch) return NaN;
  const s0 = sigmoid((c.launch - c.mid) / c.tau);
  const s = sigmoid((year - c.mid) / c.tau);
  return c.start + (1.08 - c.start) * ((s - s0) / (1 - s0));
}

/** Years from launch until the curve first reaches the human baseline (1.0). */
export function yearsToHuman(c: SaturationCurve): number {
  for (let y = c.launch; y < c.launch + 40; y += 0.01) if (saturationScore(c, y) >= 1) return y - c.launch;
  return Infinity;
}

// ============================================================================================
// Recommender systems: low-rank matrix factorisation by SGD
// ============================================================================================

export type Cell = [number, number, number]; // [user, item, rating]
export type MF = { k: number; mu: number; U: number[][]; V: number[][] };

export function initMF(m: number, n: number, k: number, mu: number, seed = 3, scale = 0.1): MF {
  const rng = makeRng(seed);
  const mk = (rows: number) => Array.from({ length: rows }, () => Array.from({ length: k }, () => scale * rng.normal()));
  return { k, mu, U: mk(m), V: mk(n) };
}

/** r̂_ij = μ + u_i · v_j */
export function predict(mf: MF, i: number, j: number): number {
  let s = mf.mu;
  for (let f = 0; f < mf.k; f++) s += mf.U[i][f] * mf.V[j][f];
  return s;
}

/**
 * One SGD epoch over the observed cells (in `order`, default as given) on
 * Σ (r − μ − u·v)² + λ(‖u‖² + ‖v‖²), updating U and V in place. Returns the training RMSE before the epoch.
 */
export function sgdEpoch(mf: MF, cells: readonly Cell[], lr: number, lambda: number, order?: readonly number[]): number {
  let se = 0;
  const idx = order ?? cells.map((_, c) => c);
  for (const c of idx) {
    const [i, j, r] = cells[c];
    const e = r - predict(mf, i, j);
    se += e * e;
    const u = mf.U[i], v = mf.V[j];
    for (let f = 0; f < mf.k; f++) {
      const uf = u[f];
      u[f] += lr * (e * v[f] - lambda * uf);
      v[f] += lr * (e * uf - lambda * v[f]);
    }
  }
  return Math.sqrt(se / (cells.length || 1));
}

export function rmse(mf: MF, cells: readonly Cell[], lo = 1, hi = 5): number {
  if (!cells.length) return NaN;
  let se = 0;
  for (const [i, j, r] of cells) se += (clamp(predict(mf, i, j), lo, hi) - r) ** 2;
  return Math.sqrt(se / cells.length);
}

export type TasteWorld = {
  users: string[];
  items: { name: string; icon: string }[];
  /** true rating (1–5) for every synthetic user; the last user ("You") has none */
  truth: number[][];
  /** observed cells for training */
  train: Cell[];
  /** hidden cells with known truth, for the held-out RMSE */
  test: Cell[];
};

/**
 * A tiny world of snack ratings with a hidden rank-2 taste structure: every snack has (sweet, crunchy) features,
 * every person has (likes-sweet, likes-crunchy) weights, rating = round(3 + 1.6·u·v) clipped to 1–5.
 * About half the cells are observed; a fixed quarter are held out as a test set; the last row is an empty "You".
 */
export function makeTasteWorld(seed = 11): TasteWorld {
  const items = [
    { name: "ice cream", icon: "🍦", v: [1, -0.6] },
    { name: "chocolate", icon: "🍫", v: [0.9, 0.1] },
    { name: "cookie", icon: "🍪", v: [0.7, 0.8] },
    { name: "crisps", icon: "🥨", v: [-0.6, 1] },
    { name: "carrot", icon: "🥕", v: [-0.2, 0.9] },
    { name: "apple", icon: "🍎", v: [0.4, 0.7] },
    { name: "soup", icon: "🍲", v: [-0.8, -0.7] },
    { name: "pizza", icon: "🍕", v: [-0.7, 0.2] },
  ];
  const people = [
    { name: "Ada", u: [1, 0.1] },
    { name: "Ben", u: [0.9, -0.7] },
    { name: "Cy", u: [-0.8, 0.9] },
    { name: "Dee", u: [-1, -0.3] },
    { name: "Eli", u: [0.2, 1] },
    { name: "Fay", u: [0.8, 0.8] },
    { name: "Gus", u: [-0.6, -0.9] },
  ];
  const truth = people.map((p) => items.map((it) => clamp(Math.round(3 + 1.6 * (p.u[0] * it.v[0] + p.u[1] * it.v[1])), 1, 5)));
  const rng = makeRng(seed);
  const train: Cell[] = [];
  const test: Cell[] = [];
  truth.forEach((row, i) =>
    row.forEach((r, j) => {
      const x = rng.next();
      if (x < 0.5) train.push([i, j, r]);
      else if (x < 0.8) test.push([i, j, r]);
    }),
  );
  return { users: [...people.map((p) => p.name), "You"], items: items.map(({ name, icon }) => ({ name, icon })), truth, train, test };
}

/** A seeded permutation of 0..n−1 (for SGD visiting order). */
export function shuffled(n: number, rng: Rng): number[] {
  const p = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = rng.int(i + 1);
    [p[i], p[j]] = [p[j], p[i]];
  }
  return p;
}

// ============================================================================================
// Local search: hill climbing, simulated annealing, a genetic algorithm on a 10-bit genome
// ============================================================================================

export const GENOME_BITS = 16;
export const CELLS = 1 << GENOME_BITS; // 65,536 positions, x = cell / 65535

export type LandscapeName = "hills" | "smooth" | "needle";
type Bump = [number, number, number]; // centre, height, width
export const NEEDLE_AT = 0.83;
const NEEDLE_W = 0.00006;
const bumps = (bs: Bump[], ripple = 0) => (x: number) =>
  bs.reduce((s, [c, h, w]) => s + h * Math.exp(-(((x - c) / w) ** 2)), 0) + ripple * (1 + Math.sin(2 * Math.PI * 9.5 * x)) / 2;

export const LANDSCAPES: Record<LandscapeName, { label: string; note: string; f: (x: number) => number }> = {
  hills: {
    label: "Bumpy hills",
    note: "Many small hills, one tallest peak. Greedy climbers get stuck on the first hill they find.",
    f: bumps([[0.13, 0.42, 0.09], [0.36, 0.58, 0.07], [0.57, 0.5, 0.1], [0.77, 0.86, 0.035], [0.93, 0.55, 0.05]], 0.12),
  },
  smooth: {
    label: "One smooth hill",
    note: "A single hill: every method finds the top, and plain hill climbing is quickest.",
    f: bumps([[0.62, 0.95, 0.3]]),
  },
  needle: {
    label: "Needle in a haystack",
    note: "Flat everywhere except one thin spike. Nothing points the way, so every method is just guessing.",
    f: (x) => 0.2 + 0.78 * Math.exp(-(((x - NEEDLE_AT) / NEEDLE_W) ** 2)),
  },
};

/** Height of landscape `land` at integer cell 0..65535 (memoised per landscape). */
const tables = new Map<LandscapeName, Float64Array>();
export function heights(land: LandscapeName): Float64Array {
  let t = tables.get(land);
  if (!t) {
    t = new Float64Array(CELLS);
    for (let c = 0; c < CELLS; c++) t[c] = LANDSCAPES[land].f(c / (CELLS - 1));
    tables.set(land, t);
  }
  return t;
}

/** Metropolis acceptance for a maximisation move with change Δ at temperature T: 1 if Δ ≥ 0, else e^{Δ/T}. */
export const acceptProb = (delta: number, T: number) => (delta >= 0 ? 1 : T <= 0 ? 0 : Math.exp(delta / T));

/**
 * Symmetric neighbour proposal: x + d, d uniform on {−r..r} \ {0}; out-of-range proposals return null (the move is
 * rejected), which keeps q(x→x′) = q(x′→x) so detailed balance holds.
 */
export function propose(x: number, r: number, rng: Rng, n = CELLS): number | null {
  let d = rng.int(2 * r) - r;
  if (d >= 0) d++;
  const y = x + d;
  return y < 0 || y >= n ? null : y;
}

/** One first-choice hill-climbing step: try a random neighbour, keep it only if it is at least as high. */
export function hillStep(h: ArrayLike<number>, x: number, r: number, rng: Rng): number {
  const y = propose(x, r, rng, h.length);
  return y !== null && h[y] >= h[x] ? y : x;
}

/** One simulated-annealing (Metropolis) step at temperature T. */
export function annealStep(h: ArrayLike<number>, x: number, T: number, r: number, rng: Rng): number {
  const y = propose(x, r, rng, h.length);
  if (y === null) return x;
  return rng.next() < acceptProb(h[y] - h[x], T) ? y : x;
}

export const toBits = (x: number, bits = GENOME_BITS) => Array.from({ length: bits }, (_, k) => (x >> (bits - 1 - k)) & 1);
export const fromBits = (b: readonly number[]) => b.reduce((s, v) => (s << 1) | v, 0);

/** Single-point crossover at `point` (1..bits−1): child = head of a + tail of b. */
export function crossover(a: number, b: number, point: number, bits = GENOME_BITS): number {
  const mask = (1 << (bits - point)) - 1; // low (bits − point) bits come from b
  return (a & ~mask & ((1 << bits) - 1)) | (b & mask);
}

export type GAOptions = { pc?: number; pm?: number; elite?: number; tournament?: number };

/**
 * One generation of a classic bit-string GA (Holland 1975 / Goldberg 1989): elitism keeps the best `elite`, the rest
 * are children of two tournament-selected parents, single-point crossover with probability pc, then each bit flips
 * with probability pm.
 */
export function gaGeneration(h: ArrayLike<number>, pop: readonly number[], rng: Rng, { pc = 0.9, pm = 1 / GENOME_BITS, elite = 1, tournament = 2 }: GAOptions = {}): number[] {
  const sorted = [...pop].sort((a, b) => h[b] - h[a]);
  const next = sorted.slice(0, elite);
  const pick = () => {
    let best = pop[rng.int(pop.length)];
    for (let k = 1; k < tournament; k++) {
      const c = pop[rng.int(pop.length)];
      if (h[c] > h[best]) best = c;
    }
    return best;
  };
  while (next.length < pop.length) {
    const a = pick(), b = pick();
    let child = rng.next() < pc ? crossover(a, b, 1 + rng.int(GENOME_BITS - 1)) : a;
    for (let k = 0; k < GENOME_BITS; k++) if (rng.next() < pm) child ^= 1 << k;
    next.push(child);
  }
  return next;
}

// ============================================================================================
// Hyperparameter search: grid vs random vs Bayesian optimisation (GP + expected improvement)
// ============================================================================================

export type Pt = [number, number]; // normalised (u, v) ∈ [0, 1]²
export type HyperName = "one-matters" | "both-matter" | "two-peaks";

/** Toy "validation accuracy" surfaces over (u = learning-rate knob, v = second knob), each in [0, 1]. Made up. */
export const HYPER: Record<HyperName, { label: string; note: string; f: (u: number, v: number) => number }> = {
  "one-matters": {
    label: "Only one knob matters",
    note: "Accuracy depends almost only on the learning rate (left–right); the other knob barely matters.",
    f: (u, v) => 0.5 + 0.45 * Math.exp(-(((u - 0.63) / 0.11) ** 2)) + 0.03 * (v - 0.5),
  },
  "both-matter": {
    label: "Both knobs matter",
    note: "A round hill: both knobs matter equally, so the grid's even spacing is no handicap.",
    f: (u, v) => 0.5 + 0.45 * Math.exp(-(((u - 0.5) / 0.22) ** 2 + ((v - 0.5) / 0.22) ** 2)),
  },
  "two-peaks": {
    label: "Two peaks",
    note: "A wide low hill and a narrow tall one. Searchers can settle on the wrong peak.",
    f: (u, v) =>
      0.5 + 0.3 * Math.exp(-(((u - 0.28) / 0.2) ** 2 + ((v - 0.3) / 0.2) ** 2)) + 0.45 * Math.exp(-(((u - 0.74) / 0.08) ** 2 + ((v - 0.72) / 0.1) ** 2)),
  },
};

/** n = k² grid points at cell centres ((i + ½)/k, (j + ½)/k). Non-squares use k = round(√n), first n points. */
export function gridTrials(n: number): Pt[] {
  const k = Math.max(1, Math.round(Math.sqrt(n)));
  const out: Pt[] = [];
  for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) out.push([(i + 0.5) / k, (j + 0.5) / k]);
  return out.slice(0, n);
}

export function randomTrials(n: number, seed: number): Pt[] {
  const rng = makeRng(seed);
  return Array.from({ length: n }, () => [rng.next(), rng.next()] as Pt);
}

export type GPOptions = { ell?: number; noise?: number };

/** Cholesky factor L (lower) of a symmetric positive-definite matrix. */
export function cholesky(A: readonly number[][]): number[][] {
  const n = A.length;
  const L = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  for (let i = 0; i < n; i++)
    for (let j = 0; j <= i; j++) {
      let s = A[i][j];
      for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
      L[i][j] = i === j ? Math.sqrt(Math.max(s, 1e-12)) : s / L[j][j];
    }
  return L;
}
const fwd = (L: number[][], b: number[]) => {
  const x = [...b];
  for (let i = 0; i < x.length; i++) { for (let k = 0; k < i; k++) x[i] -= L[i][k] * x[k]; x[i] /= L[i][i]; }
  return x;
};
const bwd = (L: number[][], b: number[]) => {
  const x = [...b];
  for (let i = x.length - 1; i >= 0; i--) { for (let k = i + 1; k < x.length; k++) x[i] -= L[k][i] * x[k]; x[i] /= L[i][i]; }
  return x;
};

export const rbf = (a: Pt, b: Pt, ell: number) => Math.exp(-((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) / (2 * ell * ell));

/**
 * Gaussian-process posterior (RBF kernel, length-scale ℓ, unit signal variance on standardised y, noise variance σₙ²)
 * at query points Q. Returns mean and standard deviation in the original y units.
 */
export function gpPosterior(X: readonly Pt[], y: readonly number[], Q: readonly Pt[], { ell = 0.15, noise = 1e-4 }: GPOptions = {}) {
  const n = X.length;
  if (!n) return { mean: Q.map(() => 0), sd: Q.map(() => 1) };
  const ym = y.reduce((s, v) => s + v, 0) / n;
  const ys = n > 1 ? Math.sqrt(y.reduce((s, v) => s + (v - ym) ** 2, 0) / n) || 1 : 1;
  const z = y.map((v) => (v - ym) / ys);
  const K = X.map((a, i) => X.map((b, j) => rbf(a, b, ell) + (i === j ? noise : 0)));
  const L = cholesky(K);
  const alpha = bwd(L, fwd(L, z));
  const mean: number[] = [];
  const sd: number[] = [];
  for (const q of Q) {
    const k = X.map((a) => rbf(a, q, ell));
    mean.push(ym + ys * k.reduce((s, v, i) => s + v * alpha[i], 0));
    const w = fwd(L, k);
    sd.push(ys * Math.sqrt(Math.max(1e-12, 1 - w.reduce((s, v) => s + v * v, 0))));
  }
  return { mean, sd };
}

/** Expected improvement for maximisation: (μ − f* − ξ)Φ(Z) + σφ(Z), Z = (μ − f* − ξ)/σ. */
export function expectedImprovement(mu: number, sd: number, best: number, xi = 0.01): number {
  if (sd <= 1e-12) return Math.max(0, mu - best - xi);
  const z = (mu - best - xi) / sd;
  return (mu - best - xi) * normalCdf(z) + sd * normalPdf(z);
}

/** Candidate grid for the acquisition argmax: k × k cell centres. */
export const candidates = (k = 24): Pt[] => gridTrials(k * k);

/**
 * Bayesian optimisation (Snoek et al. 2012 style, simplified): `init` random points, then each next point maximises
 * expected improvement of a GP fitted to everything so far. Deterministic for a given seed.
 */
export function boTrials(f: (u: number, v: number) => number, n: number, seed: number, { init = 2, ell = 0.15, cand = 24 }: { init?: number; ell?: number; cand?: number } = {}): Pt[] {
  const pts = randomTrials(Math.min(init, n), seed);
  const C = candidates(cand);
  while (pts.length < n) {
    const y = pts.map(([u, v]) => f(u, v));
    const best = Math.max(...y);
    const { mean, sd } = gpPosterior(pts, y, C, { ell });
    let bi = 0, bv = -Infinity;
    C.forEach((_, i) => {
      const ei = expectedImprovement(mean[i], sd[i], best);
      if (ei > bv) { bv = ei; bi = i; }
    });
    pts.push(C[bi]);
  }
  return pts;
}

export const bestOf = (f: (u: number, v: number) => number, pts: readonly Pt[]) => pts.reduce((m, [u, v]) => Math.max(m, f(u, v)), -Infinity);

/** Average best-found score of grid, random and BO over `runs` seeds (grid is deterministic). */
export function raceAverage(f: (u: number, v: number) => number, n: number, runs: number, seed = 1): { grid: number; random: number; bo: number } {
  let r = 0, b = 0;
  for (let s = 0; s < runs; s++) {
    r += bestOf(f, randomTrials(n, seed + s));
    b += bestOf(f, boTrials(f, n, seed + s));
  }
  return { grid: bestOf(f, gridTrials(n)), random: r / runs, bo: b / runs };
}

/** P(at least one of n independent uniform trials lands in the best fraction q of the space) = 1 − (1 − q)ⁿ. */
export const probTopFraction = (q: number, n: number) => 1 - (1 - q) ** n;

// ---------- the three searchers side by side (used by AnnealingLandscape) ----------

export type SearchMethod = "hc" | "sa" | "ga";
export type SearchState = {
  hc: number;
  sa: number;
  pop: number[];
  T: number;
  evals: number;
  best: Record<SearchMethod, number>;
  bestAt: Record<SearchMethod, number>;
  /** recent annealer positions (for a fading trail) */
  trail: number[];
  /** height change of the annealer's last accepted downhill move (≤ 0) */
  drop: number;
};
/** default neighbour reach: 10% of the range */
export const SEARCH_RADIUS = Math.round(0.1 * CELLS);
export type SearchOptions = { popSize?: number; radius?: number; coolRate?: number; cool?: boolean; budget?: number; minT?: number };

/** Hill climber and annealer both start at cell x; the GA starts from popSize random genomes (seeded). */
export function initSearch(h: ArrayLike<number>, x: number, T: number, seed: number, popSize = 12): SearchState {
  const r = makeRng(1000 + seed);
  const pop = Array.from({ length: popSize }, () => r.int(h.length));
  const bp = pop.reduce((b, c) => (h[c] > h[b] ? c : b), pop[0]);
  return { hc: x, sa: x, pop, T, evals: 0, best: { hc: h[x], sa: h[x], ga: h[bp] }, bestAt: { hc: x, sa: x, ga: bp }, trail: [], drop: 0 };
}

/**
 * One round with equal work for everyone: popSize hill-climbing steps, popSize annealing steps (cooling T ← T·coolRate
 * after each when `cool`), and one GA generation (popSize new evaluations). Pure: returns a new state.
 */
export function searchStep(h: ArrayLike<number>, s: SearchState, rng: Rng, { popSize = 12, radius = SEARCH_RADIUS, coolRate = 0.996, cool = true, budget = 1200, minT = 0.0005 }: SearchOptions = {}): SearchState {
  if (s.evals >= budget) return s;
  let { hc, sa, T, drop } = s;
  const best = { ...s.best };
  const bestAt = { ...s.bestAt };
  for (let k = 0; k < popSize; k++) {
    hc = hillStep(h, hc, radius, rng);
    const before = sa;
    sa = annealStep(h, sa, T, radius, rng);
    if (h[sa] < h[before]) drop = h[sa] - h[before];
    if (cool) T = Math.max(minT, T * coolRate);
    if (h[hc] > best.hc) { best.hc = h[hc]; bestAt.hc = hc; }
    if (h[sa] > best.sa) { best.sa = h[sa]; bestAt.sa = sa; }
  }
  const pop = gaGeneration(h, s.pop, rng);
  for (const c of pop) if (h[c] > best.ga) { best.ga = h[c]; bestAt.ga = c; }
  return { hc, sa, pop, T, evals: s.evals + popSize, best, bestAt, trail: [...s.trail.slice(-39), sa], drop };
}
