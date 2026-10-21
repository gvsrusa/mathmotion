// lib/ml/neural.ts — pure math for the L12 "Neurons & networks" visuals (components/visuals/ai/neural/).
// Perceptron learning, an activation catalogue, the ReLU interpolation behind universal approximation,
// layer-by-layer "space folding", and a tiny micrograd-style scalar autodiff engine with a parser.
// The scalar autodiff design follows the idea of Karpathy's micrograd (MIT licence,
// https://github.com/karpathy/micrograd): every node stores a value and a gradient, and backward visits
// nodes in reverse topological order, ADDING into each input's gradient. Written from scratch.
import { ACTIVATIONS, makeRng, type ActName, type Pt } from "./nn";

// ================================================================ perceptron (Rosenblatt 1958)

/** Weights of a perceptron on 2D inputs: decision w₀x + w₁y + b (class orange = 1 when > 0). */
export type Perc = { w: [number, number]; b: number };

/** Label 0/1 → −1/+1. */
export const pm = (label: number) => (label === 1 ? 1 : -1);

export const percScore = (m: Perc, p: { x: number; y: number }) => m.w[0] * p.x + m.w[1] * p.y + m.b;

/** A point is a mistake when y·(w·x + b) ≤ 0 (on the line counts as wrong, as in Rosenblatt's rule). */
export const isMistake = (m: Perc, p: Pt) => pm(p.label) * percScore(m, p) <= 0;

export const mistakes = (m: Perc, pts: readonly Pt[]) => pts.reduce((s, p) => s + (isMistake(m, p) ? 1 : 0), 0);

/** The perceptron update on one point: w ← w + η·y·x, b ← b + η·y (always applied; callers check isMistake). */
export function percUpdate(m: Perc, p: Pt, eta = 1): Perc {
  const y = pm(p.label);
  return { w: [m.w[0] + eta * y * p.x, m.w[1] + eta * y * p.y], b: m.b + eta * y };
}

/** Index of the next mistake scanning cyclically from `from` (inclusive); −1 when every point is right. */
export function nextMistake(m: Perc, pts: readonly Pt[], from = 0): number {
  const n = pts.length;
  for (let k = 0; k < n; k++) {
    const i = (((from + k) % n) + n) % n;
    if (isMistake(m, pts[i])) return i;
  }
  return -1;
}

export type PercRun = { models: Perc[]; picks: number[]; converged: boolean };

/**
 * Run the cyclic perceptron: scan the points in order, update on each mistake, stop when a full pass has no
 * mistake (converged) or after `maxUpdates`. models[0] is the start; models[k] follows the k-th update on picks[k−1].
 */
export function percTrain(pts: readonly Pt[], init: Perc = { w: [0, 0], b: 0 }, eta = 1, maxUpdates = 1000): PercRun {
  const models: Perc[] = [init];
  const picks: number[] = [];
  let m = init;
  let from = 0;
  for (let u = 0; u < maxUpdates; u++) {
    const i = nextMistake(m, pts, from);
    if (i < 0) return { models, picks, converged: true };
    m = percUpdate(m, pts[i], eta);
    models.push(m);
    picks.push(i);
    from = i + 1;
  }
  return { models, picks, converged: nextMistake(m, pts) < 0 };
}

/**
 * Novikoff's bound with bias absorbed: x̃ = (x, y, 1). R = max‖x̃‖; γ = min yᵢ u·x̃ᵢ for the unit vector u along the
 * given separating model. Returns { R, gamma, bound = (R/γ)² } (bound = ∞ when the model does not separate).
 */
export function novikoff(pts: readonly Pt[], m: Perc) {
  const norm = Math.hypot(m.w[0], m.w[1], m.b) || 1;
  let R = 0;
  let gamma = Infinity;
  for (const p of pts) {
    R = Math.max(R, Math.hypot(p.x, p.y, 1));
    gamma = Math.min(gamma, (pm(p.label) * percScore(m, p)) / norm);
  }
  return { R, gamma, bound: gamma > 0 ? (R / gamma) ** 2 : Infinity };
}

/** The segment of the line w₀x + w₁y + b = 0 inside the box [−s, s]² (null when it misses the box). */
export const lineInBox = (m: Perc, s = 1) => lineInRect(m, -s, s, -s, s);

/** The segment of the line w₀x + w₁y + b = 0 inside [x0, x1] × [y0, y1] (null when it misses). */
export function lineInRect(m: Perc, x0: number, x1: number, y0: number, y1: number): [[number, number], [number, number]] | null {
  const [a, c] = m.w;
  const b = m.b;
  const eps = 1e-9 * Math.max(1, x1 - x0, y1 - y0);
  const pts: [number, number][] = [];
  const push = (x: number, y: number) => {
    if (x >= x0 - eps && x <= x1 + eps && y >= y0 - eps && y <= y1 + eps && !pts.some((q) => Math.hypot(q[0] - x, q[1] - y) < eps * 10)) pts.push([x + 0, y + 0]); // + 0 turns −0 into 0
  };
  if (Math.abs(c) > 1e-12) for (const x of [x0, x1]) push(x, -(a * x + b) / c);
  if (Math.abs(a) > 1e-12) for (const y of [y0, y1]) push(-(c * y + b) / a, y);
  return pts.length >= 2 ? [pts[0], pts[1]] : null;
}

/**
 * The part of the box [−s, s]² where w₀x + w₁y + b > 0 (the orange side), as a polygon (Sutherland–Hodgman against
 * one half-plane). Empty array when the whole box is on the blue side.
 */
export function halfPlanePoly(m: Perc, s = 1): [number, number][] {
  const box: [number, number][] = [[-s, -s], [s, -s], [s, s], [-s, s]];
  const out: [number, number][] = [];
  const f = (p: [number, number]) => percScore(m, { x: p[0], y: p[1] });
  for (let i = 0; i < box.length; i++) {
    const a = box[i];
    const b = box[(i + 1) % box.length];
    const fa = f(a);
    const fb = f(b);
    if (fa > 0) out.push(a);
    if (fa > 0 !== fb > 0) {
      const t = fa / (fa - fb);
      out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
    }
  }
  return out;
}

export type PercData = "apart" | "close" | "xor";

/**
 * Datasets for the perceptron in [−1, 1]². "apart": separable by the line 0.5x + y = 0.1 with a clear gap (fast
 * convergence); "close": the same line but a gap of only 0.02 (many more mistakes, as Novikoff predicts);
 * "xor": four clumps where opposite corners share a class (no line works).
 */
export function percData(kind: PercData, n = 24, seed = 1): Pt[] {
  const rng = makeRng(seed);
  const pts: Pt[] = [];
  const norm = Math.hypot(0.5, 1);
  let guard = 0;
  while (pts.length < n && guard++ < 50 * n) {
    if (kind === "xor") {
      const q = pts.length % 4;
      const cx = q === 0 || q === 3 ? 0.55 : -0.55;
      const cy = q < 2 ? 0.55 : -0.55;
      pts.push({ x: cx + (rng() - 0.5) * 0.55, y: cy + (rng() - 0.5) * 0.55, label: cx * cy > 0 ? 0 : 1 });
      continue;
    }
    const x = rng() * 1.8 - 0.9;
    const y = rng() * 1.8 - 0.9;
    const d = (0.5 * x + y - 0.1) / norm;
    const gap = kind === "apart" ? 0.12 : 0.02;
    if (Math.abs(d) < gap) continue;
    const label = d > 0 ? 1 : 0;
    // keep the classes balanced
    if (pts.filter((p) => p.label === label).length >= Math.ceil(n / 2)) continue;
    pts.push({ x, y, label });
  }
  return pts;
}

/** Smoothly blend two perceptrons (for the rotating-line animation). */
export const lerpPerc = (a: Perc, b: Perc, t: number): Perc => ({ w: [a.w[0] + (b.w[0] - a.w[0]) * t, a.w[1] + (b.w[1] - a.w[1]) * t], b: a.b + (b.b - a.b) * t });

// ================================================================ activation catalogue

export type ActKey = "step" | "sigmoid" | "tanh" | "relu" | "leaky" | "elu" | "gelu" | "silu" | "softplus" | "linear";

/** erf via Abramowitz & Stegun 7.1.26 (|error| < 1.5·10⁻⁷). */
export function erf(x: number): number {
  const s = Math.sign(x);
  const a = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * a);
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a);
  return s * y;
}
/** Standard normal CDF Φ and density φ. */
export const Phi = (x: number) => 0.5 * (1 + erf(x / Math.SQRT2));
export const phi = (x: number) => Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI);
export const sigm = (x: number) => (x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x)));

export type ActInfo = { label: string; f: (x: number) => number; df: (x: number) => number; tex: string; dtex: string; who: string };

/**
 * Activation functions and their derivatives (at a kink the derivative takes the right-hand convention used by
 * deep-learning libraries: ReLU′(0) = 0, step′ = 0 everywhere it exists). GELU here is the exact x·Φ(x); lib/ml/nn.ts
 * trains with the common tanh approximation (they differ by < 10⁻³).
 */
export const ACT_INFO: Record<ActKey, ActInfo> = {
  step: { label: "step", f: (x) => (x > 0 ? 1 : 0), df: () => 0, tex: "\\mathbb{1}[z>0]", dtex: "0", who: "Rosenblatt 1958" },
  sigmoid: { label: "sigmoid", f: sigm, df: (x) => sigm(x) * (1 - sigm(x)), tex: "\\frac{1}{1+e^{-z}}", dtex: "\\sigma(z)(1-\\sigma(z))", who: "Rumelhart et al. 1986" },
  tanh: { label: "tanh", f: Math.tanh, df: (x) => 1 - Math.tanh(x) ** 2, tex: "\\tanh z", dtex: "1-\\tanh^2 z", who: "LeCun et al. 1998" },
  relu: { label: "ReLU", f: ACTIVATIONS.relu.f, df: ACTIVATIONS.relu.df, tex: "\\max(0,z)", dtex: "\\mathbb{1}[z>0]", who: "Nair & Hinton 2010" },
  leaky: { label: "leaky ReLU", f: ACTIVATIONS.leaky.f, df: ACTIVATIONS.leaky.df, tex: "\\max(0.01z,z)", dtex: "1 \\text{ or } 0.01", who: "Maas et al. 2013" },
  elu: { label: "ELU", f: (x) => (x > 0 ? x : Math.expm1(x)), df: (x) => (x > 0 ? 1 : Math.exp(x)), tex: "z \\text{ or } e^{z}-1", dtex: "1 \\text{ or } e^{z}", who: "Clevert et al. 2015" },
  gelu: { label: "GELU", f: (x) => x * Phi(x), df: (x) => Phi(x) + x * phi(x), tex: "z\\,\\Phi(z)", dtex: "\\Phi(z)+z\\,\\varphi(z)", who: "Hendrycks & Gimpel 2016" },
  silu: { label: "SiLU / swish", f: (x) => x * sigm(x), df: (x) => sigm(x) * (1 + x * (1 - sigm(x))), tex: "z\\,\\sigma(z)", dtex: "\\sigma(z)(1+z(1-\\sigma(z)))", who: "Elfwing et al. 2018" },
  softplus: { label: "softplus", f: (x) => (x > 30 ? x : Math.log1p(Math.exp(x))), df: sigm, tex: "\\ln(1+e^{z})", dtex: "\\sigma(z)", who: "Dugas et al. 2001" },
  linear: { label: "none", f: (x) => x, df: () => 1, tex: "z", dtex: "1", who: "" },
};

/** Product of derivatives along a chain of `depth` layers that all sit at pre-activation z (gradient survival). */
export const chainGain = (k: ActKey, z: number, depth: number) => ACT_INFO[k].df(z) ** depth;

/**
 * Dead ReLU units of a 1-input hidden layer (W0[i] = weight of neuron i, b0[i] its bias) over the inputs xs:
 * a unit is dead when its pre-activation w·x + b ≤ 0 for every input, so its gradient is exactly zero on the data.
 */
export function deadUnits(W0: ArrayLike<number>, b0: ArrayLike<number>, xs: readonly number[]): boolean[] {
  return Array.from({ length: b0.length }, (_, i) => xs.every((x) => W0[i] * x + b0[i] <= 0));
}

// ================================================================ universal approximation with ReLUs

/** f(x) = c + Σ aₖ·ReLU(x − kₖ): one hidden layer of ReLUs with unit input weights. */
export type ReluSum = { c: number; a: number[]; knots: number[] };

export const relu = (x: number) => (x > 0 ? x : 0);
export const evalRelu = (m: ReluSum, x: number) => m.a.reduce((s, a, k) => s + a * relu(x - m.knots[k]), m.c);

/**
 * The constructive proof in 1D: n ReLUs reproduce the piecewise-linear interpolant of f at n + 1 equally spaced
 * knots on [lo, hi]. Neuron k turns on at knot k and changes the slope by aₖ = sₖ − sₖ₋₁ (s₋₁ = 0).
 */
export function reluInterp(f: (x: number) => number, n: number, lo = -1, hi = 1): ReluSum {
  const N = Math.max(1, Math.round(n));
  const h = (hi - lo) / N;
  const xs = Array.from({ length: N + 1 }, (_, k) => lo + k * h);
  const ys = xs.map(f);
  const s = Array.from({ length: N }, (_, k) => (ys[k + 1] - ys[k]) / h);
  return { c: ys[0], a: s.map((v, k) => v - (k ? s[k - 1] : 0)), knots: xs.slice(0, N) };
}

/** Contribution of neuron k alone: aₖ·ReLU(x − kₖ). */
export const reluPart = (m: ReluSum, k: number, x: number) => m.a[k] * relu(x - m.knots[k]);

/** A hat ("bump") of height 1 centred at m with half-width h, built from exactly three ReLUs. */
export const hat = (x: number, m: number, h: number) => (relu(x - (m - h)) - 2 * relu(x - m) + relu(x - (m + h))) / h;

/** Largest |f − g| on a fine grid of [lo, hi]. */
export function supError(f: (x: number) => number, g: (x: number) => number, lo = -1, hi = 1, samples = 801) {
  let e = 0;
  for (let i = 0; i < samples; i++) {
    const x = lo + ((hi - lo) * i) / (samples - 1);
    e = Math.max(e, Math.abs(f(x) - g(x)));
  }
  return e;
}

/** Piecewise-linear function through samples ys at equally spaced xs on [lo, hi] (used for a hand-drawn curve). */
export function sampledFn(ys: readonly number[], lo = -1, hi = 1) {
  const n = ys.length;
  return (x: number) => {
    const u = ((x - lo) / (hi - lo)) * (n - 1);
    const i = Math.max(0, Math.min(n - 2, Math.floor(u)));
    const t = Math.max(0, Math.min(1, u - i));
    return ys[i] + (ys[i + 1] - ys[i]) * t;
  };
}

/** Curve presets for the bump builder (values roughly in [−0.9, 0.9] on [−1, 1]). */
export const CURVES: Record<"wave" | "smile" | "step" | "heartbeat" | "zigzag", { label: string; f: (x: number) => number }> = {
  wave: { label: "wave", f: (x) => 0.7 * Math.sin(3 * x) },
  smile: { label: "smile", f: (x) => 1.3 * x * x - 0.6 },
  step: { label: "step", f: (x) => (x > 0.1 ? 0.6 : -0.6) },
  heartbeat: { label: "heartbeat", f: (x) => 0.85 * Math.exp(-40 * (x - 0.1) ** 2) - 0.45 * Math.exp(-60 * (x + 0.15) ** 2) - 0.2 },
  zigzag: { label: "zigzag", f: (x) => { const u = 1.5 * (x + 1); return 0.7 * (1 - 4 * Math.abs(u - Math.floor(u) - 0.5)); } },
};

/** Evaluate a 1-input, 1-output MLP stored as flat layer weights (the trainer snapshot format). */
export function mlp1(W: ArrayLike<number>[], b: ArrayLike<number>[], sizes: number[], acts: ActName[], x: number): number {
  let a: number[] = [x];
  for (let l = 0; l < W.length; l++) {
    const nin = sizes[l];
    const f = ACTIVATIONS[acts[l]].f;
    const out: number[] = [];
    for (let o = 0; o < sizes[l + 1]; o++) {
      let s = b[l][o];
      for (let i = 0; i < nin; i++) s += W[l][o * nin + i] * a[i];
      out.push(f(s));
    }
    a = out;
  }
  return a[0];
}

// ================================================================ space folding (one layer = affine map + squash)

export type Layers = { W: ArrayLike<number>[]; b: ArrayLike<number>[]; sizes: number[]; acts: ActName[] };

const smooth = (t: number) => t * t * (3 - 2 * t);

/**
 * Where a 2D point sits at "time" t of the forward pass through the hidden layers of a net whose hidden layers are
 * all 2 wide. t ∈ [0, H] (H = hidden layers). Within layer l, the first half of [l, l+1] slides the point from h to
 * the affine image W h + b, the second half from there to the squashed f(W h + b). Integer t = a layer's output.
 */
export function foldPoint(net: Layers, p: [number, number], t: number): [number, number] {
  const H = net.W.length - 1;
  const tt = Math.max(0, Math.min(H, t));
  let h: [number, number] = [p[0], p[1]];
  for (let l = 0; l < H; l++) {
    if (tt <= l) break;
    const s = Math.min(1, tt - l);
    const nin = net.sizes[l];
    const w = net.W[l];
    const z: [number, number] = [0, 1].map((o) => net.b[l][o] + w[o * nin] * h[0] + w[o * nin + 1] * h[1]) as [number, number];
    if (s < 0.5) {
      const u = smooth(s * 2);
      return [h[0] + (z[0] - h[0]) * u, h[1] + (z[1] - h[1]) * u];
    }
    const f = ACTIVATIONS[net.acts[l]].f;
    const a: [number, number] = [f(z[0]), f(z[1])];
    if (s < 1) {
      const u = smooth((s - 0.5) * 2);
      return [z[0] + (a[0] - z[0]) * u, z[1] + (a[1] - z[1]) * u];
    }
    h = a;
  }
  return h;
}

/** The output unit's line in the last hidden space: w₀h₀ + w₁h₁ + b = 0 (as a Perc for lineInBox). */
export function outputLine(net: Layers): Perc {
  const L = net.W.length - 1;
  const w = net.W[L];
  return { w: [w[0], w[1]], b: net.b[L][0] };
}

/** Telgarsky's tent map on [0, 1], written with two ReLUs: t(x) = 2·ReLU(x) − 4·ReLU(x − ½). */
export const tent = (x: number) => 2 * relu(x) - 4 * relu(x - 0.5);
/** The tent map composed k times (2ᵏ linear pieces on [0, 1]). */
export function tentPow(x: number, k: number) {
  let v = x;
  for (let i = 0; i < k; i++) v = tent(v);
  return v;
}
/** Number of linear pieces of a function on [0, 1], counted from slope changes on a fine grid. */
export function countPieces(f: (x: number) => number, samples = 4097) {
  let pieces = 1;
  let prev = NaN;
  const h = 1 / (samples - 1);
  for (let i = 0; i < samples - 1; i++) {
    const s = (f((i + 1) * h) - f(i * h)) / h;
    if (Number.isFinite(prev) && Math.abs(s - prev) > 1e-6 * Math.max(1, Math.abs(prev))) pieces++;
    prev = s;
  }
  return pieces;
}

// ================================================================ micrograd-style scalar autodiff

export type GOp = "var" | "const" | "+" | "-" | "*" | "/" | "neg" | "pow" | "tanh" | "relu" | "exp" | "sigmoid" | "log";
export type GNode = { id: number; op: GOp; inputs: number[]; name?: string; c?: number };
export type ExprGraph = { nodes: GNode[]; out: number; vars: string[] };

const FUNCS = new Set(["tanh", "relu", "exp", "sigmoid", "log"]);
const MAX_NODES = 24;

/**
 * Parse an expression like "tanh(w1*x1 + w2*x2 + b)" into a DAG. Grammar: + − (left assoc) < * / < unary − < ^
 * (right assoc, numeric exponent) < calls tanh relu exp sigmoid log, numbers, parentheses, variables [a-z][a-z0-9]*.
 * A variable used twice is ONE node with two out-edges (so its gradient accumulates). Throws Error on bad input.
 */
export function parseExpr(src: string): ExprGraph {
  const toks = src.match(/\d+\.?\d*|\.\d+|[A-Za-z_]\w*|\S/g) ?? [];
  let pos = 0;
  const nodes: GNode[] = [];
  const varIds = new Map<string, number>();
  const add = (n: Omit<GNode, "id">) => {
    if (nodes.length >= MAX_NODES) throw new Error(`Too big: at most ${MAX_NODES} nodes`);
    nodes.push({ ...n, id: nodes.length });
    return nodes.length - 1;
  };
  const peek = () => toks[pos];
  const eat = (t?: string) => {
    const k = toks[pos];
    if (t !== undefined && k !== t) throw new Error(k === undefined ? `Expected "${t}" at the end` : `Expected "${t}" but found "${k}"`);
    pos++;
    return k;
  };
  const expr = (): number => {
    let l = term();
    while (peek() === "+" || peek() === "-") {
      const op = eat() as "+" | "-";
      l = add({ op, inputs: [l, term()] });
    }
    return l;
  };
  const term = (): number => {
    let l = unary();
    while (peek() === "*" || peek() === "/") {
      const op = eat() as "*" | "/";
      l = add({ op, inputs: [l, unary()] });
    }
    return l;
  };
  const unary = (): number => {
    if (peek() === "-") {
      eat();
      return add({ op: "neg", inputs: [unary()] });
    }
    return power();
  };
  const power = (): number => {
    const base = atom();
    if (peek() !== "^") return base;
    eat();
    return add({ op: "pow", inputs: [base], c: numExp() });
  };
  // a numeric exponent, right-associative: 3^2 inside 2^3^2 is 9
  const numExp = (): number => {
    let sign = 1;
    if (peek() === "-") {
      eat();
      sign = -1;
    }
    const t = eat();
    if (t === undefined || !/^[\d.]/.test(t)) throw new Error("Exponents must be numbers, like x^2");
    let e = Number(t);
    if (peek() === "^") {
      eat();
      e = e ** numExp();
    }
    return sign * e;
  };
  const atom = (): number => {
    const t = peek();
    if (t === undefined) throw new Error("The expression ends too early");
    if (t === "(") {
      eat();
      const v = expr();
      eat(")");
      return v;
    }
    if (/^[\d.]/.test(t)) {
      eat();
      return add({ op: "const", inputs: [], c: Number(t) });
    }
    if (/^[A-Za-z_]/.test(t)) {
      eat();
      const name = t.toLowerCase();
      if (FUNCS.has(name)) {
        eat("(");
        const v = expr();
        eat(")");
        return add({ op: name as GOp, inputs: [v] });
      }
      if (!varIds.has(name)) varIds.set(name, add({ op: "var", inputs: [], name }));
      return varIds.get(name)!;
    }
    throw new Error(`Unexpected "${t}"`);
  };
  const out = expr();
  if (pos < toks.length) throw new Error(`Unexpected "${toks[pos]}"`);
  return { nodes, out, vars: [...varIds.keys()] };
}

/** Topological order of the nodes the output depends on (inputs before the nodes that use them). */
export function topoOrder(g: ExprGraph): number[] {
  const seen = new Set<number>();
  const order: number[] = [];
  const visit = (i: number) => {
    if (seen.has(i)) return;
    seen.add(i);
    for (const j of g.nodes[i].inputs) visit(j);
    order.push(i);
  };
  visit(g.out);
  return order;
}

/** Forward pass: the value of every node (NaN for nodes the output does not use). */
export function evalExpr(g: ExprGraph, vals: Record<string, number>): number[] {
  const v = new Array(g.nodes.length).fill(NaN);
  for (const i of topoOrder(g)) {
    const n = g.nodes[i];
    const [a, b] = n.inputs.map((j) => v[j]);
    v[i] = applyOp(n, a, b, vals);
  }
  return v;
}

function applyOp(n: GNode, a: number, b: number, vals: Record<string, number>): number {
  switch (n.op) {
    case "var": return vals[n.name!] ?? 0;
    case "const": return n.c!;
    case "+": return a + b;
    case "-": return a - b;
    case "*": return a * b;
    case "/": return a / b;
    case "neg": return -a;
    case "pow": return a ** n.c!;
    case "tanh": return Math.tanh(a);
    case "relu": return a > 0 ? a : 0;
    case "exp": return Math.exp(a);
    case "sigmoid": return sigm(a);
    case "log": return Math.log(a);
  }
}

/** Local derivatives ∂node/∂input_k for every input k, given the forward values v. */
export function localGrads(n: GNode, v: number[]): number[] {
  const [a, b] = n.inputs.map((j) => v[j]);
  const out = v[n.id];
  switch (n.op) {
    case "+": return [1, 1];
    case "-": return [1, -1];
    case "*": return [b, a];
    case "/": return [1 / b, -a / (b * b)];
    case "neg": return [-1];
    case "pow": return [n.c! * a ** (n.c! - 1)];
    case "tanh": return [1 - out * out];
    case "relu": return [a > 0 ? 1 : 0];
    case "exp": return [out];
    case "sigmoid": return [out * (1 - out)];
    case "log": return [1 / a];
    default: return [];
  }
}

export type Backprop = {
  /** ∂out/∂node for every node */
  grad: number[];
  /** reverse topological order of the op nodes (the order backward visits them) */
  order: number[];
  /** every edge (from input `src` into node `dst`): its local derivative and the gradient it carries back */
  edges: { src: number; dst: number; local: number; carried: number }[];
};

/** Reverse-mode autodiff: seed ∂out/∂out = 1, visit nodes in reverse topological order, ADD grad·local into inputs. */
export function backpropExpr(g: ExprGraph, v: number[]): Backprop {
  const grad = new Array(g.nodes.length).fill(0);
  grad[g.out] = 1;
  const order = topoOrder(g).reverse().filter((i) => g.nodes[i].inputs.length);
  const edges: Backprop["edges"] = [];
  for (const i of order) {
    const n = g.nodes[i];
    const loc = localGrads(n, v);
    n.inputs.forEach((j, k) => {
      const carried = grad[i] * loc[k];
      grad[j] += carried;
      edges.push({ src: j, dst: i, local: loc[k], carried });
    });
  }
  return { grad, order, edges };
}

/** Central-difference ∂out/∂name. */
export function numGradExpr(g: ExprGraph, vals: Record<string, number>, name: string, h = 1e-5) {
  const up = evalExpr(g, { ...vals, [name]: (vals[name] ?? 0) + h })[g.out];
  const dn = evalExpr(g, { ...vals, [name]: (vals[name] ?? 0) - h })[g.out];
  return (up - dn) / (2 * h);
}

/**
 * Column/row layout: an op sits one column right of its deepest input; a leaf sits one column left of its first
 * consumer (so inputs hug the node that uses them). Rows: in order of appearance, then nudged toward consumers.
 */
export function layoutExpr(g: ExprGraph): { col: number[]; row: number[]; cols: number; rows: number } {
  const used = new Set(topoOrder(g));
  const col = new Array(g.nodes.length).fill(0);
  for (const i of topoOrder(g)) {
    const n = g.nodes[i];
    if (n.inputs.length) col[i] = 1 + Math.max(...n.inputs.map((j) => col[j]));
  }
  // leaves: just left of their earliest consumer
  for (const n of g.nodes) {
    if (n.inputs.length || !used.has(n.id)) continue;
    const consumers = g.nodes.filter((m) => used.has(m.id) && m.inputs.includes(n.id)).map((m) => col[m.id]);
    if (consumers.length) col[n.id] = Math.min(...consumers) - 1;
  }
  const cols = Math.max(...[...used].map((i) => col[i])) + 1;
  const row = new Array(g.nodes.length).fill(0);
  // right to left: the output at row 0; inputs take the next free row at or after their consumer's
  const taken: Set<number>[] = Array.from({ length: cols }, () => new Set());
  const place = (i: number, want: number) => {
    let r = Math.max(0, want);
    while (taken[col[i]].has(r)) r++;
    taken[col[i]].add(r);
    row[i] = r;
  };
  const placed = new Set<number>();
  const order = topoOrder(g).reverse();
  for (const i of order) {
    if (!placed.has(i)) {
      place(i, 0);
      placed.add(i);
    }
    g.nodes[i].inputs.forEach((j) => {
      if (placed.has(j)) return;
      placed.add(j);
      place(j, row[i]);
    });
  }
  const rows = Math.max(...[...used].map((i) => row[i])) + 1;
  return { col, row, cols, rows };
}

/** Short symbol for an op node. */
export const opSymbol = (n: GNode) =>
  n.op === "var" ? n.name! : n.op === "const" ? String(n.c) : n.op === "*" ? "×" : n.op === "-" ? "−" : n.op === "neg" ? "−x" : n.op === "pow" ? `^${n.c}` : n.op === "/" ? "÷" : n.op;
