// Pure maths for the probabilistic-model lessons (L10 bayes-net-inference; L11 bayes-nets, hmm, mcmc,
// variational-inference, density-estimation, anomaly-detection). No React, no DOM: every visual in
// components/visuals/ai/prob/ calls these functions, and tests/unit/prob.test.ts checks them.
// All examples (the "late for school" network, the cat HMM, the targets) are written for MathMotion.
import type { Rng } from "@/lib/math/probability";

// =====================================================================================
// Bayesian networks over binary variables
// =====================================================================================

/** One binary node. `cpt[j]` = P(node = 1 | parents in configuration j), where bit k of j is parent k's value. */
export type BNode = { id: string; label: string; parents: number[]; cpt: number[]; x: number; y: number; icon: string };
/** Nodes are stored in topological order (every parent index < child index). */
export type BayesNet = { nodes: BNode[] };
/** Per-node evidence: 1 = observed true, 0 = observed false, null = unknown. */
export type Evidence = (0 | 1 | null)[];

/** "Why is Dot late for school?" — written for MathMotion. Rain makes the bus late and shoes wet; a late bus or
 *  oversleeping makes Dot late; lateness makes the teacher frown. With `loop`, rain also makes oversleeping more
 *  likely (dark mornings), which closes an undirected cycle Rain–Bus–Late–Overslept–Rain. */
export function morningNet(loop = false): BayesNet {
  return {
    nodes: [
      { id: "rain", label: "Rain", parents: [], cpt: [0.3], x: 140, y: 52, icon: "rain" },
      loop
        ? { id: "slept", label: "Overslept", parents: [0], cpt: [0.12, 0.45], x: 400, y: 52, icon: "sleep" }
        : { id: "slept", label: "Overslept", parents: [], cpt: [0.2], x: 400, y: 52, icon: "sleep" },
      { id: "bus", label: "Bus late", parents: [0], cpt: [0.1, 0.6], x: 262, y: 182, icon: "bus" },
      { id: "shoes", label: "Wet shoes", parents: [0], cpt: [0.1, 0.8], x: 64, y: 182, icon: "shoe" },
      { id: "late", label: "Late for school", parents: [2, 1], cpt: [0.05, 0.7, 0.8, 0.95], x: 348, y: 306, icon: "clock" },
      { id: "frown", label: "Teacher frowns", parents: [4], cpt: [0.15, 0.9], x: 150, y: 306, icon: "frown" },
    ],
  };
}

/** "Snow day?" — a hub network written for MathMotion: one hidden cause (school is shut for snow) and six friends
 *  who each text "no school!" (80% if it is true, 10% as a prank if not). The classic case where elimination order
 *  matters: removing the hub first glues every friend into one big table. */
export function snowNet(): BayesNet {
  const names = ["Ana", "Ben", "Cai", "Dee", "Eli", "Fay"];
  return {
    nodes: [
      { id: "snow", label: "Snow day", parents: [], cpt: [0.1], x: 235, y: 165, icon: "snow" },
      ...names.map((nm, k) => {
        const a = -Math.PI / 2 + (k * Math.PI) / 3;
        return { id: nm.toLowerCase(), label: `${nm} texts`, parents: [0], cpt: [0.1, 0.8], x: Math.round(235 + 175 * Math.cos(a)), y: Math.round(165 + 118 * Math.sin(a)), icon: "phone" };
      }),
    ],
  };
}

const parentIndex = (nd: BNode, x: ArrayLike<number>) => {
  let j = 0;
  for (let k = 0; k < nd.parents.length; k++) j |= (x[nd.parents[k]] & 1) << k;
  return j;
};

/** P(x) = Π_i P(x_i | parents_i). */
export function jointProb(net: BayesNet, x: ArrayLike<number>): number {
  let p = 1;
  net.nodes.forEach((nd, i) => {
    const p1 = nd.cpt[parentIndex(nd, x)];
    p *= x[i] ? p1 : 1 - p1;
  });
  return p;
}

/** Exact posteriors by brute-force enumeration of all 2ⁿ worlds. marg[i] = P(X_i = 1 | e); pe = P(e). */
export function exactMarginals(net: BayesNet, ev: Evidence): { marg: number[]; pe: number } {
  const n = net.nodes.length;
  const m = new Array<number>(n).fill(0);
  const x = new Array<number>(n);
  let pe = 0;
  for (let a = 0; a < 1 << n; a++) {
    let ok = true;
    for (let i = 0; i < n; i++) {
      x[i] = (a >> i) & 1;
      if (ev[i] != null && ev[i] !== x[i]) ok = false;
    }
    if (!ok) continue;
    const p = jointProb(net, x);
    pe += p;
    for (let i = 0; i < n; i++) if (x[i]) m[i] += p;
  }
  return { marg: m.map((v) => (pe > 0 ? v / pe : NaN)), pe };
}

// ---------- factors & variable elimination ----------

/** A table over binary variables: t[idx] with bit k of idx = value of vars[k]. */
export type Factor = { vars: number[]; t: number[] };

export function cptFactor(net: BayesNet, i: number): Factor {
  const nd = net.nodes[i];
  const vars = [...nd.parents, i];
  const k = nd.parents.length;
  const t = new Array<number>(1 << (k + 1));
  for (let idx = 0; idx < t.length; idx++) {
    const j = idx & ((1 << k) - 1);
    t[idx] = (idx >> k) & 1 ? nd.cpt[j] : 1 - nd.cpt[j];
  }
  return { vars, t };
}

/** Fix observed variables to their values and drop them from the scope. */
export function restrict(f: Factor, ev: Evidence): Factor {
  const keep = f.vars.filter((v) => ev[v] == null);
  if (keep.length === f.vars.length) return f;
  const t = new Array<number>(1 << keep.length);
  for (let idx = 0; idx < t.length; idx++) {
    let full = 0;
    f.vars.forEach((v, k) => {
      const val = ev[v] != null ? (ev[v] as number) : (idx >> keep.indexOf(v)) & 1;
      full |= val << k;
    });
    t[idx] = f.t[full];
  }
  return { vars: keep, t };
}

export function multiply(a: Factor, b: Factor): Factor {
  const vars = [...a.vars, ...b.vars.filter((v) => !a.vars.includes(v))];
  const ia = a.vars.map((v) => vars.indexOf(v));
  const ib = b.vars.map((v) => vars.indexOf(v));
  const t = new Array<number>(1 << vars.length);
  for (let idx = 0; idx < t.length; idx++) {
    let ja = 0;
    let jb = 0;
    ia.forEach((p, k) => (ja |= ((idx >> p) & 1) << k));
    ib.forEach((p, k) => (jb |= ((idx >> p) & 1) << k));
    t[idx] = a.t[ja] * b.t[jb];
  }
  return { vars, t };
}

export function sumOut(f: Factor, v: number): Factor {
  const p = f.vars.indexOf(v);
  if (p < 0) return f;
  const vars = f.vars.filter((u) => u !== v);
  const t = new Array<number>(1 << vars.length).fill(0);
  for (let idx = 0; idx < f.t.length; idx++) {
    const lo = idx & ((1 << p) - 1);
    const hi = idx >> (p + 1);
    t[lo | (hi << p)] += f.t[idx];
  }
  return { vars, t };
}

export type VEStep = { v: number; joined: number; scope: number[]; size: number; work: number };

/** Eliminate `order` (skipping evidence) from the evidence-reduced CPT factors. Each step multiplies every factor
 *  mentioning v (work = entries of the product table) then sums v out, leaving a factor over `scope`. */
export function eliminate(net: BayesNet, ev: Evidence, order: number[]): { factors: Factor[]; steps: VEStep[] } {
  let factors = net.nodes.map((_, i) => restrict(cptFactor(net, i), ev));
  const steps: VEStep[] = [];
  for (const v of order) {
    if (ev[v] != null) continue;
    const touch = factors.filter((f) => f.vars.includes(v));
    if (!touch.length) continue;
    const prod = touch.reduce(multiply);
    const out = sumOut(prod, v);
    factors = [...factors.filter((f) => !f.vars.includes(v)), out];
    steps.push({ v, joined: touch.length, scope: out.vars, size: out.t.length, work: prod.t.length });
  }
  return { factors, steps };
}

/** P(query = 1 | e) by variable elimination; any variable missing from `order` is eliminated afterwards in index order. */
export function variableElimination(net: BayesNet, query: number, ev: Evidence, order: number[] = []) {
  const rest = net.nodes.map((_, i) => i).filter((i) => i !== query && !order.includes(i));
  const { factors, steps } = eliminate(net, ev, [...order.filter((v) => v !== query), ...rest]);
  const f = factors.reduce(multiply);
  const at = (val: number) => f.t[f.vars.indexOf(query) < 0 ? 0 : val << f.vars.indexOf(query)];
  const z = at(0) + at(1);
  return { p: at(1) / z, pe: z, steps, maxSize: Math.max(1, ...steps.map((s) => s.size)), work: steps.reduce((s, x) => s + x.work, 0) };
}

/** Moral graph of the unobserved variables: parent–child edges plus "married" co-parents. */
export function moralEdges(net: BayesNet, ev: Evidence): [number, number][] {
  const set = new Set<string>();
  const add = (a: number, b: number) => {
    if (a === b || ev[a] != null || ev[b] != null) return;
    set.add(a < b ? `${a},${b}` : `${b},${a}`);
  };
  net.nodes.forEach((nd, i) => {
    const fam = [...nd.parents, i];
    for (let p = 0; p < fam.length; p++) for (let q = p + 1; q < fam.length; q++) add(fam[p], fam[q]);
  });
  return [...set].map((s) => s.split(",").map(Number) as [number, number]);
}

// ---------- belief propagation (sum-product on the factor graph) ----------

/** One factor per node (its CPT family). Message edge e = (factor f, variable v). */
export type BPState = { edges: { f: number; v: number }[]; v2f: number[][]; f2v: number[][] };
/** A message travelling along DAG edge from → to during one round. */
export type BPPulse = { from: number; to: number; size: number };

export function bpInit(net: BayesNet): BPState {
  const edges: { f: number; v: number }[] = [];
  net.nodes.forEach((nd, f) => [...nd.parents, f].forEach((v) => edges.push({ f, v })));
  return { edges, v2f: edges.map(() => [1, 1]), f2v: edges.map(() => [1, 1]) };
}

const norm2 = (m: number[]) => {
  const s = m[0] + m[1];
  return s > 0 ? [m[0] / s, m[1] / s] : [0.5, 0.5];
};
const unary = (ev: Evidence, v: number) => (ev[v] == null ? [1, 1] : ev[v] ? [0, 1] : [1, 0]);

/** One flooding round: all variable→factor messages from the old factor→variable ones, then all factor→variable
 *  messages from the new ones. Returns the new state, the beliefs and the DAG-edge "pulses" whose message moved. */
export function bpRound(net: BayesNet, ev: Evidence, s: BPState): { state: BPState; beliefs: number[]; pulses: BPPulse[]; change: number } {
  const { edges } = s;
  const v2f = edges.map((e, k) => {
    const m = unary(ev, e.v).slice();
    edges.forEach((e2, k2) => {
      if (k2 !== k && e2.v === e.v) {
        m[0] *= s.f2v[k2][0];
        m[1] *= s.f2v[k2][1];
      }
    });
    return norm2(m);
  });
  const fac = net.nodes.map((_, i) => cptFactor(net, i));
  const f2v = edges.map((e) => {
    const F = fac[e.f];
    const pos = F.vars.indexOf(e.v);
    const out = [0, 0];
    for (let idx = 0; idx < F.t.length; idx++) {
      let val = F.t[idx];
      F.vars.forEach((u, q) => {
        if (q === pos) return;
        const k2 = edges.findIndex((x) => x.f === e.f && x.v === u);
        val *= v2f[k2][(idx >> q) & 1];
      });
      out[(idx >> pos) & 1] += val;
    }
    return norm2(out);
  });
  const beliefs = net.nodes.map((_, v) => {
    const m = unary(ev, v).slice();
    edges.forEach((e, k) => {
      if (e.v === v) {
        m[0] *= f2v[k][0];
        m[1] *= f2v[k][1];
      }
    });
    return norm2(m)[1];
  });
  let change = 0;
  const pulses: BPPulse[] = [];
  edges.forEach((e, k) => {
    const dDown = Math.abs(v2f[k][1] - s.v2f[k][1]);
    const dUp = Math.abs(f2v[k][1] - s.f2v[k][1]);
    change = Math.max(change, dDown, dUp);
    if (e.v === e.f) return; // internal to the node
    if (dDown > 0.004) pulses.push({ from: e.v, to: e.f, size: dDown });
    if (dUp > 0.004) pulses.push({ from: e.f, to: e.v, size: dUp });
  });
  return { state: { edges, v2f, f2v }, beliefs, pulses, change };
}

/** Run BP to convergence (or `maxRounds`); returns the beliefs after every round. */
export function beliefPropagation(net: BayesNet, ev: Evidence, maxRounds = 50, tol = 1e-10) {
  let s = bpInit(net);
  const history: number[][] = [];
  for (let r = 0; r < maxRounds; r++) {
    const o = bpRound(net, ev, s);
    s = o.state;
    history.push(o.beliefs);
    if (o.change < tol) break;
  }
  return { beliefs: history[history.length - 1], history, state: s };
}

// ---------- sampling ----------

/** Ancestral (prior) sample: each node drawn after its parents. */
export function priorSample(net: BayesNet, rng: Rng): number[] {
  const x: number[] = [];
  net.nodes.forEach((nd) => x.push(rng.next() < nd.cpt[parentIndex(nd, x)] ? 1 : 0));
  return x;
}

/** Likelihood weighting: evidence nodes are clamped and multiply the weight by their likelihood. */
export function lwSample(net: BayesNet, ev: Evidence, rng: Rng): { x: number[]; w: number } {
  const x: number[] = [];
  let w = 1;
  net.nodes.forEach((nd, i) => {
    const p1 = nd.cpt[parentIndex(nd, x)];
    if (ev[i] != null) {
      x.push(ev[i] as number);
      w *= ev[i] ? p1 : 1 - p1;
    } else x.push(rng.next() < p1 ? 1 : 0);
  });
  return { x, w };
}

/** One Gibbs sweep: resample each unobserved variable from P(x_i | everything else) ∝ joint. Mutates x. */
export function gibbsSweep(net: BayesNet, x: number[], ev: Evidence, rng: Rng): void {
  for (let i = 0; i < x.length; i++) {
    if (ev[i] != null) {
      x[i] = ev[i] as number;
      continue;
    }
    x[i] = 1;
    const p1 = jointProb(net, x);
    x[i] = 0;
    const p0 = jointProb(net, x);
    x[i] = rng.next() * (p0 + p1) < p1 ? 1 : 0;
  }
}

// =====================================================================================
// Hidden Markov models
// =====================================================================================

export type HMM = { states: string[]; symbols: string[]; pi: number[]; A: number[][]; B: number[][] };

/** A cat whose mood you cannot see (sleepy / hungry / playful); each hour you see what it does (nap / meow / zoomies). */
export const CAT_HMM: HMM = {
  states: ["Sleepy", "Hungry", "Playful"],
  symbols: ["nap", "meow", "zoom"],
  pi: [0.5, 0.3, 0.2],
  A: [
    [0.7, 0.2, 0.1],
    [0.2, 0.5, 0.3],
    [0.3, 0.2, 0.5],
  ],
  B: [
    [0.8, 0.15, 0.05],
    [0.1, 0.7, 0.2],
    [0.05, 0.25, 0.7],
  ],
};

/** Blend the transition matrix toward "stay put": A' = s·I + (1 − s)·A. */
export function withStickiness(h: HMM, s: number): HMM {
  return { ...h, A: h.A.map((row, i) => row.map((a, j) => s * (i === j ? 1 : 0) + (1 - s) * a)) };
}

const lg = (p: number) => (p > 0 ? Math.log(p) : -Infinity);

/** Viterbi in log space. logDelta[t][j] = best log-prob of any path ending in j at t; back[t][j] = its predecessor. */
export function viterbi(h: HMM, obs: number[]) {
  const S = h.states.length;
  const logDelta: number[][] = [];
  const back: number[][] = [];
  obs.forEach((o, t) => {
    const row: number[] = [];
    const bk: number[] = [];
    for (let j = 0; j < S; j++) {
      if (t === 0) {
        row.push(lg(h.pi[j]) + lg(h.B[j][o]));
        bk.push(-1);
        continue;
      }
      let best = -Infinity;
      let arg = 0;
      for (let i = 0; i < S; i++) {
        const v = logDelta[t - 1][i] + lg(h.A[i][j]);
        if (v > best) {
          best = v;
          arg = i;
        }
      }
      row.push(best + lg(h.B[j][o]));
      bk.push(arg);
    }
    logDelta.push(row);
    back.push(bk);
  });
  const T = obs.length;
  const path = new Array<number>(T);
  if (!T) return { path, logp: 0, logDelta, back };
  let last = 0;
  for (let j = 1; j < S; j++) if (logDelta[T - 1][j] > logDelta[T - 1][last]) last = j;
  path[T - 1] = last;
  for (let t = T - 1; t > 0; t--) path[t - 1] = back[t][path[t]];
  return { path, logp: logDelta[T - 1][last], logDelta, back };
}

export function pathProb(h: HMM, obs: number[], path: number[]): number {
  let p = 1;
  obs.forEach((o, t) => (p *= (t === 0 ? h.pi[path[0]] : h.A[path[t - 1]][path[t]]) * h.B[path[t]][o]));
  return p;
}

/** Scaled forward pass: alpha[t] = P(z_t | x_1..t) (filtering) and log P(x_1..T). */
export function forward(h: HMM, obs: number[]) {
  const S = h.states.length;
  const alpha: number[][] = [];
  let logLik = 0;
  obs.forEach((o, t) => {
    const a = new Array<number>(S).fill(0);
    for (let j = 0; j < S; j++) {
      const prior = t === 0 ? h.pi[j] : alpha[t - 1].reduce((s, ai, i) => s + ai * h.A[i][j], 0);
      a[j] = prior * h.B[j][o];
    }
    const c = a.reduce((s, v) => s + v, 0);
    logLik += Math.log(c);
    alpha.push(a.map((v) => v / c));
  });
  return { alpha, logLik };
}

/** Forward–backward smoothing: gamma[t][j] = P(z_t = j | x_1..T). */
export function posteriors(h: HMM, obs: number[]): number[][] {
  const S = h.states.length;
  const T = obs.length;
  const { alpha } = forward(h, obs);
  const beta: number[][] = new Array(T);
  if (!T) return [];
  beta[T - 1] = new Array<number>(S).fill(1);
  for (let t = T - 2; t >= 0; t--) {
    const b = new Array<number>(S).fill(0);
    for (let i = 0; i < S; i++) for (let j = 0; j < S; j++) b[i] += h.A[i][j] * h.B[j][obs[t + 1]] * beta[t + 1][j];
    const c = b.reduce((s, v) => s + v, 0);
    beta[t] = b.map((v) => v / c);
  }
  return alpha.map((a, t) => {
    const g = a.map((v, j) => v * beta[t][j]);
    const z = g.reduce((s, v) => s + v, 0);
    return g.map((v) => v / z);
  });
}

/** Enumerate all Sᵀ hidden paths (small T only): the best path, its probability, and P(x) = Σ over paths. */
export function bruteForceHMM(h: HMM, obs: number[]) {
  const S = h.states.length;
  const T = obs.length;
  let best: number[] = [];
  let bestP = -1;
  let total = 0;
  const path = new Array<number>(T).fill(0);
  for (let c = 0; c < S ** T; c++) {
    let r = c;
    for (let t = 0; t < T; t++) {
      path[t] = r % S;
      r = Math.floor(r / S);
    }
    const p = pathProb(h, obs, path);
    total += p;
    if (p > bestP) {
      bestP = p;
      best = path.slice();
    }
  }
  return { best, bestP, total };
}

// =====================================================================================
// MCMC on 2-D targets
// =====================================================================================

export type Target2D = {
  id: string;
  label: string;
  /** unnormalised log density */
  logp: (x: number, y: number) => number;
  grad: (x: number, y: number) => [number, number];
  view: [number, number, number, number];
  start: [number, number];
  /** true mean (for the readout) */
  mean: [number, number];
};

const gauss2 = (x: number, y: number, mx: number, my: number, s: number) => -((x - mx) ** 2 + (y - my) ** 2) / (2 * s * s);
const lse2 = (a: number, b: number) => {
  const m = Math.max(a, b);
  return m === -Infinity ? m : m + Math.log(Math.exp(a - m) + Math.exp(b - m));
};

const HILL_A: [number, number] = [-1.7, -0.8];
const HILL_B: [number, number] = [1.7, 0.9];
const HILL_S = 0.55;
const RHO = 0.95;

export const TARGETS: Record<"hills" | "banana" | "ridge", Target2D> = {
  hills: {
    id: "hills",
    label: "Two hills",
    logp: (x, y) => lse2(gauss2(x, y, ...HILL_A, HILL_S), gauss2(x, y, ...HILL_B, HILL_S)),
    grad: (x, y) => {
      const a = gauss2(x, y, ...HILL_A, HILL_S);
      const b = gauss2(x, y, ...HILL_B, HILL_S);
      const l = lse2(a, b);
      const wa = Math.exp(a - l);
      const wb = Math.exp(b - l);
      const s2 = HILL_S * HILL_S;
      return [(-wa * (x - HILL_A[0]) - wb * (x - HILL_B[0])) / s2, (-wa * (y - HILL_A[1]) - wb * (y - HILL_B[1])) / s2];
    },
    view: [-4, 4, -3, 3],
    start: [-1.7, -0.8],
    mean: [0, 0.05],
  },
  banana: {
    id: "banana",
    label: "Banana",
    // x ~ N(0, 1.4²), y | x ~ N(0.35x² − 1.6, 0.35²)
    logp: (x, y) => -(x * x) / (2 * 1.96) - (y - 0.35 * x * x + 1.6) ** 2 / (2 * 0.1225),
    grad: (x, y) => {
      const r = y - 0.35 * x * x + 1.6;
      return [-x / 1.96 + (r * 0.7 * x) / 0.1225, -r / 0.1225];
    },
    view: [-4, 4, -3, 3],
    start: [0, -1.6],
    mean: [0, 0.35 * 1.96 - 1.6],
  },
  ridge: {
    id: "ridge",
    label: "Narrow ridge",
    // N(0, Σ) with Σ = [[1.4², ρ·1.4·1], [ρ·1.4·1, 1]], ρ = 0.95
    logp: (x, y) => {
      const u = x / 1.4;
      return -(u * u - 2 * RHO * u * y + y * y) / (2 * (1 - RHO * RHO));
    },
    grad: (x, y) => {
      const u = x / 1.4;
      const k = 1 - RHO * RHO;
      return [-(u - RHO * y) / (k * 1.4), -(y - RHO * u) / k];
    },
    view: [-4, 4, -3, 3],
    start: [-2.5, 2],
    mean: [0, 0],
  },
};

export type MHMove = { from: [number, number]; to: [number, number]; accepted: boolean; path?: [number, number][] };

/** Random-walk Metropolis: propose x' = x + σ·N(0, I), accept with prob min(1, p(x')/p(x)). */
export function mhStep(T: Target2D, x: [number, number], sigma: number, rng: Rng): MHMove {
  const to: [number, number] = [x[0] + sigma * rng.normal(), x[1] + sigma * rng.normal()];
  const a = T.logp(to[0], to[1]) - T.logp(x[0], x[1]);
  const accepted = Math.log(rng.next()) < a;
  return { from: x, to, accepted };
}

/** Leapfrog integration of H(q, p) = −log p(q) + |p|²/2; returns every position visited. */
export function leapfrog(T: Target2D, q0: [number, number], p0: [number, number], eps: number, L: number) {
  let q: [number, number] = [...q0];
  let p: [number, number] = [...p0];
  const path: [number, number][] = [q];
  let g = T.grad(q[0], q[1]);
  for (let l = 0; l < L; l++) {
    p = [p[0] + (eps / 2) * g[0], p[1] + (eps / 2) * g[1]];
    q = [q[0] + eps * p[0], q[1] + eps * p[1]];
    g = T.grad(q[0], q[1]);
    p = [p[0] + (eps / 2) * g[0], p[1] + (eps / 2) * g[1]];
    path.push(q);
  }
  return { q, p, path };
}

export const hamiltonian = (T: Target2D, q: [number, number], p: [number, number]) => -T.logp(q[0], q[1]) + (p[0] * p[0] + p[1] * p[1]) / 2;

/** Hamiltonian Monte Carlo: flick a random momentum, glide L leapfrog steps, accept with min(1, e^{H₀−H₁}). */
export function hmcStep(T: Target2D, x: [number, number], eps: number, L: number, rng: Rng): MHMove {
  const p0: [number, number] = [rng.normal(), rng.normal()];
  const { q, p, path } = leapfrog(T, x, p0, eps, L);
  const dH = hamiltonian(T, x, p0) - hamiltonian(T, q, p);
  const accepted = Number.isFinite(dH) && Math.log(rng.next()) < dH;
  return { from: x, to: q, accepted, path };
}

/** Metropolis transition matrix for a discrete target π and symmetric proposal Q (rows sum to 1). */
export function mhMatrix(pi: number[], Q: number[][]): number[][] {
  return pi.map((pa, i) => {
    const row = pi.map((pb, j) => (i === j ? 0 : Q[i][j] * Math.min(1, pb / pa)));
    row[i] = 1 - row.reduce((s, v) => s + v, 0);
    return row;
  });
}

// =====================================================================================
// Variational inference: fit a Gaussian q to a 1-D mixture p
// =====================================================================================

export type Mix1D = { w: number[]; mu: number[]; s: number[] };
const LOG_SQRT_2PI = 0.5 * Math.log(2 * Math.PI);
const logNormal = (x: number, mu: number, s: number) => -((x - mu) ** 2) / (2 * s * s) - Math.log(s) - LOG_SQRT_2PI;

export function mixLogPdf(m: Mix1D, x: number): number {
  let mx = -Infinity;
  const terms = m.w.map((w, k) => Math.log(w) + logNormal(x, m.mu[k], m.s[k]));
  for (const t of terms) mx = Math.max(mx, t);
  return mx + Math.log(terms.reduce((s, t) => s + Math.exp(t - mx), 0));
}
export const mixPdf = (m: Mix1D, x: number) => Math.exp(mixLogPdf(m, x));
export const gaussPdf = (x: number, mu: number, s: number) => Math.exp(logNormal(x, mu, s));

/** Two equal bumps at ±gap/2 with width 0.6 (the lesson's bimodal "p"). */
export const twoBumps = (gap: number, wLeft = 0.5): Mix1D => ({ w: [wLeft, 1 - wLeft], mu: [-gap / 2, gap / 2], s: [0.6, 0.6] });

const GRID_LO = -12;
const GRID_HI = 12;
const GRID_N = 2400;

/** KL(p ‖ q) — "forward", inclusive: q must cover everywhere p has mass. Trapezoid rule on [−12, 12]. */
export function klForward(m: Mix1D, mu: number, s: number): number {
  const h = (GRID_HI - GRID_LO) / GRID_N;
  let sum = 0;
  for (let i = 0; i <= GRID_N; i++) {
    const x = GRID_LO + i * h;
    const lp = mixLogPdf(m, x);
    const p = Math.exp(lp);
    if (p > 0) sum += (i === 0 || i === GRID_N ? 0.5 : 1) * p * (lp - logNormal(x, mu, s));
  }
  return sum * h;
}

/** KL(q ‖ p) — "reverse", exclusive: q is punished for putting mass where p has none. */
export function klReverse(m: Mix1D, mu: number, s: number): number {
  const h = (GRID_HI - GRID_LO) / GRID_N;
  let sum = 0;
  for (let i = 0; i <= GRID_N; i++) {
    const x = GRID_LO + i * h;
    const lq = logNormal(x, mu, s);
    const q = Math.exp(lq);
    if (q > 0) sum += (i === 0 || i === GRID_N ? 0.5 : 1) * q * (lq - mixLogPdf(m, x));
  }
  return sum * h;
}

/** Closed form KL(N(μ₁, s₁²) ‖ N(μ₂, s₂²)). */
export const gaussKL = (mu1: number, s1: number, mu2: number, s2: number) => Math.log(s2 / s1) + (s1 * s1 + (mu1 - mu2) ** 2) / (2 * s2 * s2) - 0.5;

/** Mean and sd of the mixture: the exact minimiser of forward KL over Gaussians (moment matching). */
export function momentMatch(m: Mix1D): [number, number] {
  const mean = m.w.reduce((s, w, k) => s + w * m.mu[k], 0);
  const second = m.w.reduce((s, w, k) => s + w * (m.s[k] ** 2 + m.mu[k] ** 2), 0);
  return [mean, Math.sqrt(second - mean * mean)];
}

export type KLKind = "forward" | "reverse";
export const klOf = (kind: KLKind, m: Mix1D, mu: number, s: number) => (kind === "forward" ? klForward(m, mu, s) : klReverse(m, mu, s));

/** One gradient step on (μ, log s), gradient by central differences, step capped at 0.5 per coordinate. */
export function fitStep(m: Mix1D, kind: KLKind, mu: number, s: number, lr = 0.15): [number, number] {
  const e = 1e-4;
  const ls = Math.log(s);
  const f = (a: number, b: number) => klOf(kind, m, a, Math.exp(b));
  const gMu = (f(mu + e, ls) - f(mu - e, ls)) / (2 * e);
  const gLs = (f(mu, ls + e) - f(mu, ls - e)) / (2 * e);
  const cap = (v: number) => Math.max(-0.5, Math.min(0.5, v));
  const nls = Math.max(Math.log(0.15), Math.min(Math.log(6), ls - cap(lr * gLs)));
  return [Math.max(-6, Math.min(6, mu - cap(lr * gMu))), Math.exp(nls)];
}

export function fitQ(m: Mix1D, kind: KLKind, mu0: number, s0: number, steps = 300, lr = 0.15): [number, number] {
  let mu = mu0;
  let s = s0;
  for (let i = 0; i < steps; i++) [mu, s] = fitStep(m, kind, mu, s, lr);
  return [mu, s];
}

// =====================================================================================
// Kernel density estimation
// =====================================================================================

export type KernelName = "gauss" | "epan" | "box";

/** Standardised kernels: each integrates to 1 and has unit "width" scale. */
export function kernel(k: KernelName, u: number): number {
  if (k === "gauss") return Math.exp(-0.5 * u * u) / Math.sqrt(2 * Math.PI);
  if (k === "epan") return Math.abs(u) <= 1 ? 0.75 * (1 - u * u) : 0;
  return Math.abs(u) <= 1 ? 0.5 : 0;
}

/** f̂_h(x) = (1 / nh) Σ K((x − xᵢ) / h). */
export function kdeAt(xs: readonly number[], h: number, k: KernelName, x: number): number {
  if (!xs.length) return 0;
  let s = 0;
  for (const xi of xs) s += kernel(k, (x - xi) / h);
  return s / (xs.length * h);
}

function quantile(sorted: number[], q: number) {
  const pos = (sorted.length - 1) * q;
  const lo = Math.floor(pos);
  return sorted[lo] + (sorted[Math.min(lo + 1, sorted.length - 1)] - sorted[lo]) * (pos - lo);
}

/** Silverman's rule of thumb: h = 0.9 · min(sd, IQR / 1.34) · n^(−1/5). */
export function silverman(xs: readonly number[]): number {
  const n = xs.length;
  if (n < 2) return 1;
  const mean = xs.reduce((a, b) => a + b, 0) / n;
  const sd = Math.sqrt(xs.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1));
  const s = [...xs].sort((a, b) => a - b);
  const iqr = quantile(s, 0.75) - quantile(s, 0.25);
  const spread = iqr > 0 ? Math.min(sd, iqr / 1.34) : sd;
  return 0.9 * spread * n ** -0.2;
}

/** Leave-one-out log-likelihood (mean over points): score each point with the KDE built from the others. */
export function looLogLik(xs: readonly number[], h: number, k: KernelName): number {
  const n = xs.length;
  if (n < 2) return NaN;
  let total = 0;
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let j = 0; j < n; j++) if (j !== i) s += kernel(k, (xs[i] - xs[j]) / h);
    total += Math.log(Math.max(s / ((n - 1) * h), 1e-12));
  }
  return total / n;
}

// =====================================================================================
// Isolation forest
// =====================================================================================

export type Pt = [number, number];
export type ITree = { leaf: true; size: number; depth: number } | { leaf: false; dim: 0 | 1; v: number; left: ITree; right: ITree };

const EULER_GAMMA = 0.5772156649015329;
/** c(n): the average unsuccessful-search depth in a random binary search tree of n points (normalises path length). */
export function cFactor(n: number): number {
  if (n <= 1) return 0;
  if (n === 2) return 1;
  return 2 * (Math.log(n - 1) + EULER_GAMMA) - (2 * (n - 1)) / n;
}

/** Pick a random cut for the points `ids`: a random axis with spread, then a uniform value inside that spread. */
function randomCut(pts: readonly Pt[], ids: number[], rng: Rng): { dim: 0 | 1; v: number } | null {
  const ext = [0, 1].map((d) => {
    let lo = Infinity;
    let hi = -Infinity;
    for (const i of ids) {
      lo = Math.min(lo, pts[i][d]);
      hi = Math.max(hi, pts[i][d]);
    }
    return [lo, hi];
  });
  const ok = [0, 1].filter((d) => ext[d][1] > ext[d][0]) as (0 | 1)[];
  if (!ok.length) return null;
  const dim = ok.length === 2 ? (rng.next() < 0.5 ? 0 : 1) : ok[0];
  return { dim, v: ext[dim][0] + rng.next() * (ext[dim][1] - ext[dim][0]) };
}

export function buildITree(pts: readonly Pt[], ids: number[], rng: Rng, limit: number, depth = 0): ITree {
  if (ids.length <= 1 || depth >= limit) return { leaf: true, size: ids.length, depth };
  const cut = randomCut(pts, ids, rng);
  if (!cut) return { leaf: true, size: ids.length, depth };
  const L = ids.filter((i) => pts[i][cut.dim] < cut.v);
  const R = ids.filter((i) => pts[i][cut.dim] >= cut.v);
  return { leaf: false, dim: cut.dim, v: cut.v, left: buildITree(pts, L, rng, limit, depth + 1), right: buildITree(pts, R, rng, limit, depth + 1) };
}

/** h(x): edges from the root to x's leaf, plus c(leaf size) for points the tree stopped splitting. */
export function pathLength(t: ITree, x: Pt, depth = 0): number {
  if (t.leaf) return depth + cFactor(t.size);
  return pathLength(x[t.dim] < t.v ? t.left : t.right, x, depth + 1);
}

export type IForest = { trees: ITree[]; psi: number };

/** Liu, Ting & Zhou (2008): `nTrees` trees, each on a random subsample of ψ points, depth limit ⌈log₂ ψ⌉. */
export function isolationForest(pts: readonly Pt[], rng: Rng, nTrees = 100, psi = 64): IForest {
  const n = pts.length;
  const m = Math.min(psi, n);
  const limit = Math.ceil(Math.log2(Math.max(2, m)));
  const trees: ITree[] = [];
  for (let k = 0; k < nTrees; k++) {
    const idx = Array.from({ length: n }, (_, i) => i);
    for (let i = 0; i < m; i++) {
      const j = i + Math.floor(rng.next() * (n - i));
      [idx[i], idx[j]] = [idx[j], idx[i]];
    }
    trees.push(buildITree(pts, idx.slice(0, m), rng, limit));
  }
  return { trees, psi: m };
}

export const meanPath = (f: IForest, x: Pt) => f.trees.reduce((s, t) => s + pathLength(t, x), 0) / f.trees.length;
/** s(x) = 2^(−E[h(x)] / c(ψ)): near 1 → anomaly, ≲ 0.5 → normal. */
export const anomalyScore = (f: IForest, x: Pt) => 2 ** (-meanPath(f, x) / cFactor(f.psi));

export type Cut = { dim: 0 | 1; v: number; cell: [number, number, number, number]; left: number };

/** The cuts one random isolation tree makes on the way to point `target`, until it sits alone. Each cut lies inside
 *  the current cell [x0, x1, y0, y1]; `left` = points still sharing target's cell afterwards. */
export function isolationCuts(pts: readonly Pt[], target: number, rng: Rng, box: [number, number, number, number], maxCuts = 60): Cut[] {
  let ids = pts.map((_, i) => i);
  const cell: [number, number, number, number] = [...box];
  const cuts: Cut[] = [];
  while (ids.length > 1 && cuts.length < maxCuts) {
    const c = randomCut(pts, ids, rng);
    if (!c) break;
    const before: [number, number, number, number] = [...cell];
    const goLeft = pts[target][c.dim] < c.v;
    ids = ids.filter((i) => pts[i][c.dim] < c.v === goLeft);
    if (c.dim === 0) {
      if (goLeft) cell[1] = c.v;
      else cell[0] = c.v;
    } else if (goLeft) cell[3] = c.v;
    else cell[2] = c.v;
    cuts.push({ dim: c.dim, v: c.v, cell: before, left: ids.length });
  }
  return cuts;
}

/** A seeded blob of "normal" 2-D points: two soft clusters (the friends who stand together). */
export function normalCloud(rng: Rng, n = 60): Pt[] {
  const out: Pt[] = [];
  for (let i = 0; i < n; i++) {
    const c = i % 3 === 0 ? [1.2, 1.0] : [-0.6, -0.4];
    const s = i % 3 === 0 ? 0.45 : 0.6;
    out.push([c[0] + s * rng.normal(), c[1] + s * rng.normal()]);
  }
  return out;
}
