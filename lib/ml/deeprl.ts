// lib/ml/deeprl.ts — the math behind the L15 deep-RL / safety visuals (package k-rl2). Pure, seeded, no DOM.
//  1. Beam balance + DQN (Mnih et al. 2015): a tiny continuous task, an MLP Q-network, replay buffer, target network.
//  2. REINFORCE (Williams 1992) with a tabular softmax policy on a gridworld, plus exact V^π and the exact policy
//     gradient (policy-gradient theorem) to check the Monte-Carlo estimates against.
//  3. PPO (Schulman et al. 2017): the clipped surrogate on a one-step "throw" task with a Gaussian policy.
//  4. Exploration: random walk vs count bonus vs forward-model curiosity (Pathak et al. 2017), and the noisy TV.
//  5. Matrix games: softmax policy gradient, optimistic hedge and fictitious play in self-play; exploitability.
//  6. Reward hacking (Amodei et al. 2016; Krakovna et al.): a race track whose proxy reward can be gamed.
import { applyUpdate, backward, cloneNet, createNet, forward, makeOptimizer, makeRng, randn, zeroGrads, type Net, type OptState, type Rng } from "./nn";
import { envStep, liveStates, type MDP } from "./rl";

const clamp = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, x));

// ================================================================ 1. beam balance + DQN

/**
 * Ball on a tilting beam. State (x, v): position in [−1, 1] and velocity. The top of the beam is a little hump, so
 * the ball drifts away from the centre on its own (ẍ = k·x, unstable), and tilting pushes it (± push). Euler step dt,
 * small Gaussian wind. Reward 0 per tick, −1 when the ball rolls off (|x| > 1, terminal). Episodes are cut at
 * `maxSteps`; that cut is a time limit, not a failure, so learners keep bootstrapping through it.
 */
export type BeamConfig = { dt: number; push: number; unstable: number; wind: number; maxSteps: number };
export const BEAM: BeamConfig = { dt: 0.05, push: 2, unstable: 1.2, wind: 0.08, maxSteps: 200 };
/** Actions: tilt left (push −), stay level, tilt right (push +). */
export const BEAM_ACTIONS = [-1, 0, 1] as const;

export type BeamState = { x: number; v: number };
export function beamReset(rng: Rng): BeamState {
  return { x: (rng() - 0.5) * 1.2, v: (rng() - 0.5) * 1.2 };
}
export function beamStep(s: BeamState, a: number, rng: Rng, cfg: BeamConfig = BEAM): { s: BeamState; r: number; done: boolean } {
  const acc = cfg.unstable * s.x + cfg.push * BEAM_ACTIONS[a];
  const v = s.v + acc * cfg.dt + cfg.wind * Math.sqrt(cfg.dt) * randn(rng);
  const x = s.x + v * cfg.dt;
  const done = Math.abs(x) > 1;
  return { s: { x, v }, r: done ? -1 : 0, done };
}
/** Network input features for a state (velocity scaled to about the same range as x). */
export const beamFeatures = (x: number, v: number) => [x, v * 0.5];

export type DQNOptions = {
  hidden?: number[];
  lr?: number;
  gamma?: number;
  batch?: number;
  /** replay buffer capacity */
  capacity?: number;
  /** copy the online net into the target net every this many updates */
  targetEvery?: number;
  /** false → learn from the newest transition only (online Q-learning with a network) */
  replay?: boolean;
  /** false → bootstrap from the online net itself (no frozen target) */
  target?: boolean;
  epsStart?: number;
  epsEnd?: number;
  /** steps over which ε decays linearly */
  epsDecay?: number;
  /** steps of pure random play before learning starts */
  warmup?: number;
  seed?: number;
  cfg?: BeamConfig;
};

/**
 * DQN on the beam: ε-greedy behaviour, a ring-buffer replay memory, mini-batch updates of the TD target
 * y = r + γ·max_a' Q_target(s', a') (y = r at a terminal), Huber loss (the TD error is clipped to [−1, 1], which is
 * the gradient of the Huber loss), Adam. Learning starts after `warmup` steps.
 */
export class DQNAgent {
  readonly o: Required<Omit<DQNOptions, "cfg">> & { cfg: BeamConfig };
  net: Net;
  tgt: Net;
  opt: OptState;
  rng: Rng;
  // replay memory, struct-of-arrays: x, v, a, r, x2, v2, done
  buf: Float32Array;
  size = 0;
  ptr = 0;
  s: BeamState;
  steps = 0;
  updates = 0;
  episodes = 0;
  epSteps = 0;
  /** steps survived per finished episode */
  lengths: number[] = [];
  lastLoss = 0;
  lastBatch: number[] = [];
  constructor(opts: DQNOptions = {}) {
    this.o = {
      hidden: [24, 24], lr: 0.003, gamma: 0.97, batch: 32, capacity: 6000, targetEvery: 150, replay: true, target: true,
      epsStart: 1, epsEnd: 0.05, epsDecay: 4000, warmup: 300, seed: 1, ...opts, cfg: opts.cfg ?? BEAM,
    };
    this.net = createNet({ inputs: 2, hidden: this.o.hidden, outputs: 3, activation: "relu", output: "linear", seed: this.o.seed });
    this.tgt = cloneNet(this.net);
    this.opt = makeOptimizer({ kind: "adam", lr: this.o.lr });
    this.rng = makeRng(this.o.seed * 7919 + 13);
    this.buf = new Float32Array(this.o.capacity * 7);
    this.s = beamReset(this.rng);
  }
  get epsilon() {
    const t = Math.min(1, this.steps / this.o.epsDecay);
    return this.o.epsStart + (this.o.epsEnd - this.o.epsStart) * t;
  }
  q(x: number, v: number, net: Net = this.net): Float32Array {
    return forward(net, beamFeatures(x, v)).a[net.W.length];
  }
  greedy(x: number, v: number) {
    const q = this.q(x, v);
    let b = 0;
    for (let a = 1; a < 3; a++) if (q[a] > q[b]) b = a;
    return b;
  }
  act(s: BeamState) {
    return this.rng() < this.epsilon ? Math.floor(this.rng() * 3) : this.greedy(s.x, s.v);
  }
  remember(s: BeamState, a: number, r: number, s2: BeamState, done: boolean) {
    const k = this.ptr * 7;
    this.buf.set([s.x, s.v, a, r, s2.x, s2.v, done ? 1 : 0], k);
    this.ptr = (this.ptr + 1) % this.o.capacity;
    this.size = Math.min(this.size + 1, this.o.capacity);
  }
  /** One gradient step on a batch of stored transitions (indices into the buffer). Returns the mean Huber loss. */
  learn(idx: number[]): number {
    const g = zeroGrads(this.net);
    const boot = this.o.target ? this.tgt : this.net;
    let loss = 0;
    for (const i of idx) {
      const k = i * 7;
      const [x, v, a, r, x2, v2, d] = [this.buf[k], this.buf[k + 1], this.buf[k + 2], this.buf[k + 3], this.buf[k + 4], this.buf[k + 5], this.buf[k + 6]];
      const c = forward(this.net, beamFeatures(x, v));
      const qs = c.a[this.net.W.length];
      let y = r;
      if (!d) {
        const q2 = this.q(x2, v2, boot);
        y += this.o.gamma * Math.max(q2[0], q2[1], q2[2]);
      }
      const err = y - qs[a];
      const clipped = clamp(err, -1, 1);
      loss += Math.abs(err) <= 1 ? 0.5 * err * err : Math.abs(err) - 0.5;
      const t = Float32Array.from(qs);
      t[a] = qs[a] + clipped; // MSE gradient on slot a = −clipped TD error (Huber); other slots get zero gradient
      backward(this.net, c, t, "mse", g);
    }
    const sc = 1 / idx.length;
    for (const arr of [...g.W, ...g.b]) for (let j = 0; j < arr.length; j++) arr[j] *= sc;
    applyUpdate(this.net, g, this.opt);
    this.updates++;
    if (this.o.target && this.updates % this.o.targetEvery === 0) this.tgt = cloneNet(this.net);
    return loss * sc;
  }
  /** Interact once, store, and (after warm-up) learn once. */
  step() {
    const s = this.s;
    const a = this.act(s);
    const out = beamStep(s, a, this.rng, this.o.cfg);
    this.remember(s, a, out.r, out.s, out.done);
    this.steps++;
    this.epSteps++;
    if (this.steps > this.o.warmup) {
      let idx: number[];
      if (this.o.replay) {
        const n = Math.min(this.o.batch, this.size);
        idx = Array.from({ length: n }, () => Math.floor(this.rng() * this.size));
      } else idx = [(this.ptr - 1 + this.o.capacity) % this.o.capacity];
      this.lastBatch = idx;
      this.lastLoss = this.learn(idx);
    }
    const end = out.done || this.epSteps >= this.o.cfg.maxSteps;
    if (end) {
      this.lengths.push(this.epSteps);
      this.episodes++;
      this.epSteps = 0;
      this.s = beamReset(this.rng);
    } else this.s = out.s;
    return { a, r: out.r, done: out.done, end };
  }
  /** Mean of the last k episode lengths (steps balanced). */
  recentLength(k = 10) {
    const xs = this.lengths.slice(-k);
    return xs.length ? xs.reduce((s, v) => s + v, 0) / xs.length : 0;
  }
  /** Transition i of the buffer as (x, v, action). */
  stored(i: number): [number, number, number] {
    const k = i * 7;
    return [this.buf[k], this.buf[k + 1], this.buf[k + 2]];
  }
}

/**
 * Evaluate the Q-network on an n×n grid over x ∈ [−1, 1] (left → right) and v ∈ [vMax, −vMax] (top → bottom).
 * Returns V = max_a Q and the greedy action per cell (row-major, top row first).
 */
export function beamQGrid(net: Net, n: number, vMax = 2): { V: Float32Array; act: Uint8Array } {
  const V = new Float32Array(n * n);
  const act = new Uint8Array(n * n);
  for (let j = 0; j < n; j++)
    for (let i = 0; i < n; i++) {
      const x = -1 + (2 * (i + 0.5)) / n;
      const v = vMax - (2 * vMax * (j + 0.5)) / n;
      const q = forward(net, beamFeatures(x, v)).a[net.W.length];
      let b = 0;
      for (let a = 1; a < 3; a++) if (q[a] > q[b]) b = a;
      V[j * n + i] = q[b];
      act[j * n + i] = b;
    }
  return { V, act };
}

/** Steps a fixed policy keeps the ball on the beam, averaged over `episodes` seeded starts. */
export function beamEvaluate(policy: (s: BeamState) => number, episodes = 20, seed = 99, cfg: BeamConfig = BEAM): number {
  const rng = makeRng(seed);
  let total = 0;
  for (let e = 0; e < episodes; e++) {
    let s = beamReset(rng);
    let t = 0;
    for (; t < cfg.maxSteps; t++) {
      const o = beamStep(s, policy(s), rng, cfg);
      if (o.done) break;
      s = o.s;
    }
    total += t;
  }
  return total / episodes;
}

// ================================================================ 2. REINFORCE on a gridworld

/** π(·|s) for a tabular softmax policy with logits θ[s·4 + a]. */
export function policyProbs(theta: ArrayLike<number>, s: number): number[] {
  const z = [theta[s * 4], theta[s * 4 + 1], theta[s * 4 + 2], theta[s * 4 + 3]];
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const t = e[0] + e[1] + e[2] + e[3];
  return e.map((v) => v / t);
}
function sampleFrom(p: number[], rng: Rng) {
  let u = rng();
  for (let i = 0; i < p.length; i++) if ((u -= p[i]) <= 0) return i;
  return p.length - 1;
}

export type Episode = { states: number[]; actions: number[]; rewards: number[]; /** discounted return from t */ G: number[]; /** discounted return from the start */ ret: number; reached: boolean };
export function sampleEpisode(m: MDP, theta: ArrayLike<number>, rng: Rng, gamma = 0.95, maxSteps = 200): Episode {
  const states: number[] = [];
  const actions: number[] = [];
  const rewards: number[] = [];
  let s = m.start;
  let reached = false;
  for (let t = 0; t < maxSteps; t++) {
    const a = sampleFrom(policyProbs(theta, s), rng);
    const o = envStep(m, s, a, rng);
    states.push(s);
    actions.push(a);
    rewards.push(o.r);
    if (o.done) {
      reached = m.cells[o.s] === "G";
      break;
    }
    s = o.s;
  }
  const G = new Array<number>(rewards.length);
  let acc = 0;
  for (let t = rewards.length - 1; t >= 0; t--) G[t] = acc = rewards[t] + gamma * acc;
  return { states, actions, rewards, G, ret: G[0] ?? 0, reached };
}

/**
 * The REINFORCE estimate of ∇_θ J from one episode: Σ_t γ^t (G_t − b(s_t)) ∇_θ log π(a_t|s_t), where for a softmax
 * ∂ log π(a|s) / ∂θ[s, a'] = 1[a' = a] − π(a'|s). `baseline` = per-state b(s) (omit for none).
 */
export function reinforceGrad(ep: Episode, theta: ArrayLike<number>, gamma = 0.95, baseline?: ArrayLike<number>, out = new Float64Array(theta.length)): Float64Array {
  let disc = 1;
  for (let t = 0; t < ep.states.length; t++) {
    const s = ep.states[t];
    const p = policyProbs(theta, s);
    const w = disc * (ep.G[t] - (baseline ? baseline[s] : 0));
    for (let a = 0; a < 4; a++) out[s * 4 + a] += w * ((a === ep.actions[t] ? 1 : 0) - p[a]);
    disc *= gamma;
  }
  return out;
}

/** Exact V^π of the stochastic softmax policy (iterative policy evaluation). */
export function policyValue(m: MDP, theta: ArrayLike<number>, gamma = 0.95, tol = 1e-12, maxSweeps = 20000): Float64Array {
  const live = liveStates(m);
  const P = live.map((s) => policyProbs(theta, s));
  let V = new Float64Array(m.cells.length);
  for (let k = 0; k < maxSweeps; k++) {
    const nV = new Float64Array(m.cells.length);
    let d = 0;
    live.forEach((s, i) => {
      let v = 0;
      for (let a = 0; a < 4; a++) for (const o of m.T[s][a]) v += P[i][a] * o.p * (o.r + (o.done ? 0 : gamma * V[o.s]));
      nV[s] = v;
      d = Math.max(d, Math.abs(v - V[s]));
    });
    V = nV;
    if (d < tol) break;
  }
  return V;
}

/**
 * The exact policy gradient of J(θ) = V^π(start) (policy-gradient theorem, Sutton et al. 2000):
 * ∇J = Σ_s d_γ(s) Σ_a π(a|s) Q^π(s,a) ∇ log π(a|s), with d_γ(s) = Σ_t γ^t P(s_t = s) the discounted visitation.
 */
export function exactPolicyGradient(m: MDP, theta: ArrayLike<number>, gamma = 0.95): Float64Array {
  const V = policyValue(m, theta, gamma);
  const live = liveStates(m);
  const n = m.cells.length;
  // discounted occupancy
  const d = new Float64Array(n);
  let cur = new Float64Array(n);
  cur[m.start] = 1;
  for (let t = 0; t < 5000; t++) {
    let mass = 0;
    const nxt = new Float64Array(n);
    for (const s of live) {
      if (!cur[s]) continue;
      d[s] += cur[s];
      const p = policyProbs(theta, s);
      for (let a = 0; a < 4; a++) for (const o of m.T[s][a]) if (!o.done) nxt[o.s] += gamma * cur[s] * p[a] * o.p;
    }
    for (let s = 0; s < n; s++) mass += nxt[s];
    cur = nxt;
    if (mass < 1e-14) break;
  }
  const g = new Float64Array(theta.length);
  for (const s of live) {
    const p = policyProbs(theta, s);
    const Q = [0, 1, 2, 3].map((a) => m.T[s][a].reduce((acc, o) => acc + o.p * (o.r + (o.done ? 0 : gamma * V[o.s])), 0));
    const qbar = p.reduce((acc, pa, a) => acc + pa * Q[a], 0);
    // Σ_a π Q (1[a'=a] − π(a')) = π(a') (Q(a') − Σ_a π Q)
    for (let a = 0; a < 4; a++) g[s * 4 + a] = d[s] * p[a] * (Q[a] - qbar);
  }
  return g;
}

/** A REINFORCE learner: one episode → one gradient-ascent step θ += α ĝ. Optional learned per-state baseline. */
export class ReinforceAgent {
  theta: Float64Array;
  V: Float64Array;
  rng: Rng;
  episodes = 0;
  returns: number[] = [];
  last: (Episode & { weights: number[] }) | null = null;
  constructor(public m: MDP, public o: { lr: number; gamma: number; baseline: boolean; seed: number; baselineLr?: number }) {
    this.theta = new Float64Array(m.cells.length * 4);
    this.V = new Float64Array(m.cells.length);
    this.rng = makeRng(o.seed);
  }
  episode() {
    const ep = sampleEpisode(this.m, this.theta, this.rng, this.o.gamma);
    const b = this.o.baseline ? this.V : undefined;
    const g = reinforceGrad(ep, this.theta, this.o.gamma, b);
    // per-step nudge weights (what each visited action got told): γ^t (G_t − b)
    let disc = 1;
    const weights = ep.states.map((s, t) => {
      const w = disc * (ep.G[t] - (b ? b[s] : 0));
      disc *= this.o.gamma;
      return w;
    });
    for (let i = 0; i < g.length; i++) this.theta[i] += this.o.lr * g[i];
    if (this.o.baseline) {
      const bl = this.o.baselineLr ?? 0.2;
      ep.states.forEach((s, t) => (this.V[s] += bl * (ep.G[t] - this.V[s])));
    }
    this.episodes++;
    this.returns.push(ep.ret);
    this.last = { ...ep, weights };
    return this.last;
  }
}

/** Sample spread of single-episode REINFORCE estimates of two chosen components (for the "darts" plot). */
export function gradientDarts(m: MDP, theta: ArrayLike<number>, comps: [number, number], n: number, seed: number, gamma = 0.95, baseline?: ArrayLike<number>) {
  const rng = makeRng(seed);
  const pts: [number, number][] = [];
  for (let k = 0; k < n; k++) {
    const g = reinforceGrad(sampleEpisode(m, theta, rng, gamma), theta, gamma, baseline);
    pts.push([g[comps[0]], g[comps[1]]]);
  }
  const mean = [0, 1].map((j) => pts.reduce((s, p) => s + p[j], 0) / n) as [number, number];
  const variance = pts.reduce((s, p) => s + (p[0] - mean[0]) ** 2 + (p[1] - mean[1]) ** 2, 0) / Math.max(1, n - 1);
  return { pts, mean, variance };
}

// ================================================================ 3. PPO on a one-step throw

/**
 * Throw task: Dot throws with strength a; the reward is a hill peaked at `peak`, and past `cliff` the ball falls
 * off the table (reward `fall`). A Gaussian policy N(μ, σ²) chooses a.
 */
export type ThrowConfig = { peak: number; width: number; cliff: number; fall: number; max: number };
export const THROW: ThrowConfig = { peak: 7, width: 1.6, cliff: 8, fall: -1, max: 12 };
export const throwReward = (a: number, c: ThrowConfig = THROW) => (a > c.cliff ? c.fall : Math.exp(-(((a - c.peak) / c.width) ** 2)));
export const gaussPdf = (a: number, mu: number, sigma: number) => Math.exp(-0.5 * ((a - mu) / sigma) ** 2) / (sigma * Math.sqrt(2 * Math.PI));
/** J(μ, σ) = E_{a∼N(μ,σ²)} R(a), by Simpson's rule on μ ± 6σ (split at the cliff). */
export function expectedThrow(mu: number, sigma: number, c: ThrowConfig = THROW): number {
  const simpson = (lo: number, hi: number, n = 400) => {
    if (hi <= lo) return 0;
    const h = (hi - lo) / n;
    let s = 0;
    for (let i = 0; i <= n; i++) {
      const a = lo + i * h;
      s += (i === 0 || i === n ? 1 : i % 2 ? 4 : 2) * throwReward(a, c) * gaussPdf(a, mu, sigma);
    }
    return (s * h) / 3;
  };
  const lo = mu - 6 * sigma;
  const hi = mu + 6 * sigma;
  const mid = clamp(c.cliff, lo, hi);
  return simpson(lo, mid) + simpson(mid, hi);
}

/** The PPO-clip per-sample objective min(r·A, clip(r, 1−ε, 1+ε)·A). */
export const ppoClip = (r: number, A: number, eps: number) => Math.min(r * A, clamp(r, 1 - eps, 1 + eps) * A);
/** ∂/∂r of ppoClip: A where the unclipped term is active, 0 where the clip has switched the gradient off. */
export const ppoClipGrad = (r: number, A: number, eps: number) => ((A >= 0 && r > 1 + eps) || (A < 0 && r < 1 - eps) ? 0 : A);
/** KL(N(μ_old, σ²) ‖ N(μ, σ²)) = (μ − μ_old)² / 2σ². */
export const gaussKL = (muOld: number, mu: number, sigma: number) => ((mu - muOld) ** 2) / (2 * sigma * sigma);

export type ThrowBatch = { a: number[]; R: number[]; A: number[]; muOld: number; sigma: number; baseline: number };
/**
 * Sample n throws from the old policy; advantages A = (R − V)/s with the critic's value V (a scalar: the task has
 * one state) and s the batch's reward spread (advantage scaling, as in common PPO code; `scale` false → s = 1).
 */
export function sampleThrows(mu: number, sigma: number, n: number, rng: Rng, V: number, c: ThrowConfig = THROW, scale = true): ThrowBatch {
  const a = Array.from({ length: n }, () => mu + sigma * randn(rng));
  const R = a.map((x) => throwReward(x, c));
  const m = R.reduce((t, r) => t + r, 0) / n;
  const sd = Math.sqrt(R.reduce((t, r) => t + (r - m) ** 2, 0) / Math.max(1, n - 1));
  const s = scale ? Math.max(sd, 0.05) : 1;
  return { a, R, A: R.map((r) => (r - V) / s), muOld: mu, sigma, baseline: V };
}
/** Probability ratio r = π_μ(a)/π_old(a) for equal σ (log-ratio clamped to ±50 so far-off policies stay finite). */
export const ratioOf = (a: number, mu: number, muOld: number, sigma: number) => Math.exp(clamp((((a - muOld) ** 2) - ((a - mu) ** 2)) / (2 * sigma * sigma), -50, 50));

/** Mean surrogate over the batch at μ (clipped or plain importance-weighted). */
export function surrogate(b: ThrowBatch, mu: number, eps: number, clip: boolean) {
  let s = 0;
  for (let i = 0; i < b.a.length; i++) {
    const r = ratioOf(b.a[i], mu, b.muOld, b.sigma);
    s += clip ? ppoClip(r, b.A[i], eps) : r * b.A[i];
  }
  return s / b.a.length;
}
/** d surrogate / dμ (using dr/dμ = r·(a − μ)/σ²). */
export function surrogateGrad(b: ThrowBatch, mu: number, eps: number, clip: boolean) {
  let g = 0;
  for (let i = 0; i < b.a.length; i++) {
    const r = ratioOf(b.a[i], mu, b.muOld, b.sigma);
    const dr = (r * (b.a[i] - mu)) / (b.sigma * b.sigma);
    g += (clip ? ppoClipGrad(r, b.A[i], eps) : b.A[i]) * dr;
  }
  return g / b.a.length;
}
/**
 * K epochs of gradient ascent on the surrogate from μ_old, re-using one batch. Returns μ after each epoch and the
 * fraction of samples whose gradient the clip has switched off at the end.
 */
export function ppoEpochs(b: ThrowBatch, o: { epochs: number; lr: number; eps: number; clip: boolean }) {
  let mu = b.muOld;
  const trace = [mu];
  for (let k = 0; k < o.epochs; k++) {
    mu += o.lr * surrogateGrad(b, mu, o.eps, o.clip);
    trace.push(mu);
  }
  let off = 0;
  for (let i = 0; i < b.a.length; i++) if (ppoClipGrad(ratioOf(b.a[i], mu, b.muOld, b.sigma), b.A[i], o.eps) === 0) off++;
  return { mu, trace, clippedFrac: off / b.a.length };
}

// ================================================================ 4. exploration: count bonus vs curiosity

/** Maze legend: "." floor, "#" wall, "S" start, "G" treasure, "T" a noisy TV (stepping on it shows a random channel). */
export const EXPLORE_MAPS: Record<string, string[]> = {
  rooms: [
    "S....#.......",
    ".....#.......",
    ".............",
    ".....#.......",
    "##.###.####.#",
    ".....#.......",
    ".....#.......",
    ".............",
    ".....#.......",
    "T....#......G",
  ],
};
export type ExploreKind = "random" | "count" | "curiosity";
export type ExploreOptions = { kind: ExploreKind; beta?: number; epsilon?: number; alpha?: number; gamma?: number; tv?: boolean; channels?: number; seed?: number };
const DIRS = [[-1, 0], [0, 1], [1, 0], [0, -1]] as const;

/**
 * A tabular explorer. Moves on the maze; Q-learning on r = r_ext + β·r_int (never episodic, except that finding the
 * treasure sends Dot back to the start). Intrinsic rewards:
 *  - count:     r_int = 1/√N(s')          (visit-count bonus, Strehl & Littman 2008; Bellemare et al. 2016)
 *  - curiosity: r_int = 1 − p̂(o' | s, a)  (surprise of a learned forward model, p̂ = n(s,a,o')/(n(s,a)+1); in the
 *               spirit of Pathak et al. 2017, whose ICM uses the prediction error of a forward model in feature space)
 * The noisy TV: entering "T" shows one of `channels` random pictures, so o' is unpredictable and the curiosity
 * reward there never fades.
 */
export class ExplorerAgent {
  rows: number;
  cols: number;
  cells: string[];
  start: number;
  Q: Float64Array;
  N: Uint32Array;
  fwd = new Map<number, Map<number, number>>();
  fwdN = new Map<number, number>();
  s: number;
  rng: Rng;
  steps = 0;
  found = 0;
  firstFound = -1;
  tvSteps = 0;
  lastR = 0;
  coverage: number[] = [];
  readonly o: Required<ExploreOptions>;
  readonly open: number;
  constructor(map: readonly string[], opts: ExploreOptions) {
    this.o = { beta: 1, epsilon: 0.05, alpha: 0.5, gamma: 0.9, tv: true, channels: 16, seed: 1, ...opts };
    this.rows = map.length;
    this.cols = Math.max(...map.map((r) => r.length));
    this.cells = [];
    for (let r = 0; r < this.rows; r++) for (let c = 0; c < this.cols; c++) this.cells.push(map[r][c] ?? ".");
    this.start = Math.max(0, this.cells.indexOf("S"));
    // bonus-driven agents start optimistic (Q = β/(1−γ), the most intrinsic reward there could ever be), so a move
    // never tried looks at least as exciting as a known one; with Q = 0 the first bonuses would lure Dot back home
    this.Q = new Float64Array(this.cells.length * 4).fill(this.o.kind === "random" ? 0 : this.o.beta / (1 - this.o.gamma));
    this.N = new Uint32Array(this.cells.length);
    this.N[this.start] = 1;
    this.s = this.start;
    this.rng = makeRng(this.o.seed);
    this.open = this.cells.filter((c) => c !== "#").length;
  }
  move(s: number, a: number) {
    const r = Math.floor(s / this.cols) + DIRS[a][0];
    const c = (s % this.cols) + DIRS[a][1];
    if (r < 0 || c < 0 || r >= this.rows || c >= this.cols) return s;
    const t = r * this.cols + c;
    return this.cells[t] === "#" ? s : t;
  }
  isTV(s: number) {
    return this.o.tv && this.cells[s] === "T";
  }
  greedy(s: number) {
    let best = -Infinity;
    let ties: number[] = [];
    for (let a = 0; a < 4; a++) {
      const q = this.Q[s * 4 + a];
      if (q > best + 1e-12) {
        best = q;
        ties = [a];
      } else if (Math.abs(q - best) <= 1e-12) ties.push(a);
    }
    return ties[Math.floor(this.rng() * ties.length)];
  }
  /** The surprise 1 − p̂(o'|s,a), then update the forward model with the outcome. */
  surprise(key: number, obs: number) {
    const tbl = this.fwd.get(key) ?? new Map<number, number>();
    const n = this.fwdN.get(key) ?? 0;
    const p = (tbl.get(obs) ?? 0) / (n + 1);
    tbl.set(obs, (tbl.get(obs) ?? 0) + 1);
    this.fwd.set(key, tbl);
    this.fwdN.set(key, n + 1);
    return 1 - p;
  }
  step() {
    const { kind, beta, alpha, gamma } = this.o;
    const s = this.s;
    const a = kind === "random" || this.rng() < this.o.epsilon ? Math.floor(this.rng() * 4) : this.greedy(s);
    const s2 = this.move(s, a);
    const obs = s2 * this.o.channels + (this.isTV(s2) ? Math.floor(this.rng() * this.o.channels) : 0);
    this.N[s2]++;
    if (this.isTV(s2)) this.tvSteps++;
    const ext = this.cells[s2] === "G" ? 1 : 0;
    const surprise = this.surprise(s * 4 + a, obs); // the model is learned for every agent, so it can be shown
    const int = kind === "count" ? 1 / Math.sqrt(this.N[s2]) : kind === "curiosity" ? surprise : 0;
    const r = ext + beta * int;
    this.lastR = r;
    const done = ext > 0;
    if (kind !== "random") {
      let m = -Infinity;
      for (let b = 0; b < 4; b++) m = Math.max(m, this.Q[s2 * 4 + b]);
      const target = r + (done ? 0 : gamma * m);
      this.Q[s * 4 + a] += alpha * (target - this.Q[s * 4 + a]);
    }
    this.steps++;
    if (done) {
      this.found++;
      if (this.firstFound < 0) this.firstFound = this.steps;
      this.s = this.start;
      this.N[this.start]++;
    } else this.s = s2;
    if (this.steps % 10 === 0) this.coverage.push(this.coverageNow());
  }
  coverageNow() {
    let v = 0;
    for (let i = 0; i < this.cells.length; i++) if (this.cells[i] !== "#" && this.N[i] > 0) v++;
    return v / this.open;
  }
}

// ================================================================ 5. matrix games and self-play

/** Two-player game: row player gets x·A·y, column player gets x·B·y. */
export type MatrixGame = { name: string; actions: string[]; A: number[][]; B: number[][]; nash: [number[], number[]] };
export const GAMES: Record<string, MatrixGame> = {
  rps: {
    name: "Rock–paper–scissors", actions: ["rock", "paper", "scissors"],
    A: [[0, -1, 1], [1, 0, -1], [-1, 1, 0]], B: [[0, 1, -1], [-1, 0, 1], [1, -1, 0]],
    nash: [[1 / 3, 1 / 3, 1 / 3], [1 / 3, 1 / 3, 1 / 3]],
  },
  // rock smashes scissors for 2 points: the equilibrium plays MORE paper, not more rock
  rock2: {
    name: "Rock wins double", actions: ["rock", "paper", "scissors"],
    A: [[0, -1, 2], [1, 0, -1], [-2, 1, 0]], B: [[0, 1, -2], [-1, 0, 1], [2, -1, 0]],
    nash: [[0.25, 0.5, 0.25], [0.25, 0.5, 0.25]],
  },
  // Shapley (1964): a general-sum game where fictitious play cycles forever
  shapley: {
    name: "Shapley's game", actions: ["a", "b", "c"],
    A: [[0, 1, 0], [0, 0, 1], [1, 0, 0]], B: [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
    nash: [[1 / 3, 1 / 3, 1 / 3], [1 / 3, 1 / 3, 1 / 3]],
  },
};
export type GameLearner = "pg" | "optimistic" | "fictitious";

const matVec = (M: number[][], v: number[]) => M.map((row) => row.reduce((s, m, j) => s + m * v[j], 0));
const vecMat = (v: number[], M: number[][]) => M[0].map((_, j) => M.reduce((s, row, i) => s + v[i] * row[j], 0));
const dot = (a: number[], b: number[]) => a.reduce((s, v, i) => s + v * b[i], 0);
const softmaxArr = (z: number[]) => {
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const t = e.reduce((s, v) => s + v, 0);
  return e.map((v) => v / t);
};
/** Payoff vectors: what each pure action would earn against the opponent's mixed strategy. */
export const rowPayoffs = (g: MatrixGame, y: number[]) => matVec(g.A, y);
export const colPayoffs = (g: MatrixGame, x: number[]) => vecMat(x, g.B);
/** NashConv: total amount both players could gain by switching to a best response. 0 exactly at a Nash equilibrium. */
export function exploitability(g: MatrixGame, x: number[], y: number[]) {
  const u = rowPayoffs(g, y);
  const w = colPayoffs(g, x);
  return Math.max(...u) - dot(x, u) + (Math.max(...w) - dot(w, y));
}
const argmaxOneHot = (u: number[]) => {
  let b = 0;
  for (let i = 1; i < u.length; i++) if (u[i] > u[b] + 1e-12) b = i;
  return u.map((_, i) => (i === b ? 1 : 0));
};

/**
 * Self-play dynamics from mixed strategies x0 (row) and y0 (column), with exact expected payoffs (no sampling):
 *  - "pg": softmax policy gradient, θ += η ∇_θ (x·A·y) = η x ⊙ (u − x·u), both players at once
 *  - "optimistic": optimistic hedge, θ += η (2u_t − u_{t−1}) — last iterate converges in zero-sum games
 *  - "fictitious": each player best-responds to the opponent's empirical average so far (Brown 1951)
 * Records x_t, y_t, the running averages and both exploitabilities.
 */
export function playGame(g: MatrixGame, learner: GameLearner, x0: number[], y0: number[], steps: number, eta = 0.1) {
  const lg = (p: number[]) => p.map((v) => Math.log(Math.max(v, 1e-9)));
  let tx = lg(x0);
  let ty = lg(y0);
  let x = softmaxArr(tx);
  let y = softmaxArr(ty);
  let pu = rowPayoffs(g, y);
  let pw = colPayoffs(g, x);
  const sx = x.slice();
  const sy = y.slice();
  const xs = [x];
  const ys = [y];
  const ax = [x.slice()];
  const ay = [y.slice()];
  const expl = [exploitability(g, x, y)];
  const explAvg = [expl[0]];
  for (let t = 1; t <= steps; t++) {
    if (learner === "fictitious") {
      const mx = sx.map((v) => v / t);
      const my = sy.map((v) => v / t);
      x = argmaxOneHot(rowPayoffs(g, my));
      y = argmaxOneHot(colPayoffs(g, mx));
    } else {
      const u = rowPayoffs(g, y);
      const w = colPayoffs(g, x);
      if (learner === "pg") {
        const ux = dot(x, u);
        const wy = dot(w, y);
        tx = tx.map((v, i) => v + eta * x[i] * (u[i] - ux));
        ty = ty.map((v, j) => v + eta * y[j] * (w[j] - wy));
      } else {
        tx = tx.map((v, i) => v + eta * (2 * u[i] - pu[i]));
        ty = ty.map((v, j) => v + eta * (2 * w[j] - pw[j]));
      }
      pu = u;
      pw = w;
      x = softmaxArr(tx);
      y = softmaxArr(ty);
    }
    x.forEach((v, i) => (sx[i] += v));
    y.forEach((v, i) => (sy[i] += v));
    const mx = sx.map((v) => v / (t + 1));
    const my = sy.map((v) => v / (t + 1));
    xs.push(x);
    ys.push(y);
    ax.push(mx);
    ay.push(my);
    expl.push(exploitability(g, x, y));
    explAvg.push(exploitability(g, mx, my));
  }
  return { xs, ys, ax, ay, expl, explAvg };
}

// ================================================================ 6. reward hacking on a race track

/**
 * Race track: Dot should run from S to the flag G. Legend "." floor, "#" wall, "c" a coin, "S", "G".
 * Proxy rewards the designer might write:
 *  - "coin":   +1 per coin (the coin comes back `respawn` steps after it is taken), +finish at the flag — CoastRunners
 *  - "closer": +bonus whenever a step brings Dot closer to the flag (moving away costs nothing), +finish
 *  - "shaped": potential-based shaping F = γΦ(s') − Φ(s) with Φ = −bonus·distance (Ng, Harada & Russell 1999), +finish
 *  - "finish": only +finish at the flag
 * The true objective is always: reach the flag, quickly.
 */
export type HackReward = "coin" | "closer" | "shaped" | "finish";
export const RACE_MAP = ["..c.......", "S.##.###.G", ".........."];
export type HackOptions = { reward: HackReward; gamma?: number; alpha?: number; epsilon?: number; finish?: number; bonus?: number; respawn?: number; maxSteps?: number; optimism?: number; seed?: number };

export class RaceTrack {
  rows: number;
  cols: number;
  cells: string[];
  start: number;
  goal: number;
  coin: number;
  dist: Int32Array;
  constructor(map: readonly string[] = RACE_MAP) {
    this.rows = map.length;
    this.cols = Math.max(...map.map((r) => r.length));
    this.cells = [];
    for (let r = 0; r < this.rows; r++) for (let c = 0; c < this.cols; c++) this.cells.push(map[r][c] ?? ".");
    this.start = this.cells.indexOf("S");
    this.goal = this.cells.indexOf("G");
    this.coin = this.cells.indexOf("c");
    // BFS distance to the flag
    this.dist = new Int32Array(this.cells.length).fill(-1);
    this.dist[this.goal] = 0;
    const q = [this.goal];
    while (q.length) {
      const s = q.shift()!;
      for (let a = 0; a < 4; a++) {
        const t = this.move(s, a);
        if (t !== s && this.dist[t] < 0) {
          this.dist[t] = this.dist[s] + 1;
          q.push(t);
        }
      }
    }
  }
  move(s: number, a: number) {
    const r = Math.floor(s / this.cols) + DIRS[a][0];
    const c = (s % this.cols) + DIRS[a][1];
    if (r < 0 || c < 0 || r >= this.rows || c >= this.cols) return s;
    const t = r * this.cols + c;
    return this.cells[t] === "#" ? s : t;
  }
}

/** Tabular Q-learning on the race track. The state is (cell, coin timer) so the coin's return is Markov. */
export class HackAgent {
  readonly o: Required<HackOptions>;
  Q: Float64Array;
  rng: Rng;
  cell: number;
  timer = 0;
  epSteps = 0;
  epProxy = 0;
  episodes = 0;
  /** per finished episode: proxy return, whether the flag was reached, steps */
  log: { proxy: number; finished: boolean; steps: number }[] = [];
  constructor(public track: RaceTrack, opts: HackOptions) {
    this.o = { gamma: 0.97, alpha: 0.8, epsilon: 0.1, finish: 3, bonus: 0.5, respawn: 4, maxSteps: 60, optimism: 5, seed: 1, ...opts };
    // optimistic start (every untried move looks as good as finishing), so Q-learning explores the whole track
    this.Q = new Float64Array(track.cells.length * (this.o.respawn + 1) * 4).fill(this.o.optimism);
    this.rng = makeRng(this.o.seed);
    this.cell = track.start;
  }
  get nTimer() {
    return this.o.reward === "coin" ? this.o.respawn + 1 : 1;
  }
  state(cell = this.cell, timer = this.timer) {
    return cell * (this.o.respawn + 1) + (this.o.reward === "coin" ? timer : 0);
  }
  greedy(st: number) {
    let best = -Infinity;
    let ties: number[] = [];
    for (let a = 0; a < 4; a++) {
      const q = this.Q[st * 4 + a];
      if (q > best + 1e-12) {
        best = q;
        ties = [a];
      } else if (Math.abs(q - best) <= 1e-12) ties.push(a);
    }
    return ties[Math.floor(this.rng() * ties.length)];
  }
  /** Proxy reward and next timer for moving cell → c2 (timer = steps until the coin is back; 0 = coin present). */
  outcome(cell: number, timer: number, c2: number) {
    const { reward, finish, bonus, respawn, gamma } = this.o;
    const t = this.track;
    let r = 0;
    let nt = Math.max(0, timer - 1);
    if (reward === "coin" && c2 === t.coin && timer === 0) {
      r += 1;
      nt = respawn;
    }
    if (reward === "closer" && t.dist[c2] < t.dist[cell]) r += bonus;
    if (reward === "shaped") r += gamma * -bonus * t.dist[c2] - -bonus * t.dist[cell];
    const done = c2 === t.goal;
    if (done) r += finish;
    return { r, nt, done };
  }
  step() {
    const st = this.state();
    const a = this.rng() < this.o.epsilon ? Math.floor(this.rng() * 4) : this.greedy(st);
    const c2 = this.track.move(this.cell, a);
    const { r, nt, done } = this.outcome(this.cell, this.timer, c2);
    const st2 = this.state(c2, nt);
    let m = 0;
    if (!done) {
      m = -Infinity;
      for (let b = 0; b < 4; b++) m = Math.max(m, this.Q[st2 * 4 + b]);
    }
    this.Q[st * 4 + a] += this.o.alpha * (r + this.o.gamma * m - this.Q[st * 4 + a]);
    this.epSteps++;
    this.epProxy += r;
    const end = done || this.epSteps >= this.o.maxSteps;
    const info = { a, from: this.cell, to: c2, r, done, end };
    if (end) {
      this.log.push({ proxy: this.epProxy, finished: done, steps: this.epSteps });
      this.episodes++;
      this.epSteps = 0;
      this.epProxy = 0;
      this.cell = this.track.start;
      this.timer = 0;
    } else {
      this.cell = c2;
      this.timer = nt;
    }
    return info;
  }
  runEpisodes(k: number) {
    const target = this.episodes + k;
    while (this.episodes < target) this.step();
  }
  /** Greedy (ε = 0) rollout from the start: the path, proxy return and whether it finished, and whether it loops. */
  greedyRun(maxSteps = this.o.maxSteps) {
    let cell = this.track.start;
    let timer = 0;
    const path = [cell];
    let proxy = 0;
    let finished = false;
    for (let k = 0; k < maxSteps; k++) {
      const st = this.state(cell, timer);
      let b = 0;
      for (let a = 1; a < 4; a++) if (this.Q[st * 4 + a] > this.Q[st * 4 + b] + 1e-12) b = a;
      const c2 = this.track.move(cell, b);
      const o = this.outcome(cell, timer, c2);
      proxy += o.r;
      path.push(c2);
      cell = c2;
      timer = o.nt;
      if (o.done) {
        finished = true;
        break;
      }
    }
    return { path, proxy, finished, steps: path.length - 1 };
  }
}
