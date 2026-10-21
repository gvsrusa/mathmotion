// lib/ml/bandits.ts — multi-armed bandits for the L15 RL lessons: Bernoulli arms, ε-greedy, UCB1, Thompson
// sampling (Beta–Bernoulli), the gradient bandit (preference + softmax), regret curves and the Lai–Robbins
// constant. Pure and seeded (mulberry32 from nn.ts).
import { makeRng, randn, type Rng } from "./nn";

export type BanditStrategy = "greedy" | "epsilon-greedy" | "ucb" | "thompson" | "random";
export type BanditOptions = { epsilon?: number; c?: number; prior?: [number, number] };

/** Gamma(shape, 1) sample: Marsaglia & Tsang (2000); shape < 1 via the boost Gamma(a+1)·U^(1/a). */
export function sampleGamma(shape: number, rng: Rng): number {
  if (shape < 1) return sampleGamma(shape + 1, rng) * Math.pow(Math.max(rng(), 1e-300), 1 / shape);
  const d = shape - 1 / 3;
  const c = 1 / Math.sqrt(9 * d);
  for (;;) {
    let x: number;
    let v: number;
    do {
      x = randn(rng);
      v = 1 + c * x;
    } while (v <= 0);
    v = v * v * v;
    const u = rng();
    if (u < 1 - 0.0331 * x ** 4 || Math.log(Math.max(u, 1e-300)) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
  }
}

/** Beta(a, b) sample as X / (X + Y) with X ~ Gamma(a), Y ~ Gamma(b). */
export function sampleBeta(a: number, b: number, rng: Rng): number {
  const x = sampleGamma(a, rng);
  const y = sampleGamma(b, rng);
  return x / (x + y);
}

/** log Γ via Lanczos (g = 7), for drawing Beta densities. */
export function lgamma(z: number): number {
  const g = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  if (z < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * z))) - lgamma(1 - z);
  z -= 1;
  let x = g[0];
  for (let i = 1; i < 9; i++) x += g[i] / (z + i);
  const t = z + 7.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
}

/** Beta(a, b) density at x ∈ (0, 1). */
export function betaPdf(x: number, a: number, b: number): number {
  if (x <= 0 || x >= 1) return 0;
  return Math.exp((a - 1) * Math.log(x) + (b - 1) * Math.log(1 - x) + lgamma(a + b) - lgamma(a) - lgamma(b));
}

/** UCB1 score (Auer, Cesa-Bianchi & Fischer 2002): mean + c·√(ln t / n). Untried arms score +∞. */
export const ucbScore = (mean: number, n: number, t: number, c = Math.SQRT2) => (n === 0 ? Infinity : mean + c * Math.sqrt(Math.log(Math.max(t, 1)) / n));

/** One learner's running statistics over K arms and its choice rule. */
export class BanditLearner {
  n: Float64Array;
  wins: Float64Array;
  t = 0;
  readonly eps: number;
  readonly c: number;
  readonly prior: [number, number];
  constructor(public K: number, public strategy: BanditStrategy, opts: BanditOptions = {}, public rng: Rng = makeRng(1)) {
    this.n = new Float64Array(K);
    this.wins = new Float64Array(K);
    this.eps = opts.epsilon ?? 0.1;
    this.c = opts.c ?? Math.SQRT2;
    this.prior = opts.prior ?? [1, 1];
  }
  /** Sample-average estimate (0 for untried arms). */
  mean(k: number) {
    return this.n[k] ? this.wins[k] / this.n[k] : 0;
  }
  /** Posterior Beta parameters of arm k (Thompson). */
  posterior(k: number): [number, number] {
    return [this.prior[0] + this.wins[k], this.prior[1] + this.n[k] - this.wins[k]];
  }
  private argmax(score: (k: number) => number) {
    let best = -Infinity;
    let ties: number[] = [];
    for (let k = 0; k < this.K; k++) {
      const v = score(k);
      if (v > best + 1e-12) {
        best = v;
        ties = [k];
      } else if (Math.abs(v - best) <= 1e-12) ties.push(k);
    }
    return ties[Math.floor(this.rng() * ties.length)];
  }
  choose(): number {
    switch (this.strategy) {
      case "random":
        return Math.floor(this.rng() * this.K);
      case "greedy":
        return this.argmax((k) => this.mean(k));
      case "epsilon-greedy":
        return this.rng() < this.eps ? Math.floor(this.rng() * this.K) : this.argmax((k) => this.mean(k));
      case "ucb":
        return this.argmax((k) => ucbScore(this.mean(k), this.n[k], this.t + 1, this.c));
      case "thompson": {
        const draws = Array.from({ length: this.K }, (_, k) => sampleBeta(...this.posterior(k), this.rng));
        return this.argmax((k) => draws[k]);
      }
    }
  }
  update(k: number, r: number) {
    this.t++;
    this.n[k]++;
    this.wins[k] += r;
  }
}

/** Bernoulli pull. */
export const pullArm = (p: number, rng: Rng) => (rng() < p ? 1 : 0);

export type BanditRun = { regret: Float64Array; choices: Int8Array; rewards: Uint8Array; learner: BanditLearner };

/**
 * Play `T` rounds. Arms and the learner use separate seeded streams, so two strategies with the same seed face
 * the same coin flips per arm (arm k's i-th pull is identical across strategies). `regret[t]` is the cumulative
 * pseudo-regret Σ (p* − p_{A_s}) after t + 1 rounds.
 */
export function runBandit(probs: readonly number[], strategy: BanditStrategy, T: number, seed = 1, opts: BanditOptions = {}): BanditRun {
  const learner = new BanditLearner(probs.length, strategy, opts, makeRng(seed * 7919 + 13));
  const armRng = probs.map((_, k) => makeRng(seed * 104729 + k * 31 + 1));
  const best = Math.max(...probs);
  const regret = new Float64Array(T);
  const choices = new Int8Array(T);
  const rewards = new Uint8Array(T);
  let acc = 0;
  for (let t = 0; t < T; t++) {
    const k = learner.choose();
    const r = pullArm(probs[k], armRng[k]);
    learner.update(k, r);
    acc += best - probs[k];
    regret[t] = acc;
    choices[t] = k;
    rewards[t] = r;
  }
  return { regret, choices, rewards, learner };
}

/** Mean cumulative pseudo-regret over `runs` independent runs (seeds seed … seed + runs − 1). */
export function meanRegret(probs: readonly number[], strategy: BanditStrategy, T: number, runs = 100, seed = 1, opts: BanditOptions = {}): Float64Array {
  const out = new Float64Array(T);
  for (let i = 0; i < runs; i++) {
    const { regret } = runBandit(probs, strategy, T, seed + i, opts);
    for (let t = 0; t < T; t++) out[t] += regret[t] / runs;
  }
  return out;
}

/** Bernoulli KL divergence KL(p ‖ q). */
export function klBernoulli(p: number, q: number): number {
  const e = 1e-12;
  const P = Math.min(1 - e, Math.max(e, p));
  const Q = Math.min(1 - e, Math.max(e, q));
  return P * Math.log(P / Q) + (1 - P) * Math.log((1 - P) / (1 - Q));
}

/** Lai & Robbins (1985): any consistent policy has regret ≥ (C + o(1)) ln T with C = Σ_{Δ_k>0} Δ_k / KL(p_k ‖ p*). */
export function laiRobbinsConstant(probs: readonly number[]): number {
  const best = Math.max(...probs);
  return probs.reduce((s, p) => (p < best ? s + (best - p) / klBernoulli(p, best) : s), 0);
}

/** Softmax of preferences (stable). */
export function softmaxPrefs(H: ArrayLike<number>): number[] {
  const m = Math.max(...Array.from(H));
  const e = Array.from(H, (h) => Math.exp(h - m));
  const z = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / z);
}

/**
 * Gradient-bandit update (Sutton & Barto §2.8): H_a ← H_a + α (R − R̄)(1[a = A] − π(a)), in place. The baseline
 * R̄ is the running mean of rewards so far (pass it in; update it after). Returns the new probabilities.
 */
export function gradientBanditUpdate(H: Float64Array, A: number, R: number, baseline: number, alpha: number): number[] {
  const pi = softmaxPrefs(H);
  for (let a = 0; a < H.length; a++) H[a] += alpha * (R - baseline) * ((a === A ? 1 : 0) - pi[a]);
  return softmaxPrefs(H);
}
