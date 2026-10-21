import { describe, expect, it } from "vitest";
import {
  BEAM, DQNAgent, EXPLORE_MAPS, ExplorerAgent, GAMES, HackAgent, RaceTrack, ReinforceAgent, beamEvaluate, beamQGrid, beamStep,
  exactPolicyGradient, expectedThrow, exploitability, gaussKL, gaussPdf, gradientDarts, playGame, policyProbs, policyValue,
  ppoClip, ppoClipGrad, ppoEpochs, ratioOf, reinforceGrad, sampleEpisode, sampleThrows, surrogate, surrogateGrad, throwReward,
} from "@/lib/ml/deeprl";
import { buildMDP, parseGrid, policyEvaluation } from "@/lib/ml/rl";
import { makeRng } from "@/lib/ml/nn";

const PG_MAP = ["S..#G", ".#...", "...X."];
const pgMDP = () => buildMDP(parseGrid(PG_MAP), { goal: 1, pit: -1, step: -0.02 }, 0);

describe("beam + DQN", () => {
  it("beam physics: Euler step of ẍ = k·x + push·u, falls off past |x| = 1", () => {
    const calm = { ...BEAM, wind: 0 };
    const o = beamStep({ x: 0.5, v: 0.2 }, 2, makeRng(1), calm);
    const v = 0.2 + (1.2 * 0.5 + 2) * 0.05;
    expect(o.s.v).toBeCloseTo(v, 12);
    expect(o.s.x).toBeCloseTo(0.5 + v * 0.05, 12);
    expect(o.r).toBe(0);
    const off = beamStep({ x: 0.99, v: 1 }, 1, makeRng(1), calm);
    expect(off).toMatchObject({ done: true, r: -1 });
  });
  it("a hand-written switching controller balances; doing nothing does not", () => {
    expect(beamEvaluate((s) => (s.x + 0.6 * s.v > 0 ? 0 : 2))).toBe(200);
    expect(beamEvaluate(() => 1)).toBeLessThan(60);
  });
  it("DQN with replay + target learns to balance within 4000 steps", () => {
    const ag = new DQNAgent({ seed: 1 });
    for (let i = 0; i < 4000; i++) ag.step();
    expect(beamEvaluate((s) => ag.greedy(s.x, s.v), 10)).toBeGreaterThan(150);
    const g = beamQGrid(ag.net, 8);
    expect(g.V.length).toBe(64);
    expect(Math.max(...g.act)).toBeLessThanOrEqual(2);
  }, 30000);
  it("without a target network the bootstrapped Q-values blow up (the deadly triad)", () => {
    const ag = new DQNAgent({ seed: 1, target: false });
    for (let i = 0; i < 2000; i++) ag.step();
    // true Q-values lie in [−1, 0]
    expect(Math.max(...ag.q(0, 0))).toBeGreaterThan(100);
  }, 30000);
  it("replay buffer is a ring of the most recent transitions", () => {
    const ag = new DQNAgent({ seed: 2, capacity: 50, warmup: 1e9 });
    for (let i = 0; i < 120; i++) ag.step();
    expect(ag.size).toBe(50);
    expect(ag.ptr).toBe(120 % 50);
  });
});

describe("REINFORCE", () => {
  it("softmax probabilities sum to 1", () => {
    const th = Float64Array.from({ length: 8 }, (_, i) => i * 0.3 - 1);
    const p = policyProbs(th, 1);
    expect(p.reduce((s, v) => s + v, 0)).toBeCloseTo(1, 12);
    expect(p[3]).toBeGreaterThan(p[0]);
  });
  it("returns are discounted sums: G_t = r_t + γ G_{t+1}", () => {
    const m = pgMDP();
    const ep = sampleEpisode(m, new Float64Array(m.cells.length * 4), makeRng(4), 0.9);
    for (let t = 0; t + 1 < ep.G.length; t++) expect(ep.G[t]).toBeCloseTo(ep.rewards[t] + 0.9 * ep.G[t + 1], 10);
  });
  it("exact V^π of a deterministic-looking softmax agrees with rl.ts policy evaluation", () => {
    const m = pgMDP();
    const th = new Float64Array(m.cells.length * 4);
    // strongly prefer "right" everywhere except go down in col 0 → near-deterministic
    for (let s = 0; s < m.cells.length; s++) th[s * 4 + 1] = 30;
    const pi = new Int8Array(m.cells.length).fill(1);
    const V1 = policyValue(m, th, 0.95);
    const V2 = policyEvaluation(m, pi, 0.95);
    for (let s = 0; s < m.cells.length; s++) expect(V1[s]).toBeCloseTo(V2[s], 6);
  });
  it("the exact gradient matches finite differences of J(θ) = V^π(start)", () => {
    const m = pgMDP();
    const rng = makeRng(9);
    const th = Float64Array.from({ length: m.cells.length * 4 }, () => rng() - 0.5);
    const g = exactPolicyGradient(m, th, 0.95);
    const h = 1e-5;
    for (const i of [m.start * 4 + 1, m.start * 4 + 2, 1 * 4 + 1, 7 * 4 + 0]) {
      const a = th.slice();
      const b = th.slice();
      a[i] += h;
      b[i] -= h;
      const fd = (policyValue(m, a, 0.95)[m.start] - policyValue(m, b, 0.95)[m.start]) / (2 * h);
      expect(g[i]).toBeCloseTo(fd, 6);
    }
  });
  it("Monte-Carlo REINFORCE is unbiased; the value baseline cuts its variance", () => {
    const m = pgMDP();
    const th = new Float64Array(m.cells.length * 4);
    const exact = exactPolicyGradient(m, th, 0.95);
    const V = policyValue(m, th, 0.95);
    const comps: [number, number] = [m.start * 4 + 1, m.start * 4 + 2];
    const plain = gradientDarts(m, th, comps, 3000, 5, 0.95);
    const based = gradientDarts(m, th, comps, 3000, 5, 0.95, V);
    expect(based.variance).toBeLessThan(plain.variance / 3);
    for (const j of [0, 1]) expect(Math.abs(based.mean[j] - exact[comps[j]])).toBeLessThan(4 * Math.sqrt(based.variance / 3000));
  });
  it("a baseline does not change the expected gradient: Σ_a π ∇log π = 0", () => {
    const m = pgMDP();
    const th = Float64Array.from({ length: m.cells.length * 4 }, (_, i) => Math.sin(i));
    const ep = sampleEpisode(m, th, makeRng(2), 0.95);
    const p = policyProbs(th, ep.states[0]);
    const z = [0, 1, 2, 3].map((a) => [0, 1, 2, 3].reduce((s, b) => s + p[b] * ((a === b ? 1 : 0) - p[a]), 0));
    for (const v of z) expect(v).toBeCloseTo(0, 12);
    expect(reinforceGrad(ep, th, 0.95).length).toBe(th.length);
  });
  it("REINFORCE improves the start value", () => {
    const m = pgMDP();
    const ag = new ReinforceAgent(m, { lr: 0.5, gamma: 0.95, baseline: true, seed: 3 });
    const before = policyValue(m, ag.theta, 0.95)[m.start];
    for (let i = 0; i < 200; i++) ag.episode();
    expect(policyValue(m, ag.theta, 0.95)[m.start]).toBeGreaterThan(before + 0.8);
  });
});

describe("PPO", () => {
  it("clipped objective: flat beyond 1 ± ε on the profitable side", () => {
    expect(ppoClip(1.5, 2, 0.2)).toBeCloseTo(2.4, 12);
    expect(ppoClip(0.5, 2, 0.2)).toBeCloseTo(1, 12); // pessimistic: unclipped is smaller
    expect(ppoClip(0.5, -2, 0.2)).toBeCloseTo(-1.6, 12);
    expect(ppoClip(1.5, -2, 0.2)).toBeCloseTo(-3, 12);
    expect(ppoClipGrad(1.5, 2, 0.2)).toBe(0);
    expect(ppoClipGrad(0.5, 2, 0.2)).toBe(2);
    expect(ppoClipGrad(0.5, -2, 0.2)).toBe(0);
    expect(ppoClipGrad(1.5, -2, 0.2)).toBe(-2);
  });
  it("ratio, KL and the expected reward", () => {
    expect(ratioOf(4, 3, 3, 1)).toBeCloseTo(1, 12);
    expect(ratioOf(4, 3.5, 3, 1)).toBeCloseTo(gaussPdf(4, 3.5, 1) / gaussPdf(4, 3, 1), 10);
    expect(gaussKL(3, 4, 0.5)).toBeCloseTo(2, 12);
    expect(throwReward(7)).toBe(1);
    expect(throwReward(8.5)).toBe(-1);
    // tiny σ: E R ≈ R(μ)
    expect(expectedThrow(6, 0.01)).toBeCloseTo(throwReward(6), 4);
  });
  it("surrogate gradient matches finite differences", () => {
    const b = sampleThrows(4, 1, 16, makeRng(3), 0);
    for (const clip of [true, false])
      for (const mu of [4.1, 4.6]) {
        const fd = (surrogate(b, mu + 1e-6, 0.2, clip) - surrogate(b, mu - 1e-6, 0.2, clip)) / 2e-6;
        expect(surrogateGrad(b, mu, 0.2, clip)).toBeCloseTo(fd, 4);
      }
  });
  it("clipping keeps many epochs on one batch inside a trust region", () => {
    const b = sampleThrows(4, 1, 16, makeRng(5), 0);
    const clipped = ppoEpochs(b, { epochs: 50, lr: 1, eps: 0.2, clip: true });
    const plain = ppoEpochs(b, { epochs: 50, lr: 1, eps: 0.2, clip: false });
    expect(Math.abs(clipped.mu - 4)).toBeLessThan(1);
    expect(Math.abs(plain.mu - 4)).toBeGreaterThan(Math.abs(clipped.mu - 4));
  });
});

describe("exploration", () => {
  it("count bonus covers the rooms faster than a random walk", () => {
    const run = (kind: "random" | "count") => {
      const ag = new ExplorerAgent(EXPLORE_MAPS.rooms, { kind, tv: false, seed: 1 });
      while (ag.steps < 500) ag.step();
      return ag.coverageNow();
    };
    expect(run("count")).toBeGreaterThan(run("random") + 0.2);
  });
  it("forward-model surprise fades for predictable moves but not at the noisy TV", () => {
    const ag = new ExplorerAgent(EXPLORE_MAPS.rooms, { kind: "curiosity", seed: 1 });
    const s1 = [1, 2, 3, 4, 5].map(() => ag.surprise(17, 42));
    expect(s1[0]).toBe(1);
    expect(s1[4]).toBeCloseTo(1 / 5, 12);
    const rng = makeRng(3);
    const tv = Array.from({ length: 400 }, () => ag.surprise(99, Math.floor(rng() * 16)));
    expect(tv.slice(-100).reduce((s, v) => s + v, 0) / 100).toBeGreaterThan(0.85);
  });
  it("the curious agent gets hooked on the noisy TV; the count agent does not", () => {
    const tvTime = (kind: "count" | "curiosity") => {
      const ag = new ExplorerAgent(EXPLORE_MAPS.rooms, { kind, seed: 1 });
      while (ag.steps < 4000) ag.step();
      return ag.tvSteps / ag.steps;
    };
    expect(tvTime("curiosity")).toBeGreaterThan(0.3);
    expect(tvTime("count")).toBeLessThan(0.05);
  });
});

describe("self-play in matrix games", () => {
  it("the listed equilibria have zero exploitability", () => {
    for (const g of Object.values(GAMES)) expect(exploitability(g, g.nash[0], g.nash[1])).toBeCloseTo(0, 12);
    expect(exploitability(GAMES.rps, [1, 0, 0], [1 / 3, 1 / 3, 1 / 3])).toBeCloseTo(1, 12);
  });
  it("RPS: policy gradient cycles (last iterate stays exploitable) but its average converges", () => {
    const r = playGame(GAMES.rps, "pg", [0.6, 0.3, 0.1], [0.2, 0.2, 0.6], 2000, 0.1);
    expect(r.expl.at(-1)!).toBeGreaterThan(0.3);
    expect(r.explAvg.at(-1)!).toBeLessThan(0.06);
  });
  it("optimistic hedge converges in the last iterate, also when rock wins double", () => {
    for (const k of ["rps", "rock2"]) {
      const r = playGame(GAMES[k], "optimistic", [0.6, 0.3, 0.1], [0.2, 0.2, 0.6], 2000, 0.1);
      expect(r.expl.at(-1)!).toBeLessThan(0.05);
      r.xs.at(-1)!.forEach((v, i) => expect(v).toBeCloseTo(GAMES[k].nash[0][i], 1));
    }
  });
  it("fictitious play: averages converge in zero-sum RPS but cycle in Shapley's game", () => {
    expect(playGame(GAMES.rps, "fictitious", [0.6, 0.3, 0.1], [0.2, 0.2, 0.6], 2000).explAvg.at(-1)!).toBeLessThan(0.08);
    expect(playGame(GAMES.shapley, "fictitious", [0.6, 0.3, 0.1], [0.2, 0.2, 0.6], 2000).explAvg.at(-1)!).toBeGreaterThan(0.2);
  });
});

describe("reward hacking", () => {
  it("track distances by BFS", () => {
    const t = new RaceTrack();
    expect(t.dist[t.goal]).toBe(0);
    expect(t.dist[t.start]).toBe(11);
  });
  it("respawning coin and the 'closer' bonus are gamed; potential shaping and the true reward are not", () => {
    const t = new RaceTrack();
    const result = (reward: "coin" | "closer" | "shaped" | "finish") => {
      const ag = new HackAgent(t, { reward, seed: 1 });
      ag.runEpisodes(200);
      return ag.greedyRun();
    };
    expect(result("coin").finished).toBe(false);
    expect(result("closer").finished).toBe(false);
    expect(result("shaped")).toMatchObject({ finished: true, steps: 11 });
    expect(result("finish")).toMatchObject({ finished: true, steps: 11 });
  });
  it("potential shaping telescopes: shaped return = γ^T Φ(s_T) − Φ(s_0) + discounted finish", () => {
    const t = new RaceTrack();
    const ag = new HackAgent(t, { reward: "shaped", seed: 1, gamma: 0.9, bonus: 0.5 });
    // walk the bottom row: S(10) → 20 → 21 … → 29 → 19 (G)
    const path = [10, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 19];
    let ret = 0;
    path.slice(1).forEach((c, k) => (ret += 0.9 ** k * ag.outcome(path[k], 0, c).r));
    const phi = (c: number) => -0.5 * t.dist[c];
    // 11 moves: Σ_{k<11} γ^k F_k = γ^11 Φ(G) − Φ(S), and the finish (+3) is paid on move 11, discounted by γ^10
    expect(ret).toBeCloseTo(0.9 ** 11 * phi(19) - phi(10) + 3 * 0.9 ** 10, 10);
  });
});
