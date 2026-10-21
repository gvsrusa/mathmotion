import { describe, expect, it } from "vitest";
import {
  GRID_PRESETS, MCControlAgent, MCPredictor, TDLambdaPredictor, TabularAgent, buildMDP, epsilonSoft, evaluatePolicyTable, liveStates,
  parseGrid, policyEvaluation, randomWalk, returnsOf, rollout, sampleEpisode, shortestPathLength, valueIteration,
} from "@/lib/ml/rl";
import {
  BanditLearner, betaPdf, gradientBanditUpdate, klBernoulli, laiRobbinsConstant, meanRegret, runBandit, sampleBeta, sampleGamma, softmaxPrefs, ucbScore,
} from "@/lib/ml/bandits";
import { makeRng } from "@/lib/ml/nn";

const rms = (V: ArrayLike<number>, idx: number[], truth: number[]) => Math.sqrt(idx.reduce((s, i, k) => s + (V[i] - truth[k]) ** 2, 0) / idx.length);

describe("policies and returns", () => {
  it("returns are discounted sums computed backwards", () => {
    const G = returnsOf([{ s: 0, a: 0, r: 1 }, { s: 1, a: 0, r: 0 }, { s: 2, a: 0, r: 2 }], 0.5);
    expect(Array.from(G)).toEqual([1.5, 1, 2]);
  });
  it("stochastic evaluation equals deterministic evaluation for a one-hot table", () => {
    const m = buildMDP(parseGrid(GRID_PRESETS.classic), {}, 0.2);
    const { policy } = valueIteration(m, 0.9, 1e-12);
    const a = evaluatePolicyTable(m, epsilonSoft(m, policy, 0), 0.9, 1e-12);
    const b = policyEvaluation(m, policy, 0.9, 1e-12);
    for (const s of liveStates(m)) expect(a[s]).toBeCloseTo(b[s], 8);
  });
  it("random walk true values are 1/6 … 5/6", () => {
    const { m, P, states, truth } = randomWalk();
    const V = evaluatePolicyTable(m, P, 1, 1e-13);
    states.forEach((s, k) => expect(V[s]).toBeCloseTo(truth[k], 8));
    expect(m.start).toBe(3);
  });
  it("shortest path by BFS: corridor and cliff", () => {
    expect(shortestPathLength(buildMDP(parseGrid(["S...G"])))).toBe(4);
    expect(shortestPathLength(buildMDP(parseGrid(GRID_PRESETS.cliff)))).toBe(13);
    expect(shortestPathLength(buildMDP(parseGrid(GRID_PRESETS.quest)))).toBe(12);
    expect(Number.isNaN(shortestPathLength(buildMDP(parseGrid(["S#G"]))))).toBe(true);
  });
});

describe("Monte Carlo", () => {
  it("first-visit MC converges to V^π on the random walk", () => {
    const { m, P, states, truth } = randomWalk();
    const mc = new MCPredictor(m.cells.length, true);
    const rng = makeRng(4);
    for (let i = 0; i < 4000; i++) mc.update(sampleEpisode(m, P, rng).steps, 1);
    expect(rms(mc.V, states, truth)).toBeLessThan(0.02);
  });
  it("every-visit and first-visit both approach V^π on the slippery 4×3 world", () => {
    const m = buildMDP(parseGrid(GRID_PRESETS.classic), {}, 0.2);
    const { policy } = valueIteration(m, 1, 1e-12);
    const P = epsilonSoft(m, policy, 0);
    const truth = evaluatePolicyTable(m, P, 1);
    for (const fv of [true, false]) {
      const mc = new MCPredictor(m.cells.length, fv);
      const rng = makeRng(9);
      for (let i = 0; i < 3000; i++) mc.update(sampleEpisode(m, P, rng).steps, 1);
      expect(Math.abs(mc.V[m.start] - truth[m.start])).toBeLessThan(0.03);
    }
  });
  it("MC control finds a route to the goal", () => {
    const m = buildMDP(parseGrid(["S...", ".#..", "...G"]), { step: -0.04 });
    const ag = new MCControlAgent(m, 1, 0.2, 3, 200);
    for (let i = 0; i < 600; i++) ag.runEpisode();
    expect(m.cells[rollout(m, ag.policy()).at(-1)!]).toBe("G");
  });
});

describe("TD(λ)", () => {
  it("TD(0) converges on the random walk and beats constant-α MC early (Sutton & Barto Fig. 6.2)", () => {
    const { m, P, states, truth } = randomWalk();
    let tdErr = 0;
    let mcErr = 0;
    const runs = 100;
    for (let run = 0; run < runs; run++) {
      const rng = makeRng(100 + run);
      const td = new TDLambdaPredictor(m.cells.length, 0.1, 1, 0, "accumulating", 0.5);
      const mc = new MCPredictor(m.cells.length, false, 0.1);
      mc.V.fill(0.5);
      for (let e = 0; e < 100; e++) {
        const ep = sampleEpisode(m, P, rng);
        ep.steps.forEach((x, t) => td.step(x.s, x.r, t + 1 < ep.steps.length ? ep.steps[t + 1].s : ep.end, t + 1 === ep.steps.length));
        mc.update(ep.steps, 1);
      }
      tdErr += rms(td.V, states, truth) / runs;
      mcErr += rms(mc.V, states, truth) / runs;
    }
    expect(tdErr).toBeLessThan(mcErr);
    expect(tdErr).toBeLessThan(0.13);
  });
  it("first TD(0) update from V = 0.5 changes only the cell next to the goal", () => {
    const { m } = randomWalk();
    const td = new TDLambdaPredictor(m.cells.length, 0.1, 1, 0, "accumulating", 0.5);
    expect(td.step(3, 0, 4, false)).toBe(0);
    expect(td.step(5, 1, 6, true)).toBeCloseTo(0.5, 12);
    expect(td.V[5]).toBeCloseTo(0.55, 12);
  });
  it("online TD(1) with a tiny step equals the every-visit MC increment (accumulating traces)", () => {
    const { m, P } = randomWalk();
    const rng = makeRng(21);
    const ep = sampleEpisode(m, P, rng);
    const alpha = 1e-7;
    const td = new TDLambdaPredictor(m.cells.length, alpha, 1, 1, "accumulating", 0.5);
    const V0 = td.V.slice();
    ep.steps.forEach((x, t) => td.step(x.s, x.r, t + 1 < ep.steps.length ? ep.steps[t + 1].s : ep.end, t + 1 === ep.steps.length));
    const G = returnsOf(ep.steps, 1);
    const want = new Float64Array(m.cells.length);
    ep.steps.forEach((x, t) => (want[x.s] += G[t] - V0[x.s]));
    for (let s = 0; s < m.cells.length; s++) expect((td.V[s] - V0[s]) / alpha).toBeCloseTo(want[s], 3);
  });
  it("replacing traces cap at 1", () => {
    const td = new TDLambdaPredictor(3, 0.1, 1, 0.9, "replacing");
    td.step(0, 0, 1, false);
    td.step(1, 0, 0, false);
    td.step(0, 0, 1, false);
    expect(td.e[0]).toBe(1);
  });
});

describe("expected SARSA", () => {
  it("solves the cliff with the optimal path at ε = 0.1 or a safe one", () => {
    const m = buildMDP(parseGrid(GRID_PRESETS.cliff), { step: -1, cliff: -100, goal: 0 });
    const ag = new TabularAgent(m, { kind: "expected-sarsa", alpha: 0.5, gamma: 1, epsilon: 0.1, seed: 3, maxSteps: 500 });
    ag.runEpisodes(400);
    expect(m.cells[rollout(m, ag.policy()).at(-1)!]).toBe("G");
    expect(ag.expectedQ(m.start)).toBeLessThanOrEqual(ag.maxQ(m.start) + 1e-12);
  });
});

describe("bandits", () => {
  it("Gamma and Beta samplers have the right means", () => {
    const rng = makeRng(5);
    let g = 0;
    let b = 0;
    let g2 = 0;
    for (let i = 0; i < 20000; i++) {
      g += sampleGamma(3, rng) / 20000;
      g2 += sampleGamma(0.5, rng) / 20000;
      b += sampleBeta(2, 6, rng) / 20000;
    }
    expect(g).toBeCloseTo(3, 1);
    expect(g2).toBeCloseTo(0.5, 1);
    expect(b).toBeCloseTo(0.25, 2);
  });
  it("Beta density integrates to 1", () => {
    let s = 0;
    for (let i = 0; i < 10000; i++) s += betaPdf((i + 0.5) / 10000, 3, 5) / 10000;
    expect(s).toBeCloseTo(1, 4);
    expect(betaPdf(0.5, 1, 1)).toBeCloseTo(1, 10);
  });
  it("UCB score: untried arms first, bonus shrinks with pulls", () => {
    expect(ucbScore(0, 0, 10)).toBe(Infinity);
    expect(ucbScore(0.5, 4, 100, Math.SQRT2)).toBeCloseTo(0.5 + Math.sqrt((2 * Math.log(100)) / 4), 12);
    expect(ucbScore(0.5, 40, 100)).toBeLessThan(ucbScore(0.5, 4, 100));
  });
  it("KL and the Lai–Robbins constant", () => {
    expect(klBernoulli(0.5, 0.6)).toBeCloseTo(0.5 * Math.log(0.5 / 0.6) + 0.5 * Math.log(0.5 / 0.4), 12);
    expect(laiRobbinsConstant([0.5, 0.6])).toBeCloseTo(0.1 / klBernoulli(0.5, 0.6), 12);
  });
  it("greedy can lock onto a bad arm; UCB and Thompson have lower regret than ε-greedy over a long run", () => {
    const probs = [0.2, 0.45, 0.55, 0.7];
    const T = 2000;
    const eg = meanRegret(probs, "epsilon-greedy", T, 60, 1, { epsilon: 0.1 });
    const ucb = meanRegret(probs, "ucb", T, 60, 1);
    const ts = meanRegret(probs, "thompson", T, 60, 1);
    const rnd = meanRegret(probs, "random", T, 20, 1);
    expect(ts[T - 1]).toBeLessThan(eg[T - 1]);
    expect(ucb[T - 1]).toBeLessThan(rnd[T - 1]);
    expect(ts[T - 1]).toBeLessThan(ucb[T - 1]);
    // uniform random: regret = T · (p* − mean p) exactly in expectation
    expect(rnd[T - 1] / T).toBeCloseTo(0.7 - (0.2 + 0.45 + 0.55 + 0.7) / 4, 1);
    // pure greedy: some runs never find the best arm → large regret in expectation
    const gr = meanRegret(probs, "greedy", T, 60, 1);
    expect(gr[T - 1]).toBeGreaterThan(ts[T - 1] * 2);
  });
  it("runs are deterministic per seed; learner counts add up", () => {
    const a = runBandit([0.3, 0.6], "thompson", 300, 7);
    const b = runBandit([0.3, 0.6], "thompson", 300, 7);
    expect(Array.from(a.choices)).toEqual(Array.from(b.choices));
    expect(a.learner.n[0] + a.learner.n[1]).toBe(300);
    const L = new BanditLearner(2, "ucb");
    expect(L.choose()).toBeGreaterThanOrEqual(0);
  });
  it("gradient bandit: rewarding one action raises its probability; equal rewards cancel against the baseline", () => {
    const H = new Float64Array(4);
    const p0 = softmaxPrefs(H)[2];
    const p = gradientBanditUpdate(H, 2, 1, 0, 0.5);
    expect(p[2]).toBeGreaterThan(p0);
    expect(p.reduce((s, x) => s + x, 0)).toBeCloseTo(1, 12);
    const H2 = new Float64Array(4);
    expect(gradientBanditUpdate(H2, 1, 1, 1, 0.5)).toEqual(softmaxPrefs(new Float64Array(4)));
  });
});
