import { describe, expect, it } from "vitest";
import {
  GRID_PRESETS, TabularAgent, buildMDP, envStep, greedyPolicy, gridToRows, liveStates, parseGrid, policyEvaluation, policyIteration, rollout, valueIteration, valueSweep,
} from "@/lib/ml/rl";
import { makeRng } from "@/lib/ml/nn";

describe("gridworld model", () => {
  it("parses maps and round-trips", () => {
    const g = parseGrid(GRID_PRESETS.classic);
    expect([g.rows, g.cols, g.start]).toEqual([3, 4, 8]);
    expect(gridToRows(g)).toEqual(GRID_PRESETS.classic);
  });
  it("transition probabilities sum to 1; walls bounce", () => {
    const m = buildMDP(parseGrid(GRID_PRESETS.classic), {}, 0.2);
    for (const s of liveStates(m)) for (let a = 0; a < 4; a++) expect(m.T[s][a].reduce((t, o) => t + o.p, 0)).toBeCloseTo(1, 12);
    // from (row 1, col 0) moving right hits the wall at (1,1): stays with prob 0.8
    const stay = m.T[4][1].find((o) => o.s === 4)!;
    expect(stay.p).toBeCloseTo(0.8, 12);
  });
  it("cliff sends Dot back to start with −100", () => {
    const m = buildMDP(parseGrid(GRID_PRESETS.cliff), { step: -1, cliff: -100, goal: 0 });
    const s = m.start;
    const o = m.T[s][1][0]; // right, into the cliff
    expect(o).toMatchObject({ s, r: -101, done: false });
  });
});

describe("dynamic programming", () => {
  it("Russell & Norvig 4×3: U(start) ≈ 0.705, U(top-left) ≈ 0.812", () => {
    // AIMA pays R(s) = −0.04 for BEING in a state and U(terminal) = ±1; we pay on ENTERING (step + cell reward).
    // With goal = 1.04, pit = −0.96 entering a terminal pays exactly ±1, and U_AIMA(s) = R(s) + V(s) = V(s) − 0.04.
    const m = buildMDP(parseGrid(GRID_PRESETS.classic), { step: -0.04, goal: 1.04, pit: -0.96 }, 0.2);
    const { V, policy } = valueIteration(m, 1, 1e-10);
    expect(V[8] - 0.04).toBeCloseTo(0.705, 3);
    expect(V[0] - 0.04).toBeCloseTo(0.812, 3);
    expect(V[2] - 0.04).toBeCloseTo(0.918, 3);
    expect(policy[8]).toBe(0); // from the start: go up
    expect(policy[6]).toBe(0); // next to the pit: go up (around), the famous detour
  });
  it("deterministic corridor: V = discounted goal reward", () => {
    const m = buildMDP(parseGrid(["S..G"]), { step: 0, goal: 1 });
    const { V, sweeps } = valueIteration(m, 0.9);
    expect(V[2]).toBeCloseTo(1, 9);
    expect(V[1]).toBeCloseTo(0.9, 9);
    expect(V[0]).toBeCloseTo(0.81, 9);
    expect(sweeps).toBeLessThanOrEqual(5);
  });
  it("one sweep spreads value one cell (the ripple)", () => {
    const m = buildMDP(parseGrid(["S...G"]), { step: 0, goal: 1 });
    let V: Float64Array = new Float64Array(5);
    V = valueSweep(m, V, 0.9).V;
    expect(Array.from(V).map((v) => +v.toFixed(3))).toEqual([0, 0, 0, 1, 0]);
    V = valueSweep(m, V, 0.9).V;
    expect(V[2]).toBeCloseTo(0.9, 9);
  });
  it("policy iteration agrees with value iteration", () => {
    const m = buildMDP(parseGrid(GRID_PRESETS.maze), { step: -0.04 }, 0.1);
    const vi = valueIteration(m, 0.95, 1e-10);
    const pi = policyIteration(m, 0.95);
    for (const s of liveStates(m)) expect(pi.V[s]).toBeCloseTo(vi.V[s], 5);
    expect(pi.iterations).toBeLessThan(20);
    const Vpe = policyEvaluation(m, vi.policy, 0.95);
    for (const s of liveStates(m)) expect(Vpe[s]).toBeCloseTo(vi.V[s], 5);
  });
  it("greedy policy reaches the goal in the maze", () => {
    const m = buildMDP(parseGrid(GRID_PRESETS.maze), { step: -0.04 });
    const { V } = valueIteration(m, 0.95);
    const path = rollout(m, greedyPolicy(m, V, 0.95));
    expect(m.cells[path.at(-1)!]).toBe("G");
    // shortest route by BFS over open cells
    const dist = new Map([[m.start, 0]]);
    const q = [m.start];
    while (q.length) {
      const c = q.shift()!;
      for (let a = 0; a < 4; a++) for (const o of m.T[c][a] ?? []) if (!dist.has(o.s)) { dist.set(o.s, dist.get(c)! + 1); if (!o.done) q.push(o.s); }
    }
    expect(path.length - 1).toBe(dist.get(m.cells.indexOf("G")));
  });
});

describe("tabular agents", () => {
  it("env sampling matches transition probabilities", () => {
    const m = buildMDP(parseGrid(GRID_PRESETS.classic), {}, 0.2);
    const rng = makeRng(3);
    let up = 0;
    for (let i = 0; i < 20000; i++) if (envStep(m, 8, 0, rng).s === 4) up++;
    expect(up / 20000).toBeCloseTo(0.8, 1);
  });
  it("Q-learning converges to the optimal values on a deterministic grid", () => {
    const m = buildMDP(parseGrid(["S..", "...", "..G"]), { step: 0, goal: 1 });
    const ag = new TabularAgent(m, { kind: "q-learning", alpha: 1, gamma: 0.9, epsilon: 0.5, seed: 2 });
    ag.runEpisodes(2000); // deterministic world: α = 1 is exact once every (s, a) has been tried
    const { V } = valueIteration(m, 0.9);
    for (const s of liveStates(m)) expect(ag.values()[s]).toBeCloseTo(V[s], 2);
    expect(m.cells[rollout(m, ag.policy()).at(-1)!]).toBe("G");
  });
  it("cliff walk: Q-learning hugs the edge, SARSA takes the safe road", () => {
    const m = buildMDP(parseGrid(GRID_PRESETS.cliff), { step: -1, cliff: -100, goal: 0 });
    const q = new TabularAgent(m, { kind: "q-learning", alpha: 0.5, gamma: 1, epsilon: 0.1, seed: 7, maxSteps: 500 });
    const s = new TabularAgent(m, { kind: "sarsa", alpha: 0.5, gamma: 1, epsilon: 0.1, seed: 7, maxSteps: 500 });
    q.runEpisodes(500);
    s.runEpisodes(500);
    const pq = rollout(m, q.policy());
    const ps = rollout(m, s.policy());
    expect(m.cells[pq.at(-1)!]).toBe("G");
    expect(m.cells[ps.at(-1)!]).toBe("G");
    expect(pq.length - 1).toBe(13); // optimal: up, 11 × right, down
    expect(ps.length - 1).toBeGreaterThan(13); // safer, longer path
    // and while exploring, SARSA's online returns are better on average (it falls less)
    const avg = (r: number[]) => r.slice(-100).reduce((a, b) => a + b, 0) / 100;
    expect(avg(s.returns)).toBeGreaterThan(avg(q.returns));
  });
  it("agents are deterministic per seed", () => {
    const m = buildMDP(parseGrid(GRID_PRESETS.open), {}, 0.1);
    const a = new TabularAgent(m, { kind: "q-learning", seed: 5 });
    const b = new TabularAgent(m, { kind: "q-learning", seed: 5 });
    a.runEpisodes(30);
    b.runEpisodes(30);
    expect(Array.from(a.Q)).toEqual(Array.from(b.Q));
    expect(a.returns).toEqual(b.returns);
  });
  it("reward hacking: with a big respawning treat the optimal policy never finishes", () => {
    const m = buildMDP(parseGrid(["S*.G"]), { step: 0, bonus: 0.5, goal: 1 });
    const { policy } = valueIteration(m, 0.95, 1e-9, 5000);
    const path = rollout(m, policy);
    expect(m.cells[path.at(-1)!]).not.toBe("G");
    const honest = valueIteration(buildMDP(parseGrid(["S*.G"]), { step: 0, bonus: 0.01, goal: 1 }), 0.95, 1e-9, 5000);
    expect(m.cells[rollout(m, honest.policy).at(-1)!]).toBe("G");
  });
});
