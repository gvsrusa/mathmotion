import { describe, expect, it } from "vitest";
import {
  CELLS, HYPER, LANDSCAPES, SATURATION, acceptProb, accuracySE, annealStep, beeswarm, boTrials, bestOf, brier, cholesky, chouldechovaFpr,
  crossover, ece, ensembleForecasts, expectedImprovement, expectedScore, fairnessGaps, fitTemperature, fromBits, gaGeneration, gpPosterior,
  gridTrials, groupRates, heights, hillStep, initMF, initSearch, makeCalibrationData, makeGroup, makeTasteWorld, matchThreshold, nll, predict,
  probTopFraction, propose, raceAverage, randomTrials, reliabilityBins, rmse, saturationScore, scaled, searchStep, sgdEpoch, sigmoid, simulateExam,
  toBits, wilson, yearsToHuman, type Cell,
} from "@/lib/ml/trust";
import { makeRng } from "@/lib/math/probability";

describe("fairness: per-group thresholds", () => {
  const A = makeGroup({ base: 0.5 });
  const B = makeGroup({ base: 0.3 });
  it("groups have the requested size and base rate, sorted by score", () => {
    expect(A).toHaveLength(100);
    expect(B.filter((p) => p.y).length).toBe(30);
    for (let i = 1; i < A.length; i++) expect(A[i].score).toBeGreaterThanOrEqual(A[i - 1].score);
  });
  it("confusion counts add up and rates match their definitions", () => {
    const r = groupRates(B, 0.5);
    expect(r.tp + r.fp + r.fn + r.tn).toBe(100);
    expect(r.sel).toBeCloseTo((r.tp + r.fp) / 100, 12);
    expect(r.tpr).toBeCloseTo(r.tp / 30, 12);
    expect(r.ppv).toBeCloseTo(r.tp / (r.tp + r.fp), 12);
    expect(groupRates(B, 1.01).ppv).toBeNaN();
  });
  it("same score model + same threshold ⇒ equal opportunity (≈), but parity and precision differ", () => {
    const g = fairnessGaps(groupRates(A, 0.5), groupRates(B, 0.5));
    expect(g.opportunity).toBeLessThanOrEqual(0.04);
    expect(g.parity).toBeGreaterThan(0.1);
    expect(g.precision).toBeGreaterThan(0.08);
  });
  it("identical groups at the same threshold satisfy all three rules exactly", () => {
    const g = fairnessGaps(groupRates(A, 0.5), groupRates(makeGroup({ base: 0.5 }), 0.5));
    expect(g).toEqual({ parity: 0, opportunity: 0, precision: 0 });
  });
  it("matching one rule breaks another when base rates differ (impossibility, live)", () => {
    for (const tA of [0.3, 0.4, 0.5, 0.6, 0.7]) {
      const rA = groupRates(A, tA);
      for (const c of ["parity", "opportunity", "precision"] as const) {
        const g = fairnessGaps(rA, groupRates(B, matchThreshold(A, tA, B, c)));
        expect(g[c]).toBeLessThan(0.05);
        expect([g.parity, g.opportunity, g.precision].filter((x) => x <= 0.04).length).toBeLessThan(3);
      }
    }
    // within the 0.04 tolerance, all three hold only in the loophole: almost nobody picked, and nobody wrongly
    for (let a = 0; a <= 100; a++)
      for (let b = 0; b <= 100; b++) {
        const ra = groupRates(A, a / 100), rb = groupRates(B, b / 100);
        const g = fairnessGaps(ra, rb);
        if ([g.parity, g.opportunity, g.precision].every((x) => x <= 0.04)) {
          expect(Math.max(ra.sel, rb.sel)).toBeLessThanOrEqual(0.15);
          expect(ra.fp + rb.fp).toBe(0);
        }
      }
  });
  it("Chouldechova's identity FPR = p/(1−p)·(1−PPV)/PPV·TPR holds for every threshold", () => {
    for (const t of [0.2, 0.35, 0.5, 0.65, 0.8]) {
      const r = groupRates(B, t);
      expect(chouldechovaFpr(r.base, r.ppv, r.tpr)).toBeCloseTo(r.fpr, 12);
    }
  });
  it("beeswarm keeps same-level dots at least one diameter apart", () => {
    const xs = A.map((a) => a.score * 400);
    const lv = beeswarm(xs, 9);
    for (let i = 0; i < xs.length; i++) for (let j = i + 1; j < xs.length; j++) if (lv[i] === lv[j]) expect(Math.abs(xs[i] - xs[j])).toBeGreaterThanOrEqual(9 - 1e-9);
  });
});

describe("calibration", () => {
  it("bins and ECE: perfectly calibrated forecasts have ECE 0", () => {
    const fs = [{ p: 0.25, y: 1 as const }, { p: 0.25, y: 0 as const }, { p: 0.25, y: 0 as const }, { p: 0.25, y: 0 as const }];
    expect(ece(fs)).toBeCloseTo(0, 12);
    const b = reliabilityBins(fs)[2];
    expect(b).toMatchObject({ n: 4, conf: 0.25, acc: 0.25 });
    expect(ece([{ p: 0.9, y: 0 }, { p: 0.9, y: 1 }])).toBeCloseTo(0.4, 12);
  });
  it("log loss and Brier score match hand values", () => {
    expect(nll([{ p: 0.8, y: 1 }, { p: 0.8, y: 0 }])).toBeCloseTo(-(Math.log(0.8) + Math.log(0.2)) / 2, 12);
    expect(brier([{ p: 0.8, y: 1 }, { p: 0.8, y: 0 }])).toBeCloseTo((0.04 + 0.64) / 2, 12);
  });
  const val = makeCalibrationData({ seed: 3, memberNoise: 3 });
  const test = makeCalibrationData({ seed: 9, memberNoise: 3 });
  it("temperature fit on an overconfident model finds T > 1 at the NLL minimum and cuts test ECE", () => {
    const { T } = fitTemperature(val.logits, val.ys);
    expect(T).toBeGreaterThan(1.8);
    expect(T).toBeLessThan(3.2);
    const f = (t: number) => nll(scaled(val.logits, val.ys, t));
    expect(f(T)).toBeLessThanOrEqual(f(T * 1.05));
    expect(f(T)).toBeLessThanOrEqual(f(T / 1.05));
    expect(ece(scaled(test.logits, test.ys, T))).toBeLessThan(ece(scaled(test.logits, test.ys, 1)) / 2);
  });
  it("averaging an ensemble beats a single member on calibration and log loss", () => {
    const ens = ensembleForecasts(test);
    const one = scaled(test.members[0], test.ys, 1);
    expect(ece(ens)).toBeLessThan(ece(one));
    expect(nll(ens)).toBeLessThan(nll(one));
    expect(ens.every((f) => (f.spread ?? 0) >= 0)).toBe(true);
  });
  it("data shift breaks a calibration tuned at home", () => {
    const { T } = fitTemperature(val.logits, val.ys);
    const shifted = makeCalibrationData({ seed: 9, memberNoise: 3, shift: 1 });
    expect(ece(scaled(shifted.logits, shifted.ys, T))).toBeGreaterThan(ece(scaled(test.logits, test.ys, T)) + 0.04);
  });
});

describe("evals & benchmarks", () => {
  it("expected contaminated score", () => {
    expect(expectedScore(0.6, 0.3)).toBeCloseTo(0.72, 12);
    expect(expectedScore(0.5, 0)).toBe(0.5);
  });
  it("Wilson interval contains p and is narrower with more questions", () => {
    const [lo, hi] = wilson(70, 100);
    expect(lo).toBeLessThan(0.7);
    expect(hi).toBeGreaterThan(0.7);
    const [lo2, hi2] = wilson(700, 1000);
    expect(hi2 - lo2).toBeLessThan(hi - lo);
    expect(accuracySE(0.5, 100)).toBeCloseTo(0.05, 12);
  });
  it("simulated exams average to the formula; leaks nest; rephrasing removes the boost", () => {
    let s = 0, fr = 0;
    for (let seed = 1; seed <= 400; seed++) {
      const e = simulateExam({ skill: 0.6, leak: 0.3, seed });
      s += e.score;
      fr += e.freshScore;
    }
    expect(s / 400).toBeCloseTo(0.72, 1);
    expect(fr / 400).toBeCloseTo(0.6, 1);
    const a = simulateExam({ skill: 0.5, leak: 0.2, seed: 5 });
    const b = simulateExam({ skill: 0.5, leak: 0.4, seed: 5 });
    a.leaked.forEach((l, i) => l && expect(b.leaked[i]).toBe(true));
    expect(a.leaked.filter(Boolean)).toHaveLength(20);
    const r = simulateExam({ skill: 0.5, leak: 0.4, seed: 5, rephrase: true });
    expect(r.score).toBeCloseTo(simulateExam({ skill: 0.5, leak: 0, seed: 5 }).score, 12);
    expect(r.score).toBe(r.freshScore);
    const z = simulateExam({ skill: 0.5, leak: 0, seed: 8 });
    expect(z.score).toBe(z.freshScore);
  });
  it("illustrative saturation curves start at their launch score and each reaches human level", () => {
    for (const c of SATURATION) {
      expect(saturationScore(c, c.launch)).toBeCloseTo(c.start, 9);
      expect(saturationScore(c, c.launch - 1)).toBeNaN();
      expect(Number.isFinite(yearsToHuman(c))).toBe(true);
    }
    const yrs = SATURATION.map(yearsToHuman);
    expect(yrs[0]).toBeGreaterThan(yrs[yrs.length - 1]);
  });
});

describe("recommender: matrix factorisation", () => {
  it("prediction is μ + u·v", () => {
    const mf = initMF(2, 2, 2, 3);
    mf.U[0] = [1, 2];
    mf.V[1] = [0.5, -1];
    expect(predict(mf, 0, 1)).toBeCloseTo(3 + 0.5 - 2, 12);
  });
  it("SGD recovers a fully observed rank-2 matrix", () => {
    const rng = makeRng(2);
    const U = Array.from({ length: 6 }, () => [rng.normal(), rng.normal()]);
    const V = Array.from({ length: 5 }, () => [rng.normal(), rng.normal()]);
    const cells: Cell[] = [];
    U.forEach((u, i) => V.forEach((v, j) => cells.push([i, j, 3 + u[0] * v[0] + u[1] * v[1]])));
    const mf = initMF(6, 5, 2, 3, 1);
    for (let e = 0; e < 3000; e++) sgdEpoch(mf, cells, 0.02, 0);
    expect(rmse(mf, cells, -Infinity, Infinity)).toBeLessThan(0.01);
  });
  it("on the snack world, rank 2 beats the global average on hidden ratings and training lowers training error", () => {
    const w = makeTasteWorld();
    const mu = w.train.reduce((s, c) => s + c[2], 0) / w.train.length;
    const mf = initMF(8, 8, 2, mu);
    const first = sgdEpoch(mf, w.train, 0.03, 0.05);
    for (let e = 0; e < 1500; e++) sgdEpoch(mf, w.train, 0.03, 0.05);
    expect(rmse(mf, w.train)).toBeLessThan(first);
    const base = Math.sqrt(w.test.reduce((s, c) => s + (c[2] - mu) ** 2, 0) / w.test.length);
    expect(rmse(mf, w.test)).toBeLessThan(0.75 * base);
    expect(w.users).toHaveLength(8);
    expect(w.train.some((c) => c[0] === 7)).toBe(false);
  });
});

describe("local search", () => {
  it("Metropolis acceptance", () => {
    expect(acceptProb(0.1, 0.5)).toBe(1);
    expect(acceptProb(-0.2, 0.1)).toBeCloseTo(Math.exp(-2), 12);
    expect(acceptProb(-0.2, 0)).toBe(0);
  });
  it("proposals are within radius, never zero, null out of range", () => {
    const r = makeRng(1);
    for (let k = 0; k < 500; k++) {
      const y = propose(50, 5, r, 100)!;
      expect(Math.abs(y - 50)).toBeGreaterThan(0);
      expect(Math.abs(y - 50)).toBeLessThanOrEqual(5);
    }
    let nulls = 0;
    for (let k = 0; k < 500; k++) if (propose(0, 3, r, 100) === null) nulls++;
    expect(nulls).toBeGreaterThan(0);
  });
  it("hill climbing never goes down", () => {
    const h = heights("hills");
    const r = makeRng(3);
    let x = 1000;
    for (let k = 0; k < 2000; k++) {
      const y = hillStep(h, x, 2000, r);
      expect(h[y]).toBeGreaterThanOrEqual(h[x]);
      x = y;
    }
  });
  it("annealing at fixed T samples the Boltzmann distribution π(x) ∝ e^{f(x)/T}", () => {
    const h = [0, 0.3, 0.1, 0.5, 0.2];
    const T = 0.2;
    const r = makeRng(9);
    const counts = new Array(5).fill(0);
    let x = 0;
    const n = 400000;
    for (let k = 0; k < n; k++) {
      x = annealStep(h, x, T, 1, r);
      counts[x]++;
    }
    const z = h.reduce((s, v) => s + Math.exp(v / T), 0);
    h.forEach((v, i) => expect(counts[i] / n).toBeCloseTo(Math.exp(v / T) / z, 2));
  });
  it("bit genomes, crossover and elitist generations", () => {
    expect(toBits(5, 4)).toEqual([0, 1, 0, 1]);
    expect(fromBits([1, 0, 1, 1])).toBe(11);
    expect(crossover(0b1111000011110000, 0b0000111100001111, 4, 16)).toBe(0b1111111100001111);
    const h = heights("hills");
    const r = makeRng(4);
    let pop = Array.from({ length: 12 }, () => r.int(CELLS));
    let best = Math.max(...pop.map((c) => h[c]));
    for (let g = 0; g < 50; g++) {
      pop = gaGeneration(h, pop, r);
      const b = Math.max(...pop.map((c) => h[c]));
      expect(b).toBeGreaterThanOrEqual(best);
      best = b;
      expect(pop).toHaveLength(12);
    }
  });
  it("on bumpy hills, annealing usually beats hill climbing; on the needle everyone mostly fails", () => {
    const wins = (land: "hills" | "needle") => {
      const h = heights(land);
      const top = h.reduce((m, v) => Math.max(m, v), 0);
      const w = { hc: 0, sa: 0, ga: 0 };
      for (let seed = 1; seed <= 40; seed++) {
        let s = initSearch(h, Math.round(0.06 * CELLS), 0.5, seed);
        const r = makeRng(seed);
        while (s.evals < 1200) s = searchStep(h, s, r);
        for (const m of ["hc", "sa", "ga"] as const) if (s.best[m] >= top - 0.01) w[m]++;
      }
      return w;
    };
    const hills = wins("hills");
    expect(hills.hc).toBe(0);
    expect(hills.sa).toBeGreaterThan(16);
    expect(hills.ga).toBeGreaterThan(30);
    const needle = wins("needle");
    expect(needle.hc + needle.sa + needle.ga).toBeLessThan(40);
    expect(Object.keys(LANDSCAPES)).toHaveLength(3);
  });
});

describe("hyperparameter search", () => {
  it("grid points are k×k cell centres; random points are seeded", () => {
    expect(gridTrials(4)).toEqual([[0.25, 0.25], [0.25, 0.75], [0.75, 0.25], [0.75, 0.75]]);
    expect(randomTrials(3, 7)).toEqual(randomTrials(3, 7));
    expect(new Set(gridTrials(9).map((p) => p[0])).size).toBe(3);
  });
  it("Cholesky reproduces the matrix", () => {
    const A = [[4, 2, 0.4], [2, 3, 0.5], [0.4, 0.5, 2]];
    const L = cholesky(A);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) expect(L[i].reduce((s, v, k) => s + v * L[j][k], 0)).toBeCloseTo(A[i][j], 12);
  });
  it("GP interpolates its data (tiny noise) and is unsure far away", () => {
    const X: [number, number][] = [[0.2, 0.2], [0.8, 0.5], [0.4, 0.9]];
    const y = [0.6, 0.9, 0.7];
    const { mean, sd } = gpPosterior(X, y, [...X, [0.95, 0.05]]);
    for (let i = 0; i < 3; i++) {
      expect(mean[i]).toBeCloseTo(y[i], 2);
      expect(sd[i]).toBeLessThan(0.01);
    }
    expect(sd[3]).toBeGreaterThan(0.05);
  });
  it("expected improvement: closed form and limits", () => {
    expect(expectedImprovement(1, 0, 0.5, 0)).toBeCloseTo(0.5, 12);
    expect(expectedImprovement(0.5, 1, 0.5, 0)).toBeCloseTo(1 / Math.sqrt(2 * Math.PI), 9);
    expect(expectedImprovement(0.5, 0.2, 0.5)).toBeGreaterThan(expectedImprovement(0.5, 0.1, 0.5));
  });
  it("Bergstra & Bengio: when one knob matters, random beats a 3×3 grid on average, and BO beats both", () => {
    const f = HYPER["one-matters"].f;
    const r = raceAverage(f, 9, 60, 100);
    expect(r.random).toBeGreaterThan(r.grid + 0.1);
    expect(r.bo).toBeGreaterThan(r.random);
    expect(boTrials(f, 9, 3)).toHaveLength(9);
    expect(bestOf(f, gridTrials(9))).toBeCloseTo(f(5 / 6, 5 / 6) > f(0.5, 0.5) ? f(5 / 6, 5 / 6) : f(0.5, 5 / 6), 9);
  });
  it("chance that n random trials hit the top 5%", () => {
    expect(probTopFraction(0.05, 60)).toBeCloseTo(0.954, 3);
    expect(probTopFraction(0.05, 1)).toBeCloseTo(0.05, 12);
  });
  it("sigmoid sanity", () => expect(sigmoid(0)).toBe(0.5));
});
