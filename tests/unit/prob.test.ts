import { describe, expect, it } from "vitest";
import { makeRng } from "@/lib/math/probability";
import { stationary } from "@/lib/math/stochastic";
import {
  CAT_HMM, TARGETS, anomalyScore, beliefPropagation, bruteForceHMM, cFactor, exactMarginals, fitQ, forward, gaussKL, gibbsSweep,
  hamiltonian, hmcStep, isolationCuts, isolationForest, jointProb, kdeAt, klForward, klReverse, kernel, leapfrog, looLogLik, lwSample,
  mhMatrix, mhStep, momentMatch, morningNet, normalCloud, pathProb, posteriors, priorSample, silverman, twoBumps, variableElimination,
  viterbi, withStickiness, type Evidence, type Pt,
} from "@/lib/ml/prob";

const N = 6;
const none: Evidence = new Array(N).fill(null);
const ev = (o: Record<number, 0 | 1>): Evidence => none.map((_, i) => (i in o ? o[i] : null));

describe("Bayes net: exact inference", () => {
  const net = morningNet();
  it("joint sums to 1", () => {
    let s = 0;
    for (let a = 0; a < 64; a++) s += jointProb(net, Array.from({ length: N }, (_, i) => (a >> i) & 1));
    expect(s).toBeCloseTo(1, 12);
  });
  it("priors match hand computation", () => {
    const { marg } = exactMarginals(net, none);
    expect(marg[0]).toBeCloseTo(0.3, 12);
    expect(marg[2]).toBeCloseTo(0.3 * 0.6 + 0.7 * 0.1, 12); // 0.25
  });
  it("explaining away: seeing wet shoes lowers P(overslept | late)", () => {
    const a = exactMarginals(net, ev({ 4: 1 })).marg[1];
    const b = exactMarginals(net, ev({ 4: 1, 3: 1 })).marg[1];
    expect(a).toBeGreaterThan(0.2);
    expect(b).toBeLessThan(a);
  });
  it("variable elimination equals enumeration for every query, any order", () => {
    const cases: Evidence[] = [none, ev({ 4: 1 }), ev({ 5: 1, 3: 0 }), ev({ 4: 1, 3: 1 })];
    for (const loop of [false, true]) {
      const g = morningNet(loop);
      for (const e of cases) {
        const ex = exactMarginals(g, e).marg;
        for (let q = 0; q < N; q++) {
          if (e[q] != null) continue;
          expect(variableElimination(g, q, e).p).toBeCloseTo(ex[q], 12);
          expect(variableElimination(g, q, e, [4, 2, 1, 3, 5, 0]).p).toBeCloseTo(ex[q], 12);
        }
      }
    }
  });
  it("VE also returns P(e) and the elimination order changes the largest table", () => {
    const e = ev({ 5: 1 });
    expect(variableElimination(net, 0, e).pe).toBeCloseTo(exactMarginals(net, e).pe, 12);
    // eliminating Late first joins Bus, Overslept and Frown's factor → table over {bus, slept}
    const bad = variableElimination(net, 0, none, [4]);
    const good = variableElimination(net, 0, none, [5, 4, 1, 3, 2]);
    expect(bad.steps[0].scope.length).toBeGreaterThanOrEqual(2);
    expect(good.maxSize).toBeLessThanOrEqual(bad.maxSize);
  });
});

describe("Bayes net: belief propagation", () => {
  it("is exact on the polytree", () => {
    const net = morningNet();
    for (const e of [none, ev({ 4: 1 }), ev({ 4: 1, 3: 1 }), ev({ 5: 0, 2: 1 })]) {
      const bp = beliefPropagation(net, e).beliefs;
      const ex = exactMarginals(net, e).marg;
      bp.forEach((b, i) => expect(b).toBeCloseTo(ex[i], 9));
    }
  });
  it("is only approximate once the loop is added", () => {
    const net = morningNet(true);
    const e = ev({ 4: 1, 3: 1 });
    const bp = beliefPropagation(net, e, 200).beliefs;
    const ex = exactMarginals(net, e).marg;
    const err = Math.max(...bp.map((b, i) => Math.abs(b - ex[i])));
    expect(err).toBeGreaterThan(1e-3);
    expect(err).toBeLessThan(0.2);
  });
});

describe("Bayes net: sampling agrees with exact inference", () => {
  const net = morningNet();
  it("prior sampling matches the prior marginals", () => {
    const rng = makeRng(1);
    const c = new Array(N).fill(0);
    const S = 40000;
    for (let s = 0; s < S; s++) priorSample(net, rng).forEach((v, i) => (c[i] += v));
    const ex = exactMarginals(net, none).marg;
    c.forEach((v, i) => expect(v / S).toBeCloseTo(ex[i], 1));
  });
  it("likelihood weighting and Gibbs estimate P(rain | late, frown)", () => {
    const e = ev({ 4: 1, 5: 1 });
    const exact = exactMarginals(net, e).marg[0];
    const rng = makeRng(7);
    let num = 0;
    let den = 0;
    for (let s = 0; s < 40000; s++) {
      const { x, w } = lwSample(net, e, rng);
      num += w * x[0];
      den += w;
    }
    expect(Math.abs(num / den - exact)).toBeLessThan(0.01);
    const x = [0, 0, 0, 0, 1, 1];
    let hits = 0;
    const S = 40000;
    for (let s = 0; s < 500; s++) gibbsSweep(net, x, e, rng);
    for (let s = 0; s < S; s++) {
      gibbsSweep(net, x, e, rng);
      hits += x[0];
    }
    expect(Math.abs(hits / S - exact)).toBeLessThan(0.015);
  });
});

describe("HMM", () => {
  it("Viterbi equals brute force over all paths", () => {
    const rng = makeRng(3);
    for (const s of [0, 0.5, 0.9]) {
      const h = withStickiness(CAT_HMM, s);
      for (let trial = 0; trial < 20; trial++) {
        const T = 1 + rng.int(7);
        const obs = Array.from({ length: T }, () => rng.int(3));
        const v = viterbi(h, obs);
        const bf = bruteForceHMM(h, obs);
        expect(pathProb(h, obs, v.path)).toBeCloseTo(bf.bestP, 14);
        expect(Math.exp(v.logp)).toBeCloseTo(bf.bestP, 14);
        expect(Math.exp(forward(h, obs).logLik)).toBeCloseTo(bf.total, 14);
      }
    }
  });
  it("smoothed posteriors are distributions and match brute force", () => {
    const obs = [0, 1, 2, 2, 0];
    const g = posteriors(CAT_HMM, obs);
    // brute force P(z_2 = Playful | x)
    let num = 0;
    let tot = 0;
    for (let c = 0; c < 3 ** 5; c++) {
      const path = [0, 1, 2, 3, 4].map((t) => Math.floor(c / 3 ** t) % 3);
      const p = pathProb(CAT_HMM, obs, path);
      tot += p;
      if (path[2] === 2) num += p;
    }
    expect(g[2][2]).toBeCloseTo(num / tot, 12);
    g.forEach((row) => expect(row.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12));
  });
  it("lesson example: nap, meow, zoom, zoom, nap", () => {
    const v = viterbi(CAT_HMM, [0, 1, 2, 2, 0]);
    expect(v.path).toEqual([0, 1, 2, 2, 0]);
  });
});

describe("MCMC", () => {
  it("Metropolis matrix has the target as its stationary distribution", () => {
    const pi = [0.1, 0.4, 0.2, 0.25, 0.05];
    const Q = pi.map((_, i) => pi.map((__, j) => ((j - i + 5) % 5 === 1 || (i - j + 5) % 5 === 1 ? 0.5 : 0)));
    const P = mhMatrix(pi, Q);
    stationary(P).forEach((v, i) => expect(v).toBeCloseTo(pi[i], 10));
    // detailed balance
    for (let i = 0; i < 5; i++) for (let j = 0; j < 5; j++) expect(pi[i] * P[i][j]).toBeCloseTo(pi[j] * P[j][i], 12);
  });
  it("random-walk Metropolis recovers the ridge's moments", () => {
    const T = TARGETS.ridge;
    const rng = makeRng(11);
    let x: [number, number] = [0, 0];
    let sx = 0;
    let sxx = 0;
    let sxy = 0;
    const S = 200000;
    for (let i = 0; i < S; i++) {
      const m = mhStep(T, x, 0.35, rng);
      if (m.accepted) x = m.to;
      sx += x[0];
      sxx += x[0] * x[0];
      sxy += x[0] * x[1];
    }
    expect(Math.abs(sx / S)).toBeLessThan(0.1);
    expect(sxx / S).toBeCloseTo(1.96, 0);
    expect(sxy / S / 1.4).toBeCloseTo(0.95, 1);
  });
  it("gradients match finite differences", () => {
    for (const T of Object.values(TARGETS)) {
      for (const [x, y] of [[0.3, -0.4], [1.1, 0.9], [-2, 1]]) {
        const e = 1e-6;
        const g = T.grad(x, y);
        expect(g[0]).toBeCloseTo((T.logp(x + e, y) - T.logp(x - e, y)) / (2 * e), 4);
        expect(g[1]).toBeCloseTo((T.logp(x, y + e) - T.logp(x, y - e)) / (2 * e), 4);
      }
    }
  });
  it("leapfrog nearly conserves energy; error shrinks like ε²", () => {
    const T = TARGETS.banana;
    const q0: [number, number] = [0.5, -1.4];
    const p0: [number, number] = [0.8, -0.3];
    const H0 = hamiltonian(T, q0, p0);
    const err = (eps: number) => {
      const r = leapfrog(T, q0, p0, eps, Math.round(1 / eps));
      return Math.abs(hamiltonian(T, r.q, r.p) - H0);
    };
    expect(err(0.01)).toBeLessThan(0.01);
    expect(err(0.005) / err(0.01)).toBeLessThan(0.4);
  });
  it("HMC crosses between the two hills; small-step Metropolis does not", () => {
    const T = TARGETS.hills;
    const rng = makeRng(5);
    let x: [number, number] = [...T.start];
    let right = 0;
    for (let i = 0; i < 4000; i++) {
      const m = hmcStep(T, x, 0.25, 12, rng);
      if (m.accepted) x = m.to;
      if (x[0] > 0) right++;
    }
    expect(right / 4000).toBeGreaterThan(0.2);
    x = [...T.start];
    let rightMH = 0;
    for (let i = 0; i < 4000; i++) {
      const m = mhStep(T, x, 0.1, rng);
      if (m.accepted) x = m.to;
      if (x[0] > 0) rightMH++;
    }
    expect(rightMH).toBe(0);
  });
});

describe("Variational inference", () => {
  it("numeric KL matches the Gaussian closed form", () => {
    const p = { w: [1], mu: [0.5], s: [1.2] };
    expect(klForward(p, -0.3, 0.8)).toBeCloseTo(gaussKL(0.5, 1.2, -0.3, 0.8), 6);
    expect(klReverse(p, -0.3, 0.8)).toBeCloseTo(gaussKL(-0.3, 0.8, 0.5, 1.2), 6);
  });
  it("forward KL fit = moment matching (covers both bumps)", () => {
    const p = twoBumps(4);
    const [mu, s] = momentMatch(p);
    expect(mu).toBeCloseTo(0, 12);
    expect(s).toBeCloseTo(Math.sqrt(0.36 + 4), 12);
    const [fm, fs] = fitQ(p, "forward", 1, 1, 600);
    expect(fm).toBeCloseTo(mu, 2);
    expect(fs).toBeCloseTo(s, 2);
  });
  it("reverse KL fit hugs one bump (mode seeking)", () => {
    const p = twoBumps(4);
    const [rm, rs] = fitQ(p, "reverse", 1, 1, 600);
    expect(rm).toBeCloseTo(2, 1);
    expect(rs).toBeCloseTo(0.6, 1);
    expect(klReverse(p, rm, rs)).toBeCloseTo(Math.log(2), 2); // q sits on half the mass
    expect(klReverse(p, 0, Math.sqrt(4.36))).toBeGreaterThan(klReverse(p, rm, rs));
  });
});

describe("KDE", () => {
  it("each kernel and the KDE integrate to 1", () => {
    const xs = [-1, 0.2, 0.3, 2.5];
    for (const k of ["gauss", "epan", "box"] as const) {
      let s = 0;
      let sk = 0;
      for (let x = -10; x <= 10; x += 0.001) {
        s += kdeAt(xs, 0.5, k, x) * 0.001;
        sk += kernel(k, x) * 0.001;
      }
      expect(s).toBeCloseTo(1, 2);
      expect(sk).toBeCloseTo(1, 2);
    }
  });
  it("Silverman's rule on a known sample", () => {
    const xs = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    // sd = 3.02765, IQR = 4.5 → 4.5/1.34 = 3.3582 → min = sd; h = 0.9·3.02765·10^−0.2
    expect(silverman(xs)).toBeCloseTo(0.9 * Math.sqrt(110 / 12) * 10 ** -0.2, 9);
  });
  it("leave-one-out likelihood peaks at a moderate bandwidth", () => {
    const rng = makeRng(2);
    const xs = Array.from({ length: 80 }, () => (rng.next() < 0.5 ? -2 : 2) + 0.6 * rng.normal());
    const tiny = looLogLik(xs, 0.01, "gauss");
    const mid = looLogLik(xs, 0.4, "gauss");
    const huge = looLogLik(xs, 5, "gauss");
    expect(mid).toBeGreaterThan(tiny);
    expect(mid).toBeGreaterThan(huge);
  });
});

describe("Isolation forest", () => {
  it("c(n) values", () => {
    expect(cFactor(1)).toBe(0);
    expect(cFactor(2)).toBe(1);
    expect(cFactor(256)).toBeCloseTo(2 * (Math.log(255) + 0.5772156649) - (2 * 255) / 256, 9);
  });
  it("an outlier scores high and is isolated in fewer cuts", () => {
    const rng = makeRng(4);
    const pts: Pt[] = [...normalCloud(rng, 80), [3.6, -2.6]];
    const f = isolationForest(pts, rng, 200, 64);
    const out = anomalyScore(f, pts[80]);
    const inl = anomalyScore(f, [-0.6, -0.4]);
    expect(out).toBeGreaterThan(0.6);
    expect(inl).toBeLessThan(0.5);
    let co = 0;
    let ci = 0;
    for (let k = 0; k < 200; k++) {
      co += isolationCuts(pts, 80, rng, [-4, 4, -3, 3]).length;
      ci += isolationCuts(pts, 1, rng, [-4, 4, -3, 3]).length;
    }
    expect(co).toBeLessThan(ci / 2);
  });
  it("each cut lies inside its cell and ends with the target alone", () => {
    const rng = makeRng(9);
    const pts = normalCloud(rng, 30);
    const cuts = isolationCuts(pts, 5, rng, [-4, 4, -3, 3]);
    expect(cuts[cuts.length - 1].left).toBe(1);
    for (const c of cuts) {
      const [lo, hi] = c.dim === 0 ? [c.cell[0], c.cell[1]] : [c.cell[2], c.cell[3]];
      expect(c.v).toBeGreaterThanOrEqual(lo);
      expect(c.v).toBeLessThanOrEqual(hi);
    }
  });
});
