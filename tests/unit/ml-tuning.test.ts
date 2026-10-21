import { describe, expect, it } from "vitest";
import { encodeChars, forward, mulberry32, randomGPT, type GPTConfig } from "@/lib/ml/gpt";
import {
  Tuner, adapterFromFlat, adapterParamCount, adapterToFlat, btGrad, btLogLik, createAdapter, dpoGrad, dpoLoss, effectiveRank,
  energy, fitBT, fitLinearBT, flattenGPT, implicitReward, klDiv, klObjective, klObjectiveGrad, klOptimalPolicy, loraBreakEven,
  loraParams, lowRank, lowRankError, mergeAdapter, residualAt, seqLogProb, slotGrads, softmaxArr, svd, tunePass, type Adapter, type LoraTarget,
} from "@/lib/ml/tuning";
import { CATCHPHRASE, GENERAL_PROBE, dotStyle, instructionCorrect, instructions, isKind, preferencePairs } from "@/lib/ml/tuneData";
import { TINY_VOCAB } from "@/lib/ml/loadGpt";

const cfg: GPTConfig = { vocab: [..."abcdefg ."], nLayer: 2, nHead: 2, dModel: 8, dFF: 16, ctx: 12, pos: "learned" };
function spicy(seed = 4) {
  const m = randomGPT(cfg, seed);
  const r = mulberry32(seed + 1);
  const bump = (a: Float32Array, k: number) => a.forEach((v, i) => (a[i] = v * k + 0.05 * (r() - 0.5)));
  for (const L of m.weights.layers) [L.wq, L.wk, L.wv, L.wo, L.w1, L.w2].forEach((a) => bump(a, 30));
  bump(m.weights.wte, 30);
  bump(m.weights.wpe, 20);
  return m;
}
const ex = { tokens: [0, 3, 1, 4, 2, 2, 1, 5, 7, 6], from: 3 };
const targetsAll: LoraTarget[] = ([0, 1] as const).flatMap((layer) => (["wq", "wk", "wv", "wo", "w1", "w2"] as const).map((mat) => ({ layer, mat })));

/** NLL of the adapted model, for finite differences. */
const nll = (m: ReturnType<typeof spicy>, a: Adapter) => -seqLogProb(mergeAdapter(m, a), ex);

function randomise(a: Adapter, seed: number) {
  const r = mulberry32(seed);
  for (const s of a.slots) for (const x of [s.A, s.B, s.D]) if (x) x.forEach((_, i) => (x[i] = (r() - 0.5) * 0.6));
}

describe("LoRA forward/backward", () => {
  it("tunePass log-likelihood equals lib/ml/gpt.ts forward", () => {
    const m = spicy();
    const tr = forward(m, ex.tokens.slice(0, -1));
    let lp = 0;
    for (let t = ex.from - 1; t < ex.tokens.length - 1; t++) lp += Math.log(tr.probs[t][ex.tokens[t + 1]]);
    expect(seqLogProb(m, ex)).toBeCloseTo(lp, 4);
  });

  it("a fresh adapter changes nothing (B = 0)", () => {
    const m = spicy();
    const a = createAdapter(cfg, { rank: 2, targets: targetsAll });
    expect(seqLogProb(mergeAdapter(m, a), ex)).toBeCloseTo(seqLogProb(m, ex), 6);
  });

  for (const rank of [2, "full"] as const)
    it(`adapter gradients match finite differences (${rank})`, () => {
      const m = spicy();
      const a = createAdapter(cfg, { rank, targets: targetsAll, seed: 2 });
      randomise(a, 9);
      const G = new Map<string, Float32Array>();
      for (const s of a.slots) G.set(`${s.layer}.${s.mat}`, new Float32Array(s.din * s.dout));
      tunePass(mergeAdapter(m, a), ex, G, 1);
      let worst = 0;
      for (const s of a.slots) {
        const out = s.D ? [new Float32Array(s.D.length)] : [new Float32Array(s.A!.length), new Float32Array(s.B!.length)];
        slotGrads(a, s, G.get(`${s.layer}.${s.mat}`)!, out);
        const arrs = s.D ? [s.D] : [s.A!, s.B!];
        arrs.forEach((x, k) => {
          for (let i = 0; i < x.length; i += 5) {
            const x0 = x[i], e = 1e-2;
            x[i] = x0 + e;
            const up = nll(m, a);
            x[i] = x0 - e;
            const dn = nll(m, a);
            x[i] = x0;
            const num = (up - dn) / (2 * e);
            worst = Math.max(worst, Math.abs(num - out[k][i]) / (2e-3 + Math.abs(num) + Math.abs(out[k][i])));
          }
        });
      }
      expect(worst).toBeLessThan(3e-2);
    });

  it("cached frozen prefix gives the same gradients as the full pass", () => {
    const m = spicy();
    const G1 = new Map([["1.w1", new Float32Array(8 * 16)]]), G2 = new Map([["1.w1", new Float32Array(8 * 16)]]);
    const a = tunePass(m, ex, G1, 1);
    const b = tunePass(m, ex, G2, 1, { startLayer: 1, x0: residualAt(m, ex, 1) });
    expect(b.logp).toBeCloseTo(a.logp, 5);
    G1.get("1.w1")!.forEach((v, i) => expect(G2.get("1.w1")![i]).toBeCloseTo(v, 5));
  });

  it("SFT steps lower the loss; merge/serialise round-trips", () => {
    const m = spicy();
    const tu = new Tuner(m, { rank: 2, targets: [{ layer: 1, mat: "wq" }, { layer: 1, mat: "w2" }], lr: 2e-2 });
    const first = tu.stepSFT([ex]);
    let last = first;
    for (let i = 0; i < 40; i++) last = tu.stepSFT([ex]);
    expect(last).toBeLessThan(first * 0.7);
    const copy = adapterFromFlat(cfg, { rank: 2, alpha: tu.adapter.alpha, targets: tu.adapter.slots }, adapterToFlat(tu.adapter));
    expect(seqLogProb(mergeAdapter(m, copy), ex)).toBeCloseTo(seqLogProb(tu.merged(), ex), 5);
    expect(flattenGPT(m).length).toBe(flattenGPT(tu.merged()).length);
  });

  it("DPO steps raise the chosen answer relative to the rejected one", () => {
    const m = spicy();
    const chosen = { tokens: [0, 3, 1, 4, 2], from: 3 }, rejected = { tokens: [0, 3, 1, 5, 6], from: 3 };
    const pair = { chosen, rejected, refChosen: seqLogProb(m, chosen), refRejected: seqLogProb(m, rejected) };
    const tu = new Tuner(m, { rank: 2, targets: targetsAll, lr: 1e-2 });
    const s0 = tu.stepDPO([pair], 0.5);
    expect(s0.margin).toBeCloseTo(0, 6);
    expect(s0.loss).toBeCloseTo(Math.log(2), 6);
    let s = s0;
    for (let i = 0; i < 30; i++) s = tu.stepDPO([pair], 0.5);
    expect(s.margin).toBeGreaterThan(1);
    expect(s.loss).toBeLessThan(Math.log(2));
  });
});

describe("LoRA counting", () => {
  it("r·(in + out) numbers versus in·out", () => {
    expect(loraParams(64, 64, 4)).toBe(512);
    expect(loraParams(4096, 4096, 8)).toBe(65536);
    expect(adapterParamCount({ dModel: 64, dFF: 256 }, [{ layer: 1, mat: "wq" }, { layer: 1, mat: "w1" }], 4)).toBe(4 * 128 + 4 * 320);
    expect(adapterParamCount({ dModel: 64, dFF: 256 }, [{ layer: 1, mat: "w1" }], "full")).toBe(64 * 256);
    expect(loraBreakEven(64, 64)).toBe(32);
  });
});

describe("DPO maths", () => {
  it("loss, gradient (finite differences) and implicit reward", () => {
    const [lw, ll, rw, rl, b] = [-3.2, -2.1, -3.0, -2.5, 0.7];
    expect(dpoLoss(b, rw, rl, rw, rl)).toBeCloseTo(Math.log(2), 12);
    const g = dpoGrad(b, lw, ll, rw, rl), e = 1e-6;
    expect(g[0]).toBeCloseTo((dpoLoss(b, lw + e, ll, rw, rl) - dpoLoss(b, lw - e, ll, rw, rl)) / (2 * e), 6);
    expect(g[1]).toBeCloseTo((dpoLoss(b, lw, ll + e, rw, rl) - dpoLoss(b, lw, ll - e, rw, rl)) / (2 * e), 6);
    expect(g[0]).toBeCloseTo(-g[1], 12);
    // loss = −log σ(implicit reward gap)
    const gap = implicitReward(b, lw, rw) - implicitReward(b, ll, rl);
    expect(dpoLoss(b, lw, ll, rw, rl)).toBeCloseTo(Math.log1p(Math.exp(-gap)), 10);
  });
});

describe("Bradley–Terry", () => {
  it("MLE has zero gradient and recovers true scores from many comparisons", () => {
    const truth = [1.5, 0.5, 0, -2];
    const r = mulberry32(3);
    const data = [];
    for (let k = 0; k < 6000; k++) {
      const i = Math.floor(r() * 4), j = (i + 1 + Math.floor(r() * 3)) % 4;
      const p = 1 / (1 + Math.exp(-(truth[i] - truth[j])));
      data.push(r() < p ? { winner: i, loser: j } : { winner: j, loser: i });
    }
    const { scores } = fitBT(4, data, 1e-6);
    const mean = truth.reduce((a, b) => a + b) / 4;
    scores.forEach((s, i) => expect(s).toBeCloseTo(truth[i] - mean, 0));
    btGrad(scores, data, 1e-6).forEach((g) => expect(Math.abs(g)).toBeLessThan(1e-3));
    expect(btLogLik(scores, data, 1e-6)).toBeGreaterThan(btLogLik(truth.map((t) => t - mean + 0.2 * (truth.indexOf(t) % 2)), data, 1e-6));
  });

  it("linear BT: the preferred feature gets a positive weight", () => {
    const f = [[1, 0], [0, 1], [2, 0], [0, 2]];
    const { w, rewards } = fitLinearBT(f, [{ winner: 0, loser: 1 }, { winner: 2, loser: 3 }, { winner: 2, loser: 1 }], 0.1);
    expect(w[0]).toBeGreaterThan(0);
    expect(w[1]).toBeLessThan(0);
    expect(rewards[2]).toBeGreaterThan(rewards[3]);
  });
});

describe("KL-regularised policy", () => {
  const ref = [0.5, 0.3, 0.15, 0.05], r = [0, 1, 2, 5];
  it("closed form is a stationary point and beats nearby policies", () => {
    for (const beta of [0.3, 1, 4]) {
      const p = klOptimalPolicy(ref, r, beta);
      const theta = p.map(Math.log);
      klObjectiveGrad(theta, ref, r, beta).forEach((g) => expect(Math.abs(g)).toBeLessThan(1e-9));
      const best = klObjective(theta, ref, r, beta);
      const q = mulberry32(7);
      for (let k = 0; k < 20; k++) expect(klObjective(theta.map((t) => t + 0.3 * (q() - 0.5)), ref, r, beta)).toBeLessThanOrEqual(best + 1e-12);
    }
  });
  it("gradient matches finite differences; ascent converges; β → 0 picks argmax, β → ∞ stays at ref", () => {
    const theta = [0.2, -0.4, 0.1, 0.3], beta = 0.8, e = 1e-6;
    const g = klObjectiveGrad(theta, ref, r, beta);
    theta.forEach((_, i) => {
      const up = theta.slice(), dn = theta.slice();
      up[i] += e;
      dn[i] -= e;
      expect(g[i]).toBeCloseTo((klObjective(up, ref, r, beta) - klObjective(dn, ref, r, beta)) / (2 * e), 6);
    });
    const th = ref.map(Math.log);
    for (let k = 0; k < 4000; k++) klObjectiveGrad(th, ref, r, beta).forEach((gi, i) => (th[i] += 0.5 * gi));
    softmaxArr(th).forEach((p, i) => expect(p).toBeCloseTo(klOptimalPolicy(ref, r, beta)[i], 3));
    expect(klOptimalPolicy(ref, r, 1e-3)[3]).toBeCloseTo(1, 6);
    expect(klDiv(klOptimalPolicy(ref, r, 1e4), ref)).toBeLessThan(1e-6);
  });
});

describe("SVD", () => {
  it("reconstructs, orders singular values, Eckart–Young error", () => {
    const r = mulberry32(5);
    const M = Array.from({ length: 7 }, () => Array.from({ length: 5 }, () => r() - 0.5));
    const d = svd(M);
    expect(d.S).toEqual([...d.S].sort((a, b) => b - a));
    const full = lowRank(d, 5);
    M.forEach((row, i) => row.forEach((v, j) => expect(full[i][j]).toBeCloseTo(v, 9)));
    const r2 = lowRank(d, 2);
    const err = Math.sqrt(M.flat().reduce((s, v, k) => s + (v - r2.flat()[k]) ** 2, 0) / M.flat().reduce((s, v) => s + v * v, 0));
    expect(lowRankError(d.S, 2)).toBeCloseTo(err, 9);
    const wide = svd(M[0].map((_, j) => M.map((row) => row[j])));
    wide.S.forEach((s, i) => expect(s).toBeCloseTo(d.S[i], 9));
  });
  it("rank-1 matrix has effective rank 1", () => {
    const u = [1, 2, 3], v = [4, 5];
    const d = svd(u.map((a) => v.map((b) => a * b)));
    expect(d.S[1]).toBeLessThan(1e-9);
    expect(energy(d.S, 1)).toBeCloseTo(1, 12);
    expect(effectiveRank(d.S)).toBe(1);
  });
});

describe("tuning data", () => {
  it("only uses TinyGPT characters and fits its context", () => {
    const ok = (s: string) => [...s].every((c) => TINY_VOCAB.includes(c));
    for (const s of dotStyle()) {
      expect(ok(s)).toBe(true);
      expect(s.length).toBeLessThanOrEqual(65);
      expect(s).toContain(CATCHPHRASE);
    }
    for (const s of GENERAL_PROBE) expect(ok(s) && s.length <= 65 && !s.includes("dot")).toBe(true);
    for (const i of [...instructions(60, 1), ...instructions(30, 1, "test")]) expect(ok(`you: ${i.prompt}\ndot: ${i.response}\n`)).toBe(true);
    for (const p of preferencePairs("all")) expect(ok(p.prompt + p.chosen + p.rejected)).toBe(true);
    expect(encodeChars(TINY_VOCAB, "dot")).toHaveLength(3);
  });
  it("held-out counting targets never appear in training", () => {
    const train = instructions(300, 1).filter((i) => i.task === "count").map((i) => i.prompt);
    expect(train.some((p) => p.includes("five") || p.includes("seven"))).toBe(false);
    const test = instructions(12, 1, "test").filter((i) => i.task === "count");
    expect(test.every((i) => /five|seven/.test(i.prompt))).toBe(true);
    expect(instructionCorrect(test[0], test[0].response + "\nmore")).toBe(true);
    expect(isKind(" yes! here")).toBe(true);
    expect(isKind("not now.")).toBe(false);
    expect(isKind("zzz")).toBe(null);
  });
});
