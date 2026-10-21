import { describe, expect, it } from "vitest";
import { forward, randomGPT, rope, type GPTConfig } from "@/lib/ml/gpt";
import {
  attend, attentionFloats, entropy, fullAttention, guessWord, headNickname, headProfile, linearAttention, linearAttentionWeights,
  logitLens, maskCount, matvec, maxDiff, nextTokenScore, onlineAttention, randMat, reachable, residualStream, ropeRotate, ropeScore,
  ropeScoreRelative, rotScale, selfAttention, shiftPE, sinusoidal, sparseMask, tiledAttention, trainWordModel, wavelength, wordMask,
} from "@/lib/ml/transformer";

describe("toy attention", () => {
  it("weights are a softmax of scaled dot products and the output is their weighted sum of values", () => {
    const r = attend([1, 0], [[2, 0], [0, 2], [-2, 0]], [[1, 0], [0, 1], [5, 5]], { scale: 1 });
    const e = [Math.exp(2), 1, Math.exp(-2)], s = e[0] + e[1] + e[2];
    r.weights.forEach((w, i) => expect(w).toBeCloseTo(e[i] / s, 10));
    expect(r.out[0]).toBeCloseTo((e[0] + 5 * e[2]) / s, 10);
    expect(r.weights.reduce((a, b) => a + b)).toBeCloseTo(1, 12);
  });
  it("default scale is 1/√d and masked keys get zero weight", () => {
    const r = attend([1, 1, 1, 1], [[1, 1, 1, 1], [0, 0, 0, 0]], [[1], [0]], { mask: [false, true] });
    expect(r.scores[0]).toBeCloseTo(2, 12);
    expect(r.weights).toEqual([0, 1]);
  });
  it("self-attention rows: causal rows ignore the future; rotScale rotates row vectors", () => {
    const X = [[1, 0], [0, 1], [1, 1]];
    const I = rotScale(0);
    const sa = selfAttention(X, I, I, I, { causal: true });
    expect(sa.weights[0]).toEqual([1, 0, 0]);
    expect(sa.weights[1][2]).toBe(0);
    const v = matvec([1, 0], rotScale(Math.PI / 2));
    expect(v[0]).toBeCloseTo(0, 12);
    expect(v[1]).toBeCloseTo(1, 12);
    expect(entropy([0.5, 0.5])).toBeCloseTo(Math.log(2), 12);
  });
});

describe("positions", () => {
  it("sinusoidal encodings: PE(p + k) is a fixed linear map of PE(p)", () => {
    for (const p of [0, 3, 17]) for (const k of [1, 5, -2]) {
      const a = shiftPE(sinusoidal(p, 16), k), b = sinusoidal(p + k, 16);
      a.forEach((v, i) => expect(v).toBeCloseTo(b[i], 10));
    }
    expect(wavelength(0, 16)).toBeCloseTo(2 * Math.PI, 10);
    expect(wavelength(7, 16)).toBeCloseTo(2 * Math.PI * Math.pow(10000, 14 / 16), 6);
  });
  it("ropeRotate matches gpt.ts rope and preserves length", () => {
    const x = [0.3, -1.2, 0.8, 2, -0.5, 0.1];
    const a = ropeRotate(x, 7), b = rope(Float32Array.from(x), 7);
    a.forEach((v, i) => expect(v).toBeCloseTo(b[i], 5));
    expect(Math.hypot(...a)).toBeCloseTo(Math.hypot(...x), 10);
  });
  it("RoPE relative property: the score depends only on m − n", () => {
    const q = [0.4, -1, 1.5, 0.2, -0.7, 0.9, 0.3, 0.6], k = [1.1, 0.5, -0.3, 0.8, 0.2, -1.4, 0.7, 0.05];
    for (const [m, n] of [[5, 2], [40, 37], [1003, 1000]]) expect(ropeScore(q, k, m, n)).toBeCloseTo(ropeScore(q, k, 3, 0), 9);
    for (const [m, n] of [[9, 4], [0, 6], [100, 13]]) expect(ropeScore(q, k, m, n)).toBeCloseTo(ropeScoreRelative(q, k, m - n), 9);
    expect(ropeScore(q, k, 0, 0)).toBeCloseTo(q.reduce((s, v, i) => s + v * k[i], 0), 12);
  });
});

describe("efficient attention", () => {
  const T = 37, d = 8;
  const Q = randMat(T, d, 1), K = randMat(T, d, 2), V = randMat(T, 5, 3);
  it("online softmax over blocks equals the full softmax for every block size", () => {
    const full = fullAttention(Q, K, V);
    for (const B of [1, 4, 7, 37, 64]) {
      const o = onlineAttention(Q[5], K, V, B);
      o.out.forEach((v, e) => expect(v).toBeCloseTo(full.out[5][e], 10));
      expect(o.steps.length).toBe(Math.ceil(T / B));
    }
  });
  it("online softmax state after the first blocks equals attention over that prefix", () => {
    const o = onlineAttention(Q[2], K, V, 5);
    const pre = fullAttention([Q[2]], K.slice(0, 10), V.slice(0, 10));
    o.steps[1].out.forEach((v, e) => expect(v).toBeCloseTo(pre.out[0][e], 10));
  });
  it("tiled (flash-style) attention equals full attention, causal or not, and moves less memory", () => {
    for (const causal of [false, true]) {
      const full = fullAttention(Q, K, V, { causal });
      for (const [Bq, Bk] of [[4, 4], [8, 3], [16, 16], [37, 37]]) {
        const t = tiledAttention(Q, K, V, { Bq, Bk, causal });
        expect(maxDiff(t.out, full.out)).toBeLessThan(1e-10);
      }
    }
    const t = tiledAttention(Q, K, V, { Bq: 8, Bk: 8, causal: true });
    expect(t.tiles.some((x) => x.skipped)).toBe(true);
    const big = tiledAttention(randMat(256, 16, 4), randMat(256, 16, 5), randMat(256, 16, 6), { Bq: 64, Bk: 64 });
    expect(big.hbmFloats).toBeLessThan(big.naiveFloats);
    expect(big.peakTile).toBe(64 * 64);
  });
  it("sparse masks: window, strided and global counts, reachability", () => {
    expect(maskCount(sparseMask("causal", 8))).toBe(36);
    expect(maskCount(sparseMask("window", 8, 3))).toBe(3 * 8 - 3);
    const g = sparseMask("global", 8, 2, 1);
    expect(g[0].every(Boolean)).toBe(true);
    expect(g.every((r) => r[0])).toBe(true);
    expect(reachable(sparseMask("window", 16, 4), 1)).toBeLessThan(1);
    expect(reachable(sparseMask("window", 16, 4), 5)).toBe(1);
    expect(reachable(sparseMask("strided", 16, 4), 2)).toBe(1);
    const sm = sparseMask("window", 12, 4);
    const f = fullAttention(Q.slice(0, 12), K.slice(0, 12), V.slice(0, 12), { mask: sm });
    f.weights.forEach((r, q) => r.forEach((w, k) => (sm[q][k] ? expect(w).toBeGreaterThan(0) : expect(w).toBe(0))));
  });
  it("causal linear attention (running sums) equals its explicit O(T²) form", () => {
    const out = linearAttention(Q, K, V);
    const W = linearAttentionWeights(Q, K);
    out.forEach((o, i) => o.forEach((v, e) => expect(v).toBeCloseTo(W[i].reduce((s, w, j) => s + w * V[j][e], 0), 10)));
    expect(attentionFloats("linear", 100000, { d: 64 })).toBe(4096);
    expect(attentionFloats("full", 1000)).toBe(1e6);
  });
});

describe("residual stream and logit lens", () => {
  const vocab = [..." abcdefgh."];
  for (const pos of ["learned", "rope"] as const) {
    it(`residualStream equals gpt forward with nothing skipped (${pos})`, () => {
      const c: GPTConfig = { vocab, nLayer: 2, nHead: 2, dModel: 8, dFF: 16, ctx: 16, pos };
      const m = randomGPT(c, 3);
      const sc = (a: Float32Array) => a.forEach((v, i) => (a[i] = v * 30));
      m.weights.layers.forEach((L) => [L.wq, L.wk, L.wv, L.w1].forEach(sc));
      sc(m.weights.wte);
      const toks = [1, 2, 3, 1, 2, 4, 5, 9];
      const f = forward(m, toks), s = residualStream(m, toks);
      expect(s.stages.length).toBe(5);
      s.stages[4].forEach((r, t) => r.forEach((v, i) => expect(v).toBeCloseTo(f.layers[1].residOut[t][i], 4)));
      s.attn[1][1].forEach((r, q) => r.forEach((w, k) => expect(w).toBeCloseTo(f.layers[1].heads[1].weights[q][k], 5)));
      const p = logitLens(m, s.stages[4][7]);
      p.forEach((v, i) => expect(v).toBeCloseTo(f.probs[7][i], 5));
      // switching a sublayer off leaves the stream unchanged across it
      const off = residualStream(m, toks, { mlp: [true, false] });
      off.stages[2].forEach((r, t) => r.forEach((v, i) => expect(v).toBe(off.stages[1][t][i])));
    });
  }
});

describe("head profiles and next-token scores", () => {
  it("a pure previous-token head and a pure copy head are recognised", () => {
    const chars = [..."abcxabc"];
    const T = chars.length;
    const prev = Array.from({ length: T }, (_, t) => Array.from({ length: T }, (_, k) => (t === 0 ? (k === 0 ? 1 : 0) : k === t - 1 ? 1 : 0)));
    expect(headProfile(prev, chars).prev).toBe(1);
    expect(headNickname(headProfile(prev, chars))).toBe("previous");
    // copy: at t = 5 ("b", after "a"), attend to k = 2 ("c", the char after the earlier "ab")
    const copy = Array.from({ length: T }, (_, t) => Array.from({ length: T }, (_, k) => (t === 5 ? (k === 2 ? 1 : 0) : t === 6 ? (k === 3 ? 1 : 0) : k === 0 ? 1 : 0)));
    expect(headProfile(copy, chars).copy).toBe(1);
    expect(headNickname(headProfile(copy, chars))).toBe("copy");
  });
  it("nextTokenScore averages the probability of the true next token", () => {
    const probs = [[0.1, 0.9], [0.6, 0.4], [0.5, 0.5]];
    const s = nextTokenScore(probs, [0, 1, 0], 0);
    expect(s.p).toBeCloseTo((0.9 + 0.6) / 2, 12);
    expect(s.acc).toBe(1);
  });
});

describe("word model for the BERT vs GPT game", () => {
  const m = trainWordModel(["the dog barked at the cat", "the cat sat on the mat", "the bird sang a song", "a dog barked loudly", "the cow said moo"]);
  it("both-sides context finds the hidden word; left-only context cannot", () => {
    const words = "the dog barked".split(" ");
    const bi = guessWord(m, words, 1, "bidirectional"), ca = guessWord(m, words, 1, "causal");
    expect(bi[0].word).toBe("dog");
    expect(bi[0].p).toBeGreaterThan(ca.find((x) => x.word === "dog")!.p);
    expect(bi.reduce((s, x) => s + x.p, 0)).toBeCloseTo(1, 10);
  });
  it("word masks", () => {
    expect(maskCount(wordMask(5, "causal"))).toBe(15);
    expect(maskCount(wordMask(5, "bidirectional"))).toBe(25);
    expect(maskCount(wordMask(5, "prefix", 3))).toBe(15 + 3);
  });
});
