import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import * as I from "@/lib/ml/interp";
import { decodeHalf, forward, fromFlat, type GPT } from "@/lib/ml/gpt";
import { makeRng } from "@/lib/ml/nn";

describe("procedural pictures and patches", () => {
  const s: I.Scene = { shape: "fish", colour: "red", big: true, x: 0.5, y: 0.5, bg: 0, seed: 3 };
  it("renders deterministically in [0, 1] with the scene colour in the middle", () => {
    const a = I.renderScene(s), b = I.renderScene(s);
    expect(a).toEqual(b);
    expect(a.length).toBe(24 * 24 * 3);
    expect(Math.min(...a)).toBeGreaterThanOrEqual(0);
    expect(Math.max(...a)).toBeLessThanOrEqual(1);
    const o = (12 * 24 + 11) * 3; // body of the fish, just left of centre
    expect(a[o]).toBeGreaterThan(0.8);
    expect(a[o + 2]).toBeLessThan(0.35);
  });
  it("every shape covers its centre or close to it, and captions/answers are consistent", () => {
    for (const sh of I.SHAPES) {
      let hits = 0;
      for (let u = -0.3; u <= 0.3; u += 0.1) for (let v = -0.3; v <= 0.3; v += 0.1) if (I.shapePart(sh, u, v)) hits++;
      expect(hits).toBeGreaterThan(5);
    }
    expect(I.captionOf(s)).toBe("a big red fish");
    expect(I.ANSWERS[I.vqaAnswer(s, "colour")]).toBe("red");
    expect(I.ANSWERS[I.vqaAnswer({ ...s, x: 0.3 }, "side")]).toBe("left");
    expect(I.answersFor("size").map((i) => I.ANSWERS[i])).toEqual(["big", "small"]);
  });
  it("patchify and unpatchify are inverse; token cost is (S/P)² + 1", () => {
    const img = I.renderScene(s);
    for (const p of [3, 4, 6, 8, 12, 24]) {
      const ps = I.patchify(img, 24, p);
      expect(ps.length).toBe((24 / p) ** 2);
      expect(ps[0].length).toBe(p * p * 3);
      expect(I.unpatchify(ps, 24, p)).toEqual(img);
    }
    expect(I.tokenCost(224, 16)).toEqual({ tokens: 197, pairs: 197 * 197, patchDim: 768 });
    expect(I.tokenCost(336, 14, false).tokens).toBe(576);
    expect(() => I.patchify(img, 24, 5)).toThrow();
  });
  it("2-D position codes are most similar to their neighbours", () => {
    const c = I.posCode2D(2, 2, 16);
    expect(I.cosine(c, I.posCode2D(2, 3, 16))).toBeGreaterThan(I.cosine(c, I.posCode2D(0, 0, 16)));
    expect(I.cosine(c, c)).toBeCloseTo(1, 6);
  });
});

function gradCheck(lossOf: () => number, param: Float32Array, grad: Float32Array, idx: number[], h = 1e-2) {
  let worst = 0;
  for (const i of idx) {
    const v = param[i];
    param[i] = v + h; const lp = lossOf();
    param[i] = v - h; const lm = lossOf();
    param[i] = v;
    const num = (lp - lm) / (2 * h);
    worst = Math.max(worst, Math.abs(num - grad[i]) / Math.max(1e-3, Math.abs(num) + Math.abs(grad[i])));
  }
  return worst;
}
const someIdx = (n: number, k = 12) => Array.from({ length: k }, (_, i) => Math.floor(((i + 0.5) * n) / k));

describe("TinyTx backprop", () => {
  it("matches finite differences for every parameter tensor", () => {
    const cfg: I.TxConfig = { din: 12, nPatch: 4, vocab: 3, nText: 2, d: 8, heads: 2, hidden: 10, out: 5, usePos: true };
    const m = I.createTx(cfg, 4);
    const rng = makeRng(1);
    const ex = { patches: Array.from({ length: 4 }, () => Float32Array.from({ length: 12 }, () => rng())), text: [1, 2], y: 3 };
    const lossOf = () => I.crossEntropy(I.txForward(m, ex).out, ex.y).loss;
    const g = I.zerosLike(m.p);
    const c = I.txForward(m, ex);
    I.txBackward(m, c, I.crossEntropy(c.out, ex.y).grad, g);
    for (const k of Object.keys(m.p) as (keyof I.TxParams)[]) {
      if (k === "tok") continue; // only rows 1, 2 used: checked below
      expect(gradCheck(lossOf, m.p[k], g[k], someIdx(m.p[k].length)), k).toBeLessThan(2e-2);
    }
    expect(gradCheck(lossOf, m.p.tok, g.tok, [8, 9, 15, 16, 20, 23])).toBeLessThan(2e-2);
    expect(Array.from(g.tok.subarray(0, 8)).every((v) => v === 0)).toBe(true);
  });
  it("attention rows are distributions; without positions the model ignores patch order", () => {
    const m = I.createTx(I.vitConfig(8, false), 2);
    const ex = I.vitExample(makeRng(5), 8);
    const c = I.txForward(m, ex);
    for (const a of c.attn) expect(a.reduce((s, v) => s + v, 0)).toBeCloseTo(1, 5);
    const shuffled = { ...ex, patches: [...ex.patches].reverse() };
    const o1 = c.out, o2 = I.txForward(m, shuffled).out;
    o1.forEach((v, i) => expect(o2[i]).toBeCloseTo(v, 4));
    const mp = I.createTx(I.vitConfig(8, true), 2);
    const d = I.txForward(mp, ex).out.reduce((s, v, i) => s + Math.abs(v - I.txForward(mp, shuffled).out[i]), 0);
    expect(d).toBeGreaterThan(1e-3);
  });
  it("a tiny ViT learns to name shapes well above chance in 400 steps", () => {
    const tr = I.createTrainer(I.vitConfig(8), 1);
    const rng = makeRng(2);
    const test = Array.from({ length: 150 }, () => I.vitExample(rng, 8));
    for (let s = 0; s < 400; s++) I.trainStep(tr, Array.from({ length: 16 }, () => I.vitExample(rng, 8)));
    expect(I.evalAccuracy(tr.model, test)).toBeGreaterThan(0.6); // chance = 1/6
  }, 60000);
  it("the toy multimodal model needs its image tokens", () => {
    const tr = I.createTrainer(I.vqaConfig(), 1);
    const rng = makeRng(3);
    for (let s = 0; s < 400; s++) I.trainStep(tr, Array.from({ length: 16 }, () => I.vqaExample(rng)));
    const test = Array.from({ length: 200 }, () => I.vqaExample(rng, 8, "colour"));
    const seeing = I.evalAccuracy(tr.model, test);
    const blind = I.evalAccuracy(tr.model, test.map((e) => ({ ...e, blind: true })));
    expect(seeing).toBeGreaterThan(0.8);
    expect(blind).toBeLessThan(0.4);
  }, 60000);
});

describe("CLIP / InfoNCE", () => {
  it("equals log N when all similarities are equal, and its gradient is exact", () => {
    const N = 4;
    expect(I.infoNCE(Array.from({ length: N }, () => new Array(N).fill(0.3))).loss).toBeCloseTo(Math.log(N), 6);
    const S = [[2, 0.1, -1], [0.3, 1, 0.2], [0, 0.5, 3]];
    const { dS } = I.infoNCE(S);
    for (let i = 0; i < 3; i++)
      for (let j = 0; j < 3; j++) {
        const h = 1e-3;
        const P = S.map((r) => r.slice()), M = S.map((r) => r.slice());
        P[i][j] += h; M[i][j] -= h;
        expect((I.infoNCE(P).loss - I.infoNCE(M).loss) / (2 * h)).toBeCloseTo(dS[i][j], 4);
      }
    // shifting every logit by a constant changes nothing: the entries of dS sum to zero
    expect(dS.flat().reduce((s, v) => s + v, 0)).toBeCloseTo(0, 6);
  });
  it("captions tokenise into the word list", () => {
    expect(I.captionIds("a big red fish").map((i) => I.CLIP_WORDS[i])).toEqual(["a", "big", "red", "fish"]);
    expect(I.ALL_CAPTIONS.length).toBe(72);
    expect(I.clipBatch(makeRng(1), 8).caps.every((c) => !I.HELD_OUT.some(([s, col]) => c.endsWith(`${col} ${s}`)))).toBe(true);
  });
  it("training pulls the diagonal up and generalises to unseen colour–shape pairs", () => {
    const c = I.createClip(3);
    const rng = makeRng(4);
    const fixed = I.clipBatch(makeRng(77), 6);
    const diag = () => {
      const S = I.simMatrix(c.model, fixed.imgs, fixed.caps);
      return S.filter((r, i) => r.indexOf(Math.max(...r)) === i).length;
    };
    const before = I.clipStep(c, fixed.imgs, fixed.caps, 0.1);
    for (let s = 0; s < 500; s++) {
      const b = I.clipBatch(rng, 12);
      I.clipStep(c, b.imgs, b.caps, 0.1);
    }
    expect(c.loss).toBeLessThan(before * 0.6);
    expect(diag()).toBeGreaterThanOrEqual(4);
    let top5 = 0, n = 0;
    for (const [shape, colour] of I.HELD_OUT) {
      const sc = { ...I.randomScene(rng), shape, colour };
      n++;
      if (I.zeroShot(c.model, I.renderScene(sc)).slice(0, 5).some((z) => z.caption === I.captionOf(sc))) top5++;
    }
    expect(top5 / n).toBeGreaterThanOrEqual(0.5); // chance: 5/72
  }, 60000);
});

describe("toy model of superposition", () => {
  it("has exact gradients", () => {
    const r = I.createToy(5, 2, 3);
    const rng = makeRng(2);
    const X = Array.from({ length: 16 }, () => I.sparseInput(rng, 5, 0.5));
    const Imp = I.importance(5, 0.8);
    r.toy.b.set([0.05, -0.02, 0.1, 0.01, 0.03]);
    const g = { W: new Float32Array(10), b: new Float32Array(5) };
    I.toyLossGrad(r.toy, X, Imp, g);
    const L = () => I.toyLossGrad(r.toy, X, Imp);
    expect(gradCheck(L, r.toy.W, g.W, someIdx(10, 10), 1e-3)).toBeLessThan(1e-2);
    expect(gradCheck(L, r.toy.b, g.b, [0, 1, 2, 3, 4], 1e-3)).toBeLessThan(1e-2);
  });
  it("dense features → only 2 fit; very sparse features → all 5 in a pentagon (2/5 dim each)", () => {
    const run = (S: number) => {
      const r = I.createToy(5, 2, 1);
      const rng = makeRng(5);
      for (let s = 0; s < 2500; s++) I.toyStep(r, rng, S, I.importance(5, 0.7), 256);
      return I.toyStats(r.toy);
    };
    const dense = run(0);
    expect(dense.represented).toBe(2);
    expect(dense.dims[0]).toBeGreaterThan(0.95);
    const sparse = run(0.97);
    expect(sparse.represented).toBe(5);
    for (const d of sparse.dims) {
      expect(d).toBeGreaterThan(0.33);
      expect(d).toBeLessThan(0.47);
    }
    expect(sparse.dimsPerFeature).toBeLessThan(0.5);
  }, 60000);
});

describe("sparse autoencoder", () => {
  it("has exact gradients (decoder norm held fixed)", () => {
    const r = I.createSAE(4, 6, 2);
    const rng = makeRng(3);
    r.sae.p.be.set([0.3, 0.2, 0.1, 0.4, 0.25, 0.15]);
    const X = Array.from({ length: 8 }, () => Float32Array.from({ length: 4 }, () => rng() * 2 - 0.5));
    const g = { We: new Float32Array(24), be: new Float32Array(6), Wd: new Float32Array(24), bd: new Float32Array(4) };
    I.saeLossGrad(r.sae, X, 0.1, g);
    const L = () => I.saeLossGrad(r.sae, X, 0.1).loss;
    for (const k of ["We", "be", "Wd", "bd"] as const) expect(gradCheck(L, r.sae.p[k], g[k], someIdx(r.sae.p[k].length, 6), 1e-3), k).toBeLessThan(2e-2);
  });
  it("recovers the toy model's hidden feature directions", () => {
    const t = I.createToy(5, 2, 1);
    const rng = makeRng(5);
    for (let s = 0; s < 2500; s++) I.toyStep(t, rng, 0.97, I.importance(5, 0.7), 256);
    const truth = Array.from({ length: 5 }, (_, i) => I.toyColumn(t.toy, i));
    const data = Array.from({ length: 3000 }, () => I.toyHidden(t.toy, I.sparseInput(rng, 5, 0.97)));
    const s = I.createSAE(2, 6, 2, 0.01);
    for (let k = 0; k < 2000; k++) I.saeStep(s, Array.from({ length: 64 }, () => data[Math.floor(rng() * data.length)]), 0.5);
    for (const m of I.dictionaryMatch(s.sae, truth)) expect(m).toBeGreaterThan(0.95);
    for (let i = 0; i < 6; i++) expect(Math.hypot(...s.sae.p.Wd.subarray(i * 2, i * 2 + 2))).toBeCloseTo(1, 5);
  }, 60000);
});

describe("circuits in the shipped TinyGPT", () => {
  it("finds induction targets", () => {
    // a b c x a b → position 5 (b after a) should look at position 2 (c, after the earlier "a b")
    expect(I.inductionTargets([1, 2, 3, 9, 1, 2])).toEqual([-1, -1, -1, -1, -1, 2]);
  });
  const dir = path.join(process.cwd(), "public/ml");
  const has = fs.existsSync(path.join(dir, "tinygpt.bin"));
  it.skipIf(!has)("copies a new code, and knocking out L2·H3 breaks the copying", () => {
    const meta = JSON.parse(fs.readFileSync(path.join(dir, "tinygpt.json"), "utf8"));
    const buf = fs.readFileSync(path.join(dir, "tinygpt.bin"));
    const m: GPT = fromFlat(meta.config, decodeHalf(new Uint16Array(buf.buffer, buf.byteOffset, buf.length / 2)));
    const v = meta.config.vocab as string[];
    const rng = makeRng(11);
    let clean = 0, cut = 0, cutPrev = 0, n = 0, ind = 0, indK = 0;
    for (let r = 0; r < 12; r++) {
      const g = I.codeGame(v, `${I.inventWord(rng)} ${I.inventWord(rng)}`);
      expect(g.text.slice(g.first, g.first + g.len)).toBe(g.text.slice(g.second, g.second + g.len));
      const c = I.copyReport(m, g.ids, g.second, g.len);
      clean += c.acc; n++;
      cut += I.copyReport(m, g.ids, g.second, g.len, ["1.2"]).acc;
      cutPrev += I.copyReport(m, g.ids, g.second, g.len, ["0.1", "0.3"]).acc;
      // path ablation: same traces reproduce the head; keys without layer-1 heads 0.1+0.3 lose induction attention
      const tc = c.trace, ta = forward(m, g.ids, { ablate: ["0.1", "0.3"] });
      const same = I.headWeightsMixed(m, tc, tc, 1, 2);
      expect(same[g.ids.length - 1][3]).toBeCloseTo(tc.layers[1].heads[2].weights[g.ids.length - 1][3], 5);
      const tg = I.inductionTargets(g.ids);
      ind += I.inductionAttention(same, tg, g.second);
      indK += I.inductionAttention(I.headWeightsMixed(m, tc, ta, 1, 2), tg, g.second);
    }
    expect(clean / n).toBeGreaterThan(0.75);
    expect(cut / n).toBeLessThan(0.4);
    expect(cutPrev / n).toBeLessThan(clean / n - 0.2);
    expect(indK).toBeLessThan(ind * 0.5);
  });
  it.skipIf(!has)("samples activations that match the full forward pass, and summarises features", () => {
    const meta = JSON.parse(fs.readFileSync(path.join(dir, "tinygpt.json"), "utf8"));
    const buf = fs.readFileSync(path.join(dir, "tinygpt.bin"));
    const m: GPT = fromFlat(meta.config, decodeHalf(new Uint16Array(buf.buffer, buf.byteOffset, buf.length / 2)));
    const xs = I.sampleActivations(m, "once there was a ", makeRng(2), 30);
    expect(xs.length).toBe(30);
    const tr = forward(m, Array.from(xs[0].text, (c) => (meta.config.vocab as string[]).indexOf(c)));
    for (const t of [0, 17, 29]) xs[t].act.forEach((v, j) => expect(v).toBeCloseTo(tr.layers[1].residIn[t][j], 4));
    const { Y, mean } = I.normalizeActs(xs.map((x) => x.act));
    expect(Y.reduce((s, y) => s + Math.hypot(...y), 0) / Y.length).toBeCloseTo(8, 4);
    expect(mean.length).toBe(64);
    // a "feature" that fires exactly on the letter "e"
    const acts = xs.map((x) => (x.text[x.pos] === "e" ? 1 + x.pos / 100 : 0));
    const card = I.featureCard(0, acts, xs);
    expect(card.label).toBe("e");
    expect(card.purity).toBe(1);
    expect(card.freq).toBeCloseTo(acts.filter((a) => a > 0).length / acts.length, 9);
  });
});
