import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  applyTopK, applyTopP, beamSearch, causalMask, createCache, decodeHalf, decodeTokens, encodeChars, floatToHalf, forward,
  fromFlat, generate, halfToFloat, inductionScore, paramCount, prefill, prevTokenScore, randomGPT, rope, sample,
  samplingDistribution, softmax, step, mulberry32, type GPTConfig,
} from "@/lib/ml/gpt";
import { decodeBPE, encodeBPE, preTokenize, trainBPE } from "@/lib/ml/bpe";
import { TINY_VOCAB } from "@/lib/ml/loadGpt";

const vocab = [..."\n abcdefghij.,"];
const cfg = (pos: "learned" | "rope"): GPTConfig => ({ vocab, nLayer: 2, nHead: 4, dModel: 16, dFF: 32, ctx: 24, pos });
// random weights at 0.02 are nearly uniform; scale them up so attention is far from uniform
function spicy(pos: "learned" | "rope") {
  const m = randomGPT(cfg(pos), 5);
  const scaleAll = (a: Float32Array) => a.forEach((v, i) => (a[i] = v * 40));
  for (const L of m.weights.layers) [L.wq, L.wk, L.wv, L.w1].forEach(scaleAll);
  scaleAll(m.weights.wte);
  if (pos === "learned") scaleAll(m.weights.wpe);
  return m;
}
const toks = [1, 4, 5, 2, 7, 7, 3, 9, 1, 4, 5, 2];

describe("gpt forward", () => {
  for (const pos of ["learned", "rope"] as const) {
    it(`cached step-by-step decoding equals the full forward pass (${pos})`, () => {
      const m = spicy(pos);
      const full = forward(m, toks);
      const { cache, steps } = prefill(m, toks);
      expect(cache.length).toBe(toks.length);
      steps.forEach((s, t) => {
        for (let v = 0; v < vocab.length; v++) expect(s.logits[v]).toBeCloseTo(full.logits[t][v], 4);
        for (let l = 0; l < 2; l++)
          for (let h = 0; h < 4; h++)
            s.layers[l].heads[h].weights.forEach((w, k) => expect(w).toBeCloseTo(full.layers[l].heads[h].weights[t][k], 5));
      });
      expect(cache.k[1][3][toks.length - 1]).toEqual(full.layers[1].heads[3].k[toks.length - 1]);
    });
  }

  it("causal mask: no attention to the future, and the past is unaffected by future tokens", () => {
    const m = spicy("learned");
    const a = forward(m, toks), b = forward(m, [...toks.slice(0, 6), 0, 0, 0, 0, 0, 0]);
    for (const L of a.layers)
      for (const h of L.heads)
        h.weights.forEach((row, q) => row.forEach((w, k) => (k > q ? expect(w).toBe(0) : null)));
    for (let t = 0; t < 6; t++) for (let v = 0; v < vocab.length; v++) expect(a.logits[t][v]).toBeCloseTo(b.logits[t][v], 5);
    expect(causalMask(3)).toEqual([[true, false, false], [true, true, false], [true, true, true]]);
  });

  it("bidirectional mode lets early tokens see later ones", () => {
    const m = spicy("learned");
    const tr = forward(m, toks, { causal: false });
    expect(tr.layers[0].heads[0].weights[0][5]).toBeGreaterThan(0);
  });

  it("attention rows and output distributions sum to 1", () => {
    const tr = forward(spicy("rope"), toks);
    for (const L of tr.layers) for (const h of L.heads) for (const row of h.weights) expect(row.reduce((s, x) => s + x, 0)).toBeCloseTo(1, 5);
    for (const p of tr.probs) expect(p.reduce((s, x) => s + x, 0)).toBeCloseTo(1, 5);
    expect(Array.from(softmax([1, 2, -Infinity]))).toEqual([expect.closeTo(0.2689, 3), expect.closeTo(0.7311, 3), 0]);
  });

  it("residual stream adds up: residOut = residIn + attnOut + mlpOut", () => {
    const tr = forward(spicy("learned"), toks);
    const L = tr.layers[1];
    for (let i = 0; i < 16; i++) expect(L.residOut[3][i]).toBeCloseTo(L.residIn[3][i] + L.attnOut[3][i] + L.mlpOut[3][i], 4);
    expect(tr.layers[1].residIn[2]).toEqual(tr.layers[0].residOut[2]);
  });

  it("head ablation zeroes that head's contribution", () => {
    const m = spicy("learned");
    const a = forward(m, toks), b = forward(m, toks, { ablate: ["0.1"] });
    expect(a.logits[5][0]).not.toBeCloseTo(b.logits[5][0], 4);
  });

  it("RoPE preserves length and makes q·k depend only on relative position", () => {
    const q = Float32Array.from([1, 2, 3, 4]), k = Float32Array.from([0.5, -1, 2, 0.3]);
    const n = (v: Float32Array) => Math.hypot(...v);
    expect(n(rope(q, 7))).toBeCloseTo(n(q), 5);
    const dot = (a: Float32Array, b: Float32Array) => a.reduce((s, x, i) => s + x * b[i], 0);
    expect(dot(rope(q, 5), rope(k, 2))).toBeCloseTo(dot(rope(q, 13), rope(k, 10)), 4);
  });

  it("head scores: previous-token and induction diagnostics", () => {
    const prev = Array.from({ length: 4 }, (_, q) => Float32Array.from({ length: 4 }, (_, k) => (q === 0 ? +(k === 0) : +(k === q - 1))));
    expect(prevTokenScore(prev)).toBe(1);
    const n = 3;
    const ind = Array.from({ length: 6 }, (_, q) => Float32Array.from({ length: 6 }, (_, k) => (q >= n && k === q - n + 1 ? 1 : 0)));
    expect(inductionScore(ind, n)).toBe(1);
  });

  it("weights round-trip through the flat layout", () => {
    const c = cfg("learned");
    const flat = Float32Array.from({ length: paramCount(c) }, (_, i) => i);
    const m = fromFlat(c, flat);
    expect(m.weights.wte[0]).toBe(0);
    expect(m.weights.lnfb[15]).toBe(flat.length - 1);
    expect(() => fromFlat(c, new Float32Array(3))).toThrow();
  });
});

describe("sampling", () => {
  const logits = Float32Array.from([2, 1, 0.5, 0, -1, -3]);
  it("top-k keeps k tokens; top-p keeps the nucleus", () => {
    const p = softmax(logits);
    expect(Array.from(applyTopK(p, 2)).filter((x) => x > 0).length).toBe(2);
    const nuc = applyTopP(p, 0.8);
    expect(nuc.reduce((s, x) => s + x, 0)).toBeCloseTo(1, 6);
    expect(Array.from(nuc).filter((x) => x > 0).length).toBe(3); // 0.55 + 0.20 + 0.12 ≥ 0.8
  });
  it("temperature 0 is greedy; high temperature flattens", () => {
    expect(Array.from(samplingDistribution(logits, { temperature: 0 }).probs)).toEqual([1, 0, 0, 0, 0, 0]);
    const hot = samplingDistribution(logits, { temperature: 5 }).probs, cold = samplingDistribution(logits, { temperature: 0.5 }).probs;
    expect(hot[0]).toBeLessThan(cold[0]);
  });
  it("seeded sampling and generation are deterministic", () => {
    const a = Array.from({ length: 20 }, ((r) => () => sample(logits, { temperature: 1 }, r))(mulberry32(9)));
    const b = Array.from({ length: 20 }, ((r) => () => sample(logits, { temperature: 1 }, r))(mulberry32(9)));
    expect(a).toEqual(b);
    const m = spicy("learned");
    const g1 = generate(m, [1, 2, 3], 40, { seed: 4, temperature: 0.9, topK: 5 });
    const g2 = generate(m, [1, 2, 3], 40, { seed: 4, temperature: 0.9, topK: 5 });
    expect(g1.tokens).toEqual(g2.tokens);
    expect(g1.tokens.length).toBe(40); // runs past ctx = 24 via the sliding window
  });
  it("greedy generation matches argmax of uncached forward passes", () => {
    const m = spicy("rope");
    const g = generate(m, [1, 2, 3], 6, { temperature: 0 });
    let seq = [1, 2, 3];
    for (const t of g.tokens) {
      const p = forward(m, seq).logits[seq.length - 1];
      expect(t).toBe(p.indexOf(Math.max(...p)));
      seq = [...seq, t];
    }
  });
  it("beam search returns beams sorted by log-probability; width 1 = greedy", () => {
    const m = spicy("learned");
    const { beams, history } = beamSearch(m, [1, 2], 3, 4);
    expect(history.length).toBe(4);
    expect(beams[0].logp).toBeGreaterThanOrEqual(beams[2].logp);
    expect(beamSearch(m, [1, 2], 1, 4).beams[0].tokens).toEqual(generate(m, [1, 2], 4, { temperature: 0 }).tokens);
  });
  it("KV cache grows by one row per token", () => {
    const m = spicy("learned");
    const c = createCache(m);
    step(m, 1, c);
    step(m, 2, c);
    expect(c.length).toBe(2);
    expect(c.v[0][0].length).toBe(2);
  });
});

describe("float16", () => {
  it("round-trips exactly representable values and rounds others closely", () => {
    for (const v of [0, 1, -2, 0.5, 65504, 6.103515625e-5, -0.000123]) expect(halfToFloat(floatToHalf(v))).toBeCloseTo(v, 6);
    expect(Math.abs(halfToFloat(floatToHalf(0.1)) - 0.1)).toBeLessThan(1e-4);
    expect(halfToFloat(floatToHalf(1e6))).toBe(Infinity);
    expect(Array.from(decodeHalf(Uint16Array.from([0x3c00, 0xc000])))).toEqual([1, -2]);
  });
});

describe("char tokenizer", () => {
  it("lower-cases, drops unknown characters and decodes back", () => {
    const ids = encodeChars(vocab, "Abc!z d");
    expect(decodeTokens(vocab, ids)).toBe("abc d");
  });
});

describe("BPE", () => {
  const text = "the hen hid the red hen in the den. then the hen ran.";
  it("round-trips any ASCII text", () => {
    const m = trainBPE(text, 20);
    for (const s of [text, "Hello, World! 123\nnew  line", "thethethe"]) expect(decodeBPE(m, encodeBPE(m, s).ids)).toBe(s);
  });
  it("learns frequent pairs first and the trace ends at the final tokens", () => {
    const m = trainBPE(text, 10);
    expect(m.merges[0].count).toBeGreaterThanOrEqual(m.merges[1].count);
    const e = encodeBPE(m, "the hen");
    expect(e.trace.at(-1)?.tokens).toEqual(e.tokens);
    expect(e.tokens.length).toBeLessThan(e.chars.length);
    expect(e.tokens).toContain(" hen");
  });
  it("pre-tokenizes into words with leading spaces", () => {
    expect(preTokenize("a cat, ok")).toEqual(["a", " cat", ",", " ok"]);
  });
});

describe("shipped TinyGPT", () => {
  const dir = path.join(process.cwd(), "public/ml");
  const has = fs.existsSync(path.join(dir, "tinygpt.bin"));
  it.skipIf(!has)("loads, fits the budget and predicts its own corpus well", () => {
    const meta = JSON.parse(fs.readFileSync(path.join(dir, "tinygpt.json"), "utf8"));
    const buf = fs.readFileSync(path.join(dir, "tinygpt.bin"));
    expect(buf.length + fs.statSync(path.join(dir, "tinygpt.json")).size).toBeLessThan(1_000_000);
    expect(fs.statSync(path.join(dir, "tinygpt-examples.json")).size).toBeLessThan(300_000);
    const flat = decodeHalf(new Uint16Array(buf.buffer, buf.byteOffset, buf.length / 2));
    const m = fromFlat(meta.config, flat);
    const v = meta.config.vocab as string[];
    expect(v).toEqual(TINY_VOCAB);
    const g = generate(m, encodeChars(v, "once there was a "), 30, { temperature: 0 });
    expect(decodeTokens(v, g.tokens)).toMatch(/^[a-z]/);
    // copying: "... said zilu. zi" → next char "l"
    const seq = encodeChars(v, "\"hello, kavo,\" said pim. \"hello, pim,\" said ka");
    const tr = forward(m, seq);
    expect(v[tr.probs.at(-1)!.indexOf(Math.max(...tr.probs.at(-1)!))]).toBe("v");
  });
});
