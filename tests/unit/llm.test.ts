import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { decodeHalf, encodeChars, forward, fromFlat, generate, randomGPT, type GPTConfig } from "@/lib/ml/gpt";
import {
  A100, ARCHS, EPOCH, HOFFMANN, MOE_DEFAULTS, beamTree, chinchillaLoss, chinchillaOptimal, createMoE, decodeCached, decodeUncached,
  isoFlopLoss, kaplanLoss, kaplanOptimalN, kvBytesPerToken, kvCacheBytes, loadBalance, meanNats, moeParams, natsToBits, passCost,
  perplexity, requestTimeline, ridge, route, sampleTokens, surprisals, trainFlops, trainStep, TINY_RUN,
} from "@/lib/ml/llm";
import { mulberry32 } from "@/lib/ml/gpt";

const vocab = [..."\n abcdefghij.,"];
const cfg: GPTConfig = { vocab, nLayer: 2, nHead: 4, dModel: 16, dFF: 32, ctx: 24, pos: "learned" };
function spicy() {
  const m = randomGPT(cfg, 7);
  const s = (a: Float32Array) => a.forEach((v, i) => (a[i] = v * 40));
  for (const L of m.weights.layers) [L.wq, L.wk, L.wv, L.w1].forEach(s);
  s(m.weights.wte);
  s(m.weights.wpe);
  return m;
}
const prompt = [1, 4, 5, 2, 7];

describe("KV cache", () => {
  for (const temperature of [0, 0.9]) {
    it(`cached decoding = uncached decoding (T = ${temperature})`, () => {
      const m = spicy();
      const a = decodeCached(m, prompt, 12, { temperature, seed: 4 });
      const b = decodeUncached(m, prompt, 12, { temperature, seed: 4 });
      expect(a.tokens).toEqual(b.tokens);
      a.logits.forEach((l, i) => l.forEach((x, v) => expect(x).toBeCloseTo(b.logits[i][v], 4)));
    });
  }
  it("counts work: n + P rows with the cache, P + (P+1) + … without", () => {
    const m = spicy();
    const a = decodeCached(m, prompt, 10), b = decodeUncached(m, prompt, 10);
    expect(a.rows.reduce((s, x) => s + x, 0)).toBe(5 + 9);
    expect(b.rows.reduce((s, x) => s + x, 0)).toBe(5 + 6 + 7 + 8 + 9 + 10 + 11 + 12 + 13 + 14);
  });
  it("cache sizes match the architectures", () => {
    expect(kvBytesPerToken(ARCHS.llama2_7b)).toBe(524_288); // 0.5 MiB per token
    expect(kvCacheBytes(ARCHS.llama2_7b, 4096)).toBe(2 ** 31); // 2 GiB at 4k context
    expect(kvBytesPerToken(ARCHS.llama2_70b)).toBe(327_680); // GQA: 8 KV heads
    expect(kvBytesPerToken(ARCHS.tinygpt)).toBe(1024);
  });
  it("roofline: prefill is compute-bound, batch-1 decode is memory-bound", () => {
    expect(ridge(A100)).toBeCloseTo(153.0, 0);
    const pre = passCost(ARCHS.llama2_7b, A100, 1000, 0);
    const dec = passCost(ARCHS.llama2_7b, A100, 1, 1000);
    expect(pre.bound).toBe("compute");
    expect(dec.bound).toBe("memory");
    expect(dec.intensity).toBeCloseTo(1, 1);
    // bigger batches raise decode intensity roughly linearly until the cache dominates
    expect(passCost(ARCHS.llama2_7b, A100, 1, 100, 64).intensity).toBeGreaterThan(30);
    const c = requestTimeline(ARCHS.llama2_7b, A100, 1000, 200);
    const u = requestTimeline(ARCHS.llama2_7b, A100, 1000, 200, 1, false);
    expect(c.decode).toHaveLength(199);
    expect(u.total).toBeGreaterThan(5 * c.total);
  });
});

describe("scaling laws", () => {
  it("Chinchilla fit numbers", () => {
    expect(chinchillaLoss(70e9, 1.4e12)).toBeCloseTo(1.937, 3);
    expect(chinchillaLoss(280e9, 300e9)).toBeCloseTo(1.993, 3); // Gopher: bigger but worse
    expect(trainFlops(70e9, 1.4e12)).toBeCloseTo(5.88e23, -21);
    const o = chinchillaOptimal(5.76e23, EPOCH);
    expect(o.N / 1e9).toBeCloseTo(72.2, 0);
    expect(o.tokensPerParam).toBeGreaterThan(17);
    expect(o.tokensPerParam).toBeLessThan(20);
    expect(chinchillaOptimal(5.76e23, HOFFMANN).tokensPerParam).toBeCloseTo(92.6, 0);
  });
  it("the closed-form optimum is the bottom of the iso-FLOP valley", () => {
    for (const f of [HOFFMANN, EPOCH])
      for (const C of [1e20, 1e23, 1e25]) {
        const o = chinchillaOptimal(C, f);
        expect(isoFlopLoss(C, o.N, f)).toBeLessThan(isoFlopLoss(C, o.N * 1.3, f));
        expect(isoFlopLoss(C, o.N, f)).toBeLessThan(isoFlopLoss(C, o.N / 1.3, f));
        expect(trainFlops(o.N, o.D)).toBeCloseTo(C, -Math.log10(C) + 6);
      }
  });
  it("Kaplan: power laws in N and D, N* ∝ C^0.73", () => {
    expect(kaplanLoss(1e9, 1e30)).toBeCloseTo((8.8e13 / 1e9) ** 0.076, 3);
    expect(kaplanOptimalN(8.64e19)).toBeCloseTo(1.3e9, -6);
    expect(kaplanOptimalN(8.64e20) / kaplanOptimalN(8.64e19)).toBeCloseTo(10 ** 0.73, 5);
    expect(TINY_RUN.D).toBe(43_008_000);
  });
});

describe("beam search tree", () => {
  it("width 1 is greedy decoding; wider beams never score worse here", () => {
    const m = spicy();
    const g = generate(m, prompt, 6, { temperature: 0 });
    const b1 = beamTree(m, prompt, 1, 6);
    expect(b1.tokens).toEqual(g.tokens);
    const b3 = beamTree(m, prompt, 3, 6);
    expect(b3.logp).toBeGreaterThanOrEqual(b1.logp - 1e-9);
    // per depth: branch·kept(prev) candidates, exactly `width` kept
    for (let d = 1; d <= 6; d++) expect(b3.nodes.filter((n) => n.depth === d && n.kept)).toHaveLength(3);
    const leaf = b3.nodes[b3.best];
    expect(leaf.logp).toBeCloseTo(b3.logp, 9);
  });
});

describe("mixture of experts", () => {
  it("routes with top-k and capacity", () => {
    const s = createMoE({ ...MOE_DEFAULTS, experts: 4, k: 2, capacity: 1 });
    const r = route(s, sampleTokens(40, 4, mulberry32(1)));
    expect(r.cap).toBe(20);
    expect(r.load.reduce((a, b) => a + b, 0) + r.dropped).toBe(80);
    r.gates.forEach((g) => expect(g[0] + g[1]).toBeCloseTo(1, 9));
    expect(r.f.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 9);
    expect(r.aux).toBeGreaterThanOrEqual(0.99); // E Σ f P ≥ … and = 1 when uniform
  });
  it("balance loss prevents collapse; a head start without it collapses", () => {
    const run = (c: Partial<typeof MOE_DEFAULTS>) => {
      const s = createMoE({ ...MOE_DEFAULTS, ...c });
      let r = trainStep(s);
      for (let i = 0; i < 300; i++) r = trainStep(s);
      return r;
    };
    const good = run({});
    expect(loadBalance(good.load)).toBeGreaterThan(0.9);
    expect(good.quality).toBeGreaterThan(0.8);
    const bad = run({ balance: 0, headStart: true });
    expect(loadBalance(bad.load)).toBeLessThan(0.1);
    expect(bad.quality).toBeLessThan(0.1);
    expect(loadBalance([5, 5, 5, 5])).toBeCloseTo(1, 9);
    expect(loadBalance([20, 0, 0, 0])).toBe(0);
    // Mixtral 8x7B-style accounting
    expect(moeParams(1.6e9, 5.64e9, 8, 2)).toEqual({ total: 1.6e9 + 8 * 5.64e9, active: 1.6e9 + 2 * 5.64e9 });
  });
});

describe("surprise and perplexity", () => {
  it("matches the full forward pass, and a uniform guesser has perplexity V", () => {
    const m = spicy();
    const toks = [1, 4, 5, 2, 7, 7, 3, 9, 1, 4];
    const s = surprisals(m, toks);
    const tr = forward(m, toks);
    s.forEach((x, i) => expect(x.p).toBeCloseTo(tr.probs[i][toks[i + 1]], 5));
    expect(perplexity(Array(10).fill(Math.log(33)))).toBeCloseTo(33, 9);
    expect(natsToBits(Math.LN2)).toBe(1);
    expect(meanNats([1, 2, 3])).toBe(2);
  });
  it("slides past the context window", () => {
    const m = spicy();
    const toks = Array.from({ length: 60 }, (_, i) => (i * 7) % 13);
    const s = surprisals(m, toks);
    expect(s).toHaveLength(59);
    s.forEach((x) => expect(Number.isFinite(x.nats)).toBe(true));
  });
});

describe("shipped TinyGPT", () => {
  const dir = path.join(process.cwd(), "public/ml");
  const has = fs.existsSync(path.join(dir, "tinygpt.bin"));
  it.skipIf(!has)("is unsurprised by its own kind of story, very surprised by random letters", () => {
    const meta = JSON.parse(fs.readFileSync(path.join(dir, "tinygpt.json"), "utf8"));
    const buf = fs.readFileSync(path.join(dir, "tinygpt.bin"));
    const m = fromFlat(meta.config, decodeHalf(new Uint16Array(buf.buffer, buf.byteOffset, buf.length / 2)));
    const v = meta.config.vocab as string[];
    const ppl = (t: string) => perplexity(surprisals(m, encodeChars(v, t)).map((s) => s.nats));
    expect(ppl("once there was a pink cow named jugu. jugu lived near the farm.")).toBeLessThan(2);
    expect(ppl("xkzv wplo jrtu mnbe zzzk vhg prst lwmx yuio")).toBeGreaterThan(33);
    // beam beats greedy on "she saw "
    const p = encodeChars(v, "she saw ");
    expect(beamTree(m, p, 3, 5).logp).toBeGreaterThan(beamTree(m, p, 1, 5).logp + 0.3);
  });
});
