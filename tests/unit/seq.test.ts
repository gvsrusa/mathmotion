import { describe, expect, it } from "vitest";
import fs from "node:fs";
import {
  analogy, bagOfWords, buildBottleneck, cosine, createSGNS, docFreq, drawIndex, entropyBits, firstInputMemory, generateNGram, idf,
  jacobianNorms, longestCopied, makeWordCorpus, matNorm2, mulberry32, nearest, nextCounts, nextProb, pcaProject, perplexity, randomOrthogonal, randomRNN,
  rnnRun, roundTrip, runBeeCell, s2sIds, similarityMatrix, spectralRadius, storyTokens, tfidf, trainNGram, trainSGNSFully,
  trueBeeCounts, vec, withTemperature, words, type BeeToken,
} from "@/lib/ml/seq";

describe("bag of words and TF-IDF", () => {
  const docs = ["the dog chased the cat", "the cat sat", "a dog barked"];
  const bow = bagOfWords(docs);
  it("counts words in order of first appearance", () => {
    expect(bow.vocab).toEqual(["the", "dog", "chased", "cat", "sat", "a", "barked"]);
    expect(bow.counts[0]).toEqual([2, 1, 1, 1, 0, 0, 0]);
  });
  it("word order is lost: dog bites man = man bites dog", () => {
    const b = bagOfWords(["dog bites man", "man bites dog"]);
    expect(cosine(b.counts[0], b.counts[1])).toBeCloseTo(1, 12);
  });
  it("idf = ln(N/df), zero for a word in every doc", () => {
    expect(docFreq(bow.counts)).toEqual([2, 2, 1, 2, 1, 1, 1]);
    const w = idf(bow.counts);
    expect(w[0]).toBeCloseTo(Math.log(3 / 2), 12);
    expect(w[2]).toBeCloseTo(Math.log(3), 12);
    expect(idf(bagOfWords(["x y", "x z"]).counts)[0]).toBe(0);
  });
  it("tf-idf = (count / length) · idf", () => {
    const t = tfidf(bow.counts);
    expect(t[0][0]).toBeCloseTo((2 / 5) * Math.log(1.5), 12);
    expect(t[1][4]).toBeCloseTo((1 / 3) * Math.log(3), 12);
  });
  it("cosine matrix is symmetric with ones on the diagonal", () => {
    const S = similarityMatrix(tfidf(bow.counts));
    for (let i = 0; i < 3; i++) {
      expect(S[i][i]).toBeCloseTo(1, 12);
      for (let j = 0; j < 3; j++) expect(S[i][j]).toBeCloseTo(S[j][i], 12);
    }
    expect(cosine([0, 0], [1, 2])).toBe(0);
  });
  it("tokenizes words", () => expect(words("The cat's HAT!")).toEqual(["the", "cat's", "hat"]));
});

describe("n-gram language models", () => {
  const toks = storyTokens("the cat sat. the cat ran. the dog sat.");
  const m = trainNGram(toks, 3);
  it("splits punctuation", () => expect(toks.slice(0, 4)).toEqual(["the", "cat", "sat", "."]));
  it("bigram counts and MLE probabilities", () => {
    expect(Object.fromEntries(nextCounts(m, ["the"], 2))).toEqual({ cat: 2, dog: 1 });
    const p = nextProb(m, ["the"], 0, 2);
    expect(p[m.vocab.indexOf("cat")]).toBeCloseTo(2 / 3, 12);
    expect(p.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12);
  });
  it("trigram context and unseen contexts", () => {
    const p = nextProb(m, ["the", "cat"], 0, 3);
    expect(p[m.vocab.indexOf("sat")]).toBeCloseTo(0.5, 12);
    expect(nextProb(m, ["dog", "dog"], 0, 3).every((v) => v === 0)).toBe(true);
    const s = nextProb(m, ["dog", "dog"], 1, 3);
    expect(s[0]).toBeCloseTo(1 / m.vocab.length, 12);
  });
  it("add-k smoothing: (c + k) / (N + kV)", () => {
    const p = nextProb(m, ["the"], 1, 2);
    expect(p[m.vocab.indexOf("cat")]).toBeCloseTo(3 / (3 + m.vocab.length), 12);
  });
  it("unigram counts = token frequencies", () => {
    expect(nextCounts(m, [], 1).get("the")).toBe(3);
    expect(m.total).toBe(toks.length);
  });
  it("temperature: 1 = same, 0 = argmax, large = flatter", () => {
    const p = [0.5, 0.3, 0.2, 0];
    expect(withTemperature(p, 1).map((v) => +v.toFixed(12))).toEqual(p);
    expect(withTemperature(p, 0)).toEqual([1, 0, 0, 0]);
    const hot = withTemperature(p, 5);
    expect(entropyBits(hot)).toBeGreaterThan(entropyBits(p));
    expect(hot[3]).toBe(0);
    const t2 = withTemperature(p, 0.5);
    expect(t2[0]).toBeCloseTo(0.25 / (0.25 + 0.09 + 0.04), 12);
  });
  it("drawIndex follows cumulative sums and skips zeros", () => {
    expect(drawIndex([0.2, 0, 0.8], 0.1)).toBe(0);
    expect(drawIndex([0.2, 0, 0.8], 0.5)).toBe(2);
    expect(drawIndex([0, 0], 0.5)).toBe(-1);
  });
  it("generation is seeded and only uses seen continuations", () => {
    const a = generateNGram(m, ["the"], 8, 1, 4), b = generateNGram(m, ["the"], 8, 1, 4);
    expect(a).toEqual(b);
    const big = trainNGram(toks, 2);
    for (let i = 0; i < a.length; i++) {
      const prev = i === 0 ? "the" : a[i - 1];
      expect(nextCounts(big, [prev], 2).has(a[i])).toBe(true);
    }
  });
  it("perplexity: uniform model → V; longer context fits training text better", () => {
    const u = trainNGram(["a", "b", "c", "d"], 1);
    expect(perplexity(u, ["a", "b", "c", "d"], 0, 1)).toBeCloseTo(4, 10);
    const text = storyTokens(fs.readFileSync("public/ml/seq-stories.txt", "utf8")).slice(0, 6000);
    const g = trainNGram(text, 3);
    const p1 = perplexity(g, text, 0.01, 1), p2 = perplexity(g, text, 0.01, 2), p3 = perplexity(g, text, 0.01, 3);
    expect(p2).toBeLessThan(p1);
    expect(p3).toBeLessThan(p2);
  });
  it("longestCopied finds verbatim runs", () => {
    expect(longestCopied(["a", "b", "c", "d"], ["x", "b", "c", "d", "y"])).toBe(3);
  });
});

describe("word2vec (SGNS) on the meaning-factor corpus", () => {
  const m = trainSGNSFully(createSGNS(makeWordCorpus(), { seed: 1 }));
  it("is deterministic and finishes the schedule", () => {
    const m2 = trainSGNSFully(createSGNS(makeWordCorpus(), { seed: 1 }));
    expect(Array.from(vec(m2, "king")!)).toEqual(Array.from(vec(m, "king")!));
    expect(m.done).toBeGreaterThanOrEqual(m.epochs);
  });
  it.each([
    ["king", "man", "woman", "queen"],
    ["queen", "woman", "man", "king"],
    ["boy", "man", "woman", "girl"],
    ["prince", "boy", "girl", "princess"],
    ["kitten", "cat", "dog", "puppy"],
    ["calf", "cow", "horse", "foal"],
    ["lamb", "sheep", "bear", "cub"],
  ])("%s − %s + %s ≈ %s", (a, b, c, want) => {
    expect(analogy(m, a, b, c).best[0].word).toBe(want);
  });
  it("neighbours share meaning", () => {
    const nn = nearest(m, vec(m, "kitten")!, 4, ["kitten"]).map((x) => x.word);
    expect(nn.some((w) => ["cat", "puppy", "chick", "lamb", "calf", "foal", "cub", "duckling"].includes(w))).toBe(true);
  });
  it("PCA coordinates are centred and explained variance is in (0, 1]", () => {
    const ids = ["king", "queen", "man", "woman", "cat", "kitten"].map((w) => m.index.get(w)!);
    const p = pcaProject(m, ids, 2);
    const mx = p.coords.reduce((s, c) => s + c[0], 0) / ids.length;
    expect(Math.abs(mx)).toBeLessThan(1e-9);
    expect(p.explained[0]).toBeGreaterThanOrEqual(p.explained[1]);
    expect(p.explained[0] + p.explained[1]).toBeLessThanOrEqual(1 + 1e-9);
    expect(Math.abs(p.comps[0].reduce((s, v, i) => s + v * p.comps[1][i], 0))).toBeLessThan(1e-6);
  });
});

describe("Elman RNN memory", () => {
  it("rescales W to the requested spectral radius", () => {
    const r = randomRNN(12, 5, 0.7, 3);
    expect(spectralRadius(r.W, 12)).toBeCloseTo(0.7, 2);
  });
  it("runs h_t = tanh(W h + U x) from h_0 = 0", () => {
    const r = randomRNN(4, 3, 0.5, 2);
    const hs = rnnRun(r, [1]);
    expect(hs[0][2]).toBeCloseTo(Math.tanh(r.U[2 * 3 + 1]), 12);
  });
  it("memory of the first input fades with small radius, lasts longer with large", () => {
    const ids = s2sIds("the fox hid a red hat in the den and then ran home");
    const small = firstInputMemory(randomRNN(16, 27, 0.5, 1), ids, 5);
    const big = firstInputMemory(randomRNN(16, 27, 1.2, 1), ids, 5);
    expect(small[20]).toBeLessThan(1e-3);
    expect(big[20]).toBeGreaterThan(small[20]);
  });
  it("Jacobian norms: last = 1, shrink geometrically when ρ < 1", () => {
    const r = randomRNN(12, 27, 0.6, 1);
    const j = jacobianNorms(r, rnnRun(r, s2sIds("abcdefghijklmnop")));
    expect(j[j.length - 1]).toBe(1);
    expect(j[0]).toBeLessThan(0.6 ** 8);
  });
  it("matNorm2 of a diagonal matrix is its biggest entry", () => {
    expect(matNorm2([[3, 0], [0, -5]])).toBeCloseTo(5, 6);
  });
});

describe("LSTM / GRU / RNN bee counter", () => {
  const toks: BeeToken[] = ["bee", "flower", "bee", "bee", "tree", "bee", "bee", "bee", "ask", "night", "bee", "ask"];
  it("true counts reset at night", () => expect(trueBeeCounts(toks)).toEqual([1, 1, 2, 3, 3, 4, 5, 6, 6, 0, 1, 1]));
  it("LSTM counts exactly (constant error carousel: f ≈ 1)", () => {
    const s = runBeeCell("lstm", toks);
    expect(s[8].answer).toBe(6);
    expect(s[11].answer).toBe(1);
    expect(s[9].c).toBeLessThan(0.01);
    expect(s[4].f).toBeGreaterThan(0.999);
  });
  it("a leaky forget gate loses the count", () => {
    const s = runBeeCell("lstm", toks, -8);
    expect(s[8].answer).toBeLessThan(6);
  });
  it("GRU and plain RNN saturate: cannot tell 6 bees from fewer", () => {
    expect(runBeeCell("gru", toks)[8].answer).toBeLessThan(6);
    expect(runBeeCell("rnn", toks)[8].answer).toBeLessThan(6);
    expect(Math.abs(runBeeCell("gru", toks)[8].h)).toBeLessThan(1);
  });
});

describe("seq2seq bottleneck", () => {
  const text = fs.readFileSync("public/ml/seq-stories.txt", "utf8").slice(0, 20000);
  const b8 = buildBottleneck(text, 8, { maxLen: 16 });
  const b64 = buildBottleneck(text, 64, { maxLen: 16 });
  it("the rotation is orthogonal: QQᵀ = I", () => {
    const d = 8, Q = randomOrthogonal(d, mulberry32(3));
    for (let i = 0; i < d; i++)
      for (let j = 0; j < d; j++) {
        let s = 0;
        for (let k = 0; k < d; k++) s += Q[i * d + k] * Q[j * d + k];
        expect(s).toBeCloseTo(i === j ? 1 : 0, 10);
      }
  });
  it("one letter always comes back; longer inputs are harder", () => {
    expect(b8.accuracy[0]).toBe(1);
    expect(b8.accuracy[0]).toBeGreaterThan(b8.accuracy[15]);
    expect(b64.accuracy[15]).toBeGreaterThan(b8.accuracy[15]);
  });
  it("a big vector rebuilds a short sentence exactly", () => {
    const r = roundTrip(b64, "dot ran home");
    expect(r.out).toEqual(r.ids);
    expect(r.conf.every((c) => c > 0 && c <= 1)).toBe(true);
  });
  it("peeking at every state reads every letter exactly, even with a tiny vector", () => {
    const r = roundTrip(b8, "the fox hid the red hat", true);
    expect(r.out).toEqual(r.ids);
  });
});
