// Sequence-model maths for the L13 "text & sequence models" lessons. Pure, dependency-free and
// seeded, so every visual replays identically and Vitest can check the numbers.
//
//  - bag of words, TF-IDF and cosine similarity            (text-as-data)
//  - n-gram language models with add-k smoothing,
//    temperature sampling and perplexity                   (language-models-ngram; Shannon 1948)
//  - a template corpus with built-in "meaning factors" and
//    skip-gram with negative sampling (word2vec)           (embeddings; Mikolov et al. 2013)
//  - an Elman RNN with a spectral-radius knob, its memory
//    of the first input and the Jacobian norms             (rnn; Elman 1990, Bengio et al. 1994)
//  - LSTM / GRU / plain-RNN cells with hand-wired weights
//    for a counting task                                    (lstm-gru; Hochreiter & Schmidhuber 1997, Cho et al. 2014)
//  - a fixed-size bottleneck: rotation-memory encoder and
//    matched-filter decoder                                 (seq2seq; Sutskever et al. 2014, Cho et al. 2014)
//
// All examples and word lists are original.

import { mulberry32 } from "./gpt";

export { mulberry32 };

export type Rng = () => number;

export function gauss(rng: Rng) {
  const u = Math.max(rng(), 1e-12), v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
export { sigmoid };

// =============================================================================================
// 1. Text as data: bag of words, TF-IDF, cosine

/** Lower-case words (letters, digits, apostrophes). "The cat's hat!" → ["the", "cat's", "hat"]. */
export function words(text: string): string[] {
  return text.toLowerCase().match(/[a-z0-9']+/g) ?? [];
}

export type BagOfWords = { vocab: string[]; counts: number[][] };

/** Count matrix: counts[d][j] = how often vocab[j] occurs in doc d. Vocab in order of first appearance. */
export function bagOfWords(docs: string[]): BagOfWords {
  const vocab: string[] = [];
  const index = new Map<string, number>();
  const toks = docs.map(words);
  for (const ws of toks)
    for (const w of ws)
      if (!index.has(w)) {
        index.set(w, vocab.length);
        vocab.push(w);
      }
  const counts = toks.map((ws) => {
    const row = new Array(vocab.length).fill(0);
    for (const w of ws) row[index.get(w)!]++;
    return row;
  });
  return { vocab, counts };
}

/** Document frequency of every column (in how many docs the word appears). */
export function docFreq(counts: number[][]): number[] {
  const V = counts[0]?.length ?? 0;
  const df = new Array(V).fill(0);
  for (const row of counts) for (let j = 0; j < V; j++) if (row[j] > 0) df[j]++;
  return df;
}

/** idf_j = ln(N / df_j): 0 for a word in every document (Spärck Jones 1972). */
export function idf(counts: number[][]): number[] {
  const N = counts.length;
  return docFreq(counts).map((d) => (d > 0 ? Math.log(N / d) : 0));
}

/** TF-IDF weights: tf = count / doc length, times idf. */
export function tfidf(counts: number[][]): number[][] {
  const w = idf(counts);
  return counts.map((row) => {
    const len = row.reduce((a, b) => a + b, 0) || 1;
    return row.map((c, j) => (c / len) * w[j]);
  });
}

export function dot(a: ArrayLike<number>, b: ArrayLike<number>) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}
export const norm = (a: ArrayLike<number>) => Math.sqrt(dot(a, a));

/** Cosine similarity; 0 when either vector is all zeros. */
export function cosine(a: ArrayLike<number>, b: ArrayLike<number>) {
  const n = norm(a) * norm(b);
  return n > 0 ? dot(a, b) / n : 0;
}

/** All-pairs cosine similarity matrix. */
export function similarityMatrix(vecs: ArrayLike<number>[]): number[][] {
  return vecs.map((a) => vecs.map((b) => cosine(a, b)));
}

// =============================================================================================
// 2. n-gram language models

export type NGram = {
  /** Highest order n (1 = unigram). */
  n: number;
  vocab: string[];
  /** counts[k] maps a context of k words joined by " " to next-word counts (k = 0 … n−1). */
  counts: Map<string, Map<string, number>>[];
  /** Total tokens trained on. */
  total: number;
};

/** Sentence-ish tokens for n-gram stories: words plus "." "," "!" "?" and quotes as their own tokens. */
export function storyTokens(text: string): string[] {
  return text.toLowerCase().match(/[a-z']+|[.,!?":]/g) ?? [];
}

/** Count every k-gram for k = 1 … n. */
export function trainNGram(tokens: string[], n: number): NGram {
  const counts: Map<string, Map<string, number>>[] = Array.from({ length: n }, () => new Map());
  const vocab = new Set<string>();
  for (let i = 0; i < tokens.length; i++) {
    vocab.add(tokens[i]);
    for (let k = 0; k < n; k++) {
      if (i - k < 0) break;
      const ctx = tokens.slice(i - k, i).join(" ");
      let m = counts[k].get(ctx);
      if (!m) counts[k].set(ctx, (m = new Map()));
      m.set(tokens[i], (m.get(tokens[i]) ?? 0) + 1);
    }
  }
  return { n, vocab: [...vocab].sort(), counts, total: tokens.length };
}

/** Raw counts of what followed the last n−1 words of `history` (empty map if never seen). */
export function nextCounts(model: NGram, history: string[], n = model.n): Map<string, number> {
  const k = Math.min(n - 1, history.length);
  return model.counts[k].get(history.slice(history.length - k).join(" ")) ?? new Map();
}

/**
 * P(w | last n−1 words) with add-k smoothing over the whole vocabulary:
 * (count(ctx, w) + k) / (count(ctx) + k·V). With k = 0 an unseen context gives all zeros.
 */
export function nextProb(model: NGram, history: string[], k = 0, n = model.n): number[] {
  const c = nextCounts(model, history, n);
  let tot = 0;
  for (const v of c.values()) tot += v;
  const V = model.vocab.length;
  const den = tot + k * V;
  return model.vocab.map((w) => (den > 0 ? ((c.get(w) ?? 0) + k) / den : 0));
}

/** Re-shape a distribution with temperature T: p_i^(1/T), renormalised. T → 0 = argmax. */
export function withTemperature(p: ArrayLike<number>, T: number): number[] {
  const out = Array.from(p, () => 0);
  if (T < 1e-3) {
    let b = -1, bi = -1;
    for (let i = 0; i < p.length; i++)
      if (p[i] > b) {
        b = p[i];
        bi = i;
      }
    if (bi >= 0 && b > 0) out[bi] = 1;
    return out;
  }
  // in log space so tiny probabilities at low temperature do not underflow to 0/0
  let m = -Infinity;
  for (let i = 0; i < p.length; i++) if (p[i] > 0) m = Math.max(m, Math.log(p[i]) / T);
  let s = 0;
  for (let i = 0; i < p.length; i++) {
    out[i] = p[i] > 0 ? Math.exp(Math.log(p[i]) / T - m) : 0;
    s += out[i];
  }
  return s > 0 ? out.map((v) => v / s) : out;
}

/** Index drawn from p using the uniform number u ∈ [0, 1) (−1 if p is all zero). */
export function drawIndex(p: ArrayLike<number>, u: number): number {
  let s = 0;
  for (let i = 0; i < p.length; i++) s += p[i];
  if (s <= 0) return -1;
  let acc = 0;
  const t = u * s;
  let last = -1;
  for (let i = 0; i < p.length; i++) {
    if (p[i] <= 0) continue;
    last = i;
    acc += p[i];
    if (t < acc) return i;
  }
  return last;
}

/**
 * Generate `steps` tokens from `history` with temperature T (seeded). If a context was never seen,
 * fall back to shorter contexts ("backoff") so the story never gets stuck.
 */
export function generateNGram(model: NGram, history: string[], steps: number, T = 1, seed = 1): string[] {
  const rng = mulberry32(seed);
  const out = history.slice();
  for (let s = 0; s < steps; s++) {
    let p: number[] = [];
    for (let n = model.n; n >= 1; n--) {
      p = nextProb(model, out, 0, n);
      if (p.some((v) => v > 0)) break;
    }
    const i = drawIndex(withTemperature(p, T), rng());
    if (i < 0) break;
    out.push(model.vocab[i]);
  }
  return out.slice(history.length);
}

/**
 * Perplexity of `tokens` under the order-n model with add-k smoothing (k > 0 needed for unseen
 * pairs): exp(−(1/N) Σ ln P(w_i | previous n−1 words)). Words outside the vocabulary are skipped.
 */
export function perplexity(model: NGram, tokens: string[], k: number, n = model.n): number {
  const V = model.vocab.length;
  const known = new Set(model.vocab);
  let ll = 0, N = 0;
  for (let i = 0; i < tokens.length; i++) {
    if (!known.has(tokens[i])) continue;
    const c = nextCounts(model, tokens.slice(0, i), n);
    let tot = 0;
    for (const v of c.values()) tot += v;
    const p = ((c.get(tokens[i]) ?? 0) + k) / (tot + k * V);
    if (p <= 0) return Infinity;
    ll += Math.log(p);
    N++;
  }
  return N ? Math.exp(-ll / N) : NaN;
}

/** Shannon entropy in bits of a distribution. */
export function entropyBits(p: ArrayLike<number>) {
  let h = 0;
  for (let i = 0; i < p.length; i++) if (p[i] > 0) h -= p[i] * Math.log2(p[i]);
  return h;
}

/** Longest run of generated tokens (after the prompt) that appears verbatim in the training tokens. */
export function longestCopied(train: string[], gen: string[]): number {
  const text = " " + train.join(" ") + " ";
  let best = 0;
  for (let i = 0; i < gen.length; i++)
    for (let j = i + best + 1; j <= gen.length; j++) {
      if (text.includes(" " + gen.slice(i, j).join(" ") + " ")) best = j - i;
      else break;
    }
  return best;
}

// =============================================================================================
// 3. Word embeddings: a template corpus with meaning factors + skip-gram with negative sampling

/** People words with three yes/no meaning factors: [word, female, royal, young]. */
export const PEOPLE: [string, 0 | 1, 0 | 1, 0 | 1][] = [
  ["king", 0, 1, 0], ["queen", 1, 1, 0], ["prince", 0, 1, 1], ["princess", 1, 1, 1],
  ["man", 0, 0, 0], ["woman", 1, 0, 0], ["boy", 0, 0, 1], ["girl", 1, 0, 1],
];
/** Animal pairs: [grown-up, baby, its sound]. */
export const ANIMALS: [string, string, string][] = [
  ["cat", "kitten", "meow"], ["dog", "puppy", "woof"], ["cow", "calf", "moo"], ["sheep", "lamb", "baa"],
  ["hen", "chick", "cluck"], ["duck", "duckling", "quack"], ["horse", "foal", "neigh"], ["bear", "cub", "growl"],
];
export const FOODS = ["apple", "cake", "bread", "soup", "plum", "pie"];
export const COLOURS = ["red", "blue", "green", "yellow", "purple"];

/**
 * A seeded corpus of tiny original sentences in which each word's contexts come from a few
 * independent "factors" (female/male via pronouns, royal/common via places and clothes,
 * young/grown-up via play and work, animal kind via its sound). Because contexts add up factor by
 * factor, the learned vectors do too, which is why king − man + woman lands near queen.
 */
export function makeWordCorpus(sentences = 6000, seed = 3): string[][] {
  const rng = mulberry32(seed);
  const pick = <T,>(a: T[]) => a[Math.floor(rng() * a.length)];
  const out: string[][] = [];
  const s = (t: string) => out.push(t.split(" "));
  for (let i = 0; i < sentences; i++) {
    const r = rng();
    if (r < 0.55) {
      const [w, f, roy, y] = pick(PEOPLE);
      const pr = f ? "she" : "he", po = f ? "her" : "his";
      const k = Math.floor(rng() * 7);
      if (k === 0) s(`the ${w} said that ${pr} was happy`);
      else if (k === 1) s(`the ${w} lost ${po} ${pick(["hat", "shoe", "key", "map"])}`);
      else if (k === 2) s(roy ? `the ${w} lived in the ${pick(["castle", "palace"])}` : `the ${w} lived in the ${pick(["town", "village"])}`);
      else if (k === 3) s(roy ? `the ${w} wore a gold crown` : `the ${w} wore an old cap`);
      else if (k === 4) s(roy ? `the ${w} ruled the land` : `the ${w} sold ${pick(FOODS)} at the market`);
      else if (k === 5) s(y ? `the ${w} played with a toy` : `the ${w} went to work`);
      else s(y ? `the little ${w} went to school` : `the tall ${w} drove a cart`);
    } else if (r < 0.85) {
      const [a, b, snd] = pick(ANIMALS);
      const baby = rng() < 0.5;
      const w = baby ? b : a;
      const k = Math.floor(rng() * 4);
      if (k <= 1) s(`the ${w} said ${snd}`);
      else if (k === 2) s(baby ? `the ${w} played with a toy` : `the ${w} went to work`);
      else s(baby ? `the little ${w} drank milk` : `the big ${w} ate ${pick(["grass", "corn", "food"])}`);
    } else if (r < 0.93) s(`the ${pick(PEOPLE)[0]} ate the ${pick(FOODS)}`);
    else s(`the ${pick([...PEOPLE.map((p) => p[0]), ...ANIMALS.map((p) => p[0])])} had a ${pick(COLOURS)} ${pick(["hat", "ball", "kite"])}`);
  }
  return out;
}

export type SGNS = {
  vocab: string[];
  index: Map<string, number>;
  dim: number;
  /** Input ("word") vectors, V × dim, row-major. These are the embeddings. */
  win: Float32Array;
  /** Output ("context") vectors. */
  wout: Float32Array;
  /** Flattened training stream (sentence breaks = −1), unigram^0.75 table for negatives. */
  stream: Int32Array;
  negTable: Int32Array;
  window: number;
  negatives: number;
  lr0: number;
  epochs: number;
  /** Position in the stream and epochs completed (fractional). */
  pos: number;
  done: number;
  rng: Rng;
  /** Running average of the SGNS loss, for a loss readout. */
  loss: number;
};

/** Words we never plot or offer for arithmetic. */
export const FUNCTION_WORDS = new Set(["the", "a", "an", "that", "was", "in", "at", "with", "to", "said", "had", "went", "his", "her", "he", "she"]);

/** Set up skip-gram with negative sampling on `corpus` (vectors start tiny and random). */
export function createSGNS(corpus: string[][], o: { dim?: number; window?: number; negatives?: number; lr?: number; epochs?: number; seed?: number } = {}): SGNS {
  const dim = o.dim ?? 16;
  const rng = mulberry32(o.seed ?? 1);
  const freq = new Map<string, number>();
  for (const sent of corpus) for (const w of sent) freq.set(w, (freq.get(w) ?? 0) + 1);
  const vocab = [...freq.keys()].sort();
  const index = new Map(vocab.map((w, i) => [w, i]));
  const stream: number[] = [];
  for (const sent of corpus) {
    for (const w of sent) stream.push(index.get(w)!);
    stream.push(-1);
  }
  const V = vocab.length;
  const win = new Float32Array(V * dim);
  for (let i = 0; i < win.length; i++) win[i] = (rng() - 0.5) / dim;
  const wout = new Float32Array(V * dim);
  // negative-sampling table ∝ count^0.75
  const tbl: number[] = [];
  const z = vocab.reduce((a, w) => a + freq.get(w)! ** 0.75, 0);
  vocab.forEach((w, i) => {
    const m = Math.max(1, Math.round((freq.get(w)! ** 0.75 / z) * 4000));
    for (let k = 0; k < m; k++) tbl.push(i);
  });
  return { vocab, index, dim, win, wout, stream: Int32Array.from(stream), negTable: Int32Array.from(tbl), window: o.window ?? 3, negatives: o.negatives ?? 4, lr0: o.lr ?? 0.05, epochs: o.epochs ?? 6, pos: 0, done: 0, rng, loss: Math.log(2) * 5 };
}

/**
 * Train for `tokens` positions of the stream (wrapping into new epochs). Each (centre, context)
 * pair takes one SGD step on  −ln σ(u_c·v_w) − Σ_neg ln σ(−u_n·v_w), with a learning rate that
 * decays linearly to 0 over `epochs` (as in word2vec).
 */
export function trainSGNS(m: SGNS, tokens: number) {
  const { dim, win, wout, stream, negTable, window: W, negatives } = m;
  const L = stream.length;
  const grad = new Float32Array(dim);
  let lossSum = 0, lossN = 0;
  for (let t = 0; t < tokens; t++) {
    if (m.done >= m.epochs) break;
    const i = m.pos;
    const w = stream[i];
    const lr = Math.max(m.lr0 * 1e-3, m.lr0 * (1 - m.done / m.epochs));
    if (w >= 0) {
      const b = 1 + Math.floor(m.rng() * W); // dynamic window, as in word2vec
      for (let j = i - b; j <= i + b; j++) {
        if (j === i || j < 0 || j >= L) continue;
        // stay inside the sentence
        let crosses = false;
        for (let q = Math.min(i, j); q <= Math.max(i, j); q++) if (stream[q] < 0) crosses = true;
        if (crosses) continue;
        const c = stream[j];
        grad.fill(0);
        const vo = w * dim;
        for (let k = 0; k <= negatives; k++) {
          const target = k === 0 ? c : negTable[Math.floor(m.rng() * negTable.length)];
          if (k > 0 && target === c) continue;
          const uo = target * dim;
          let s = 0;
          for (let d = 0; d < dim; d++) s += win[vo + d] * wout[uo + d];
          const sg = sigmoid(s);
          const label = k === 0 ? 1 : 0;
          lossSum += -Math.log(Math.max(1e-7, label ? sg : 1 - sg));
          const g = lr * (label - sg);
          for (let d = 0; d < dim; d++) {
            grad[d] += g * wout[uo + d];
            wout[uo + d] += g * win[vo + d];
          }
        }
        for (let d = 0; d < dim; d++) win[vo + d] += grad[d];
        lossN++;
      }
    }
    m.pos++;
    if (m.pos >= L) m.pos = 0;
    m.done += 1 / L;
  }
  if (lossN) m.loss = 0.9 * m.loss + 0.1 * ((lossSum / lossN) * (negatives + 1));
  return m;
}

/** Train to the end of the schedule. */
export function trainSGNSFully(m: SGNS) {
  while (m.done < m.epochs) trainSGNS(m, 20000);
  return m;
}

/** Copy of word vector w (null if unknown). */
export function vec(m: SGNS, w: string): Float32Array | null {
  const i = m.index.get(w);
  return i === undefined ? null : m.win.slice(i * m.dim, (i + 1) * m.dim);
}

/** Nearest words by cosine to vector q, skipping `exclude` and function words. */
export function nearest(m: SGNS, q: ArrayLike<number>, k = 5, exclude: string[] = [], only?: string[]): { word: string; sim: number }[] {
  const out: { word: string; sim: number }[] = [];
  m.vocab.forEach((w, i) => {
    if (exclude.includes(w) || FUNCTION_WORDS.has(w) || (only && !only.includes(w))) return;
    out.push({ word: w, sim: cosine(q, m.win.subarray(i * m.dim, (i + 1) * m.dim)) });
  });
  return out.sort((a, b) => b.sim - a.sim).slice(0, k);
}

/** a − b + c ("king − man + woman"): the vector and the nearest words (inputs excluded, as in Mikolov 2013). */
export function analogy(m: SGNS, a: string, b: string, c: string, k = 5, only?: string[]) {
  const va = vec(m, a), vb = vec(m, b), vc = vec(m, c);
  if (!va || !vb || !vc) return { v: null, best: [] as { word: string; sim: number }[] };
  // average of unit vectors is the usual "3CosAdd" recipe
  const u = (x: Float32Array) => { const n = norm(x) || 1; return Array.from(x, (v) => v / n); };
  const [ua, ub, uc] = [u(va), u(vb), u(vc)];
  const v = ua.map((x, d) => x - ub[d] + uc[d]);
  return { v, best: nearest(m, v, k, [a, b, c], only) };
}

/**
 * Principal-component projection of the rows `ids` of the embedding matrix to `k` dims (power
 * iteration with deflation on the centred covariance). Returns coords[ids.length][k] and the
 * fraction of variance each component explains.
 */
export function pcaProject(m: SGNS, ids: number[], k = 2, seed = 5, unit = false) {
  const D = m.dim;
  const X = ids.map((i) => {
    const r = Array.from(m.win.subarray(i * D, (i + 1) * D));
    const n = unit ? norm(r) || 1 : 1;
    return r.map((v) => v / n);
  });
  const mean = new Array(D).fill(0);
  for (const r of X) for (let d = 0; d < D; d++) mean[d] += r[d] / X.length;
  const Xc = X.map((r) => r.map((v, d) => v - mean[d]));
  const C = Array.from({ length: D }, (_, a) => Array.from({ length: D }, (_, b) => Xc.reduce((s, r) => s + r[a] * r[b], 0) / Math.max(1, Xc.length)));
  const total = C.reduce((s, r, i) => s + r[i], 0) || 1;
  const rng = mulberry32(seed);
  const comps: number[][] = [];
  const vars: number[] = [];
  for (let c = 0; c < k; c++) {
    let v = Array.from({ length: D }, () => rng() - 0.5);
    let lam = 0;
    for (let it = 0; it < 200; it++) {
      const w = C.map((row) => dot(row, v));
      lam = norm(w);
      if (lam < 1e-12) break;
      v = w.map((x) => x / lam);
    }
    // keep a stable sign so the map does not flip between frames
    let big = 0;
    for (let d = 1; d < D; d++) if (Math.abs(v[d]) > Math.abs(v[big])) big = d;
    if (v[big] < 0) v = v.map((x) => -x);
    comps.push(v);
    vars.push(lam / total);
    for (let a = 0; a < D; a++) for (let b = 0; b < D; b++) C[a][b] -= lam * v[a] * v[b];
  }
  return { coords: Xc.map((r) => comps.map((v) => dot(r, v))), comps, mean, explained: vars };
}

// =============================================================================================
// 4. Elman RNN: memory and the vanishing / exploding Jacobian

export type RNN = { H: number; I: number; W: Float64Array; U: Float64Array; b: Float64Array; /** Skip the tanh (a linear recurrence). */ linear?: boolean };

/** Largest |eigenvalue| estimate of a square matrix by power iteration on the matrix itself (‖Aⁿx‖^(1/n)). */
export function spectralRadius(A: Float64Array, n: number, iters = 300, seed = 9): number {
  const rng = mulberry32(seed);
  let x = Array.from({ length: n }, () => rng() - 0.5);
  let logGrowth = 0;
  const burn = 50;
  for (let it = 0; it < iters; it++) {
    const y = new Array(n).fill(0);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) y[i] += A[i * n + j] * x[j];
    const s = norm(y) || 1e-300;
    if (it >= burn) logGrowth += Math.log(s);
    x = y.map((v) => v / s);
  }
  return Math.exp(logGrowth / (iters - burn));
}

/**
 * Random Elman RNN h_t = tanh(W h_{t−1} + U x_t + b) with W rescaled to spectral radius `rho`.
 * `I` = number of input symbols (x_t is one-hot, so U x_t is a column of U).
 */
export function randomRNN(H: number, I: number, rho: number, seed = 1, inputScale = 1): RNN {
  const rng = mulberry32(seed);
  const W = new Float64Array(H * H).map(() => gauss(rng) / Math.sqrt(H));
  const r0 = spectralRadius(W, H);
  for (let i = 0; i < W.length; i++) W[i] *= rho / r0;
  const U = new Float64Array(H * I).map(() => gauss(rng) * inputScale);
  return { H, I, W, U, b: new Float64Array(H) };
}

/** Hidden states for a sequence of symbol ids: hs[t] = h after reading ids[t]. h_0 = 0. */
export function rnnRun(r: RNN, ids: number[]): number[][] {
  const { H, I, W, U, b, linear } = r;
  let h = new Array(H).fill(0);
  const hs: number[][] = [];
  for (const x of ids) {
    const n = new Array(H);
    for (let i = 0; i < H; i++) {
      let s = b[i] + (x >= 0 && x < I ? U[i * I + x] : 0);
      for (let j = 0; j < H; j++) s += W[i * H + j] * h[j];
      n[i] = linear ? s : Math.tanh(s);
    }
    h = n;
    hs.push(h);
  }
  return hs;
}

/** How much the state still "remembers" the first symbol: ‖h_t − h'_t‖ where h' read `alt` first instead. */
export function firstInputMemory(r: RNN, ids: number[], alt: number): number[] {
  if (!ids.length) return [];
  const a = rnnRun(r, ids), b = rnnRun(r, [alt, ...ids.slice(1)]);
  return a.map((h, t) => Math.sqrt(h.reduce((s, v, i) => s + (v - b[t][i]) ** 2, 0)));
}

/**
 * Spectral norms ‖∂h_T/∂h_t‖₂ for t = 1 … T (index t−1), where
 * ∂h_T/∂h_t = Π_{s=t+1}^{T} diag(1 − h_s²) W. This is how much a gradient arriving at the end can
 * reach back to step t (Bengio, Simard & Frasconi 1994; Pascanu, Mikolov & Bengio 2013).
 */
export function jacobianNorms(r: RNN, hs: number[][]): number[] {
  const { H, W } = r;
  const T = hs.length;
  const out = new Array(T).fill(0);
  // J = identity, then J ← J · diag(1 − h_s²) W walking backwards from the end
  let J = Array.from({ length: H }, (_, i) => Array.from({ length: H }, (_, j) => (i === j ? 1 : 0)));
  out[T - 1] = 1;
  for (let s = T - 1; s >= 1; s--) {
    const d = hs[s].map((v) => 1 - v * v);
    const N = Array.from({ length: H }, () => new Array(H).fill(0));
    for (let i = 0; i < H; i++)
      for (let k = 0; k < H; k++) {
        const jik = J[i][k] * d[k];
        if (jik === 0) continue;
        for (let j = 0; j < H; j++) N[i][j] += jik * W[k * H + j];
      }
    J = N;
    out[s - 1] = matNorm2(J);
  }
  return out;
}

/** Spectral norm of a dense matrix (power iteration on AᵀA). */
export function matNorm2(A: number[][], iters = 40): number {
  const n = A[0]?.length ?? 0;
  let v = new Array(n).fill(1 / Math.sqrt(n || 1));
  let s = 0;
  for (let it = 0; it < iters; it++) {
    const Av = A.map((row) => dot(row, v));
    const w = new Array(n).fill(0);
    for (let i = 0; i < A.length; i++) for (let j = 0; j < n; j++) w[j] += A[i][j] * Av[i];
    const nw = norm(w);
    if (nw === 0) return 0;
    v = w.map((x) => x / nw);
    s = Math.sqrt(nw);
  }
  return s;
}

// =============================================================================================
// 5. LSTM, GRU and a plain RNN, hand-wired to count bees

/** Token kinds in the bee-counting story. */
export const BEE_TOKENS = ["bee", "flower", "tree", "night", "ask"] as const;
export type BeeToken = (typeof BEE_TOKENS)[number];

export type CellKind = "lstm" | "gru" | "rnn";

export type GateStep = {
  token: BeeToken;
  /** LSTM: forget f, input i, output o, candidate g, cell c, hidden h. GRU: update z, reset r, candidate g, hidden h (c = h). */
  f: number; i: number; o: number; g: number; c: number; h: number;
  /** Count the readout reports at "ask" tokens (NaN elsewhere). */
  answer: number;
};

/** Pre-activations (logits) each token sends into each gate, for the hand-wired counter. */
const LSTM_LOGITS: Record<BeeToken, { f: number; i: number; o: number; g: number }> = {
  bee: { f: 8, i: 8, o: -8, g: 6 }, // open the input tap, write +1, keep the old water
  flower: { f: 8, i: -8, o: -8, g: 0 },
  tree: { f: 8, i: -8, o: -8, g: 0 },
  night: { f: -8, i: -8, o: -8, g: 0 }, // open the drain: forget everything
  ask: { f: 8, i: -8, o: 8, g: 0 }, // open the output tap
};

/**
 * Run one of three cells over a bee story with one memory unit.
 * - lstm: c = f·c + i·g, h = o·c  (output read straight from the cell; with the classic h = o·tanh(c)
 *   a learned readout would undo the squashing — we skip that step to keep the tank readable).
 *   `leak` is added to every forget logit (negative = a leaky tank).
 * - gru: h = (1 − z)·h + z·tanh(r·h + u): the memory is squashed into (−1, 1) each time it is written.
 * - rnn: h = tanh(w·h + u): a plain recurrent unit with the same "add one per bee" input.
 * The readout at an "ask" token inverts each cell's own response to n bees in a row, so a perfect
 * cell answers exactly; saturation shows up as wrong answers.
 */
export function runBeeCell(kind: CellKind, tokens: BeeToken[], leak = 0, recur = 1): GateStep[] {
  const out: GateStep[] = [];
  let c = 0, h = 0;
  const lut = kind === "lstm" ? null : readoutTable(kind, recur);
  for (const token of tokens) {
    const L = LSTM_LOGITS[token];
    if (kind === "lstm") {
      const f = sigmoid(L.f + leak), i = sigmoid(L.i), o = sigmoid(L.o), g = Math.tanh(L.g);
      c = f * c + i * g;
      h = o * c;
      out.push({ token, f, i, o, g, c, h, answer: token === "ask" ? Math.round(c) : NaN });
    } else {
      const u = token === "bee" ? 1 : 0;
      if (kind === "gru") {
        // update gate opens on bee (write) and on night (reset to the candidate 0)
        const z = token === "bee" || token === "night" ? sigmoid(8) : sigmoid(-8);
        const r = token === "night" ? sigmoid(-8) : sigmoid(8);
        const g = Math.tanh(recur * r * h + u);
        h = (1 - z) * h + z * g;
        c = h;
        out.push({ token, f: 1 - z, i: z, o: r, g, c, h, answer: token === "ask" ? decodeCount(lut!, h) : NaN });
      } else {
        const keep = token === "night" ? 0 : recur;
        h = Math.tanh(keep * h + u);
        c = h;
        out.push({ token, f: keep, i: u, o: 1, g: h, c, h, answer: token === "ask" ? decodeCount(lut!, h) : NaN });
      }
    }
  }
  return out;
}

/** State reached after n bees in a row (n = 0 … 12) for the squashing cells. */
function readoutTable(kind: "gru" | "rnn", recur: number): number[] {
  const t: number[] = [0];
  let h = 0;
  for (let n = 1; n <= 12; n++) {
    if (kind === "gru") {
      const z = sigmoid(8), r = sigmoid(8);
      h = (1 - z) * h + z * Math.tanh(recur * r * h + 1);
    } else h = Math.tanh(recur * h + 1);
    t.push(h);
  }
  return t;
}

/** Nearest entry, but states closer than 0.01 count as "can't tell apart" → the smaller count. */
function decodeCount(table: number[], h: number): number {
  let best = 0;
  for (let n = 1; n < table.length; n++) if (Math.abs(table[n] - h) < Math.abs(table[best] - h) - 0.01) best = n;
  return best;
}

/** True number of bees since the last night, at every step. */
export function trueBeeCounts(tokens: BeeToken[]): number[] {
  let n = 0;
  return tokens.map((t) => (t === "bee" ? ++n : t === "night" ? (n = 0) : n));
}

// =============================================================================================
// 6. Seq2seq bottleneck: squeeze a sentence into one vector, read it back out

export const S2S_ALPHABET = [..." abcdefghijklmnopqrstuvwxyz"];
export const s2sIds = (s: string) => [...s.toLowerCase()].map((ch) => S2S_ALPHABET.indexOf(ch)).filter((i) => i >= 0);

export type Bottleneck = {
  d: number;
  maxLen: number;
  /** The rotation Q (d × d, orthogonal, row-major) applied to the memory before each new letter. */
  Q: Float64Array;
  /** codes[k][a] = Q^k e(a): letter a's code after k more letters have been added on top. */
  codes: number[][][];
  /** Held-out letter accuracy for each input length, reading back from the final vector only. */
  accuracy: number[];
};

const argmaxArr = (x: number[]) => x.reduce((b, v, i) => (v > x[b] ? i : b), 0);

/** Random orthogonal d × d matrix (Gram–Schmidt on a Gaussian matrix), row-major. */
export function randomOrthogonal(d: number, rng: Rng): Float64Array {
  const rows: number[][] = [];
  while (rows.length < d) {
    let v = Array.from({ length: d }, () => gauss(rng));
    for (const r of rows) {
      const p = dot(v, r);
      v = v.map((x, i) => x - p * r[i]);
    }
    const n = norm(v);
    if (n > 1e-8) rows.push(v.map((x) => x / n));
  }
  return Float64Array.from(rows.flat());
}

const matVec = (M: Float64Array, v: number[], d: number) => {
  const out = new Array(d).fill(0);
  for (let i = 0; i < d; i++) {
    let s = 0;
    for (let j = 0; j < d; j++) s += M[i * d + j] * v[j];
    out[i] = s;
  }
  return out;
};

/**
 * A fixed-size "seq2seq" bottleneck. Encoder: a linear recurrent network with a rotation,
 * h_t = Q h_{t−1} + e(x_t) (each letter has a random unit code e). Decoder: to read the letter that is
 * k steps from the end, undo k rotations and see which code matches best,
 * argmax_a ⟨Q^k e(a), h_L⟩. The other letters add noise of size about √((L − 1)/d), so short inputs
 * come back exactly and long ones blur: the capacity of one vector of d numbers. (This is a
 * holographic reduced representation, Plate 1995; nothing is trained, so the limit is pure.)
 * Accuracy is measured on snippets of `text`.
 */
export function buildBottleneck(text: string, d: number, o: { maxLen?: number; test?: number; seed?: number } = {}): Bottleneck {
  const maxLen = o.maxLen ?? 20;
  const A = S2S_ALPHABET.length;
  const rng = mulberry32((o.seed ?? 4) * 131 + d);
  const Q = randomOrthogonal(d, rng);
  const base = Array.from({ length: A }, () => {
    const v = Array.from({ length: d }, () => gauss(rng));
    const n = norm(v);
    return v.map((x) => x / n);
  });
  const codes: number[][][] = [base];
  for (let k = 1; k < maxLen; k++) codes.push(codes[k - 1].map((v) => matVec(Q, v, d)));
  const b: Bottleneck = { d, maxLen, Q, codes, accuracy: [] };
  const ids = s2sIds(text.replace(/[^a-z ]+/gi, " ").replace(/ +/g, " "));
  const nTe = o.test ?? 200;
  const snippets = Array.from({ length: nTe }, () => {
    const s0 = Math.floor(rng() * Math.max(1, ids.length - maxLen));
    return ids.slice(s0, s0 + maxLen);
  });
  const ok = new Array(maxLen).fill(0), tot = new Array(maxLen).fill(0);
  for (const sn of snippets) {
    const hs = encodeBottleneck(b, sn);
    hs.forEach((h, t) => {
      const got = peelDecode(b, h, t + 1).out;
      for (let p = 0; p <= t; p++) {
        ok[t] += got[p] === sn[p] ? 1 : 0;
        tot[t]++;
      }
    });
  }
  b.accuracy = ok.map((v, i) => (tot[i] ? v / tot[i] : NaN));
  return b;
}

/** Scores for the letter k steps from the end of memory h, and the best one. */
export function decodeAt(b: Bottleneck, h: number[], k: number) {
  const scores = b.codes[k].map((c) => dot(c, h));
  return { scores, best: argmaxArr(scores) };
}

/**
 * Read all L letters back from one memory vector by "peeling": find the position whose best letter
 * stands out most (largest gap to the runner-up), accept it, subtract its code from the memory so it
 * stops blurring the others, and repeat (successive interference cancellation).
 */
export function peelDecode(b: Bottleneck, h: number[], L: number) {
  const r = h.slice();
  const out = new Array(L).fill(-1), conf = new Array(L).fill(0);
  for (let step = 0; step < L; step++) {
    let bestP = -1, bestA = 0, bestGap = -Infinity, bestConf = 0;
    for (let p = 0; p < L; p++) {
      if (out[p] >= 0) continue;
      const sc = b.codes[L - 1 - p].map((c) => dot(c, r));
      let i1 = 0;
      for (let a = 1; a < sc.length; a++) if (sc[a] > sc[i1]) i1 = a;
      let s2 = -Infinity;
      for (let a = 0; a < sc.length; a++) if (a !== i1 && sc[a] > s2) s2 = sc[a];
      if (sc[i1] - s2 > bestGap) {
        const e = sc.map((v) => Math.exp(10 * (v - sc[i1])));
        bestGap = sc[i1] - s2; bestP = p; bestA = i1; bestConf = 1 / e.reduce((x, y) => x + y, 0);
      }
    }
    out[bestP] = bestA;
    conf[bestP] = bestConf;
    const c = b.codes[L - 1 - bestP][bestA];
    for (let i = 0; i < r.length; i++) r[i] -= c[i];
  }
  return { out, conf };
}

/** Encode `s` (letters a–z and spaces, clipped to maxLen): every memory state h_t. */
export function encodeBottleneck(b: Bottleneck, ids: number[]): number[][] {
  const hs: number[][] = [];
  let h = new Array(b.d).fill(0);
  for (const x of ids) {
    h = matVec(b.Q, h, b.d).map((v, i) => v + b.codes[0][x][i]);
    hs.push(h);
  }
  return hs;
}

/**
 * Encode and decode `s`. From the final vector only (the bottleneck), or with `peek` — the decoder
 * may look at every encoder state, so letter t is h_t − Q h_{t−1} = e(x_t), read exactly (the idea
 * behind attention).
 */
export function roundTrip(b: Bottleneck, s: string, peek = false) {
  const ids = s2sIds(s).slice(0, b.maxLen);
  const states = encodeBottleneck(b, ids);
  const L = ids.length;
  if (!peek) return { ids, ...(L ? peelDecode(b, states[L - 1], L) : { out: [] as number[], conf: [] as number[] }), states };
  const out: number[] = [], conf: number[] = [];
  ids.forEach((_, p) => {
    const h = states[p].map((v, i) => v - (p ? matVec(b.Q, states[p - 1], b.d)[i] : 0));
    const { scores, best } = decodeAt(b, h, 0);
    const m = Math.max(...scores);
    const e = scores.map((v) => Math.exp(10 * (v - m)));
    out.push(best);
    conf.push(e[best] / e.reduce((x, y) => x + y, 0));
  });
  return { ids, out, conf, states };
}
