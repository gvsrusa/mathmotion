// Math for the L14 "Prompting, retrieval & agents" lessons (package g-llm3). Pure, dependency-free
// and import-free (erasable TypeScript only), so scripts/ml/record-fixtures.mjs can import it with
// Node's type stripping and compute exactly what the browser computes. Vitest: tests/unit/llmapps.test.ts.
//
//  1. Vectors: cosine similarity, top-k retrieval, a similarity-radar layout, int8 + base64 storage of embeddings.
//  2. Chain of thought: final-answer parsing, majority voting and the exact expected accuracy of
//     self-consistency with k samples (Wang et al. 2023, https://arxiv.org/abs/2203.11171).
//  3. HNSW (Malkov & Yashunin 2018, https://arxiv.org/abs/1603.09320): layered graph build, greedy
//     search with an efSearch beam, a hop trace for drawing, brute force and recall.
//  4. Agents: a safe calculator, a fact lookup, ReAct action parsing (Yao et al. 2023,
//     https://arxiv.org/abs/2210.03629) and a loop guard.

// =============================================================================================
// 1. Vectors

export const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
};
export const norm = (a: ArrayLike<number>) => Math.sqrt(dot(a, a));
export function normalize(a: ArrayLike<number>): number[] {
  const n = norm(a) || 1;
  return Array.from(a, (x) => x / n);
}
/** cos θ = a·b / (|a||b|); 0 when either vector is zero. */
export function cosine(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const d = norm(a) * norm(b);
  return d ? dot(a, b) / d : 0;
}

export type Hit = { i: number; s: number };
/** All items ranked by cosine similarity to `q` (best first); `skip` ids are left out. Ties → lower id. */
export function rankBySimilarity(q: ArrayLike<number>, vectors: ArrayLike<number>[], skip: readonly number[] = []): Hit[] {
  const out: Hit[] = [];
  vectors.forEach((v, i) => {
    if (!skip.includes(i)) out.push({ i, s: cosine(q, v) });
  });
  return out.sort((a, b) => b.s - a.s || a.i - b.i);
}
export const topK = (q: ArrayLike<number>, vectors: ArrayLike<number>[], k: number, skip: readonly number[] = []) => rankBySimilarity(q, vectors, skip).slice(0, Math.max(0, k));

/**
 * "Similarity radar" layout for drawing retrieval honestly in 2-D: the query sits at the centre and
 * each item sits at radius r = clamp((hi − s) / (hi − lo), 0.06, 1) for its cosine similarity s, so
 * nearer = more similar in the full embedding space (no projection distortion of the ranking). Items
 * are spread over angle by group (one sector per group, in order of first appearance).
 */
export function radarLayout(sims: readonly number[], groups: readonly string[], lo = 0.3, hi = 0.85): { x: number; y: number; r: number; angle: number }[] {
  const order = [...new Set(groups)];
  const per = new Map<string, number[]>();
  groups.forEach((g, i) => per.set(g, [...(per.get(g) ?? []), i]));
  const out = sims.map(() => ({ x: 0, y: 0, r: 0, angle: 0 }));
  const sector = (2 * Math.PI) / Math.max(1, order.length);
  order.forEach((g, gi) => {
    const ids = per.get(g)!;
    ids.forEach((i, j) => {
      const angle = -Math.PI / 2 + sector * (gi + (j + 1) / (ids.length + 1));
      const r = Math.min(1, Math.max(0.06, (hi - sims[i]) / (hi - lo)));
      out[i] = { x: r * Math.cos(angle), y: r * Math.sin(angle), r, angle };
    });
  });
  return out;
}

const B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
export function bytesToBase64(bytes: Uint8Array): string {
  let s = "";
  for (let i = 0; i < bytes.length; i += 3) {
    const a = bytes[i], b = bytes[i + 1], c = bytes[i + 2];
    const n = (a << 16) | ((b ?? 0) << 8) | (c ?? 0);
    s += B64[(n >> 18) & 63] + B64[(n >> 12) & 63] + (b === undefined ? "=" : B64[(n >> 6) & 63]) + (c === undefined ? "=" : B64[n & 63]);
  }
  return s;
}
export function base64ToBytes(s: string): Uint8Array {
  const clean = s.replace(/[^A-Za-z0-9+/]/g, "");
  const out = new Uint8Array(Math.floor((clean.length * 3) / 4));
  let o = 0;
  for (let i = 0; i < clean.length; i += 4) {
    const n = (B64.indexOf(clean[i]) << 18) | (B64.indexOf(clean[i + 1]) << 12) | ((B64.indexOf(clean[i + 2] ?? "A") & 63) << 6) | (B64.indexOf(clean[i + 3] ?? "A") & 63);
    if (o < out.length) out[o++] = (n >> 16) & 255;
    if (o < out.length) out[o++] = (n >> 8) & 255;
    if (o < out.length) out[o++] = n & 255;
  }
  return out;
}

/** Symmetric int8 quantisation of one vector: q_j = round(127 · v_j / max|v|). ~4× smaller than float32. */
export type Int8Vec = { s: number; b: string };
export function encodeInt8(v: ArrayLike<number>): Int8Vec {
  let m = 0;
  for (let j = 0; j < v.length; j++) m = Math.max(m, Math.abs(v[j]));
  const s = m / 127 || 1;
  const bytes = new Uint8Array(v.length);
  for (let j = 0; j < v.length; j++) bytes[j] = (Math.round(v[j] / s) + 256) & 255;
  return { s: Number(s.toPrecision(6)), b: bytesToBase64(bytes) };
}
export function decodeInt8(e: Int8Vec): Float32Array {
  const bytes = base64ToBytes(e.b);
  const out = new Float32Array(bytes.length);
  for (let j = 0; j < bytes.length; j++) out[j] = (bytes[j] > 127 ? bytes[j] - 256 : bytes[j]) * e.s;
  return out;
}

/** A short stable hash of a string (FNV-1a, hex), used to check recordings match the source text. */
export function hashText(s: string): string {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h.toString(16).padStart(8, "0");
}

// =============================================================================================
// 2. Chain of thought and self-consistency

/**
 * The final number in a model's reply: the number after "Answer:" if there is one, otherwise the
 * last number in the text; null when there is none. Commas in 1,000 are removed.
 */
export function parseAnswer(text: string): number | null {
  const t = String(text ?? "").replace(/(\d),(\d{3})\b/g, "$1$2");
  const m = t.match(/answer\s*(?:is)?\s*[:=]?\s*\**\s*\$?\s*(-?\d+(?:\.\d+)?)/i);
  if (m) return Number(m[1]);
  const all = t.match(/-?\d+(?:\.\d+)?/g);
  return all ? Number(all[all.length - 1]) : null;
}

export type Tally = { answer: number; votes: number }[];
/** Votes per answer (abstentions = null are dropped), most votes first, ties by smaller answer. */
export function tally(answers: readonly (number | null)[]): Tally {
  const m = new Map<number, number>();
  for (const a of answers) if (a !== null && Number.isFinite(a)) m.set(a, (m.get(a) ?? 0) + 1);
  return [...m].map(([answer, votes]) => ({ answer, votes })).sort((x, y) => y.votes - x.votes || x.answer - y.answer);
}

/** Credit for one vote: 1 if `truth` is the unique winner, 1/t if it is one of t tied winners, else 0. */
export function voteCredit(answers: readonly (number | null)[], truth: number): number {
  const t = tally(answers);
  if (!t.length) return 0;
  const top = t.filter((x) => x.votes === t[0].votes);
  return top.some((x) => x.answer === truth) ? 1 / top.length : 0;
}

function combos(n: number, k: number, f: (idx: number[]) => void, start = 0, acc: number[] = []) {
  if (acc.length === k) return f(acc);
  for (let i = start; i <= n - (k - acc.length); i++) {
    acc.push(i);
    combos(n, k, f, i + 1, acc);
    acc.pop();
  }
}

/**
 * Exact expected accuracy of majority voting over k samples drawn without replacement from the N
 * recorded ones (every k-subset equally likely; ties split evenly). k = 1 gives the plain sampling
 * accuracy, the fraction of samples that are right.
 */
export function expectedVoteAccuracy(samples: readonly (number | null)[], truth: number, k: number): number {
  const n = samples.length;
  if (!n || k < 1) return 0;
  k = Math.min(k, n);
  let sum = 0, count = 0;
  combos(n, k, (idx) => {
    sum += voteCredit(idx.map((i) => samples[i]), truth);
    count++;
  });
  return sum / count;
}

/** Mean over questions of expectedVoteAccuracy: one point on the self-consistency curve. */
export function voteCurvePoint(questions: { samples: (number | null)[]; truth: number }[], k: number): number {
  if (!questions.length) return 0;
  return questions.reduce((s, q) => s + expectedVoteAccuracy(q.samples, q.truth, k), 0) / questions.length;
}

/** n choose k (exact for the small n used here). */
export function choose(n: number, k: number): number {
  if (k < 0 || k > n) return 0;
  let r = 1;
  for (let i = 1; i <= k; i++) r = (r * (n - k + i)) / i;
  return Math.round(r);
}

/**
 * Majority vote of k independent samples that are each right with probability p, when every wrong
 * sample picks a different wrong answer (the best case for voting, Condorcet-style): the vote is
 * right when the right answer gets the most votes. Here we use the simpler two-answer case
 * (right vs one wrong answer): P(more than k/2 right), ties split. Used for the "why voting helps" curve.
 */
export function binaryMajority(p: number, k: number): number {
  let s = 0;
  for (let r = 0; r <= k; r++) {
    const pr = choose(k, r) * p ** r * (1 - p) ** (k - r);
    if (2 * r > k) s += pr;
    else if (2 * r === k) s += pr / 2;
  }
  return s;
}

// =============================================================================================
// 3. HNSW

/** Seeded PRNG (mulberry32), local copy so this file stays import-free. */
export function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const gauss = (r: () => number) => Math.sqrt(-2 * Math.log(r() || 1e-12)) * Math.cos(2 * Math.PI * r());

/** n points in `dim` dimensions: `clusters` Gaussian blobs (0 = uniform in [−1, 1]^dim). */
export function makePoints(n: number, dim: number, seed: number, clusters = 0, spread = 0.18): number[][] {
  const r = rng(seed);
  const centres = Array.from({ length: clusters }, () => Array.from({ length: dim }, () => r() * 1.6 - 0.8));
  return Array.from({ length: n }, () => {
    if (!clusters) return Array.from({ length: dim }, () => r() * 2 - 1);
    const c = centres[Math.floor(r() * clusters)];
    return c.map((x) => Math.max(-1, Math.min(1, x + gauss(r) * spread)));
  });
}

export const dist2 = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    s += d * d;
  }
  return s;
};

export type HNSW = {
  points: number[][];
  M: number;
  /** max neighbours on layer 0 (2M in the paper) */
  M0: number;
  /** top layer of each node */
  level: number[];
  /** links[l][node] = neighbour ids on layer l (empty for nodes above their level) */
  links: number[][][];
  entry: number;
  maxLevel: number;
  /** distance computations spent building */
  buildDistances: number;
};

export type HNSWOptions = { M?: number; efConstruction?: number; seed?: number; /** one layer only (a flat navigable small world) */ flat?: boolean; /** neighbour heuristic (Alg. 4) instead of plain closest-M (Alg. 3) */ heuristic?: boolean; /** cap on levels (default 6) */ maxLayers?: number };

type Cand = { id: number; d: number };

/** Algorithm 2 of the paper: best-first search on one layer with a dynamic list of size ef. */
function searchLayer(index: HNSW, q: ArrayLike<number>, entries: Cand[], ef: number, layer: number, counter: { n: number }, visitedOut?: number[]): Cand[] {
  const visited = new Set(entries.map((e) => e.id));
  const cand = [...entries];
  const found = [...entries];
  while (cand.length) {
    cand.sort((a, b) => a.d - b.d);
    const c = cand.shift()!;
    found.sort((a, b) => a.d - b.d);
    if (c.d > found[found.length - 1].d) break;
    visitedOut?.push(c.id);
    for (const e of index.links[layer][c.id]) {
      if (visited.has(e)) continue;
      visited.add(e);
      counter.n++;
      const d = dist2(q, index.points[e]);
      found.sort((a, b) => a.d - b.d);
      if (found.length < ef || d < found[found.length - 1].d) {
        cand.push({ id: e, d });
        found.push({ id: e, d });
        found.sort((a, b) => a.d - b.d);
        if (found.length > ef) found.pop();
      }
    }
  }
  return found.sort((a, b) => a.d - b.d);
}

/** Algorithm 4 (simple heuristic): keep a candidate only if it is closer to the base than to every kept one. */
function selectNeighbours(index: HNSW, base: number, cands: Cand[], m: number, heuristic: boolean, counter: { n: number }): number[] {
  const sorted = [...cands].sort((a, b) => a.d - b.d);
  if (!heuristic) return sorted.slice(0, m).map((c) => c.id);
  const keep: Cand[] = [];
  for (const c of sorted) {
    if (keep.length >= m) break;
    let good = true;
    for (const k of keep) {
      counter.n++;
      if (dist2(index.points[c.id], index.points[k.id]) < c.d) {
        good = false;
        break;
      }
    }
    if (good) keep.push(c);
  }
  // fill up with the closest leftovers (keepPrunedConnections)
  for (const c of sorted) if (keep.length < m && !keep.includes(c)) keep.push(c);
  void base;
  return keep.map((c) => c.id);
}

/** Builds the index by inserting points one at a time (Algorithm 1). Level ~ ⌊−ln U · mL⌋, mL = 1/ln M. */
export function buildHNSW(points: number[][], o: HNSWOptions = {}): HNSW {
  const M = Math.max(1, o.M ?? 6);
  const efC = Math.max(M, o.efConstruction ?? 32);
  const maxLayers = o.flat ? 1 : (o.maxLayers ?? 6);
  const mL = 1 / Math.log(Math.max(2, M));
  const r = rng(o.seed ?? 1);
  const index: HNSW = { points, M, M0: 2 * M, level: [], links: Array.from({ length: maxLayers }, () => points.map(() => [] as number[])), entry: -1, maxLevel: 0, buildDistances: 0 };
  const counter = { n: 0 };
  const heuristic = o.heuristic ?? true;
  points.forEach((p, id) => {
    const lvl = o.flat ? 0 : Math.min(maxLayers - 1, Math.floor(-Math.log(r() || 1e-12) * mL));
    index.level[id] = lvl;
    if (index.entry < 0) {
      index.entry = id;
      index.maxLevel = lvl;
      return;
    }
    counter.n++;
    let ep: Cand[] = [{ id: index.entry, d: dist2(p, points[index.entry]) }];
    for (let l = index.maxLevel; l > lvl; l--) ep = searchLayer(index, p, ep, 1, l, counter).slice(0, 1);
    for (let l = Math.min(lvl, index.maxLevel); l >= 0; l--) {
      const W = searchLayer(index, p, ep, efC, l, counter);
      const mMax = l === 0 ? index.M0 : M;
      const nb = selectNeighbours(index, id, W, M, heuristic, counter);
      index.links[l][id] = nb;
      for (const e of nb) {
        const list = index.links[l][e];
        list.push(id);
        if (list.length > mMax) {
          const cs = list.map((x) => {
            counter.n++;
            return { id: x, d: dist2(points[e], points[x]) };
          });
          index.links[l][e] = selectNeighbours(index, e, cs, mMax, heuristic, counter);
        }
      }
      ep = W;
    }
    if (lvl > index.maxLevel) {
      index.maxLevel = lvl;
      index.entry = id;
    }
  });
  index.buildDistances = counter.n;
  return index;
}

export type SearchTrace = {
  /** result ids, nearest first */
  ids: number[];
  /** greedy path on each layer, top layer first: { layer, path: node ids visited in order } */
  layers: { layer: number; path: number[] }[];
  /** distance computations used by this query */
  distances: number;
};

/** K-NN search (Algorithm 5): greedy ef = 1 descent through the upper layers, then a beam of efSearch on layer 0. */
export function searchHNSW(index: HNSW, q: ArrayLike<number>, k: number, efSearch: number): SearchTrace {
  if (index.entry < 0) return { ids: [], layers: [], distances: 0 };
  const counter = { n: 1 };
  let ep: Cand[] = [{ id: index.entry, d: dist2(q, index.points[index.entry]) }];
  const layers: SearchTrace["layers"] = [];
  for (let l = index.maxLevel; l > 0; l--) {
    // greedy walk, recorded hop by hop
    const path = [ep[0].id];
    let cur = ep[0];
    for (;;) {
      let best = cur;
      for (const e of index.links[l][cur.id]) {
        counter.n++;
        const d = dist2(q, index.points[e]);
        if (d < best.d) best = { id: e, d };
      }
      if (best.id === cur.id) break;
      cur = best;
      path.push(cur.id);
    }
    layers.push({ layer: l, path });
    ep = [cur];
  }
  const visit: number[] = [];
  const W = searchLayer(index, q, ep, Math.max(k, efSearch), 0, counter, visit);
  layers.push({ layer: 0, path: visit });
  return { ids: W.slice(0, k).map((c) => c.id), layers, distances: counter.n };
}

/** Exact k nearest neighbours by scanning every point (n distance computations). */
export function bruteForce(points: number[][], q: ArrayLike<number>, k: number): number[] {
  return points
    .map((p, i) => ({ i, d: dist2(q, p) }))
    .sort((a, b) => a.d - b.d || a.i - b.i)
    .slice(0, k)
    .map((x) => x.i);
}

/** |found ∩ truth| / |truth|. */
export function recall(found: readonly number[], truth: readonly number[]): number {
  if (!truth.length) return 1;
  const s = new Set(found);
  return truth.filter((t) => s.has(t)).length / truth.length;
}

/** Average recall@k and distance computations of HNSW over `queries`, against brute force. */
export function benchmark(index: HNSW, queries: number[][], k: number, efSearch: number): { recall: number; distances: number; brute: number } {
  let rc = 0, ds = 0;
  for (const q of queries) {
    const res = searchHNSW(index, q, k, efSearch);
    rc += recall(res.ids, bruteForce(index.points, q, k));
    ds += res.distances;
  }
  return { recall: rc / queries.length, distances: ds / queries.length, brute: index.points.length };
}

/** Nodes per layer (layer 0 = everyone). */
export const layerCounts = (index: HNSW) => Array.from({ length: index.maxLevel + 1 }, (_, l) => index.level.filter((x) => x >= l).length);

// =============================================================================================
// 4. Agents: tools, action parsing, loop guard

/**
 * A safe calculator: + − × ÷, brackets, unary minus and decimals (× and ÷ may be written * / x).
 * Recursive descent, never eval. Throws Error with a readable message on anything else.
 */
export function calculate(expr: string): number {
  const s = String(expr).replace(/[×x]/g, "*").replace(/÷/g, "/").replace(/\s+/g, "");
  let i = 0;
  const fail = (msg: string): never => {
    throw new Error(msg);
  };
  const num = (): number => {
    const m = s.slice(i).match(/^\d+(\.\d+)?/);
    if (!m) return fail(`I can't read "${s.slice(i, i + 6) || "the end"}"`);
    i += m[0].length;
    return Number(m[0]);
  };
  const atom = (): number => {
    if (s[i] === "-") {
      i++;
      return -atom();
    }
    if (s[i] === "(") {
      i++;
      const v = sum();
      if (s[i] !== ")") fail("a bracket is not closed");
      i++;
      return v;
    }
    return num();
  };
  const prod = (): number => {
    let v = atom();
    while (s[i] === "*" || s[i] === "/") {
      const op = s[i++];
      const w = atom();
      if (op === "/" && w === 0) fail("division by zero");
      v = op === "*" ? v * w : v / w;
    }
    return v;
  };
  const sum = (): number => {
    let v = prod();
    while (s[i] === "+" || s[i] === "-") {
      const op = s[i++];
      const w = prod();
      v = op === "+" ? v + w : v - w;
    }
    return v;
  };
  if (!s) fail("the expression is empty");
  const v = sum();
  if (i < s.length) fail(`I can't read "${s.slice(i, i + 6)}"`);
  return Math.round(v * 1e9) / 1e9;
}

/** Finds a fact: exact key, then singular/plural, then any key contained in the query (or vice versa). */
export function lookupFact(query: string, facts: Record<string, string>): string | null {
  const q = String(query).toLowerCase().replace(/^(the|a|an)\s+/, "").replace(/[^a-z0-9 &-]/g, "").trim();
  if (!q) return null;
  const keys = Object.keys(facts);
  const sing = q.replace(/(es|s)$/, "");
  for (const k of keys) if (k === q || k === sing || k + "s" === q) return facts[k];
  const hit = keys.filter((k) => q.includes(k) || k.includes(q)).sort((a, b) => b.length - a.length)[0];
  return hit ? facts[hit] : null;
}

export type AgentAction = { kind: "tool"; tool: "lookup" | "calculator"; arg: string } | { kind: "final"; answer: string } | { kind: "none" };

/** Reads the first `Action: tool[arg]` or `Final Answer: …` in a model's step. */
export function parseAction(text: string): AgentAction {
  const t = String(text ?? "");
  const fin = t.match(/final answer\s*:\s*([^\n]+)/i);
  const act = t.match(/action\s*:\s*(lookup|calculator)\s*\[([^\]\n]*)\]/i);
  if (act && (!fin || (act.index ?? 0) < (fin.index ?? 0))) return { kind: "tool", tool: act[1].toLowerCase() as "lookup" | "calculator", arg: act[2].trim() };
  if (fin) return { kind: "final", answer: fin[1].trim() };
  return { kind: "none" };
}

export type ToolScenario = "normal" | "broken-calculator" | "busy-lookup";

/** The observation the toy world returns for an action (same in the recorder, browser and tests). */
export function runTool(a: Extract<AgentAction, { kind: "tool" }>, facts: Record<string, string>, scenario: ToolScenario = "normal"): { ok: boolean; text: string } {
  if (a.tool === "calculator") {
    if (scenario === "broken-calculator") return { ok: false, text: "Error: the calculator is out of batteries." };
    try {
      return { ok: true, text: String(calculate(a.arg)) };
    } catch (e) {
      return { ok: false, text: `Error: ${(e as Error).message}.` };
    }
  }
  if (scenario === "busy-lookup") return { ok: false, text: "Busy: the lookup service is busy, try again." };
  const f = lookupFact(a.arg, facts);
  return f ? { ok: true, text: f } : { ok: false, text: `Not found: nothing about "${a.arg}". Try a simpler word.` };
}

export type GuardStop = { stop: false } | { stop: true; reason: "max-steps" | "repeat"; at: number };

/**
 * Loop guard: stop before step `maxSteps` (0-based count of actions taken), or when the same tool
 * call has been made `repeatLimit` times in a row.
 */
export function loopGuard(actions: readonly string[], maxSteps: number, repeatLimit = 3): GuardStop {
  for (let i = 0; i < actions.length; i++) {
    if (i >= maxSteps) return { stop: true, reason: "max-steps", at: i };
    if (i + 1 >= repeatLimit && actions.slice(i + 1 - repeatLimit, i + 1).every((a) => a === actions[i])) return { stop: true, reason: "repeat", at: i };
  }
  return { stop: false };
}

/**
 * A recorded agent step for display: the reasoning before its Action / Final Answer (with "Thought:"
 * labels and stray one-word "thought" lines, a chat-template artefact, removed) and the parsed action.
 */
export function splitStep(text: string): { thought: string; action: AgentAction } {
  const t = String(text ?? "");
  const cut = t.search(/action\s*:|final answer\s*:/i);
  const before = (cut >= 0 ? t.slice(0, cut) : t)
    .split("\n")
    .filter((l) => !/^\s*thought\s*$/i.test(l))
    .join(" ")
    .replace(/thought\s*:/gi, " ")
    .replace(/\s+/g, " ")
    .trim();
  return { thought: before, action: parseAction(t) };
}
