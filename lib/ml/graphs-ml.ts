// lib/ml/graphs-ml.ts — pure maths for the L15 graph-neural-network lesson: small preset graphs, neighbourhood
// averaging (message passing), the over-smoothing measure, and a two-layer GCN (Kipf & Welling 2017) trained by
// hand-written backprop for semi-supervised node classification. No React; all randomness is seeded.
import { makeRng, randn } from "./nn";

export type GraphPreset = "friends" | "molecule" | "ring";
export type Graph = {
  n: number;
  edges: [number, number][];
  /** layout in [0, 1]² (y down) */
  pos: [number, number][];
  names: string[];
  /** starting 3-feature vector per node (colour slots blue, orange, green) */
  x0: number[][];
  /** ground-truth class (friends: which group) or atom type index */
  group: number[];
};

const circle = (k: number, n: number, cx: number, cy: number, r: number, phase = 0): [number, number] => [cx + r * Math.cos(phase + (2 * Math.PI * k) / n), cy + r * Math.sin(phase + (2 * Math.PI * k) / n)];

/**
 * friends: two friend groups of 7 (dense inside, one bridge 3–10); molecule: ethanol C₂H₅OH (C blue, O orange, H
 * green); ring: an 8-cycle (every node looks the same to message passing).
 */
export function makeGraph(p: GraphPreset): Graph {
  if (p === "friends") {
    const names = ["Ava", "Ben", "Cai", "Dev", "Eli", "Fay", "Gus", "Hana", "Ivo", "Jun", "Kit", "Leo", "Mia", "Noor"];
    const inA: [number, number][] = [[0, 1], [0, 2], [1, 2], [1, 3], [2, 3], [3, 4], [2, 5], [4, 5], [5, 6], [4, 6], [0, 6]];
    const edges: [number, number][] = [...inA, ...inA.map(([a, b]) => [a + 7, b + 7] as [number, number]), [3, 10]];
    // Dev (3) sits rightmost in group A and Kit (10) leftmost in group B, so the bridge is short
    const step = (2 * Math.PI) / 7;
    const pos = Array.from({ length: 14 }, (_, k) => (k < 7 ? circle(k, 7, 0.22, 0.5, 0.21, -3 * step) : circle(k - 7, 7, 0.78, 0.5, 0.21, Math.PI - 3 * step)));
    const x0 = names.map((_, k) => (k === 0 ? [0, 1, 0] : [1, 0, 0]));
    return { n: 14, edges, pos, names, x0, group: names.map((_, k) => (k < 7 ? 0 : 1)) };
  }
  if (p === "molecule") {
    // C0 – C1 – O2 – H8, H3 H4 H5 on C0, H6 H7 on C1
    const names = ["C", "C", "O", "H", "H", "H", "H", "H", "H"];
    const edges: [number, number][] = [[0, 1], [1, 2], [2, 8], [0, 3], [0, 4], [0, 5], [1, 6], [1, 7]];
    const pos: [number, number][] = [[0.35, 0.55], [0.55, 0.45], [0.74, 0.58], [0.2, 0.42], [0.24, 0.75], [0.38, 0.8], [0.5, 0.2], [0.62, 0.22], [0.9, 0.48]];
    const type = names.map((s) => (s === "C" ? 0 : s === "O" ? 1 : 2));
    const x0 = type.map((t) => [0, 1, 2].map((q) => (q === t ? 1 : 0)));
    return { n: 9, edges, pos, names, x0, group: type };
  }
  const n = 8;
  return {
    n,
    edges: Array.from({ length: n }, (_, k) => [k, (k + 1) % n] as [number, number]),
    pos: Array.from({ length: n }, (_, k) => circle(k, n, 0.5, 0.5, 0.36, -Math.PI / 2)),
    names: Array.from({ length: n }, (_, k) => String(k + 1)),
    x0: Array.from({ length: n }, (_, k) => (k === 0 ? [0, 1, 0] : [1, 0, 0])),
    group: new Array(n).fill(0),
  };
}

export const neighbours = (g: Graph): number[][] => {
  const nb: number[][] = Array.from({ length: g.n }, () => []);
  for (const [a, b] of g.edges) {
    nb[a].push(b);
    nb[b].push(a);
  }
  return nb;
};

/**
 * Normalised adjacency with self-loops, dense n×n. "mean": D̃⁻¹(A + I) (each node averages itself and its
 * neighbours); "gcn": D̃^{−½}(A + I)D̃^{−½} (Kipf & Welling's symmetric version).
 */
export function normAdj(g: Graph, kind: "mean" | "gcn" = "mean"): number[][] {
  const A: number[][] = Array.from({ length: g.n }, (_, i) => Array.from({ length: g.n }, (_, j) => (i === j ? 1 : 0)));
  for (const [a, b] of g.edges) A[a][b] = A[b][a] = 1;
  const d = A.map((r) => r.reduce((s, v) => s + v, 0));
  return A.map((r, i) => r.map((v, j) => (kind === "mean" ? v / d[i] : v / Math.sqrt(d[i] * d[j]))));
}

export const matmul = (A: number[][], B: number[][]): number[][] => A.map((r) => B[0].map((_, j) => r.reduce((s, v, k) => s + v * B[k][j], 0)));
const transpose = (A: number[][]) => A[0].map((_, j) => A.map((r) => r[j]));

/** One round of message passing without weights: every node becomes the average of itself and its neighbours. */
export const passMessages = (Ahat: number[][], H: number[][]) => matmul(Ahat, H);

/** H₀ = X, H₁ = ÂX, …, H_L = Â^L X. */
export function spreadLayers(g: Graph, X: number[][], L: number, kind: "mean" | "gcn" = "mean"): number[][][] {
  const A = normAdj(g, kind);
  const out = [X.map((r) => r.slice())];
  for (let l = 0; l < L; l++) out.push(passMessages(A, out[l]));
  return out;
}

/** Mean squared distance of the node vectors from their average (0 = every node identical: over-smoothed). */
export function spread(H: number[][]): number {
  const n = H.length;
  const d = H[0].length;
  const mu = Array.from({ length: d }, (_, j) => H.reduce((s, r) => s + r[j], 0) / n);
  return H.reduce((s, r) => s + r.reduce((t, v, j) => t + (v - mu[j]) ** 2, 0), 0) / n;
}

/** Dirichlet energy ½Σ_{(i,j)∈E} ‖hᵢ − hⱼ‖² (how much neighbours still differ). */
export function dirichlet(g: Graph, H: number[][]): number {
  return g.edges.reduce((s, [a, b]) => s + H[a].reduce((t, v, j) => t + (v - H[b][j]) ** 2, 0), 0) / 2;
}

/** Nodes within k hops of `src` (including it): the receptive field of a k-layer GNN. */
export function hopsFrom(g: Graph, src: number): number[] {
  const nb = neighbours(g);
  const dist = new Array(g.n).fill(Infinity);
  dist[src] = 0;
  const q = [src];
  while (q.length) {
    const u = q.shift()!;
    for (const v of nb[u]) if (dist[v] === Infinity) {
      dist[v] = dist[u] + 1;
      q.push(v);
    }
  }
  return dist;
}

/** 1-WL colour refinement: returns the number of distinct colours after convergence (a bound on what a message-passing GNN can tell apart). */
export function wlColours(g: Graph, init?: number[]): number {
  const nb = neighbours(g);
  let col = init ? init.slice() : new Array(g.n).fill(0);
  for (let it = 0; it < g.n; it++) {
    const sig = col.map((c, i) => `${c}|${nb[i].map((j) => col[j]).sort((a, b) => a - b).join(",")}`);
    const ids = new Map<string, number>();
    const next = sig.map((s) => (ids.has(s) ? ids.get(s)! : (ids.set(s, ids.size), ids.size - 1)));
    const before = new Set(col).size;
    col = next;
    if (new Set(col).size === before) break;
  }
  return new Set(col).size;
}

// ============================================================================================
// Two-layer GCN for semi-supervised node classification (Kipf & Welling 2017)
// ============================================================================================

export type GcnState = { W1: number[][]; W2: number[][]; m: number[][][]; v: number[][][]; t: number; epoch: number; loss: number };

/** X = I (each node starts with only its identity), so Â X W₁ = Â W₁. Hidden width h, 2 classes. */
export function gcnInit(n: number, h = 4, seed = 1): GcnState {
  const rng = makeRng(seed);
  const W1 = Array.from({ length: n }, () => Array.from({ length: h }, () => randn(rng) * Math.sqrt(2 / (n + h))));
  const W2 = Array.from({ length: h }, () => Array.from({ length: 2 }, () => randn(rng) * Math.sqrt(2 / (h + 2))));
  const z = (M: number[][]) => M.map((r) => r.map(() => 0));
  return { W1, W2, m: [z(W1), z(W2)], v: [z(W1), z(W2)], t: 0, epoch: 0, loss: 0 };
}

const softmaxRow = (r: number[]) => {
  const m = Math.max(...r);
  const e = r.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
};

/** Forward pass: P = ÂW₁, H = relu(P), Z = ÂHW₂, Y = softmax(Z) row-wise. */
export function gcnForward(A: number[][], s: GcnState) {
  const P = matmul(A, s.W1);
  const H = P.map((r) => r.map((v) => Math.max(0, v)));
  const Z = matmul(A, matmul(H, s.W2));
  return { P, H, Z, Y: Z.map(softmaxRow) };
}

/** Mean cross-entropy over labelled nodes (labels: −1 = unlabelled, 0/1 = class) and its gradients. */
export function gcnGrads(A: number[][], s: GcnState, labels: number[], l2 = 5e-4) {
  const { P, H, Y } = gcnForward(A, s);
  const lab = labels.map((c, i) => [c, i]).filter(([c]) => c >= 0);
  const m = Math.max(1, lab.length);
  let loss = 0;
  const dZ = Y.map((r) => r.map(() => 0));
  for (const [c, i] of lab) {
    loss -= Math.log(Math.max(1e-12, Y[i][c])) / m;
    dZ[i] = Y[i].map((p, k) => (p - (k === c ? 1 : 0)) / m);
  }
  const dQ = matmul(transpose(A), dZ);
  const dW2 = matmul(transpose(H), dQ).map((r, i) => r.map((v, j) => v + l2 * s.W2[i][j]));
  const dH = matmul(dQ, transpose(s.W2));
  const dP = dH.map((r, i) => r.map((v, j) => (P[i][j] > 0 ? v : 0)));
  const dW1 = matmul(transpose(A), dP).map((r, i) => r.map((v, j) => v + l2 * s.W1[i][j]));
  return { loss, dW1, dW2 };
}

/** One full-batch Adam step (lr 0.05). Mutates and returns s. */
export function gcnStep(A: number[][], s: GcnState, labels: number[], lr = 0.05): GcnState {
  const { loss, dW1, dW2 } = gcnGrads(A, s, labels);
  s.t++;
  const b1 = 0.9;
  const b2 = 0.999;
  [[s.W1, dW1], [s.W2, dW2]].forEach(([W, G], q) =>
    W.forEach((r, i) =>
      r.forEach((_, j) => {
        s.m[q][i][j] = b1 * s.m[q][i][j] + (1 - b1) * G[i][j];
        s.v[q][i][j] = b2 * s.v[q][i][j] + (1 - b2) * G[i][j] ** 2;
        W[i][j] -= (lr * (s.m[q][i][j] / (1 - b1 ** s.t))) / (Math.sqrt(s.v[q][i][j] / (1 - b2 ** s.t)) + 1e-8);
      }),
    ),
  );
  s.epoch++;
  s.loss = loss;
  return s;
}
