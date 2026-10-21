// lib/ml/trees.ts — decision trees (CART), random forests and gradient boosting for the L11 lessons.
//
// Everything is pure, deterministic (seeded) and small enough to rerun on every slider move:
// - impurity measures (Gini, entropy in bits, misclassification error) and the information gain of a split
// - axis-aligned classification trees on 2D points in [−1, 1]², addressed by *path keys* ("" = root,
//   "L"/"R" = children, "LR" = right child of the left child, …) so a lesson can grow a tree one split at a time
// - greedy CART growth (depth-first) and best-first "which leaf should I split next?"
// - random forests: bootstrap bags + a random feature subset at each node, soft voting, out-of-bag error
// - 1D regression trees (piecewise-constant fits) and gradient boosting with squared or absolute loss
//
// Conventions: a split {f, t} sends a point LEFT when its coordinate f (0 = x, 1 = y) is < t.

import { makeDataset, makeRng, randn, type Pt, type Rng } from "./nn";

// ---------------------------------------------------------------- impurity

export type Criterion = "gini" | "entropy" | "error";

/** Class counts of the points at indices `idx` (duplicates count again: bootstrap bags). */
export function classCounts(pts: readonly Pt[], idx: readonly number[], K: number): number[] {
  const c = new Array(K).fill(0);
  for (const i of idx) c[pts[i].label]++;
  return c;
}

/** Impurity of a node from its class counts. Gini 1 − Σp², entropy −Σ p log₂ p (bits), error 1 − max p. Empty → 0. */
export function impurity(c: readonly number[], crit: Criterion = "gini"): number {
  const n = c.reduce((s, v) => s + v, 0);
  if (n <= 0) return 0;
  if (crit === "gini") return 1 - c.reduce((s, v) => s + (v / n) ** 2, 0);
  if (crit === "error") return 1 - Math.max(...c) / n;
  let h = 0;
  for (const v of c) if (v > 0) h -= (v / n) * Math.log2(v / n);
  return h;
}

export type Split = { f: 0 | 1; t: number };
export type SplitEval = Split & { gain: number; imp: number; impL: number; impR: number; nL: number; nR: number; cL: number[]; cR: number[] };

const coord = (p: Pt, f: 0 | 1) => (f === 0 ? p.x : p.y);

/** Impurity before/after a split and the gain imp − (n_L/n)·imp_L − (n_R/n)·imp_R. */
export function evalSplit(pts: readonly Pt[], idx: readonly number[], s: Split, K: number, crit: Criterion = "gini"): SplitEval {
  const cL = new Array(K).fill(0);
  const cR = new Array(K).fill(0);
  for (const i of idx) (coord(pts[i], s.f) < s.t ? cL : cR)[pts[i].label]++;
  const nL = cL.reduce((a, b) => a + b, 0);
  const nR = cR.reduce((a, b) => a + b, 0);
  const n = nL + nR;
  const imp = impurity(cL.map((v, k) => v + cR[k]), crit);
  const impL = impurity(cL, crit);
  const impR = impurity(cR, crit);
  const gain = n ? imp - (nL / n) * impL - (nR / n) * impR : 0;
  return { ...s, gain, imp, impL, impR, nL, nR, cL, cR };
}

/**
 * Best axis-aligned split of the points at `idx` (exhaustive CART search): thresholds are midpoints between
 * consecutive distinct coordinates; each side keeps ≥ minLeaf points. `features` restricts the search (forests).
 * Ties keep the first found (feature order, then smallest threshold). Null if no valid split exists.
 */
export function bestSplit(pts: readonly Pt[], idx: readonly number[], K: number, crit: Criterion = "gini", features: readonly (0 | 1)[] = [0, 1], minLeaf = 1): SplitEval | null {
  const n = idx.length;
  if (n < 2 * minLeaf) return null;
  const total = classCounts(pts, idx, K);
  const imp = impurity(total, crit);
  let best: { f: 0 | 1; t: number; gain: number } | null = null;
  for (const f of features) {
    const s = idx.slice().sort((a, b) => coord(pts[a], f) - coord(pts[b], f));
    const cL = new Array(K).fill(0);
    for (let j = 0; j < n - 1; j++) {
      cL[pts[s[j]].label]++;
      const v = coord(pts[s[j]], f);
      const w = coord(pts[s[j + 1]], f);
      if (w - v < 1e-12) continue;
      const nL = j + 1;
      if (nL < minLeaf || n - nL < minLeaf) continue;
      const cR = total.map((t, k) => t - cL[k]);
      const g = imp - (nL / n) * impurity(cL, crit) - ((n - nL) / n) * impurity(cR, crit);
      if (!best || g > best.gain + 1e-12) best = { f, t: (v + w) / 2, gain: g };
    }
  }
  return best ? evalSplit(pts, idx, { f: best.f, t: best.t }, K, crit) : null;
}

// ---------------------------------------------------------------- classification trees

export type Box = [x0: number, x1: number, y0: number, y1: number];
export type TreeNode = {
  path: string;
  depth: number;
  idx: number[];
  counts: number[];
  imp: number;
  box: Box;
  split?: Split;
  left?: TreeNode;
  right?: TreeNode;
};

function makeNode(pts: readonly Pt[], idx: number[], K: number, crit: Criterion, path: string, box: Box): TreeNode {
  const counts = classCounts(pts, idx, K);
  return { path, depth: path.length, idx, counts, imp: impurity(counts, crit), box };
}

function divide(pts: readonly Pt[], node: TreeNode, s: Split): [number[], number[], Box, Box] {
  const L: number[] = [];
  const R: number[] = [];
  for (const i of node.idx) (coord(pts[i], s.f) < s.t ? L : R).push(i);
  const [x0, x1, y0, y1] = node.box;
  const bl: Box = s.f === 0 ? [x0, s.t, y0, y1] : [x0, x1, y0, s.t];
  const br: Box = s.f === 0 ? [s.t, x1, y0, y1] : [x0, x1, s.t, y1];
  return [L, R, bl, br];
}

/** Rebuild a tree from a map path → split (splits under a missing parent are ignored). */
export function buildTree(pts: readonly Pt[], splits: Readonly<Record<string, Split>>, K: number, crit: Criterion = "gini", idx?: number[]): TreeNode {
  const rec = (node: TreeNode): TreeNode => {
    const s = splits[node.path];
    if (!s) return node;
    const [L, R, bl, br] = divide(pts, node, s);
    node.split = s;
    node.left = rec(makeNode(pts, L, K, crit, node.path + "L", bl));
    node.right = rec(makeNode(pts, R, K, crit, node.path + "R", br));
    return node;
  };
  return rec(makeNode(pts, idx ?? pts.map((_, i) => i), K, crit, "", [-1, 1, -1, 1]));
}

export const isLeaf = (n: TreeNode) => !n.split;
export function leavesOf(t: TreeNode): TreeNode[] {
  return isLeaf(t) ? [t] : [...leavesOf(t.left!), ...leavesOf(t.right!)];
}
export function nodesOf(t: TreeNode): TreeNode[] {
  return isLeaf(t) ? [t] : [t, ...nodesOf(t.left!), ...nodesOf(t.right!)];
}
export const treeDepth = (t: TreeNode): number => (isLeaf(t) ? 0 : 1 + Math.max(treeDepth(t.left!), treeDepth(t.right!)));

export function findLeaf(t: TreeNode, x: number, y: number): TreeNode {
  let n = t;
  while (n.split) n = (n.split.f === 0 ? x : y) < n.split.t ? n.left! : n.right!;
  return n;
}

/** Leaf class frequencies (uniform if the leaf is empty). */
export function leafProbs(n: TreeNode): number[] {
  const s = n.counts.reduce((a, b) => a + b, 0);
  return s ? n.counts.map((c) => c / s) : n.counts.map(() => 1 / n.counts.length);
}
export const argmax = (v: readonly number[]) => v.reduce((b, x, i) => (x > v[b] ? i : b), 0);
export const predictTree = (t: TreeNode, x: number, y: number) => argmax(leafProbs(findLeaf(t, x, y)));

export function treeAccuracy(t: TreeNode, pts: readonly Pt[]): number {
  return pts.length ? pts.filter((p) => predictTree(t, p.x, p.y) === p.label).length / pts.length : NaN;
}

/** Training impurity of the whole tree: Σ_leaves (n_leaf / n) · imp(leaf). */
export function weightedLeafImpurity(t: TreeNode): number {
  const n = t.idx.length;
  return n ? leavesOf(t).reduce((s, l) => s + (l.idx.length / n) * l.imp, 0) : 0;
}

/** Grid cell centre (i, j) of an n×n grid over [−1, 1]², top row first (matches lib/ml/nn gridPoint). */
const gp = (i: number, j: number, n: number): [number, number] => [-1 + (2 * (i + 0.5)) / n, 1 - (2 * (j + 0.5)) / n];

/**
 * Per-class probability grid: Float32Array of n·n·K, cell-major ([cell·K + k]).
 */
export function probGrid(prob: (x: number, y: number) => number[], n: number, K: number): Float32Array {
  const g = new Float32Array(n * n * K);
  for (let j = 0; j < n; j++)
    for (let i = 0; i < n; i++) {
      const [x, y] = gp(i, j, n);
      const p = prob(x, y);
      for (let k = 0; k < K; k++) g[(j * n + i) * K + k] = p[k];
    }
  return g;
}

/**
 * Probability grid → the Heatmap paint format of components/visuals/ai/aiKit: K = 2 → p(class 1);
 * K > 2 → winning class + its probability ("multiclass").
 */
export function toPaint(g: Float32Array, n: number, K: number): Float32Array {
  const out = new Float32Array(n * n);
  for (let c = 0; c < n * n; c++) {
    if (K === 2) out[c] = g[c * 2 + 1];
    else {
      let b = 0;
      for (let k = 1; k < K; k++) if (g[c * K + k] > g[c * K + b]) b = k;
      out[c] = b + Math.min(0.999, g[c * K + b]);
    }
  }
  return out;
}

export const treeGrid = (t: TreeNode, n: number, K: number) => toPaint(probGrid((x, y) => leafProbs(findLeaf(t, x, y)), n, K), n, K);

export type GrowOptions = { maxDepth?: number; minLeaf?: number; crit?: Criterion; mtry?: 1 | 2; rng?: Rng };

/** Greedy depth-first CART: split every node with positive gain until maxDepth / purity. Returns the split map. */
export function growSplits(pts: readonly Pt[], K: number, o: GrowOptions = {}, idx?: number[]): Record<string, Split> {
  const { maxDepth = 6, minLeaf = 1, crit = "gini", mtry = 2, rng } = o;
  const out: Record<string, Split> = {};
  const rec = (node: TreeNode) => {
    if (node.depth >= maxDepth || node.imp <= 1e-12) return;
    const feats: (0 | 1)[] = mtry >= 2 || !rng ? [0, 1] : [rng() < 0.5 ? 0 : 1];
    let s = bestSplit(pts, node.idx, K, crit, feats, minLeaf);
    // a forest node whose random feature cannot split falls back to the other one (as sklearn does)
    if ((!s || s.gain <= 1e-12) && feats.length === 1) s = bestSplit(pts, node.idx, K, crit, [feats[0] === 0 ? 1 : 0], minLeaf);
    if (!s || s.gain <= 1e-12) return;
    out[node.path] = { f: s.f, t: s.t };
    const [L, R, bl, br] = divide(pts, node, s);
    rec(makeNode(pts, L, K, crit, node.path + "L", bl));
    rec(makeNode(pts, R, K, crit, node.path + "R", br));
  };
  rec(makeNode(pts, idx ?? pts.map((_, i) => i), K, crit, "", [-1, 1, -1, 1]));
  return out;
}

export const growTree = (pts: readonly Pt[], K: number, o: GrowOptions = {}, idx?: number[]) => buildTree(pts, growSplits(pts, K, o, idx), K, o.crit ?? "gini", idx);

/**
 * Best-first growth step: over all leaves (depth < maxDepth), the split with the largest *weighted* gain
 * (n_leaf / n_root) · gain. Null when no leaf can improve.
 */
export function bestLeafSplit(pts: readonly Pt[], t: TreeNode, K: number, crit: Criterion = "gini", maxDepth = 12, minLeaf = 1): { path: string; s: SplitEval; weighted: number } | null {
  const N = t.idx.length || 1;
  let best: { path: string; s: SplitEval; weighted: number } | null = null;
  for (const l of leavesOf(t)) {
    if (l.depth >= maxDepth || l.imp <= 1e-12) continue;
    const s = bestSplit(pts, l.idx, K, crit, [0, 1], minLeaf);
    if (!s || s.gain <= 1e-12) continue;
    const w = (l.idx.length / N) * s.gain;
    if (!best || w > best.weighted + 1e-12) best = { path: l.path, s, weighted: w };
  }
  return best;
}

// ---------------------------------------------------------------- random forests

export type Forest = { trees: TreeNode[]; bags: number[][]; K: number };
export type ForestOptions = { nTrees: number; bootstrap?: boolean; mtry?: 1 | 2; maxDepth?: number; minLeaf?: number; crit?: Criterion; seed?: number };

/** Bootstrap bag: n indices drawn with replacement. */
export function bootstrapIdx(n: number, rng: Rng): number[] {
  return Array.from({ length: n }, () => Math.floor(rng() * n));
}

/** Breiman's random forest: each tree sees a bootstrap bag and picks among `mtry` random features per node. */
export function growForest(pts: readonly Pt[], K: number, o: ForestOptions): Forest {
  const { nTrees, bootstrap = true, mtry = 1, maxDepth = 12, minLeaf = 1, crit = "gini", seed = 1 } = o;
  const trees: TreeNode[] = [];
  const bags: number[][] = [];
  const all = pts.map((_, i) => i);
  for (let b = 0; b < nTrees; b++) {
    const rng = makeRng(seed * 7919 + b * 104729 + 13);
    const bag = bootstrap ? bootstrapIdx(pts.length, rng) : all;
    bags.push(bag);
    trees.push(growTree(pts, K, { maxDepth, minLeaf, crit, mtry, rng }, bag));
  }
  return { trees, bags, K };
}

/** Soft vote of the first m trees: the average of their leaf class frequencies. */
export function forestProbs(trees: readonly TreeNode[], x: number, y: number, K: number, m = trees.length): number[] {
  const p = new Array(K).fill(0);
  const M = Math.min(m, trees.length);
  for (let b = 0; b < M; b++) {
    const q = leafProbs(findLeaf(trees[b], x, y));
    for (let k = 0; k < K; k++) p[k] += q[k] / M;
  }
  return p;
}

export function forestAccuracy(trees: readonly TreeNode[], pts: readonly Pt[], K: number, m = trees.length): number {
  return pts.length ? pts.filter((p) => argmax(forestProbs(trees, p.x, p.y, K, m)) === p.label).length / pts.length : NaN;
}

/**
 * Out-of-bag error of the first m trees: each training point is predicted only by the trees whose bag missed it.
 * Points that every tree saw are skipped. NaN if no point is out of bag.
 */
export function oobError(f: Forest, pts: readonly Pt[], m = f.trees.length): number {
  const M = Math.min(m, f.trees.length);
  const inBag = f.bags.slice(0, M).map((bag) => {
    const s = new Uint8Array(pts.length);
    for (const i of bag) s[i] = 1;
    return s;
  });
  let wrong = 0;
  let used = 0;
  pts.forEach((p, i) => {
    const v = new Array(f.K).fill(0);
    let any = false;
    for (let b = 0; b < M; b++)
      if (!inBag[b][i]) {
        any = true;
        const q = leafProbs(findLeaf(f.trees[b], p.x, p.y));
        for (let k = 0; k < f.K; k++) v[k] += q[k];
      }
    if (!any) return;
    used++;
    if (argmax(v) !== p.label) wrong++;
  });
  return used ? wrong / used : NaN;
}

/** Fraction of grid cells (n×n) where two trees predict the same class: a picture of tree correlation. */
export function agreement(a: TreeNode, b: TreeNode, n = 30): number {
  let same = 0;
  for (let j = 0; j < n; j++)
    for (let i = 0; i < n; i++) {
      const [x, y] = gp(i, j, n);
      if (predictTree(a, x, y) === predictTree(b, x, y)) same++;
    }
  return same / (n * n);
}

/** Variance of the mean of B identically distributed variables with variance σ² and pairwise correlation ρ. */
export const ensembleVariance = (sigma2: number, rho: number, B: number) => rho * sigma2 + ((1 - rho) * sigma2) / B;

// ---------------------------------------------------------------- 1D regression trees & boosting

/** Piecewise-constant function: values[i] on [cuts[i−1], cuts[i]) (cuts sorted; values.length = cuts.length + 1). */
export type Piecewise = { cuts: number[]; values: number[] };

export function evalPiecewise(p: Piecewise, x: number): number {
  let i = 0;
  while (i < p.cuts.length && x >= p.cuts[i]) i++;
  return p.values[i];
}

export const mean = (v: readonly number[]) => (v.length ? v.reduce((a, b) => a + b, 0) / v.length : 0);
export function median(v: readonly number[]): number {
  if (!v.length) return 0;
  const s = v.slice().sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/**
 * Least-squares regression tree on one feature: recursive binary splits minimising the summed squared error of
 * `targets`, up to `maxDepth` (depth 1 = a stump), each leaf with ≥ minLeaf points. Leaf values are the mean of
 * `leafTargets` (default `targets`) or their median (`leaf: "median"`, for absolute-loss boosting).
 */
export function fitRegTree1D(xs: readonly number[], targets: readonly number[], maxDepth = 1, minLeaf = 1, leafTargets: readonly number[] = targets, leaf: "mean" | "median" = "mean"): Piecewise {
  const order = xs.map((_, i) => i).sort((a, b) => xs[a] - xs[b]);
  const cuts: number[] = [];
  const values: number[] = [];
  const leafVal = (ids: number[]) => (leaf === "median" ? median(ids.map((i) => leafTargets[i])) : mean(ids.map((i) => leafTargets[i])));
  const rec = (ids: number[], depth: number) => {
    const n = ids.length;
    let best = -1;
    let bestGain = 1e-12;
    if (depth < maxDepth && n >= 2 * minLeaf) {
      let sum = 0;
      let tot = 0;
      for (const i of ids) tot += targets[i];
      for (let j = 0; j < n - 1; j++) {
        sum += targets[ids[j]];
        const nL = j + 1;
        if (nL < minLeaf || n - nL < minLeaf || xs[ids[j + 1]] - xs[ids[j]] < 1e-12) continue;
        // SSE reduction = nL·mL² + nR·mR² − n·m²
        const g = (sum * sum) / nL + ((tot - sum) * (tot - sum)) / (n - nL) - (tot * tot) / n;
        if (g > bestGain) {
          bestGain = g;
          best = j;
        }
      }
    }
    if (best < 0) {
      values.push(leafVal(ids));
      return;
    }
    rec(ids.slice(0, best + 1), depth + 1);
    cuts.push((xs[ids[best]] + xs[ids[best + 1]]) / 2);
    rec(ids.slice(best + 1), depth + 1);
  };
  rec(order, 0);
  return { cuts, values };
}

export type BoostLoss = "squared" | "absolute";
export type BoostModel = { f0: number; lr: number; trees: Piecewise[]; loss: BoostLoss };

/**
 * Friedman's gradient boosting in 1D. Squared loss: each tree fits the residuals y − F (the negative gradient of
 * ½(y − F)²). Absolute loss (LAD-TreeBoost): each tree is grown on sign(y − F) and its leaves are set to the
 * median residual. F_m = F_{m−1} + lr · h_m, starting from the mean (squared) or median (absolute).
 */
export function boost(xs: readonly number[], ys: readonly number[], o: { stages: number; lr?: number; depth?: number; minLeaf?: number; loss?: BoostLoss }): BoostModel {
  const { stages, lr = 0.3, depth = 1, minLeaf = 2, loss = "squared" } = o;
  const f0 = loss === "absolute" ? median(ys) : mean(ys);
  const F = ys.map(() => f0);
  const trees: Piecewise[] = [];
  for (let m = 0; m < stages; m++) {
    const r = ys.map((y, i) => y - F[i]);
    const h = loss === "absolute" ? fitRegTree1D(xs, r.map(Math.sign), depth, minLeaf, r, "median") : fitRegTree1D(xs, r, depth, minLeaf);
    trees.push(h);
    for (let i = 0; i < F.length; i++) F[i] += lr * evalPiecewise(h, xs[i]);
  }
  return { f0, lr, trees, loss };
}

/** Prediction of the first m stages (m = 0 → the constant start). */
export function predictBoost(b: BoostModel, x: number, m = b.trees.length): number {
  let f = b.f0;
  for (let k = 0; k < Math.min(m, b.trees.length); k++) f += b.lr * evalPiecewise(b.trees[k], x);
  return f;
}

/** Mean squared error after each stage 0..M on (xs, ys). */
export function boostCurve(b: BoostModel, xs: readonly number[], ys: readonly number[]): number[] {
  const F = xs.map(() => b.f0);
  const out = [mean(ys.map((y, i) => (y - F[i]) ** 2))];
  for (const h of b.trees) {
    for (let i = 0; i < F.length; i++) F[i] += b.lr * evalPiecewise(h, xs[i]);
    out.push(mean(ys.map((y, i) => (y - F[i]) ** 2)));
  }
  return out;
}

/** Hidden curve for the boosting lessons and a noisy sample of it (x sorted in [−1, 1]). */
export const boostTruth = (x: number) => 0.55 * Math.sin(3.2 * x) + 0.25 * x;
export function boostData(n: number, noise: number, seed: number): { xs: number[]; ys: number[] } {
  const rng = makeRng(seed);
  const xs = Array.from({ length: n }, (_, i) => -0.97 + (1.94 * (i + rng())) / n);
  return { xs, ys: xs.map((x) => boostTruth(x) + randn(rng) * noise) };
}

// ---------------------------------------------------------------- datasets for the tree lessons

export type TreeDataName = "boxes" | "steps" | "circle" | "xor" | "spiral" | "moons" | "gauss" | "blobs" | "linear" | "rings";

/**
 * "boxes": orange lives in two axis-aligned rooms (trees love this); "steps": a staircase border;
 * the rest are lib/ml/nn presets. `noise` flips that fraction of labels for boxes/steps (label noise),
 * and is passed through as position noise for the nn presets.
 */
export function makeTreeData(name: TreeDataName, n = 120, noise = 0.05, seed = 1, classes = 3): Pt[] {
  if (name !== "boxes" && name !== "steps") return makeDataset(name, n, noise, seed, classes);
  const rng = makeRng(seed);
  return Array.from({ length: n }, () => {
    const x = (rng() * 2 - 1) * 0.96;
    const y = (rng() * 2 - 1) * 0.96;
    let label = name === "boxes" ? +((x > -0.15 && y < 0.25) || (x < -0.5 && y > 0.45)) : +(y > Math.floor((x + 1) * 2) / 2 - 0.9 + 0.15);
    if (rng() < noise) label = 1 - label;
    return { x, y, label };
  });
}
