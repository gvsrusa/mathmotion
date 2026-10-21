// lib/ml/cluster.ts — clustering for the L11 unsupervised lessons: k-means (Lloyd, k-means++), Gaussian
// mixtures fitted by EM, agglomerative clustering (single / complete / average / Ward, Lance–Williams updates),
// dendrogram layout and cuts, and DBSCAN. Pure, deterministic, seeded; points live in [−1, 1]².

import { makeDataset, makeRng, randn, type Pt, type Rng } from "./nn";

export type P2 = { x: number; y: number };
export const dist2 = (a: P2, b: P2) => (a.x - b.x) ** 2 + (a.y - b.y) ** 2;
const clamp1 = (v: number) => Math.max(-1, Math.min(1, v));

// ---------------------------------------------------------------- datasets

export type ClusterSet = "blobs" | "uneven" | "stretched" | "moons" | "rings" | "bridge" | "density" | "four";
export const CLUSTER_LABELS: Record<ClusterSet, string> = {
  blobs: "3 blobs", four: "4 blobs", uneven: "Big & small", stretched: "Stretched", moons: "Moons", rings: "Rings", bridge: "Bridge", density: "Dense & sparse",
};

/** Clustering datasets; `label` is the true group (never shown to the algorithms). */
export function makeClusters(name: ClusterSet, n = 90, seed = 1): Pt[] {
  const rng = makeRng(seed);
  const g = (mx: number, my: number, s: number, label: number, sy = s, rot = 0): Pt => {
    const a = randn(rng) * s;
    const b = randn(rng) * sy;
    return { x: clamp1(mx + a * Math.cos(rot) - b * Math.sin(rot)), y: clamp1(my + a * Math.sin(rot) + b * Math.cos(rot)), label };
  };
  const out: Pt[] = [];
  switch (name) {
    case "blobs":
      for (let i = 0; i < n; i++) {
        const [mx, my] = [[-0.5, 0.4], [0.5, 0.45], [0, -0.5]][i % 3];
        out.push(g(mx, my, 0.14, i % 3));
      }
      return out;
    case "four":
      for (let i = 0; i < n; i++) {
        const [mx, my] = [[-0.5, 0.5], [0.5, 0.5], [-0.5, -0.5], [0.5, -0.5]][i % 4];
        out.push(g(mx, my, 0.13, i % 4));
      }
      return out;
    case "uneven":
      for (let i = 0; i < n; i++) out.push(i % 5 < 3 ? g(-0.35, 0, 0.3, 0) : i % 5 === 3 ? g(0.62, 0.55, 0.07, 1) : g(0.62, -0.5, 0.07, 2));
      return out;
    case "stretched":
      for (let i = 0; i < n; i++) {
        const k = i % 3;
        out.push(k === 0 ? g(-0.35, 0.35, 0.42, 0, 0.07, -0.6) : k === 1 ? g(0.3, -0.05, 0.42, 1, 0.07, -0.6) : g(0.25, 0.6, 0.12, 2, 0.12));
      }
      return out;
    case "moons":
      return makeDataset("moons", n, 0.12, seed).map((p) => ({ ...p, x: p.x * 1.15, y: p.y * 1.15 }));
    case "rings":
      return makeDataset("circle", n, 0.08, seed);
    case "bridge": {
      const nb = Math.round(n * 0.12);
      for (let i = 0; i < n - nb; i++) out.push(i % 2 ? g(0.55, 0, 0.13, 1) : g(-0.55, 0, 0.13, 0));
      for (let i = 0; i < nb; i++) out.push({ x: -0.32 + (0.64 * (i + 0.5)) / nb, y: randn(rng) * 0.015, label: 2 });
      return out;
    }
    case "density":
      for (let i = 0; i < n; i++) out.push(i % 3 ? g(-0.45, 0.2, 0.08, 0) : g(0.4, -0.15, 0.3, 1));
      return out;
  }
}

// ---------------------------------------------------------------- k-means

/** Index of the nearest centre for each point (ties → lowest index). */
export function assign(pts: readonly P2[], cents: readonly P2[]): number[] {
  return pts.map((p) => {
    let b = 0;
    let d = Infinity;
    cents.forEach((c, k) => {
      const e = dist2(p, c);
      if (e < d - 1e-15) {
        d = e;
        b = k;
      }
    });
    return b;
  });
}

/** Each centre moves to the mean of its points; a centre with no points stays where it is. */
export function update(pts: readonly P2[], labels: readonly number[], cents: readonly P2[]): P2[] {
  const sx = cents.map(() => 0);
  const sy = cents.map(() => 0);
  const n = cents.map(() => 0);
  pts.forEach((p, i) => {
    sx[labels[i]] += p.x;
    sy[labels[i]] += p.y;
    n[labels[i]]++;
  });
  return cents.map((c, k) => (n[k] ? { x: sx[k] / n[k], y: sy[k] / n[k] } : { ...c }));
}

/** Within-cluster sum of squares Σᵢ ‖xᵢ − μ_{c(i)}‖². */
export function inertia(pts: readonly P2[], labels: readonly number[], cents: readonly P2[]): number {
  return pts.reduce((s, p, i) => s + dist2(p, cents[labels[i]]), 0);
}

/** k-means++ seeding (Arthur & Vassilvitskii 2007): each new centre is drawn with probability ∝ D(x)². */
export function kmeansPP(pts: readonly P2[], k: number, rng: Rng): P2[] {
  const c: P2[] = [{ ...pts[Math.floor(rng() * pts.length)] }];
  while (c.length < k) {
    const d = pts.map((p) => Math.min(...c.map((q) => dist2(p, q))));
    const tot = d.reduce((a, b) => a + b, 0);
    if (tot <= 0) {
      c.push({ ...pts[Math.floor(rng() * pts.length)] });
      continue;
    }
    let r = rng() * tot;
    let i = 0;
    while (i < d.length - 1 && r >= d[i]) r -= d[i++];
    c.push({ ...pts[i] });
  }
  return c;
}

/** k distinct random data points as centres (Forgy initialisation). */
export function randomInit(pts: readonly P2[], k: number, rng: Rng): P2[] {
  const idx = pts.map((_, i) => i);
  for (let i = idx.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [idx[i], idx[j]] = [idx[j], idx[i]];
  }
  return idx.slice(0, k).map((i) => ({ ...pts[i] }));
}

/** Lloyd's algorithm from `init` until the assignment stops changing (or maxIter). history = inertia after each update. */
export function lloyd(pts: readonly P2[], init: readonly P2[], maxIter = 100): { cents: P2[]; labels: number[]; iters: number; history: number[] } {
  let cents = init.map((c) => ({ ...c }));
  let labels = assign(pts, cents);
  const history: number[] = [inertia(pts, labels, cents)];
  let iters = 0;
  for (; iters < maxIter; iters++) {
    cents = update(pts, labels, cents);
    const next = assign(pts, cents);
    history.push(inertia(pts, next, cents));
    const same = next.every((v, i) => v === labels[i]);
    labels = next;
    if (same) {
      iters++;
      break;
    }
  }
  return { cents, labels, iters, history };
}

/** Lowest inertia over `restarts` k-means++ runs (for the elbow chart). */
export function bestInertia(pts: readonly P2[], k: number, restarts = 5, seed = 1): number {
  let best = Infinity;
  for (let r = 0; r < restarts; r++) {
    const res = lloyd(pts, kmeansPP(pts, k, makeRng(seed * 31 + r * 977 + k)));
    best = Math.min(best, inertia(pts, res.labels, res.cents));
  }
  return best;
}

/**
 * A deliberately bad start: find a good solution, then put two captains inside the most isolated cluster and merge the
 * two closest remaining clusters into one captain at their midpoint. Lloyd's algorithm usually cannot escape this.
 */
export function badInit(pts: readonly P2[], k: number, seed = 1): P2[] {
  if (k < 2) return [{ ...pts[0] }];
  let best: P2[] = [];
  let bi = Infinity;
  for (let r = 0; r < 5; r++) {
    const res = lloyd(pts, kmeansPP(pts, k, makeRng(seed * 31 + r)));
    const v = inertia(pts, res.labels, res.cents);
    if (v < bi) {
      bi = v;
      best = res.cents;
    }
  }
  const near = (i: number) => Math.min(...best.map((c, j) => (j === i ? Infinity : dist2(c, best[i]))));
  const iso = best.map((_, i) => i).reduce((a, i) => (near(i) > near(a) ? i : a), 0);
  const c = best[iso];
  const rest = best.filter((_, i) => i !== iso);
  const out: P2[] = [{ x: c.x - 0.06, y: c.y }, { x: c.x + 0.06, y: c.y }];
  if (rest.length >= 2) {
    let a = 0;
    let b = 1;
    for (let i = 0; i < rest.length; i++) for (let j = i + 1; j < rest.length; j++) if (dist2(rest[i], rest[j]) < dist2(rest[a], rest[b])) [a, b] = [i, j];
    out.push({ x: (rest[a].x + rest[b].x) / 2, y: (rest[a].y + rest[b].y) / 2 });
    rest.forEach((r, i) => i !== a && i !== b && out.push({ ...r }));
  }
  return out.slice(0, k);
}

/** Mean silhouette s = (b − a) / max(a, b) over points in clusters of size ≥ 2 (others score 0). */
export function silhouette(pts: readonly P2[], labels: readonly number[]): number {
  const K = Math.max(...labels) + 1;
  if (K < 2) return 0;
  let tot = 0;
  pts.forEach((p, i) => {
    const sum = new Array(K).fill(0);
    const cnt = new Array(K).fill(0);
    pts.forEach((q, j) => {
      if (i === j) return;
      sum[labels[j]] += Math.sqrt(dist2(p, q));
      cnt[labels[j]]++;
    });
    const own = labels[i];
    if (!cnt[own]) return;
    const a = sum[own] / cnt[own];
    let b = Infinity;
    for (let k = 0; k < K; k++) if (k !== own && cnt[k]) b = Math.min(b, sum[k] / cnt[k]);
    if (Number.isFinite(b)) tot += (b - a) / Math.max(a, b);
  });
  return tot / pts.length;
}

// ---------------------------------------------------------------- Gaussian mixtures & EM

/** One 2D Gaussian component: weight, mean, covariance [[sxx, sxy], [sxy, syy]]. */
export type Gauss = { w: number; mx: number; my: number; sxx: number; sxy: number; syy: number };

/** log N((x, y) | μ, Σ). */
export function logGauss(g: Gauss, x: number, y: number): number {
  const det = g.sxx * g.syy - g.sxy * g.sxy;
  if (!(det > 0)) return -Infinity;
  const dx = x - g.mx;
  const dy = y - g.my;
  const q = (g.syy * dx * dx - 2 * g.sxy * dx * dy + g.sxx * dy * dy) / det;
  return -Math.log(2 * Math.PI) - 0.5 * Math.log(det) - 0.5 * q;
}

const lse = (v: number[]) => {
  const m = Math.max(...v);
  return m === -Infinity ? -Infinity : m + Math.log(v.reduce((s, a) => s + Math.exp(a - m), 0));
};

/** Average log-likelihood per point (1/n) Σᵢ log Σₖ wₖ N(xᵢ | μₖ, Σₖ). */
export function logLik(pts: readonly P2[], comps: readonly Gauss[]): number {
  return pts.reduce((s, p) => s + lse(comps.map((g) => Math.log(g.w) + logGauss(g, p.x, p.y))), 0) / pts.length;
}

/** E-step: responsibilities r[i][k] = wₖN(xᵢ|k) / Σⱼ wⱼN(xᵢ|j), computed with log-sum-exp. */
export function eStep(pts: readonly P2[], comps: readonly Gauss[]): number[][] {
  return pts.map((p) => {
    const l = comps.map((g) => Math.log(g.w) + logGauss(g, p.x, p.y));
    const z = lse(l);
    return z === -Infinity ? comps.map(() => 1 / comps.length) : l.map((v) => Math.exp(v - z));
  });
}

/**
 * M-step: weighted means, covariances and weights. `floor` is added to the covariance diagonal (a variance floor
 * that prevents the singular collapse onto one point; 0 = the textbook update). A component with no responsibility
 * keeps its old shape with weight → tiny.
 */
export function mStep(pts: readonly P2[], resp: readonly number[][], prev: readonly Gauss[], floor = 1e-3): Gauss[] {
  const n = pts.length;
  return prev.map((old, k) => {
    let nk = 0;
    let mx = 0;
    let my = 0;
    pts.forEach((p, i) => {
      nk += resp[i][k];
      mx += resp[i][k] * p.x;
      my += resp[i][k] * p.y;
    });
    if (nk < 1e-9) return { ...old, w: 1e-9 };
    mx /= nk;
    my /= nk;
    let sxx = 0;
    let sxy = 0;
    let syy = 0;
    pts.forEach((p, i) => {
      const r = resp[i][k];
      sxx += r * (p.x - mx) ** 2;
      sxy += r * (p.x - mx) * (p.y - my);
      syy += r * (p.y - my) ** 2;
    });
    return { w: nk / n, mx, my, sxx: sxx / nk + floor, sxy: sxy / nk, syy: syy / nk + floor };
  });
}

/** Equal-weight round components at the given centres (EM start). */
export const gaussAt = (cents: readonly P2[], s = 0.2): Gauss[] => cents.map((c) => ({ w: 1 / cents.length, mx: c.x, my: c.y, sxx: s * s, sxy: 0, syy: s * s }));

/** Covariance ellipse at `k` standard deviations: semi-axes and rotation (radians, from +x, counter-clockwise). */
export function ellipseOf(g: Gauss, k = 1): { rx: number; ry: number; angle: number } {
  const a = g.sxx;
  const b = g.sxy;
  const c = g.syy;
  const m = (a + c) / 2;
  const d = Math.sqrt(((a - c) / 2) ** 2 + b * b);
  const l1 = Math.max(0, m + d);
  const l2 = Math.max(0, m - d);
  return { rx: k * Math.sqrt(l1), ry: k * Math.sqrt(l2), angle: 0.5 * Math.atan2(2 * b, a - c) };
}

/** Run EM for `iters` iterations; returns the components and the log-likelihood after each M-step. */
export function em(pts: readonly P2[], init: readonly Gauss[], iters = 50, floor = 1e-3): { comps: Gauss[]; history: number[] } {
  let comps = init.map((g) => ({ ...g }));
  const history = [logLik(pts, comps)];
  for (let t = 0; t < iters; t++) {
    comps = mStep(pts, eStep(pts, comps), comps, floor);
    history.push(logLik(pts, comps));
  }
  return { comps, history };
}

// ---------------------------------------------------------------- agglomerative clustering

export type Linkage = "single" | "complete" | "average" | "ward";
/** Merge i joins clusters a and b (ids < n are points, n + j is merge j) at height h, giving `size` points. */
export type Merge = { a: number; b: number; h: number; size: number };

/**
 * Agglomerative clustering with Lance–Williams updates (O(n³), fine for n ≲ 150). Heights match scipy:
 * single/complete/average on Euclidean distances; Ward on the recurrence for squared distances, reported as
 * sqrt, so h² / 2 = the increase in within-cluster sum of squares (n_a n_b / (n_a + n_b))‖μ_a − μ_b‖².
 */
export function agglomerate(pts: readonly P2[], link: Linkage): Merge[] {
  const n = pts.length;
  const sq = link === "ward";
  const D: number[][] = pts.map((p) => pts.map((q) => (sq ? dist2(p, q) : Math.sqrt(dist2(p, q)))));
  const alive = new Array(n).fill(true);
  const size = new Array(n).fill(1);
  const id = pts.map((_, i) => i);
  const merges: Merge[] = [];
  for (let m = 0; m < n - 1; m++) {
    let bi = -1;
    let bj = -1;
    let bd = Infinity;
    for (let i = 0; i < n; i++)
      if (alive[i])
        for (let j = i + 1; j < n; j++)
          if (alive[j] && D[i][j] < bd - 1e-15) {
            bd = D[i][j];
            bi = i;
            bj = j;
          }
    const si = size[bi];
    const sj = size[bj];
    merges.push({ a: id[bi], b: id[bj], h: sq ? Math.sqrt(bd) : bd, size: si + sj });
    for (let k = 0; k < n; k++) {
      if (!alive[k] || k === bi || k === bj) continue;
      const dik = D[bi][k];
      const djk = D[bj][k];
      let d: number;
      if (link === "single") d = Math.min(dik, djk);
      else if (link === "complete") d = Math.max(dik, djk);
      else if (link === "average") d = (si * dik + sj * djk) / (si + sj);
      else {
        const sk = size[k];
        const T = si + sj + sk;
        d = ((si + sk) * dik + (sj + sk) * djk - sk * bd) / T;
      }
      D[bi][k] = D[k][bi] = d;
    }
    alive[bj] = false;
    size[bi] = si + sj;
    id[bi] = n + m;
  }
  return merges;
}

/** Union-find labels after applying the first `count` merges, renumbered 0.. by first appearance. */
export function labelsAfter(merges: readonly Merge[], n: number, count: number): number[] {
  const parent = Array.from({ length: 2 * n }, (_, i) => i);
  const find = (x: number): number => (parent[x] === x ? x : (parent[x] = find(parent[x])));
  for (let m = 0; m < Math.min(count, merges.length); m++) {
    parent[find(merges[m].a)] = n + m;
    parent[find(merges[m].b)] = n + m;
  }
  const map = new Map<number, number>();
  return Array.from({ length: n }, (_, i) => {
    const r = find(i);
    if (!map.has(r)) map.set(r, map.size);
    return map.get(r)!;
  });
}

/** Cut the dendrogram at height h: merges with height ≤ h are applied (heights are non-decreasing). */
export function cutAt(merges: readonly Merge[], n: number, h: number): number[] {
  let c = 0;
  while (c < merges.length && merges[c].h <= h) c++;
  return labelsAfter(merges, n, c);
}

/** Cut into exactly k clusters. */
export const cutK = (merges: readonly Merge[], n: number, k: number) => labelsAfter(merges, n, Math.max(0, n - Math.max(1, k)));

/** Dendrogram layout: leaf order (left → right) and an x position (0..n−1) for every node id 0..2n−2. */
export function dendroLayout(merges: readonly Merge[], n: number): { order: number[]; x: number[] } {
  const x = new Array(2 * n - 1).fill(0);
  const order: number[] = [];
  if (n === 1) return { order: [0], x: [0] };
  const walk = (node: number) => {
    if (node < n) {
      x[node] = order.length;
      order.push(node);
      return;
    }
    const m = merges[node - n];
    walk(m.a);
    walk(m.b);
    x[node] = (x[m.a] + x[m.b]) / 2;
  };
  walk(2 * n - 2);
  return { order, x };
}

// ---------------------------------------------------------------- DBSCAN

/**
 * DBSCAN (Ester et al. 1996). A point is *core* if at least minPts points (itself included) lie within ε.
 * Clusters grow from core points through ε-neighbourhoods; non-core points reached are *border*; the rest are noise (−1).
 */
export function dbscan(pts: readonly P2[], eps: number, minPts: number): { labels: number[]; core: boolean[] } {
  const n = pts.length;
  const e2 = eps * eps;
  const nb = pts.map((p) => pts.map((_, j) => j).filter((j) => dist2(p, pts[j]) <= e2));
  const core = nb.map((v) => v.length >= minPts);
  const labels = new Array(n).fill(-1);
  let c = 0;
  for (let i = 0; i < n; i++) {
    if (!core[i] || labels[i] !== -1) continue;
    labels[i] = c;
    const queue = [i];
    while (queue.length) {
      const q = queue.pop()!;
      if (!core[q]) continue;
      for (const j of nb[q])
        if (labels[j] === -1) {
          labels[j] = c;
          queue.push(j);
        }
    }
    c++;
  }
  return { labels, core };
}

/** Rand-style agreement: fraction of point pairs on which two labellings agree (same / different cluster). */
export function pairAgreement(a: readonly number[], b: readonly number[]): number {
  let agree = 0;
  let tot = 0;
  for (let i = 0; i < a.length; i++)
    for (let j = i + 1; j < a.length; j++) {
      tot++;
      if ((a[i] === a[j]) === (b[i] === b[j])) agree++;
    }
  return tot ? agree / tot : 1;
}
