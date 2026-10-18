// Pure graph-theory core for GraphNetwork: degrees, Euler trails, BFS/DFS, Dijkstra, Kruskal,
// colouring, plus presets and step-by-step "frames" the visual animates.
// Edges are stored by index so multi-edges (Königsberg's doubled bridges) are allowed.

export type GNode = { id: string; x: number; y: number; label?: string };
export type GEdge = { a: string; b: string; w?: number };
export type Graph = { nodes: GNode[]; edges: GEdge[]; directed?: boolean };

export type Adj = { to: string; e: number; w: number };

export const weightOf = (e: GEdge) => (e.w === undefined || !Number.isFinite(e.w) ? 1 : e.w);

/** Adjacency lists (both directions unless directed). Self-loops appear once. */
export function adjacency(g: Graph): Map<string, Adj[]> {
  const m = new Map<string, Adj[]>(g.nodes.map((n) => [n.id, []]));
  g.edges.forEach((e, i) => {
    if (!m.has(e.a) || !m.has(e.b)) return;
    m.get(e.a)!.push({ to: e.b, e: i, w: weightOf(e) });
    if (!g.directed && e.a !== e.b) m.get(e.b)!.push({ to: e.a, e: i, w: weightOf(e) });
  });
  return m;
}

/** Undirected degree (a self-loop counts 2). For directed graphs: out + in. */
export function degrees(g: Graph): Map<string, number> {
  const d = new Map<string, number>(g.nodes.map((n) => [n.id, 0]));
  for (const e of g.edges) {
    if (!d.has(e.a) || !d.has(e.b)) continue;
    d.set(e.a, d.get(e.a)! + 1);
    d.set(e.b, d.get(e.b)! + 1);
  }
  return d;
}

export function inOut(g: Graph) {
  const inn = new Map<string, number>(g.nodes.map((n) => [n.id, 0]));
  const out = new Map<string, number>(g.nodes.map((n) => [n.id, 0]));
  for (const e of g.edges) {
    if (!inn.has(e.a) || !inn.has(e.b)) continue;
    out.set(e.a, out.get(e.a)! + 1);
    inn.set(e.b, inn.get(e.b)! + 1);
  }
  return { inn, out };
}

/** Connected components (weakly connected for directed graphs), as arrays of node ids. */
export function components(g: Graph): string[][] {
  const und = adjacency({ ...g, directed: false });
  const seen = new Set<string>();
  const out: string[][] = [];
  for (const n of g.nodes) {
    if (seen.has(n.id)) continue;
    const comp: string[] = [];
    const stack = [n.id];
    seen.add(n.id);
    while (stack.length) {
      const u = stack.pop()!;
      comp.push(u);
      for (const { to } of und.get(u)!)
        if (!seen.has(to)) {
          seen.add(to);
          stack.push(to);
        }
    }
    out.push(comp);
  }
  return out;
}

/** A tree: connected, at least one node, exactly n − 1 edges (so no cycles). */
export function isTree(g: Graph): boolean {
  return g.nodes.length > 0 && components(g).length === 1 && g.edges.length === g.nodes.length - 1;
}

/** Number of independent cycles (cyclomatic number) m − n + c. */
export const cycleRank = (g: Graph) => g.edges.length - g.nodes.length + components(g).length;

export type EulerKind = "circuit" | "path" | "none";
export type EulerInfo = { kind: EulerKind; odd: string[]; connected: boolean; start?: string; reason: string };

/**
 * Euler's degree-parity test. Undirected: a walk using every edge once exists iff the edges lie in one
 * component and 0 (circuit) or 2 (path, start at an odd vertex) vertices have odd degree.
 * Directed: every vertex in = out (circuit), or one start with out = in + 1 and one end with in = out + 1.
 */
export function eulerInfo(g: Graph): EulerInfo {
  const deg = degrees(g);
  const used = g.nodes.filter((n) => deg.get(n.id)! > 0).map((n) => n.id);
  const comps = components(g).filter((c) => c.some((id) => deg.get(id)! > 0));
  const connected = comps.length <= 1;
  if (!g.edges.length) return { kind: "none", odd: [], connected: true, reason: "There are no edges to walk." };
  if (g.directed) {
    const { inn, out } = inOut(g);
    const starts = used.filter((id) => out.get(id)! - inn.get(id)! === 1);
    const ends = used.filter((id) => inn.get(id)! - out.get(id)! === 1);
    const bad = used.filter((id) => Math.abs(out.get(id)! - inn.get(id)!) > 1);
    const odd = used.filter((id) => out.get(id) !== inn.get(id));
    if (!connected) return { kind: "none", odd, connected, reason: "The edges are in more than one piece." };
    if (!odd.length) return { kind: "circuit", odd, connected, start: used[0], reason: "Every vertex has in-degree = out-degree." };
    if (!bad.length && starts.length === 1 && ends.length === 1)
      return { kind: "path", odd, connected, start: starts[0], reason: `Start at ${starts[0]} (one extra exit), end at ${ends[0]}.` };
    return { kind: "none", odd, connected, reason: `${odd.length} vertices have in-degree ≠ out-degree.` };
  }
  const odd = used.filter((id) => deg.get(id)! % 2 === 1);
  if (!connected) return { kind: "none", odd, connected, reason: "The edges are in more than one piece." };
  if (odd.length === 0) return { kind: "circuit", odd, connected, start: used[0], reason: "Every vertex has even degree." };
  if (odd.length === 2) return { kind: "path", odd, connected, start: odd[0], reason: `Exactly two odd vertices: start at ${odd[0]}, end at ${odd[1]}.` };
  return { kind: "none", odd, connected, reason: `${odd.length} vertices have odd degree (need 0 or 2).` };
}

/** Hierholzer's algorithm: the edge indices of an Euler trail in walking order, or null. */
export function eulerTrail(g: Graph): { edges: number[]; nodes: string[] } | null {
  const info = eulerInfo(g);
  if (info.kind === "none" || !info.start) return null;
  const adj = adjacency(g);
  const usedE = new Set<number>();
  const ptr = new Map<string, number>(g.nodes.map((n) => [n.id, 0]));
  const stack: { v: string; e: number }[] = [{ v: info.start, e: -1 }];
  const outV: string[] = [];
  const outE: number[] = [];
  while (stack.length) {
    const top = stack[stack.length - 1];
    const list = adj.get(top.v)!;
    let p = ptr.get(top.v)!;
    while (p < list.length && usedE.has(list[p].e)) p++;
    ptr.set(top.v, p);
    if (p < list.length) {
      usedE.add(list[p].e);
      stack.push({ v: list[p].to, e: list[p].e });
    } else {
      stack.pop();
      outV.push(top.v);
      if (top.e >= 0) outE.push(top.e);
    }
  }
  if (outE.length !== g.edges.length) return null;
  return { nodes: outV.reverse(), edges: outE.reverse() };
}

/** Breadth-first search order with the tree edge used to reach each node and its depth (hops). */
export function bfs(g: Graph, s: string) {
  const adj = adjacency(g);
  const depth = new Map<string, number>([[s, 0]]);
  const via = new Map<string, number>();
  const parent = new Map<string, string>();
  const order: string[] = [];
  const q = [s];
  while (q.length) {
    const u = q.shift()!;
    order.push(u);
    for (const { to, e } of adj.get(u) ?? [])
      if (!depth.has(to)) {
        depth.set(to, depth.get(u)! + 1);
        via.set(to, e);
        parent.set(to, u);
        q.push(to);
      }
  }
  return { order, depth, via, parent };
}

/** Depth-first search (recursive order, neighbours in list order). */
export function dfs(g: Graph, s: string) {
  const adj = adjacency(g);
  const seen = new Set<string>();
  const via = new Map<string, number>();
  const order: string[] = [];
  const go = (u: string) => {
    seen.add(u);
    order.push(u);
    for (const { to, e } of adj.get(u) ?? [])
      if (!seen.has(to)) {
        via.set(to, e);
        go(to);
      }
  };
  if (adj.has(s)) go(s);
  return { order, via };
}

/** Dijkstra from s (non-negative weights). `settled` lists nodes in the order they are finalised. */
export function dijkstra(g: Graph, s: string) {
  const adj = adjacency(g);
  const dist = new Map<string, number>(g.nodes.map((n) => [n.id, Infinity]));
  const via = new Map<string, number>();
  const prev = new Map<string, string>();
  const done = new Set<string>();
  const settled: { node: string; dist: number }[] = [];
  if (!dist.has(s)) return { dist, via, prev, settled };
  dist.set(s, 0);
  for (;;) {
    let u: string | null = null;
    for (const n of g.nodes) if (!done.has(n.id) && dist.get(n.id)! < Infinity && (u === null || dist.get(n.id)! < dist.get(u)!)) u = n.id;
    if (u === null) break;
    done.add(u);
    settled.push({ node: u, dist: dist.get(u)! });
    for (const { to, e, w } of adj.get(u)!) {
      const nd = dist.get(u)! + Math.max(0, w);
      if (nd < dist.get(to)!) {
        dist.set(to, nd);
        via.set(to, e);
        prev.set(to, u);
      }
    }
  }
  return { dist, via, prev, settled };
}

/** Node path s → t from a `prev` map (empty if unreachable). */
export function pathTo(prev: Map<string, string>, s: string, t: string): string[] {
  if (s === t) return [s];
  if (!prev.has(t)) return [];
  const p = [t];
  while (p[0] !== s) {
    const q = prev.get(p[0]);
    if (q === undefined) return [];
    p.unshift(q);
  }
  return p;
}

export const shortestDistance = (g: Graph, s: string, t: string) => dijkstra(g, s).dist.get(t) ?? Infinity;

/** Kruskal's minimum spanning forest: every edge in weight order, accepted or rejected (would close a cycle). */
export function kruskal(g: Graph) {
  const parent = new Map<string, string>(g.nodes.map((n) => [n.id, n.id]));
  const find = (x: string): string => {
    while (parent.get(x) !== x) {
      parent.set(x, parent.get(parent.get(x)!)!);
      x = parent.get(x)!;
    }
    return x;
  };
  const order = g.edges.map((e, i) => i).filter((i) => parent.has(g.edges[i].a) && parent.has(g.edges[i].b));
  order.sort((i, j) => weightOf(g.edges[i]) - weightOf(g.edges[j]) || i - j);
  const steps: { e: number; ok: boolean }[] = [];
  const tree: number[] = [];
  let total = 0;
  for (const i of order) {
    const ra = find(g.edges[i].a);
    const rb = find(g.edges[i].b);
    const ok = ra !== rb;
    if (ok) {
      parent.set(ra, rb);
      tree.push(i);
      total += weightOf(g.edges[i]);
    }
    steps.push({ e: i, ok });
  }
  return { steps, tree, total };
}

/** Greedy colouring: visit nodes in order, give each the smallest colour no neighbour has. */
export function greedyColoring(g: Graph, order: "given" | "largest-first" = "given") {
  const adj = adjacency({ ...g, directed: false });
  const ids = g.nodes.map((n) => n.id);
  if (order === "largest-first") {
    const d = degrees(g);
    ids.sort((a, b) => d.get(b)! - d.get(a)!);
  }
  const color = new Map<string, number>();
  for (const u of ids) {
    const taken = new Set(adj.get(u)!.map((x) => color.get(x.to)).filter((c) => c !== undefined));
    let c = 0;
    while (taken.has(c)) c++;
    color.set(u, c);
  }
  const count = ids.length ? Math.max(...color.values()) + 1 : 0;
  return { order: ids, color, count };
}

/** True when no edge joins two nodes of the same colour and every node is coloured. */
export function isProperColoring(g: Graph, color: Record<string, number | undefined>): boolean {
  if (g.nodes.some((n) => color[n.id] === undefined || color[n.id]! < 0)) return false;
  return g.edges.every((e) => e.a === e.b || color[e.a] !== color[e.b]);
}

export const colorsUsed = (color: Record<string, number | undefined>) => new Set(Object.values(color).filter((c) => c !== undefined && c >= 0)).size;

/** Exact chromatic number by backtracking (fine up to ~14 nodes; returns NaN beyond 18). */
export function chromaticNumber(g: Graph): number {
  const n = g.nodes.length;
  if (!n) return 0;
  if (n > 18) return NaN;
  const idx = new Map(g.nodes.map((v, i) => [v.id, i]));
  const nb: number[][] = g.nodes.map(() => []);
  for (const e of g.edges) {
    const a = idx.get(e.a);
    const b = idx.get(e.b);
    if (a === undefined || b === undefined || a === b) continue;
    nb[a].push(b);
    nb[b].push(a);
  }
  const col = new Array<number>(n).fill(-1);
  const order = [...nb.keys()].sort((a, b) => nb[b].length - nb[a].length);
  const tryK = (k: number, i: number): boolean => {
    if (i === n) return true;
    const v = order[i];
    for (let c = 0; c < k; c++) {
      if (nb[v].some((u) => col[u] === c)) continue;
      col[v] = c;
      if (tryK(k, i + 1)) return true;
      col[v] = -1;
      if (c > Math.max(-1, ...col)) break; // symmetry: no need to try more fresh colours
    }
    return false;
  };
  for (let k = 1; k <= n; k++) {
    col.fill(-1);
    if (tryK(k, 0)) return k;
  }
  return n;
}

// ---------- animation frames ----------

export type Algo = "none" | "euler" | "bfs" | "dfs" | "dijkstra" | "mst" | "color";
export type NodeMark = "current" | "done" | "frontier" | "odd";
export type EdgeMark = "tree" | "try" | "reject" | "trail";
export type AlgoFrame = {
  nodes: Record<string, NodeMark>;
  edges: Record<number, EdgeMark>;
  /** small label drawn under a node (distance, depth, order) */
  labels: Record<string, string>;
  /** label drawn on an edge (trail order) */
  edgeLabels?: Record<number, string>;
  colors?: Record<string, number>;
  /** Dijkstra: wavefront radius (distance flooded so far) */
  t?: number;
  caption: string;
};

const fmtW = (w: number) => (Number.isFinite(w) ? String(Math.round(w * 100) / 100) : "∞");

/** Every algorithm as a list of frames (frame 0 = start, last = result). */
export function algoFrames(g: Graph, algo: Algo, source?: string): AlgoFrame[] {
  const s = source && g.nodes.some((n) => n.id === source) ? source : g.nodes[0]?.id;
  if (algo === "none" || !s) return [{ nodes: {}, edges: {}, labels: {}, caption: "" }];
  const deg = degrees(g);
  if (algo === "euler") {
    const info = eulerInfo(g);
    const labels: Record<string, string> = {};
    for (const n of g.nodes) labels[n.id] = `deg ${deg.get(n.id)}`;
    const oddMarks: Record<string, NodeMark> = {};
    for (const id of info.odd) oddMarks[id] = "odd";
    const f0: AlgoFrame = { nodes: oddMarks, edges: {}, labels, caption: `Degrees labelled (odd ones ringed). ${info.reason}` };
    const trail = eulerTrail(g);
    if (!trail) return [f0, { ...f0, caption: `No Euler ${g.directed ? "trail" : "path"}: ${info.reason}` }];
    const frames = [f0];
    const edges: Record<number, EdgeMark> = {};
    const edgeLabels: Record<number, string> = {};
    trail.edges.forEach((e, k) => {
      edges[e] = "trail";
      edgeLabels[e] = String(k + 1);
      const at = trail.nodes[k + 1];
      frames.push({
        nodes: { ...oddMarks, [at]: "current" },
        edges: { ...edges },
        edgeLabels: { ...edgeLabels },
        labels,
        caption: k + 1 === trail.edges.length ? `Done: every edge once — an Euler ${info.kind}${info.kind === "circuit" ? " (back at the start)" : ""}.` : `Edge ${k + 1} of ${trail.edges.length}: walk to ${at}.`,
      });
    });
    return frames;
  }
  if (algo === "bfs" || algo === "dfs") {
    const r = algo === "bfs" ? bfs(g, s) : dfs(g, s);
    const depth = algo === "bfs" ? (r as ReturnType<typeof bfs>).depth : null;
    const frames: AlgoFrame[] = [{ nodes: { [s]: "frontier" }, edges: {}, labels: {}, caption: `Start at ${s}.` }];
    const nodes: Record<string, NodeMark> = {};
    const edges: Record<number, EdgeMark> = {};
    const labels: Record<string, string> = {};
    r.order.forEach((u, k) => {
      for (const id in nodes) if (nodes[id] === "current") nodes[id] = "done";
      nodes[u] = "current";
      if (r.via.has(u)) edges[r.via.get(u)!] = "tree";
      labels[u] = depth ? `${depth.get(u)} hop${depth.get(u) === 1 ? "" : "s"}` : `#${k + 1}`;
      const fr: Record<string, NodeMark> = { ...nodes };
      if (algo === "bfs") {
        const par = (r as ReturnType<typeof bfs>).parent;
        for (const v of r.order.slice(k + 1)) if (r.order.indexOf(par.get(v)!) <= k) fr[v] = "frontier";
      }
      frames.push({ nodes: fr, edges: { ...edges }, labels: { ...labels }, caption: algo === "bfs" ? `Visit ${u} (${depth!.get(u)} hop${depth!.get(u) === 1 ? "" : "s"} from ${s}). The queue holds the next ring.` : `Visit ${u} (#${k + 1}), then dive into its first unvisited neighbour.` });
    });
    const last = frames[frames.length - 1];
    last.nodes = Object.fromEntries(Object.keys(last.nodes).map((id) => [id, "done" as NodeMark]));
    last.caption = `${algo.toUpperCase()} done: reached ${r.order.length} of ${g.nodes.length} nodes.`;
    return frames;
  }
  if (algo === "dijkstra") {
    const r = dijkstra(g, s);
    const frames: AlgoFrame[] = [{ nodes: { [s]: "frontier" }, edges: {}, labels: { [s]: "0" }, t: 0, caption: `Pour water in at ${s}. It spreads along every pipe at the same speed.` }];
    const done = new Set<string>();
    const tent = new Map<string, number>([[s, 0]]);
    const via = new Map<string, number>();
    const adj = adjacency(g);
    for (const { node: u, dist: du } of r.settled) {
      done.add(u);
      for (const { to, e, w } of adj.get(u)!)
        if (du + Math.max(0, w) < (tent.get(to) ?? Infinity)) {
          tent.set(to, du + Math.max(0, w));
          via.set(to, e);
        }
      const nodes: Record<string, NodeMark> = {};
      const labels: Record<string, string> = {};
      for (const [id, d] of tent) {
        nodes[id] = done.has(id) ? "done" : "frontier";
        labels[id] = fmtW(d);
      }
      nodes[u] = "current";
      const edges: Record<number, EdgeMark> = {};
      for (const id of done) if (via.has(id)) edges[via.get(id)!] = "tree";
      frames.push({ nodes, edges, labels, t: du, caption: `Water reaches ${u} at distance ${fmtW(du)}: that is its shortest distance. Update its neighbours.` });
    }
    const last = frames[frames.length - 1];
    last.caption = `Done: shortest distances from ${s} to all ${r.settled.length} reachable nodes. Orange edges form the shortest-path tree.`;
    return frames;
  }
  if (algo === "mst") {
    const r = kruskal(g);
    const frames: AlgoFrame[] = [{ nodes: {}, edges: {}, labels: {}, caption: "Kruskal: sort the edges by weight; take each one unless it closes a loop." }];
    const edges: Record<number, EdgeMark> = {};
    let total = 0;
    r.steps.forEach(({ e, ok }) => {
      edges[e] = ok ? "tree" : "reject";
      if (ok) total += weightOf(g.edges[e]);
      const cur = { ...edges, [e]: ok ? ("tree" as EdgeMark) : ("reject" as EdgeMark) };
      frames.push({ nodes: { [g.edges[e].a]: "current", [g.edges[e].b]: "current" }, edges: cur, labels: {}, caption: ok ? `Take ${g.edges[e].a}–${g.edges[e].b} (${fmtW(weightOf(g.edges[e]))}). Total ${fmtW(total)}.` : `Skip ${g.edges[e].a}–${g.edges[e].b}: it would close a loop.` });
    });
    frames.push({ nodes: {}, edges: Object.fromEntries(r.tree.map((e) => [e, "tree" as EdgeMark])), labels: {}, caption: `Minimum spanning ${components(g).length > 1 ? "forest" : "tree"}: ${r.tree.length} edges, total weight ${fmtW(r.total)}.` });
    return frames;
  }
  // colour
  const r = greedyColoring(g, "largest-first");
  const chi = chromaticNumber(g);
  const frames: AlgoFrame[] = [{ nodes: {}, edges: {}, labels: {}, colors: {}, caption: "Greedy: take nodes from most to fewest neighbours; give each the first colour its neighbours don't use." }];
  const colors: Record<string, number> = {};
  r.order.forEach((u) => {
    colors[u] = r.color.get(u)!;
    frames.push({ nodes: { [u]: "current" }, edges: {}, labels: {}, colors: { ...colors }, caption: `${u} (degree ${deg.get(u)}) gets colour ${colors[u] + 1}.` });
  });
  frames.push({ nodes: {}, edges: {}, labels: {}, colors: { ...colors }, caption: `Greedy used ${r.count} colour${r.count === 1 ? "" : "s"}. The fewest possible (chromatic number χ) is ${Number.isNaN(chi) ? "?" : chi}.` });
  return frames;
}

// ---------- presets (coordinates in a 400 × 300 box) ----------

export type PresetId = "konigsberg" | "k5" | "petersen" | "tree" | "grid" | "map" | "envelope" | "city" | "empty";

const N = (id: string, x: number, y: number, label?: string): GNode => ({ id, x, y, label });
const E = (a: string, b: string, w?: number): GEdge => (w === undefined ? { a, b } : { a, b, w });

export function preset(id: PresetId): Graph {
  switch (id) {
    case "konigsberg":
      // A north bank, B south bank, C Kneiphof island, D Lomse (east). Seven bridges.
      return {
        nodes: [N("A", 175, 45, "North bank"), N("B", 175, 255, "South bank"), N("C", 150, 150, "Kneiphof island"), N("D", 330, 150, "East island")],
        edges: [E("A", "C"), E("A", "C"), E("C", "B"), E("C", "B"), E("A", "D"), E("B", "D"), E("C", "D")],
      };
    case "k5": {
      const ids = ["A", "B", "C", "D", "E"];
      const nodes = ids.map((v, i) => N(v, 200 + 115 * Math.sin((2 * Math.PI * i) / 5), 158 - 115 * Math.cos((2 * Math.PI * i) / 5)));
      const edges: GEdge[] = [];
      for (let i = 0; i < 5; i++) for (let j = i + 1; j < 5; j++) edges.push(E(ids[i], ids[j]));
      return { nodes: nodes.map((n) => ({ ...n, x: Math.round(n.x), y: Math.round(n.y) })), edges };
    }
    case "petersen": {
      const nodes: GNode[] = [];
      const edges: GEdge[] = [];
      for (let i = 0; i < 5; i++) {
        const a = (2 * Math.PI * i) / 5;
        nodes.push(N(String.fromCharCode(65 + i), Math.round(200 + 125 * Math.sin(a)), Math.round(160 - 125 * Math.cos(a))));
      }
      for (let i = 0; i < 5; i++) {
        const a = (2 * Math.PI * i) / 5;
        nodes.push(N(String.fromCharCode(70 + i), Math.round(200 + 58 * Math.sin(a)), Math.round(160 - 58 * Math.cos(a))));
      }
      for (let i = 0; i < 5; i++) {
        edges.push(E(String.fromCharCode(65 + i), String.fromCharCode(65 + ((i + 1) % 5))));
        edges.push(E(String.fromCharCode(65 + i), String.fromCharCode(70 + i)));
        edges.push(E(String.fromCharCode(70 + i), String.fromCharCode(70 + ((i + 2) % 5))));
      }
      return { nodes, edges };
    }
    case "tree":
      return {
        nodes: [N("A", 200, 35), N("B", 110, 105), N("C", 290, 105), N("D", 55, 180), N("E", 155, 180), N("F", 245, 180), N("G", 345, 180), N("H", 120, 260), N("I", 190, 260), N("J", 345, 260)],
        edges: [E("A", "B"), E("A", "C"), E("B", "D"), E("B", "E"), E("C", "F"), E("C", "G"), E("E", "H"), E("E", "I"), E("G", "J")],
      };
    case "grid": {
      const nodes: GNode[] = [];
      const edges: GEdge[] = [];
      const id = (r: number, c: number) => String.fromCharCode(65 + r * 4 + c);
      for (let r = 0; r < 3; r++) for (let c = 0; c < 4; c++) nodes.push(N(id(r, c), 65 + c * 90, 55 + r * 95));
      const W = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2];
      let k = 0;
      for (let r = 0; r < 3; r++)
        for (let c = 0; c < 4; c++) {
          if (c < 3) edges.push(E(id(r, c), id(r, c + 1), W[k++ % W.length]));
          if (r < 2) edges.push(E(id(r, c), id(r + 1, c), W[k++ % W.length]));
        }
      return { nodes, edges };
    }
    case "map":
      // A map of seven countries: a centre country ringed by five neighbours (an odd ring → needs 4 colours).
      return {
        nodes: [N("A", 200, 150, "Centre"), N("B", 200, 45, "North"), N("C", 315, 115, "East"), N("D", 275, 250, "South-east"), N("E", 125, 250, "South-west"), N("F", 85, 115, "West"), N("G", 360, 270, "Island coast")],
        edges: [E("A", "B"), E("A", "C"), E("A", "D"), E("A", "E"), E("A", "F"), E("B", "C"), E("C", "D"), E("D", "E"), E("E", "F"), E("F", "B"), E("C", "G"), E("D", "G")],
      };
    case "envelope":
      // "Das Haus vom Nikolaus": draw it without lifting the pen.
      return {
        nodes: [N("A", 120, 270), N("B", 280, 270), N("C", 280, 140), N("D", 120, 140), N("E", 200, 40)],
        edges: [E("A", "B"), E("B", "C"), E("C", "D"), E("D", "A"), E("A", "C"), E("B", "D"), E("D", "E"), E("E", "C")],
      };
    case "city":
      return {
        nodes: [N("A", 40, 150, "Home"), N("B", 130, 55), N("C", 140, 245), N("D", 225, 150), N("E", 285, 50), N("F", 300, 250), N("G", 370, 150, "School")],
        edges: [E("A", "B", 4), E("A", "C", 2), E("B", "C", 1), E("B", "D", 5), E("C", "D", 8), E("C", "F", 10), E("D", "E", 2), E("D", "F", 2), E("E", "G", 6), E("F", "G", 3), E("B", "E", 10)],
      };
    default:
      return { nodes: [], edges: [] };
  }
}

/** Next free node id: A…Z, then A1, B1 … */
export function nextNodeId(g: Graph): string {
  const used = new Set(g.nodes.map((n) => n.id));
  for (let k = 0; ; k++) {
    const id = String.fromCharCode(65 + (k % 26)) + (k >= 26 ? String(Math.floor(k / 26)) : "");
    if (!used.has(id)) return id;
  }
}
