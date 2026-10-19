"use client";
// @visual view
// @height 620
import { useEffect, useId, useMemo, useRef, useState } from "react";
import { forceCenter, forceCollide, forceLink, forceManyBody, forceSimulation, type SimulationNodeDatum } from "d3-force";
import { Button, Frame, PlayButton, Slider, useRaf } from "../shared";
import {
  adjacency,
  algoFrames,
  chromaticNumber,
  colorsUsed,
  components,
  degrees,
  dijkstra,
  eulerInfo,
  isProperColoring,
  isTree,
  kruskal,
  nextNodeId,
  preset as makePreset,
  weightOf,
  type Algo,
  type AlgoFrame,
  type GEdge,
  type GNode,
  type Graph,
  type PresetId,
} from "@/lib/math/graphs";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

type Tool = "move" | "node" | "edge" | "delete" | "paint" | "walk";
type TaskOn = "eulerKind" | "eulerAdded" | "odd" | "nodes" | "edges" | "tree" | "spanningTree" | "colors" | "dist" | "mst" | "finished" | "walk" | "components";

export type GraphNetworkProps = {
  /** starting graph: konigsberg, k5, petersen, tree, grid, map, envelope, city (weighted), empty */
  preset?: PresetId;
  /** custom graph (overrides preset): nodes {id, x, y, label?} in a 400 × 300 box, edges {a, b, w?} */
  graph?: { nodes: GNode[]; edges: GEdge[]; directed?: boolean };
  /** one-way edges (drawn with arrows) */
  directed?: boolean;
  /** show edge weights (default: when any edge has a weight) */
  weighted?: boolean;
  /** show the editing tools (move, add node, add edge, delete) — default true */
  editable?: boolean;
  /** preset picker: true = all presets, or a list */
  presets?: boolean | PresetId[];
  /** algorithm buttons to offer (default all): euler, bfs, dfs, dijkstra, mst, color */
  algorithms?: Algo[];
  /** algorithm selected at start */
  algorithm?: Algo;
  /** start node for BFS / DFS / Dijkstra (default: first node) */
  source?: string;
  /** end node for the "dist" task and the highlighted shortest path */
  target?: string;
  /** extra tools: "paint" (colour nodes by hand) and/or "walk" (walk edge by edge) */
  tools?: ("paint" | "walk")[];
  /** "konigsberg" draws the river and land behind the graph (toggle "map / graph") */
  backdrop?: "konigsberg" | "none";
  /** offer the d3-force "tidy layout" button (default: when editable) */
  force?: boolean;
  /** draw node names (e.g. "Home", "School") above the nodes that have one — default true */
  nodeLabels?: boolean;
  /** start the chosen algorithm playing */
  autoplay?: boolean;
  title?: string;
  /**
   * on: "eulerKind" (0 none, 1 path, 2 circuit) · "eulerAdded" (like eulerKind, but 0 unless the graph has more
   * edges than it started with — for "add a bridge" tasks that deleting must not solve) · "odd" (# odd-degree vertices) · "nodes" · "edges" ·
   * "tree" (1 when the graph is a tree) · "spanningTree" (1 when it is a tree that still has every starting node) · "components" · "colors" (colours used by your hand colouring, NaN until
   * every node is coloured and no edge joins equal colours) · "dist" (shortest distance source → target) ·
   * "mst" (minimum spanning tree weight) · "finished" (1 when an algorithm animation reached its last step) ·
   * "walk" (edges in your walk so far, each used once).
   */
  task?: TaskSpec & { on?: TaskOn };
};

const W = 400;
const H = 300;
const R = 16;
const PAL = ["var(--link-1)", "var(--link-2)", "var(--link-3)", "var(--link-4)", "var(--accent)", "var(--muted)"];
const PAL_NAMES = ["blue", "green", "yellow", "pink", "orange", "grey"];
const ALGO_LABEL: Record<Algo, string> = {
  none: "none",
  euler: "Euler check",
  bfs: "BFS",
  dfs: "DFS",
  dijkstra: "Dijkstra",
  mst: "MST (Kruskal)",
  color: "Colour",
};
const PRESET_LABEL: Record<PresetId, string> = {
  konigsberg: "Königsberg bridges",
  k5: "K₅ (complete)",
  petersen: "Petersen graph",
  tree: "Tree",
  grid: "Weighted grid",
  map: "Map of countries",
  envelope: "Envelope (house)",
  city: "City roads",
  empty: "Empty",
};
const ALL_PRESETS = Object.keys(PRESET_LABEL) as PresetId[];
const ALL_ALGOS: Algo[] = ["euler", "bfs", "dfs", "dijkstra", "mst", "color"];

const clampX = (x: number) => Math.max(R + 2, Math.min(W - R - 2, x));
const clampY = (y: number) => Math.max(R + 2, Math.min(H - R - 2, y));

type Geo = {
  d: string;
  rev: string;
  lx: number;
  ly: number;
  ax: number;
  ay: number;
  ang: number;
};

/** Curved paths for parallel edges, label point, arrow tip. */
function geometry(g: Graph): Geo[] {
  const pos = new Map(g.nodes.map((n) => [n.id, n]));
  const groups = new Map<string, number[]>();
  g.edges.forEach((e, i) => {
    const k = [e.a, e.b].sort().join("|");
    groups.set(k, [...(groups.get(k) ?? []), i]);
  });
  return g.edges.map((e, i) => {
    const A = pos.get(e.a);
    const B = pos.get(e.b);
    if (!A || !B) return { d: "", rev: "", lx: 0, ly: 0, ax: 0, ay: 0, ang: 0 };
    const grp = groups.get([e.a, e.b].sort().join("|"))!;
    const k = grp.indexOf(i);
    let off = (k - (grp.length - 1) / 2) * 34;
    if (g.directed && grp.length === 1 && g.edges.some((f, j) => j !== i && f.a === e.b && f.b === e.a)) off = 18;
    if (e.a > e.b) off = -off; // same side for both orientations
    const dx = B.x - A.x;
    const dy = B.y - A.y;
    const L = Math.hypot(dx, dy) || 1;
    const nx = -dy / L;
    const ny = dx / L;
    const cx = (A.x + B.x) / 2 + nx * off * 2;
    const cy = (A.y + B.y) / 2 + ny * off * 2;
    const lx = 0.25 * A.x + 0.5 * cx + 0.25 * B.x;
    const ly = 0.25 * A.y + 0.5 * cy + 0.25 * B.y;
    const tx = B.x - cx;
    const ty = B.y - cy;
    const tl = Math.hypot(tx, ty) || 1;
    return {
      d: `M${A.x},${A.y} Q${cx},${cy} ${B.x},${B.y}`,
      rev: `M${B.x},${B.y} Q${cx},${cy} ${A.x},${A.y}`,
      lx,
      ly,
      ax: B.x - (tx / tl) * (R + 2),
      ay: B.y - (ty / tl) * (R + 2),
      ang: Math.atan2(ty, tx),
    };
  });
}

/** Stylised Königsberg: the Pregel river with the Kneiphof island; the east land sits between two branches. */
function KonigsbergMap({ banks }: { banks: boolean }) {
  return (
    <g aria-hidden>
      <path d="M0,95 L240,95 L400,58 L400,102 L262,135 L262,165 L400,198 L400,242 L240,205 L0,205 Z" fill="var(--link-1)" fillOpacity={0.22} />
      <ellipse cx={140} cy={150} rx={78} ry={30} fill="var(--surface)" stroke="var(--line)" />
      {banks && (
        <>
          <text x={20} y={30} fontSize={12} fill="var(--muted)">
            north bank
          </text>
          <text x={20} y={285} fontSize={12} fill="var(--muted)">
            south bank
          </text>
        </>
      )}
      <text x={8} y={114} fontSize={12} fill="var(--muted)">
        river Pregel
      </text>
    </g>
  );
}

/**
 * The graph / network builder. Nodes and edges (optionally weighted and one-way) on a 400 × 300 board:
 * drag nodes, add nodes (click empty space), add edges (click two nodes), delete, or colour nodes by hand.
 * Everything works by keyboard: Tab to a node or edge; arrows move a node; Enter acts like a click with the current
 * tool; Delete removes; +/− change a selected edge's weight. Presets include Königsberg (with a river backdrop),
 * K₅, the Petersen graph, a tree, a weighted grid, a map of countries, the envelope and city roads.
 * Algorithms play step by step: Euler check (degree parity, then Hierholzer's trail), BFS rings, DFS, Dijkstra as
 * water flooding the pipes (a wavefront), Kruskal's MST and greedy colouring with the exact chromatic number.
 * "Tidy layout" runs a d3-force spring layout.
 * Links: "E" edges (1), "V" nodes (2), "dist" distance labels (3), "odd" odd-degree vertices (4), "tree" chosen
 * tree / trail edges (5).
 */
export function GraphNetwork({
  preset = "konigsberg",
  graph,
  directed,
  weighted,
  editable = true,
  presets = false,
  algorithms = ALL_ALGOS,
  algorithm = "none",
  source,
  target,
  tools = [],
  backdrop = "none",
  force,
  autoplay = false,
  nodeLabels = true,
  title,
  task,
}: GraphNetworkProps) {
  const build = (p: PresetId): Graph => {
    const g =
      graph && p === preset
        ? {
            nodes: graph.nodes.map((n) => ({ ...n })),
            edges: graph.edges.map((e) => ({ ...e })),
            directed: graph.directed,
          }
        : makePreset(p);
    return { ...g, directed: directed ?? g.directed ?? false };
  };
  const [presetId, setPresetId] = useState<PresetId>(preset);
  const [g, setG] = useState<Graph>(() => build(preset));
  // the graph this figure started with (for "eulerAdded" / "spanningTree" tasks)
  const [g0, setG0] = useState<Graph>(g);
  const [tool, setTool] = useState<Tool>(tools.includes("walk") && !editable ? "walk" : tools.includes("paint") && !editable ? "paint" : "move");
  const [sel, setSel] = useState<{ kind: "node"; id: string } | { kind: "edge"; i: number } | null>(source ? { kind: "node", id: source } : null);
  const [src, setSrc] = useState<string | undefined>(source);
  const [pending, setPending] = useState<string | null>(null);
  const [paint, setPaint] = useState<Record<string, number>>({});
  const [brush, setBrush] = useState(0);
  const [walk, setWalk] = useState<{ start: string | null; edges: number[] }>({
    start: null,
    edges: [],
  });
  const [algo, setAlgo] = useState<Algo>(algorithm);
  const [k, setK] = useState(0);
  const [t, setT] = useState(0); // Dijkstra flood level
  const [playing, setPlaying] = useState(autoplay && algorithm !== "none");
  const [showMap, setShowMap] = useState(backdrop === "konigsberg");
  const [forcing, setForcing] = useState(0);
  const drag = useRef<string | null>(null);
  const svg = useRef<SVGSVGElement>(null);
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const uid = useId();
  const lE = useLink("E");
  const lV = useLink("V");
  const lDist = useLink("dist");
  const lOdd = useLink("odd");
  const lTree = useLink("tree");

  const showW = weighted ?? g.edges.some((e) => e.w !== undefined);
  const geo = useMemo(() => geometry(g), [g]);
  // algorithms ignore positions: only recompute (and restart the animation) when the structure changes
  const structKey = JSON.stringify([g.nodes.map((n) => n.id), g.edges, g.directed]);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const sg = useMemo(() => g, [structKey]);
  const deg = useMemo(() => degrees(sg), [sg]);
  const euler = useMemo(() => eulerInfo(sg), [sg]);
  const source0 = src && g.nodes.some((n) => n.id === src) ? src : g.nodes[0]?.id;
  const frames = useMemo(() => algoFrames(sg, algo, source0), [sg, algo, source0]);
  const dij = useMemo(() => (algo === "dijkstra" && source0 ? dijkstra(sg, source0) : null), [sg, algo, source0]);
  const maxT = useMemo(() => (dij ? Math.max(0, ...dij.settled.map((s) => s.dist)) : 0), [dij]);
  const showEnd = reduced && playing; // reduced motion: "play" shows the final frame
  const tt = showEnd ? maxT + 1 : t;
  let kk = showEnd ? frames.length - 1 : Math.min(k, frames.length - 1);
  if (algo === "dijkstra") {
    kk = 0;
    frames.forEach((f, i) => {
      if ((f.t ?? 0) <= tt + 1e-9) kk = i;
    });
  }
  const frame: AlgoFrame = frames[kk] ?? frames[0];
  const atEnd = algo !== "none" && kk === frames.length - 1 && (algo !== "dijkstra" || tt >= maxT + 0.999);

  // reset animation when the graph or algorithm changes
  const [animKey, setAnimKey] = useState(`${structKey}|${algo}|${source0}`);
  if (animKey !== `${structKey}|${algo}|${source0}`) {
    setAnimKey(`${structKey}|${algo}|${source0}`);
    setK(0);
    setT(0);
  }
  const acc = useRef(0);

  useRaf(playing && algo !== "none", (dt) => {
    if (algo === "dijkstra") {
      const speed = Math.max(1, maxT / 7);
      setT((v) => {
        const nv = v + dt * speed;
        if (nv >= maxT + 1) setPlaying(false);
        return Math.min(nv, maxT + 1);
      });
    } else {
      acc.current += dt;
      if (acc.current > 0.75) {
        acc.current = 0;
        setK((v) => {
          if (v + 1 >= frames.length - 1) setPlaying(false);
          return Math.min(v + 1, frames.length - 1);
        });
      }
    }
  });
  useEffect(() => {
    if (frame.caption) announce(frame.caption);
  }, [frame.caption, announce]);

  const stepBy = (d: number) => {
    setPlaying(false);
    if (algo === "dijkstra") {
      const next = Math.max(0, Math.min(frames.length - 1, kk + d));
      setT(next === frames.length - 1 && d > 0 && kk === frames.length - 1 ? maxT + 1 : (frames[next].t ?? 0));
    } else setK(Math.max(0, Math.min(frames.length - 1, kk + d)));
  };
  const restart = () => {
    setK(0);
    setT(0);
    setPlaying(true);
  };

  // ---------- force layout ----------
  type SimNode = SimulationNodeDatum & { id: string };
  const sim = useRef<ReturnType<typeof forceSimulation<SimNode>> | null>(null);
  const startForce = () => {
    const ns: SimNode[] = g.nodes.map((n) => ({ id: n.id, x: n.x, y: n.y }));
    const s = forceSimulation(ns)
      .force(
        "link",
        forceLink(g.edges.filter((e) => e.a !== e.b).map((e) => ({ source: e.a, target: e.b })))
          .id((d) => (d as { id: string }).id)
          .distance(80),
      )
      .force("charge", forceManyBody().strength(-260))
      .force("center", forceCenter(W / 2, H / 2))
      .force("collide", forceCollide(R * 2))
      .stop();
    sim.current = s;
    if (reduced) {
      s.tick(300);
      applySim();
      return;
    }
    setForcing(90);
  };
  const applySim = () => {
    const s = sim.current;
    if (!s) return;
    const byId = new Map(s.nodes().map((n) => [n.id, n]));
    setG((old) => ({
      ...old,
      nodes: old.nodes.map((n) => ({
        ...n,
        x: Math.round(clampX(byId.get(n.id)?.x ?? n.x)),
        y: Math.round(clampY(byId.get(n.id)?.y ?? n.y)),
      })),
    }));
  };
  useRaf(forcing > 0, () => {
    sim.current?.tick(3);
    applySim();
    setForcing((f) => f - 1);
  });

  // ---------- editing ----------
  const loadPreset = (p: PresetId) => {
    setPresetId(p);
    const ng = build(p);
    setG(ng);
    setG0(ng);
    setSel(null);
    setSrc(undefined);
    setPending(null);
    setPaint({});
    setWalk({ start: null, edges: [] });
    setShowMap(p === "konigsberg" && backdrop === "konigsberg");
    announce(`Loaded ${PRESET_LABEL[p]}.`);
  };
  const addNode = (x = W / 2 + ((g.nodes.length * 47) % 140) - 70, y = H / 2 + ((g.nodes.length * 71) % 120) - 60) => {
    const id = nextNodeId(g);
    setG({
      ...g,
      nodes: [...g.nodes, { id, x: Math.round(clampX(x)), y: Math.round(clampY(y)) }],
    });
    setSel({ kind: "node", id });
    announce(`Added node ${id}.`);
  };
  const removeNode = (id: string) => {
    setG({
      ...g,
      nodes: g.nodes.filter((n) => n.id !== id),
      edges: g.edges.filter((e) => e.a !== id && e.b !== id),
    });
    setSel(null);
    setWalk({ start: null, edges: [] });
    announce(`Deleted node ${id} and its edges.`);
  };
  const removeEdge = (i: number) => {
    const e = g.edges[i];
    setG({ ...g, edges: g.edges.filter((_, j) => j !== i) });
    setSel(null);
    setWalk({ start: null, edges: [] });
    announce(`Deleted edge ${e.a}–${e.b}.`);
  };
  const setWeight = (i: number, w: number) => setG({ ...g, edges: g.edges.map((e, j) => (j === i ? { ...e, w } : e)) });
  const flipEdge = (i: number) =>
    setG({
      ...g,
      edges: g.edges.map((e, j) => (j === i ? { ...e, a: e.b, b: e.a } : e)),
    });

  const walkEnd = (): string | null => {
    if (!walk.start) return null;
    let at = walk.start;
    for (const i of walk.edges) at = g.edges[i].a === at ? g.edges[i].b : g.edges[i].a;
    return at;
  };
  const walkEdge = (i: number) => {
    const at = walkEnd();
    const e = g.edges[i];
    if (walk.edges.includes(i)) return announce(`Edge ${e.a}–${e.b} is already used.`);
    if (!at) {
      // no start yet: start at the edge's first end
      setWalk({ start: e.a, edges: [i] });
      return announce(`Walk: ${e.a} → ${e.b}. 1 edge.`);
    }
    const ok = e.a === at || (!g.directed && e.b === at);
    if (!ok) return announce(`You are at ${at}; edge ${e.a}–${e.b} doesn't start there.`);
    const nextAt = e.a === at ? e.b : e.a;
    setWalk({ ...walk, edges: [...walk.edges, i] });
    announce(
      `Walk to ${nextAt}. ${walk.edges.length + 1} of ${g.edges.length} edges.${walk.edges.length + 1 === g.edges.length ? " Every edge used once!" : ""}`,
    );
  };

  const clickNode = (id: string) => {
    if (tool === "delete") return removeNode(id);
    if (tool === "paint") {
      setPaint((p) => ({ ...p, [id]: brush }));
      return announce(`${id} painted ${PAL_NAMES[brush]}.`);
    }
    if (tool === "edge") {
      if (!pending) {
        setPending(id);
        return announce(`Edge from ${id}: now pick the other end.`);
      }
      if (pending !== id) {
        setG({
          ...g,
          edges: [...g.edges, showW ? { a: pending, b: id, w: 1 } : { a: pending, b: id }],
        });
        announce(`Added edge ${pending}–${id}.`);
      }
      setPending(null);
      return;
    }
    if (tool === "walk") {
      const at = walkEnd();
      if (!at) {
        setWalk({ start: id, edges: [] });
        return announce(`Walk starts at ${id}. Pick a neighbour.`);
      }
      const adj = adjacency(g).get(at) ?? [];
      const nb = adj.find((a) => a.to === id && !walk.edges.includes(a.e));
      if (nb) return walkEdge(nb.e);
      return announce(`No unused edge from ${at} to ${id}.`);
    }
    setSel({ kind: "node", id });
    setSrc(id);
    announce(`Selected ${id} (degree ${deg.get(id)}); algorithms start here.`);
  };
  const clickEdge = (i: number) => {
    if (tool === "delete") return removeEdge(i);
    if (tool === "walk") return walkEdge(i);
    if (tool === "move") {
      setSel({ kind: "edge", i });
      announce(`Selected edge ${g.edges[i].a}–${g.edges[i].b}${showW ? `, weight ${weightOf(g.edges[i])}` : ""}.`);
    }
  };

  const toSvg = (e: React.PointerEvent) => {
    const r = svg.current!.getBoundingClientRect();
    return [((e.clientX - r.left) / r.width) * W, ((e.clientY - r.top) / r.height) * H] as const;
  };
  const onBgDown = (e: React.PointerEvent) => {
    if (e.target !== e.currentTarget && (e.target as Element).getAttribute("data-bg") !== "1") return;
    if (tool === "node" && editable) {
      const [x, y] = toSvg(e);
      addNode(x, y);
    } else if (tool === "edge") setPending(null);
    else if (tool === "move") setSel(null);
  };
  const onNodeDown = (e: React.PointerEvent, id: string) => {
    e.stopPropagation();
    if (tool === "move" && editable) {
      drag.current = id;
      svg.current?.setPointerCapture(e.pointerId);
    }
    clickNode(id);
  };
  const onMove = (e: React.PointerEvent) => {
    if (!drag.current) return;
    const [x, y] = toSvg(e);
    const id = drag.current;
    setG((old) => ({
      ...old,
      nodes: old.nodes.map((n) => (n.id === id ? { ...n, x: Math.round(clampX(x)), y: Math.round(clampY(y)) } : n)),
    }));
  };
  const onUp = () => (drag.current = null);
  const nodeKey = (e: React.KeyboardEvent, id: string) => {
    const s = e.shiftKey ? 30 : 10;
    const mv = (dx: number, dy: number) =>
      setG((old) => ({
        ...old,
        nodes: old.nodes.map((n) => (n.id === id ? { ...n, x: clampX(n.x + dx), y: clampY(n.y + dy) } : n)),
      }));
    if (e.key === "Enter" || e.key === " ") clickNode(id);
    else if (editable && e.key === "ArrowLeft") mv(-s, 0);
    else if (editable && e.key === "ArrowRight") mv(s, 0);
    else if (editable && e.key === "ArrowUp") mv(0, -s);
    else if (editable && e.key === "ArrowDown") mv(0, s);
    else if (editable && (e.key === "Delete" || e.key === "Backspace")) removeNode(id);
    else return;
    e.preventDefault();
  };
  const edgeKey = (e: React.KeyboardEvent, i: number) => {
    if (e.key === "Enter" || e.key === " ") clickEdge(i);
    else if (editable && (e.key === "Delete" || e.key === "Backspace")) removeEdge(i);
    else if (editable && showW && (e.key === "+" || e.key === "=")) setWeight(i, Math.min(20, weightOf(g.edges[i]) + 1));
    else if (editable && showW && e.key === "-") setWeight(i, Math.max(0, weightOf(g.edges[i]) - 1));
    else return;
    e.preventDefault();
  };

  // ---------- task ----------
  const nComp = useMemo(() => components(sg).length, [sg]);
  const properPaint = isProperColoring(g, paint);
  const taskValue = (() => {
    switch (task?.on) {
      case "eulerKind":
        return euler.kind === "circuit" ? 2 : euler.kind === "path" ? 1 : 0;
      case "eulerAdded":
        return g.edges.length <= g0.edges.length ? 0 : euler.kind === "circuit" ? 2 : euler.kind === "path" ? 1 : 0;
      case "odd":
        return euler.odd.length;
      case "nodes":
        return g.nodes.length;
      case "edges":
        return g.edges.length;
      case "tree":
        return isTree(g) ? 1 : 0;
      case "spanningTree":
        return isTree(g) && g0.nodes.every((n) => g.nodes.some((m) => m.id === n.id)) ? 1 : 0;
      case "components":
        return nComp;
      case "colors":
        return properPaint ? colorsUsed(paint) : NaN;
      case "dist":
        return source0 && target ? (dijkstra(g, source0).dist.get(target) ?? NaN) : NaN;
      case "mst":
        return kruskal(g).total;
      case "finished":
        return atEnd ? 1 : 0;
      case "walk":
        return walk.edges.length;
      default:
        return NaN;
    }
  })();
  const done = useTask(task, taskValue);

  // ---------- render helpers ----------
  const wantChi = algo === "color";
  const chi = useMemo(() => (wantChi ? chromaticNumber(sg) : NaN), [sg, wantChi]);
  const dist = dij?.dist;
  const nodeById = new Map(g.nodes.map((n) => [n.id, n]));
  const pathEdges = new Set<number>();
  if (target && dij && atEnd) {
    let v = target;
    while (dij.via.has(v)) {
      const e = dij.via.get(v)!;
      pathEdges.add(e);
      v = dij.prev.get(v)!;
    }
  }
  const walkAt = walkEnd();
  const nodeFill = (id: string) => {
    const c = frame.colors?.[id] ?? (tools.includes("paint") || tool === "paint" ? paint[id] : undefined);
    return c === undefined ? "var(--surface)" : PAL[Math.min(c, PAL.length - 1)];
  };
  const summary = `${g.nodes.length} nodes, ${g.edges.length} edges${g.directed ? " (one-way)" : ""}, ${euler.odd.length} odd-degree vertices, ${nComp} piece${nComp === 1 ? "" : "s"}. Euler: ${euler.kind}.`;

  const toolBtns: [Tool, string][] = [
    ...(editable
      ? ([
          ["move", "✥ select / move"],
          ["node", "+ node (click board)"],
          ["edge", "— edge (click 2 nodes)"],
          ["delete", "✕ delete"],
        ] as [Tool, string][])
      : []),
    ...(tools.includes("paint") ? ([["paint", "paint"]] as [Tool, string][]) : []),
    ...(tools.includes("walk") ? ([["walk", "walk"]] as [Tool, string][]) : []),
  ];
  const presetList = presets === true ? ALL_PRESETS : presets || [];
  const selEdge = sel?.kind === "edge" ? sel.i : -1;

  return (
    <Frame
      title={title ?? "Graph builder"}
      desc={`${summary} ${frame.caption}`}
      controls={
        <>
          {presetList.length > 0 && (
            <label className="flex items-center gap-2 text-sm">
              <span>graph</span>
              <select
                value={presetId}
                onChange={(e) => loadPreset(e.target.value as PresetId)}
                className="rounded-lg border border-line bg-surface px-2 py-1 text-sm text-ink"
              >
                {presetList.map((p) => (
                  <option key={p} value={p}>
                    {PRESET_LABEL[p]}
                  </option>
                ))}
              </select>
            </label>
          )}
          {backdrop === "konigsberg" && presetId === "konigsberg" && (
            <Button onClick={() => setShowMap((m) => !m)} pressed={!showMap}>
              {showMap ? "Map → graph" : "Graph → map"}
            </Button>
          )}
          {toolBtns.length > 1 && (
            <div className="flex flex-wrap gap-2" role="group" aria-label="Tools">
              {toolBtns.map(([id, label]) => (
                <Button
                  key={id}
                  pressed={tool === id}
                  onClick={() => {
                    setTool(id);
                    setPending(null);
                  }}
                >
                  {label}
                </Button>
              ))}
            </div>
          )}
          {editable && <Button onClick={() => addNode()}>+ add node</Button>}
          {editable && (
            <Button onClick={() => setG({ ...g, directed: !g.directed })} pressed={g.directed}>
              ↗ one-way edges
            </Button>
          )}
          {(force ?? editable) && <Button onClick={startForce}>⚛ tidy layout</Button>}
          {(tool === "paint" || (tools.includes("paint") && !editable)) && (
            <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Paint colour">
              {PAL.slice(0, 5).map((c, i) => (
                <button
                  key={c}
                  type="button"
                  aria-label={`colour ${PAL_NAMES[i]}`}
                  aria-pressed={brush === i}
                  onClick={() => {
                    setBrush(i);
                    setTool("paint");
                  }}
                  className="h-11 w-11 rounded-full border-2 aria-pressed:border-[var(--ink)]"
                  style={{
                    background: c,
                    borderColor: brush === i ? "var(--ink)" : "var(--line)",
                  }}
                />
              ))}
              <Button onClick={() => setPaint({})}>clear colours</Button>
              <span className="font-mono text-sm tabular-nums">
                {colorsUsed(paint)} colour{colorsUsed(paint) === 1 ? "" : "s"}
                {g.nodes.every((n) => paint[n.id] !== undefined) ? (properPaint ? " ✓ proper" : " ✗ clash") : ""}
              </span>
            </div>
          )}
          {tool === "walk" && (
            <div className="flex flex-wrap items-center gap-2">
              <Button
                onClick={() =>
                  setWalk((w) => ({
                    ...w,
                    edges: w.edges.slice(0, -1),
                    start: w.edges.length ? w.start : null,
                  }))
                }
              >
                ↶ undo
              </Button>
              <Button onClick={() => setWalk({ start: null, edges: [] })}>restart walk</Button>
              <span className="font-mono text-sm tabular-nums">
                {walk.start ? `at ${walkAt} · ${walk.edges.length}/${g.edges.length} edges` : "click a starting node"}
              </span>
            </div>
          )}
          {selEdge >= 0 && editable && g.edges[selEdge] && (
            <div className="flex w-full flex-wrap items-center gap-2">
              {showW && (
                <Slider
                  label={`weight ${g.edges[selEdge].a}–${g.edges[selEdge].b}`}
                  value={weightOf(g.edges[selEdge])}
                  min={0}
                  max={20}
                  onChange={(v) => setWeight(selEdge, v)}
                />
              )}
              {g.directed && <Button onClick={() => flipEdge(selEdge)}>⇄ flip</Button>}
              <Button onClick={() => removeEdge(selEdge)}>delete edge</Button>
            </div>
          )}
          {algorithms.length > 0 && (
            <div className="flex w-full flex-wrap items-center gap-2" role="group" aria-label="Algorithms">
              {algorithms.map((a) => (
                <Button
                  key={a}
                  pressed={algo === a}
                  onClick={() => {
                    setAlgo(a);
                    setPlaying(true);
                  }}
                >
                  {ALGO_LABEL[a]}
                </Button>
              ))}
              {algo !== "none" && (
                <>
                  <Button onClick={() => stepBy(-1)}>◀ step</Button>
                  <PlayButton playing={playing} onToggle={() => (atEnd ? restart() : setPlaying((p) => !p))} />
                  <Button onClick={() => stepBy(1)}>step ▶</Button>
                  <Button onClick={() => (setAlgo("none"), setPlaying(false))}>clear</Button>
                </>
              )}
            </div>
          )}
          <p className="w-full font-mono text-xs tabular-nums text-muted">
            <span style={{ color: "var(--link-2)" }}>V = {g.nodes.length}</span> · <span style={{ color: "var(--link-1)" }}>E = {g.edges.length}</span> ·{" "}
            <span style={{ color: "var(--link-4)" }}>odd = {euler.odd.length}</span> · pieces {nComp}
            {Number.isFinite(chi) ? ` · χ = ${chi}` : ""}
            {source0 && algorithms.some((a) => a === "bfs" || a === "dfs" || a === "dijkstra") ? ` · start ${source0}` : ""}
            {target && dist ? ` · to ${target}: ${Number.isFinite(dist.get(target) ?? Infinity) ? dist.get(target) : "∞"}` : ""}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <p className="mb-1 min-h-[1.25rem] text-sm" aria-live="polite">
        {algo !== "none"
          ? frame.caption
          : pending
            ? `Edge from ${pending}: click the other end.`
            : tool === "walk"
              ? "Walk: click a node to start, then neighbouring edges or nodes."
              : tool === "paint" || (tools.includes("paint") && !editable)
                ? "Pick a colour below, then click nodes to paint them."
                : algorithms.includes("euler")
                  ? euler.reason
                  : editable
                    ? `Click a node to make it the start${showW ? "; click an edge to change its weight" : ""}.`
                    : ""}
      </p>
      <svg
        ref={svg}
        viewBox={`0 0 ${W} ${H}`}
        className="w-full touch-none select-none"
        role="group"
        aria-label={`Graph board. ${summary}`}
        onPointerDown={onBgDown}
        onPointerMove={onMove}
        onPointerUp={onUp}
        onPointerCancel={onUp}
      >
        <rect data-bg="1" x={0} y={0} width={W} height={H} fill="transparent" />
        {showMap && <KonigsbergMap banks={!nodeLabels || !g.nodes.some((n) => n.label)} />}
        <defs>
          <filter id={`${uid}-glow`}>
            <feGaussianBlur stdDeviation="2.5" />
          </filter>
        </defs>
        {/* edges */}
        {g.edges.map((e, i) => {
          const G = geo[i];
          if (!G.d) return null;
          const mark = frame.edges[i];
          const inWalk = walk.edges.indexOf(i);
          const isTreeE = mark === "tree" || mark === "trail" || pathEdges.has(i) || inWalk >= 0;
          const color = isTreeE ? "var(--accent)" : mark === "reject" ? "var(--bad)" : mark === "try" ? "var(--link-3)" : "var(--link-1)";
          const wdt = (isTreeE ? 4 : 2.5) + (lE.on || (isTreeE && lTree.on) ? 2 : 0) + (selEdge === i ? 2 : 0);
          // Dijkstra flood
          let flood: React.ReactNode = null;
          if (dist && algo === "dijkstra") {
            const w = Math.max(1e-6, weightOf(e));
            const da = dist.get(e.a) ?? Infinity;
            const db = dist.get(e.b) ?? Infinity;
            const fa = Number.isFinite(da) ? Math.max(0, Math.min(1, (tt - da) / w)) : 0;
            const fb = !g.directed && Number.isFinite(db) ? Math.max(0, Math.min(1, (tt - db) / w)) : 0;
            flood = (
              <g pointerEvents="none">
                {fa > 0 && (
                  <path
                    d={G.d}
                    pathLength={1}
                    strokeDasharray={`${fa} 2`}
                    fill="none"
                    stroke="var(--link-1)"
                    strokeWidth={7}
                    strokeOpacity={0.55}
                    strokeLinecap="round"
                  />
                )}
                {fb > 0 && (
                  <path
                    d={G.rev}
                    pathLength={1}
                    strokeDasharray={`${fb} 2`}
                    fill="none"
                    stroke="var(--link-1)"
                    strokeWidth={7}
                    strokeOpacity={0.55}
                    strokeLinecap="round"
                  />
                )}
              </g>
            );
          }
          const label = `Edge ${e.a}${g.directed ? "→" : "–"}${e.b}${showW ? `, weight ${weightOf(e)}` : ""}${inWalk >= 0 ? `, walked step ${inWalk + 1}` : ""}`;
          return (
            <g key={i} {...(isTreeE ? lTree.props : lE.props)}>
              {flood}
              <path
                d={G.d}
                fill="none"
                stroke={color}
                strokeWidth={wdt}
                strokeOpacity={mark === "reject" ? 0.5 : 0.95}
                strokeDasharray={mark === "reject" ? "5 4" : undefined}
                pointerEvents="none"
              />
              <path
                d={G.d}
                fill="none"
                stroke="transparent"
                strokeWidth={16}
                role="button"
                tabIndex={editable || tool === "walk" ? 0 : -1}
                aria-label={label}
                className="cursor-pointer outline-none focus-visible:stroke-[color-mix(in_srgb,var(--ink)_25%,transparent)]"
                onPointerDown={(ev) => {
                  ev.stopPropagation();
                  clickEdge(i);
                }}
                onKeyDown={(ev) => edgeKey(ev, i)}
              />
              {g.directed && (
                <path
                  d={`M${G.ax},${G.ay} l${-10 * Math.cos(G.ang - 0.45)},${-10 * Math.sin(G.ang - 0.45)} M${G.ax},${G.ay} l${-10 * Math.cos(G.ang + 0.45)},${-10 * Math.sin(G.ang + 0.45)}`}
                  stroke={color}
                  strokeWidth={2.5}
                  fill="none"
                  strokeLinecap="round"
                  pointerEvents="none"
                />
              )}
              {showW && (
                <g pointerEvents="none">
                  <rect
                    x={G.lx - 12}
                    y={G.ly - 10}
                    width={24}
                    height={20}
                    rx={4}
                    fill="var(--surface)"
                    stroke={selEdge === i ? "var(--accent)" : "var(--line)"}
                  />
                  <text x={G.lx} y={G.ly + 5} fontSize={14} textAnchor="middle" fill="var(--ink)" className="font-mono">
                    {weightOf(e)}
                  </text>
                </g>
              )}
              {(frame.edgeLabels?.[i] || inWalk >= 0) && (
                <text
                  x={G.lx}
                  y={G.ly - (showW ? 14 : 5)}
                  fontSize={14}
                  textAnchor="middle"
                  fill="var(--accent)"
                  stroke="var(--surface)"
                  strokeWidth={3}
                  paintOrder="stroke"
                  pointerEvents="none"
                  className="font-mono"
                >
                  {frame.edgeLabels?.[i] ?? inWalk + 1}
                </text>
              )}
            </g>
          );
        })}
        {pending && nodeById.get(pending) && (
          <circle cx={nodeById.get(pending)!.x} cy={nodeById.get(pending)!.y} r={R + 6} fill="none" stroke="var(--accent)" strokeDasharray="4 3" />
        )}
        {/* nodes */}
        {g.nodes.map((n) => {
          const mark = frame.nodes[n.id];
          const isOdd = deg.get(n.id)! % 2 === 1 && !g.directed;
          const showOdd = mark === "odd" || (lOdd.on && isOdd);
          const selected = (sel?.kind === "node" && sel.id === n.id) || walkAt === n.id;
          const stroke =
            mark === "current"
              ? "var(--accent)"
              : mark === "done"
                ? "var(--link-1)"
                : mark === "frontier"
                  ? "var(--accent)"
                  : showOdd
                    ? "var(--link-4)"
                    : "var(--ink)";
          const fill = mark === "current" && !frame.colors ? "var(--accent)" : nodeFill(n.id);
          const label = frame.labels[n.id];
          const flooded = algo === "dijkstra" && dist && (dist.get(n.id) ?? Infinity) <= tt;
          return (
            <g key={n.id}>
              <g
                role="button"
                tabIndex={0}
                aria-label={`Node ${n.id}${n.label ? ` (${n.label})` : ""}, degree ${deg.get(n.id)}${label ? `, ${label}` : ""}${paint[n.id] !== undefined ? `, ${PAL_NAMES[paint[n.id]]}` : ""}`}
                aria-pressed={selected}
                onPointerDown={(ev) => onNodeDown(ev, n.id)}
                onKeyDown={(ev) => nodeKey(ev, n.id)}
                className="cursor-pointer outline-none [&:focus-visible>circle.ring]:stroke-[var(--ink)]"
                {...(showOdd ? lOdd.props : lV.props)}
              >
                <circle className="ring" cx={n.x} cy={n.y} r={R + 5} fill="none" stroke={selected ? "var(--accent)" : "transparent"} strokeWidth={2} />
                {flooded && <circle cx={n.x} cy={n.y} r={R + 3} fill="var(--link-1)" fillOpacity={0.35} />}
                <circle
                  cx={n.x}
                  cy={n.y}
                  r={R + (lV.on ? 2 : 0)}
                  fill={fill}
                  stroke={lV.on ? "var(--link-2)" : stroke}
                  strokeWidth={mark || showOdd || lV.on ? 3.5 : 2}
                  strokeDasharray={mark === "frontier" ? "4 3" : undefined}
                />
                <text
                  x={n.x}
                  y={n.y + 5}
                  fontSize={14}
                  textAnchor="middle"
                  fill="var(--ink)"
                  stroke="var(--surface)"
                  strokeWidth={3}
                  paintOrder="stroke"
                  pointerEvents="none"
                  fontWeight={600}
                >
                  {n.id}
                </text>
              </g>
              {label && (
                <text
                  aria-hidden
                  x={n.x}
                  y={n.y + R + 16 > H - 2 ? n.y - R - 6 : n.y + R + 16}
                  fontSize={14}
                  textAnchor="middle"
                  fill={algo === "dijkstra" ? "var(--link-3)" : "var(--ink)"}
                  stroke="var(--surface)"
                  strokeWidth={3}
                  paintOrder="stroke"
                  pointerEvents="none"
                  className="font-mono"
                  fontWeight={lDist.on ? 700 : 400}
                  {...lDist.props}
                >
                  {label}
                </text>
              )}
              {nodeLabels && n.label && (
                <text
                  aria-hidden
                  x={Math.max(40, Math.min(W - 40, n.x))}
                  y={n.y - R - 7}
                  fontSize={14}
                  textAnchor="middle"
                  fill="var(--ink)"
                  stroke="var(--surface)"
                  strokeWidth={3}
                  paintOrder="stroke"
                  pointerEvents="none"
                  fontWeight={600}
                >
                  {n.label}
                </text>
              )}
            </g>
          );
        })}
      </svg>
    </Frame>
  );
}

export const demo: GraphNetworkProps = {
  preset: "city",
  presets: true,
  tools: ["paint", "walk"],
  algorithm: "dijkstra",
  target: "G",
};
