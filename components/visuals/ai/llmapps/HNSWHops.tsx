"use client";
// @visual view
// @height 860
// HNSW (Malkov & Yashunin 2018) built live in the browser: a stack of ever-sparser "floors" of a
// small-world graph over star points; a query drops in at the top, hops greedily towards itself on
// each floor, falls to the floor below, and finishes with an efSearch-wide beam on the ground floor.
// Brute force is computed alongside for the truth. A speed test on 2,000 points in 16-D draws
// recall vs work. Algorithms in lib/ml/llmapps.ts; written from scratch.
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { useThemeRGB } from "../aiKit";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { benchmark, bruteForce, buildHNSW, layerCounts, makePoints, rng, searchHNSW } from "@/lib/ml/llmapps";

export type HNSWHopsProps = {
  /** number of stars (default 240) */
  n?: number;
  /** links per node M (default 6; layer 0 keeps up to 2M) */
  M?: number;
  /** efSearch: beam width on the ground floor (default 4) */
  ef?: number;
  /** start with a single flat floor (no hierarchy) */
  flat?: boolean;
  /** "all" (default), "graph" or "curve" */
  view?: "all" | "graph" | "curve";
  seed?: number;
  title?: string;
  /**
   * Visual exercise. `on`: "hops" (hops on the upper floors), "distances" (distance computations
   * for this query), "found" (1 when the true nearest star was found), "recall" (% of 100 random
   * queries whose true nearest star is found), "ef", "M", "layers" (floors in the graph).
   */
  task?: TaskSpec & { on?: "hops" | "distances" | "found" | "recall" | "ef" | "M" | "layers" };
};

type Bench = { ef: number; recall: number; distances: number }[];

/**
 * HNSWHops: Hierarchical Navigable Small World search, live. Each floor is a graph over the stars
 * that reached that level (about 1 in M of the floor below); the top floor has a handful of long
 * links, the ground floor has everyone. Click or drag on the picture (or use the arrow keys) to move
 * the query star; Play replays the search hop by hop: greedy hops on each upper floor (accent path),
 * a drop to the floor below, then a best-first beam of size efSearch on the ground floor (blue
 * rings = stars it looked at). Green ring = the true nearest star from brute force (it measures
 * every star). Break it: "Flat" removes the floors and with M = 2 greedy search gets stuck in a
 * local minimum. The speed test plots recall@10 against distance computations on 2,000 random
 * 16-D vectors for efSearch 10…200, next to brute force. Link ids: "query" (5 accent: the query
 * star), "beam" (1 blue: ground-floor rings), "truth" (2 green: brute-force answer), "work"
 * (3 yellow: distance computations).
 */
export function HNSWHops({ n: n0 = 240, M: M0 = 6, ef: ef0 = 4, flat: flat0 = false, view = "all", seed = 3, title = "Hop down the floors to the nearest star", task }: HNSWHopsProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const th = useThemeRGB();
  const [n, setN] = useState(n0);
  const [M, setM] = useState(M0);
  const [ef, setEf] = useState(ef0);
  const [flat, setFlat] = useState(flat0);
  const [q, setQ] = useState<[number, number]>([0.62, -0.48]);
  const [t, setT] = useState(1e9); // animation progress in hops
  const [playing, setPlaying] = useState(false);
  const [bench, setBench] = useState<{ hnsw: Bench; flat: Bench } | null>(null);
  const cvs = useRef<HTMLCanvasElement>(null);
  const qL = useLink("query"), bL = useLink("beam"), tL = useLink("truth"), wL = useLink("work");

  const points = useMemo(() => makePoints(n, 2, seed), [n, seed]);
  const index = useMemo(() => buildHNSW(points, { M, efConstruction: 32, seed: seed + 1, flat, heuristic: !flat }), [points, M, flat, seed]);
  const trace = useMemo(() => searchHNSW(index, q, 1, ef), [index, q, ef]);
  const truth = useMemo(() => bruteForce(points, q, 1)[0], [points, q]);
  const found = trace.ids[0] === truth;
  const counts = layerCounts(index);
  const upperHops = trace.layers.filter((l) => l.layer > 0).reduce((s, l) => s + l.path.length - 1, 0);
  const randomRecall = useMemo(() => {
    const r = rng(seed * 7 + 1);
    let hit = 0;
    for (let i = 0; i < 100; i++) {
      const qq = [r() * 2 - 1, r() * 2 - 1];
      if (searchHNSW(index, qq, 1, ef).ids[0] === bruteForce(points, qq, 1)[0]) hit++;
    }
    return hit;
  }, [index, points, ef, seed]);

  // hop sequence for the replay: every node in order, floor by floor
  const seq = useMemo(() => trace.layers.flatMap((l) => l.path.map((id) => ({ layer: l.layer, id }))), [trace]);
  const total = seq.length;
  useRaf(playing, (dt) => {
    setT((x) => {
      const nx = x + dt * 5;
      if (nx >= total) setPlaying(false);
      return Math.min(nx, total);
    });
  });
  const shownHops = reduced ? total : Math.min(Math.floor(t), total);

  const value = task?.on === "hops" ? upperHops : task?.on === "distances" ? trace.distances : task?.on === "found" ? (found ? 1 : 0) : task?.on === "recall" ? randomRecall : task?.on === "ef" ? ef : task?.on === "M" ? M : counts.length;
  const done = useTask(task, value);

  useEffect(() => {
    announce(`${found ? "Found" : "Missed"} the nearest star with ${trace.distances} distance computations; brute force needs ${n}.`);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [found, index, ef]);

  // speed test, in small slices so the page stays responsive
  useEffect(() => {
    if (view === "graph") return;
    let off = false;
    const timers: ReturnType<typeof setTimeout>[] = [];
    const later = (f: () => void, ms = 30) => timers.push(setTimeout(() => !off && f(), ms));
    later(() => {
      const pts = makePoints(2000, 16, 21, 8);
      const qs = makePoints(60, 16, 77, 8);
      const res: { hnsw: Bench; flat: Bench } = { hnsw: [], flat: [] };
      const efs = [10, 16, 32, 64, 128, 200];
      const ix = buildHNSW(pts, { M: 8, efConstruction: 48, seed: 5 });
      later(() => {
        const fl = buildHNSW(pts, { M: 8, efConstruction: 48, seed: 5, flat: true });
        efs.forEach((e, i) =>
          later(() => {
            const a = benchmark(ix, qs, 10, e), b = benchmark(fl, qs, 10, e);
            res.hnsw.push({ ef: e, recall: a.recall, distances: a.distances });
            res.flat.push({ ef: e, recall: b.recall, distances: b.distances });
            if (i === efs.length - 1) setBench({ hnsw: [...res.hnsw], flat: [...res.flat] });
          }, 20 * (i + 1)),
        );
      });
    }, 400);
    return () => {
      off = true;
      timers.forEach(clearTimeout);
    };
  }, [view]);

  // ---- drawing ----
  const L = counts.length;
  const H = TOP + L * (LH + GAP);
  useEffect(() => {
    const c = cvs.current;
    if (!c) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    c.width = PW * dpr;
    c.height = H * dpr;
    const g = c.getContext("2d");
    if (!g) return;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, PW, H);
    const rgb = (k: keyof typeof th, a = 1) => `rgba(${th[k].join(",")},${a})`;
    const visibleOn = new Map<number, number>(); // layer → hops shown on that layer
    seq.slice(0, shownHops).forEach((s) => visibleOn.set(s.layer, (visibleOn.get(s.layer) ?? 0) + 1));
    for (let l = L - 1; l >= 0; l--) {
      // floor
      const corners = [project(-1, 1, l, L), project(1, 1, l, L), project(1, -1, l, L), project(-1, -1, l, L)];
      g.beginPath();
      corners.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y)));
      g.closePath();
      g.fillStyle = rgb("--muted", 0.07);
      g.fill();
      g.strokeStyle = rgb("--muted", 0.35);
      g.lineWidth = 1;
      g.stroke();
      g.fillStyle = rgb("--muted", 0.9);
      g.font = "11px ui-monospace, monospace";
      g.fillText(l === 0 ? `ground floor · ${counts[0]} stars` : `floor ${l} · ${counts[l]} stars`, corners[0][0], corners[0][1] - 5);
      // edges
      g.lineWidth = 1;
      g.strokeStyle = rgb("--link-1", l === 0 ? 0.13 : 0.35);
      g.beginPath();
      index.links[l].forEach((nb, a) => {
        if (index.level[a] < l) return;
        const [ax, ay] = project(points[a][0], points[a][1], l, L);
        for (const b of nb)
          if (b > a || !index.links[l][b].includes(a)) {
            const [bx, by] = project(points[b][0], points[b][1], l, L);
            g.moveTo(ax, ay);
            g.lineTo(bx, by);
          }
      });
      g.stroke();
      // nodes
      g.fillStyle = rgb("--ink", l === 0 ? 0.55 : 0.85);
      points.forEach((p, i) => {
        if (index.level[i] < l) return;
        const [x, y] = project(p[0], p[1], l, L);
        g.beginPath();
        g.arc(x, y, l === 0 ? 1.6 : 2.6, 0, Math.PI * 2);
        g.fill();
      });
      // query star (projection on every floor)
      const [qx, qy] = project(q[0], q[1], l, L);
      drawStar(g, qx, qy, l === 0 ? 7 : 5, rgb("--accent", l === 0 ? 1 : 0.6), qL.on);
      // search path on this floor
      const layerTrace = trace.layers.find((x) => x.layer === l);
      const k = visibleOn.get(l) ?? 0;
      if (layerTrace && k > 0) {
        const path = layerTrace.path.slice(0, k);
        if (l > 0) {
          g.strokeStyle = rgb("--accent");
          g.lineWidth = 2.5;
          g.beginPath();
          path.forEach((id, i) => {
            const [x, y] = project(points[id][0], points[id][1], l, L);
            if (i) g.lineTo(x, y);
            else g.moveTo(x, y);
          });
          g.stroke();
          path.forEach((id, i) => {
            const [x, y] = project(points[id][0], points[id][1], l, L);
            g.fillStyle = rgb("--accent");
            g.beginPath();
            g.arc(x, y, i === path.length - 1 ? 5 : 3.5, 0, Math.PI * 2);
            g.fill();
          });
        } else {
          g.strokeStyle = rgb("--link-1", bL.on ? 1 : 0.85);
          g.lineWidth = 1.5;
          path.forEach((id) => {
            const [x, y] = project(points[id][0], points[id][1], 0, L);
            g.beginPath();
            g.arc(x, y, 4.5, 0, Math.PI * 2);
            g.stroke();
          });
        }
        // drop line to the floor below from the last node reached
        if (l > 0 && k >= layerTrace.path.length) {
          const id = layerTrace.path[layerTrace.path.length - 1];
          const [x1, y1] = project(points[id][0], points[id][1], l, L);
          const [x2, y2] = project(points[id][0], points[id][1], l - 1, L);
          g.setLineDash([3, 3]);
          g.strokeStyle = rgb("--accent", 0.8);
          g.lineWidth = 1.5;
          g.beginPath();
          g.moveTo(x1, y1);
          g.lineTo(x2, y2);
          g.stroke();
          g.setLineDash([]);
        }
      }
    }
    // truth and result on the ground floor
    const [tx, ty] = project(points[truth][0], points[truth][1], 0, L);
    g.strokeStyle = rgb("--link-2");
    g.lineWidth = tL.on ? 3.5 : 2.5;
    g.beginPath();
    g.arc(tx, ty, 9, 0, Math.PI * 2);
    g.stroke();
    if (shownHops >= total && trace.ids[0] !== undefined) {
      const r = trace.ids[0];
      const [rx, ry] = project(points[r][0], points[r][1], 0, L);
      g.strokeStyle = rgb("--accent");
      g.lineWidth = 2.5;
      g.beginPath();
      g.arc(rx, ry, 6.5, 0, Math.PI * 2);
      g.stroke();
    }
  }, [th, index, points, q, trace, truth, shownHops, total, seq, L, H, counts, qL.on, bL.on, tL.on]);

  // pointer → ground-floor coordinates
  const toPlane = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const c = cvs.current!;
    const box = c.getBoundingClientRect();
    const sx = ((e.clientX - box.left) / box.width) * PW;
    const sy = ((e.clientY - box.top) / box.height) * H;
    // invert project(, L) on the ground floor
    const y0 = TOP + (L - 1) * (LH + GAP);
    const v = Math.max(0, Math.min(1, (sy - y0) / LH));
    const skew = (1 - v) * 50;
    const x = ((sx - 40 - skew) / (PW - 140)) * 2 - 1;
    return [Math.max(-1, Math.min(1, x)), 1 - 2 * v] as [number, number];
  };
  const drag = useRef(false);
  const restart = () => {
    setT(0);
    setPlaying(!reduced);
  };

  const showGraph = view !== "curve";
  const showCurve = view !== "graph";
  // speed-test chart
  const CW = 520, CH = 220, CL = 44, CR = 14, CT = 10, CB = 34;
  const lx = (d: number) => CL + (Math.log10(Math.max(10, d)) - 1) / (Math.log10(3000) - 1) * (CW - CL - CR);
  const ly = (r: number) => CT + (1 - r) * (CH - CT - CB);

  return (
    <Frame
      title={title}
      desc={`HNSW over ${n} stars with ${L} floors (${counts.join(", ")} stars). The query took ${upperHops} hops on the upper floors and ${trace.distances} distance computations; brute force needs ${n}. ${found ? "It found the true nearest star." : "It missed the true nearest star."} Over 100 random queries it finds the nearest star ${randomRecall} times.`}
      controls={
        showGraph ? (
          <>
            <PlayButton playing={playing} onToggle={() => (playing ? setPlaying(false) : restart())} />
            <Button onClick={() => {
              const r = rng(Math.floor(Math.random() * 1e9));
              setQ([r() * 2 - 1, r() * 2 - 1]);
              restart();
            }}>
              ✦ New query
            </Button>
            <Button pressed={flat} onClick={() => (setFlat(!flat), restart())}>
              {flat ? "Flat graph (no floors)" : "Make it flat"}
            </Button>
            <Slider label="M (links)" value={M} min={2} max={12} step={1} onChange={(v) => (setM(v), restart())} />
            <Slider label="efSearch" value={ef} min={1} max={32} step={1} onChange={(v) => (setEf(v), restart())} color="var(--link-1)" />
            <Slider label="Stars" value={n} min={60} max={600} step={20} onChange={(v) => (setN(v), restart())} />
          </>
        ) : undefined
      }
    >
      <TaskBanner task={task} done={done} />
      {showGraph && (
        <>
          <div
            role="group"
            tabIndex={0}
            aria-label="HNSW floors. Click or drag to move the query star; arrow keys move it too."
            className="rounded-xl border border-line bg-bg outline-none focus-visible:ring-2 focus-visible:ring-accent"
            onKeyDown={(e) => {
              const d = { ArrowLeft: [-0.05, 0], ArrowRight: [0.05, 0], ArrowUp: [0, 0.05], ArrowDown: [0, -0.05] }[e.key];
              if (!d) return;
              e.preventDefault();
              setQ(([x, y]) => [Math.max(-1, Math.min(1, x + d[0])), Math.max(-1, Math.min(1, y + d[1]))]);
              setT(1e9);
            }}
          >
            <canvas
              ref={cvs}
              className="block w-full touch-none select-none"
              style={{ aspectRatio: `${PW} / ${H}` }}
              aria-hidden
              onPointerDown={(e) => {
                drag.current = true;
                e.currentTarget.setPointerCapture(e.pointerId);
                setQ(toPlane(e));
                setT(1e9);
              }}
              onPointerMove={(e) => {
                if (!drag.current) return;
                setQ(toPlane(e));
              }}
              onPointerUp={() => {
                drag.current = false;
                restart();
              }}
            />
          </div>
          <div className="mt-3 grid gap-2 text-sm sm:grid-cols-3" {...wL.props}>
            <div className="rounded-lg border border-line p-2">
              <p className="text-xs text-muted">Hops on the floors</p>
              <p className="font-mono text-xs">
                {trace.layers.map((l) => (l.layer > 0 ? `F${l.layer}: ${l.path.length - 1}` : `ground: ${l.path.length} looked at`)).join(" · ")}
              </p>
            </div>
            <div className={`rounded-lg border p-2 ${wL.on ? "border-[var(--link-3)]" : "border-line"}`}>
              <p className="text-xs text-muted">Distance computations</p>
              <p className="font-mono">
                <span className="text-accent">{trace.distances}</span> vs brute force <span style={{ color: "var(--link-2)" }}>{n}</span>
              </p>
              <div className="mt-1 h-2 rounded bg-line/40">
                <div className="h-2 rounded bg-accent" style={{ width: `${Math.min(100, (trace.distances / n) * 100)}%` }} />
              </div>
            </div>
            <div className="rounded-lg border border-line p-2">
              <p className="text-xs text-muted">Did it find the nearest star?</p>
              <p className={`font-mono ${found ? "text-ok" : "text-bad"}`}>{found ? "✓ yes" : "✗ no: stuck in a local minimum"}</p>
              <p className="text-xs text-muted">100 random queries: {randomRecall}% found</p>
            </div>
          </div>
        </>
      )}

      {showCurve && (
        <div className="mt-4" {...wL.props}>
          <p className="mb-1 text-xs text-muted">Speed test: 2,000 random 16-D vectors, 60 queries, recall@10 vs work (efSearch 10 → 200)</p>
          {!bench ? (
            <p className="text-sm text-muted">Building two indexes and measuring…</p>
          ) : (
            <svg viewBox={`0 0 ${CW} ${CH}`} className="w-full" role="img" aria-label={`HNSW recall from ${fmt(bench.hnsw[0].recall * 100, 0)}% at ${fmt(bench.hnsw[0].distances, 0)} distances to ${fmt(bench.hnsw.at(-1)!.recall * 100, 0)}% at ${fmt(bench.hnsw.at(-1)!.distances, 0)}; brute force is 100% at 2000.`}>
              {[0, 0.25, 0.5, 0.75, 1].map((r) => (
                <g key={r}>
                  <line x1={CL} x2={CW - CR} y1={ly(r)} y2={ly(r)} stroke="var(--line)" />
                  <text x={CL - 4} y={ly(r) + 3} fontSize={12} textAnchor="end" fill="var(--muted)">
                    {r * 100}%
                  </text>
                </g>
              ))}
              {[10, 100, 1000].map((d) => (
                <text key={d} x={lx(d)} y={CH - CB + 14} fontSize={12} textAnchor="middle" fill="var(--muted)">
                  {d}
                </text>
              ))}
              <text x={(CL + CW - CR) / 2} y={CH - 4} fontSize={12} textAnchor="middle" fill="var(--muted)">
                distance computations per query (log scale)
              </text>
              <line x1={lx(2000)} x2={lx(2000)} y1={ly(1)} y2={ly(0)} stroke="var(--link-2)" strokeDasharray="4 3" />
              <circle cx={lx(2000)} cy={ly(1)} r={5} fill="var(--link-2)" />
              <text x={lx(2000) - 6} y={ly(1) + 16} fontSize={12} textAnchor="end" fill="var(--link-2)">
                brute force
              </text>
              {(["flat", "hnsw"] as const).map((key) => {
                const col = key === "hnsw" ? "var(--accent)" : "var(--link-4)";
                const b = bench[key];
                return (
                  <g key={key}>
                    <polyline points={b.map((p) => `${lx(p.distances)},${ly(p.recall)}`).join(" ")} fill="none" stroke={col} strokeWidth={2.5} />
                    {b.map((p) => (
                      <g key={p.ef}>
                        <circle cx={lx(p.distances)} cy={ly(p.recall)} r={3.5} fill={col} />
                        {key === "hnsw" && (
                          <text x={lx(p.distances)} y={ly(p.recall) - 7} fontSize={9} textAnchor="middle" fill="var(--muted)">
                            {p.ef}
                          </text>
                        )}
                      </g>
                    ))}
                  </g>
                );
              })}
            </svg>
          )}
          <p className="mt-1 text-xs text-muted">
            <span className="text-accent">HNSW (floors)</span> vs <span style={{ color: "var(--link-4)" }}>one flat floor</span>; numbers = efSearch. Both computed in your browser just now.
          </p>
        </div>
      )}
    </Frame>
  );
}

const PW = 560, LH = 92, GAP = 20, TOP = 18;
/** Ground-plane point (x, y) ∈ [−1, 1]² on floor `layer` of `L` → canvas pixels (top floor drawn first). */
function project(x: number, y: number, layer: number, L: number): [number, number] {
  const row = L - 1 - layer;
  const y0 = TOP + row * (LH + GAP);
  const v = (1 - y) / 2; // 0 top … 1 bottom
  const skew = (1 - v) * 50;
  return [40 + skew + ((x + 1) / 2) * (PW - 140), y0 + v * LH];
}

function drawStar(g: CanvasRenderingContext2D, x: number, y: number, R: number, fill: string, glow: boolean) {
  g.beginPath();
  for (let i = 0; i < 10; i++) {
    const a = -Math.PI / 2 + (i * Math.PI) / 5;
    const d = i % 2 ? R * 0.45 : R;
    if (i) g.lineTo(x + d * Math.cos(a), y + d * Math.sin(a));
    else g.moveTo(x + d * Math.cos(a), y + d * Math.sin(a));
  }
  g.closePath();
  g.fillStyle = fill;
  g.fill();
  if (glow) {
    g.lineWidth = 2;
    g.strokeStyle = fill;
    g.stroke();
  }
}

export const demo: HNSWHopsProps = { n: 240, M: 6, ef: 4 };
