"use client";
// @visual view
// @height 920
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { agglomerate, cutAt, dbscan, dendroLayout, makeClusters, CLUSTER_LABELS, type ClusterSet, type Linkage } from "@/lib/ml/cluster";
import { PX, PY, Pills, classColor } from "../aiKit";
import { Stat } from "./parts";

type Mode = "tree" | "dbscan";

export type DendrogramCutProps = {
  /** dataset: blobs | four | uneven | stretched | moons | rings | bridge | density (default "blobs") */
  preset?: ClusterSet;
  presets?: ClusterSet[];
  n?: number;
  seed?: number;
  /** linkage: single | complete | average | ward (default "average") */
  linkage?: Linkage;
  /** "tree" (dendrogram + cut, default) or "dbscan" (ε-bubbles); `modes` lists the modes offered (default both) */
  mode?: Mode;
  modes?: Mode[];
  /** starting cut height as a fraction of the tallest merge (default 0.55) */
  cut?: number;
  /** DBSCAN radius ε (default 0.2) and minPts (default 4, counting the dot itself) */
  eps?: number;
  minPts?: number;
  title?: string;
  /**
   * Visual exercise. `on`: "clusters" (groups of ≥ 2 in tree mode; DBSCAN clusters in dbscan mode), "height" (cut
   * height), "eps", "noise" (DBSCAN noise dots), "merges" (merges below the cut).
   */
  task?: TaskSpec & { on?: "clusters" | "height" | "eps" | "noise" | "merges" };
};

const W = 360;
const DH = 200;

/**
 * DendrogramCut — two ways to cluster without choosing k first. Tree mode: agglomerative clustering joins the two
 * closest groups again and again; the dendrogram records each merge at its height. Drag the orange cut line (or use
 * ↑/↓ on it, or Play to raise it from the floor) and every branch under the cut becomes one colour on the plane, with
 * lines showing which groups were joined. Switch linkage (single / complete / average / Ward) to see "closest" redefined;
 * single linkage chains across the Bridge. DBSCAN mode: a bubble of radius ε around every dot; a dot with ≥ minPts dots
 * in its bubble is a core dot, bubbles of touching core dots fuse into a cluster, and lonely dots are noise (×).
 * Links: "cut" (5 accent, the cut line), "merge" (3 yellow, merge lines), "eps" (1 blue, the ε bubbles),
 * "core" (2 green, core dots), "noise" (4 pink, noise dots).
 */
export function DendrogramCut({
  preset = "blobs", presets = [], n = 36, seed = 2, linkage: l0 = "average", mode: m0 = "tree", modes = ["tree", "dbscan"], cut = 0.55, eps: e0 = 0.2, minPts: p0 = 4,
  title = "Grow a family tree, then cut it", task,
}: DendrogramCutProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [name, setName] = useState(preset);
  const [link, setLink] = useState<Linkage>(l0);
  const [mode, setMode] = useState<Mode>(m0);
  const [eps, setEps] = useState(e0);
  const [minPts, setMinPts] = useState(p0);
  const pts = useMemo(() => makeClusters(name, n, seed), [name, n, seed]);
  const merges = useMemo(() => agglomerate(pts, link), [pts, link]);
  const top = merges[merges.length - 1]?.h ?? 1;
  const [frac, setFrac] = useState(cut);
  const [playing, setPlaying] = useState(false);
  const dsvg = useRef<SVGSVGElement>(null);
  const [drag, setDrag] = useState(false);

  const h = frac * top * 1.05;
  const labels = useMemo(() => cutAt(merges, pts.length, h), [merges, pts.length, h]);
  const sizes = useMemo(() => {
    const s = new Map<number, number>();
    labels.forEach((l) => s.set(l, (s.get(l) ?? 0) + 1));
    return s;
  }, [labels]);
  // colour index per cluster: groups of size ≥ 2 get colours in order; singletons stay grey
  const colourOf = useMemo(() => {
    const m = new Map<number, number>();
    labels.forEach((l) => {
      if ((sizes.get(l) ?? 0) >= 2 && !m.has(l)) m.set(l, m.size);
    });
    return m;
  }, [labels, sizes]);
  const col = (l: number) => (colourOf.has(l) ? classColor(colourOf.get(l)!) : "var(--muted)");
  const groups = colourOf.size;
  const applied = merges.filter((m) => m.h <= h).length;

  // members of each node id → centroid, for merge lines on the plane
  const centroids = useMemo(() => {
    const sum: { x: number; y: number; c: number }[] = pts.map((p) => ({ x: p.x, y: p.y, c: 1 }));
    merges.forEach((m) => sum.push({ x: sum[m.a].x + sum[m.b].x, y: sum[m.a].y + sum[m.b].y, c: sum[m.a].c + sum[m.b].c }));
    return sum.map((s) => ({ x: s.x / s.c, y: s.y / s.c }));
  }, [pts, merges]);
  const layout = useMemo(() => dendroLayout(merges, pts.length), [merges, pts.length]);
  const db = useMemo(() => dbscan(pts, eps, minPts), [pts, eps, minPts]);
  const dbClusters = db.labels.length ? Math.max(-1, ...db.labels) + 1 : 0;
  const noise = db.labels.filter((l) => l < 0).length;

  useRaf(playing, (dt) => {
    const f = frac + dt * 0.12;
    if (f >= 1) {
      setFrac(1);
      setPlaying(false);
    } else setFrac(f);
  });

  const tv: Record<string, number> = { clusters: mode === "tree" ? groups : dbClusters, height: h, eps, noise, merges: applied };
  const done = useTask(task, tv[task?.on ?? "clusters"]);
  const lCut = useLink("cut");
  const lMerge = useLink("merge");
  const lEps = useLink("eps");
  const lCore = useLink("core");
  const lNoise = useLink("noise");

  // dendrogram geometry
  const N = pts.length;
  const dx = (i: number) => 14 + (i * (W - 28)) / Math.max(1, N - 1);
  const dy = (v: number) => DH - 16 - (v / (top * 1.05)) * (DH - 30);
  const nodeH = (id: number) => (id < N ? 0 : merges[id - N].h);
  const setFromY = (clientY: number) => {
    const r = dsvg.current!.getBoundingClientRect();
    const v = ((clientY - r.top) / r.height) * DH;
    const hh = ((DH - 16 - v) / (DH - 30)) * top * 1.05;
    setFrac(Math.max(0, Math.min(1, hh / (top * 1.05))));
  };

  const desc =
    mode === "tree"
      ? `${link} linkage on ${N} dots. Cut at height ${fmt(h, 3)}: ${groups} groups of two or more and ${[...sizes.values()].filter((s) => s === 1).length} dots still alone; ${applied} of ${N - 1} merges below the cut.`
      : `DBSCAN with ε = ${fmt(eps)} and minPts = ${minPts}: ${dbClusters} clusters, ${db.core.filter(Boolean).length} core dots, ${noise} noise dots.`;

  return (
    <Frame
      title={title}
      desc={desc}
      controls={
        <>
          {modes.length > 1 && <Pills label="Method" value={mode} options={modes.map((v) => ({ v, label: v === "tree" ? "family tree" : "DBSCAN bubbles" }))} onChange={(v) => { setMode(v); setPlaying(false); }} />}
          {mode === "tree" && <Pills label="Linkage" value={link} options={(["single", "complete", "average", "ward"] as const).map((v) => ({ v, label: v === "ward" ? "Ward" : v }))} onChange={(v) => { setLink(v); announce(`${v} linkage`); }} />}
          {mode === "dbscan" && (
            <>
              <Slider label="ε (bubble size)" value={eps} min={0.03} max={0.5} step={0.01} onChange={setEps} format={(v) => fmt(v)} color="var(--link-1)" />
              <Slider label="minPts" value={minPts} min={1} max={10} onChange={setMinPts} color="var(--link-2)" />
            </>
          )}
          {presets.length > 0 && <Pills label="Data" value={name} options={presets.map((v) => ({ v, label: CLUSTER_LABELS[v] }))} onChange={setName} />}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {mode === "tree" && (
        <div className="mb-3 flex flex-wrap items-center gap-2">
          {!reduced && <PlayButton playing={playing} onToggle={() => { if (frac >= 1) setFrac(0); setPlaying((p) => !p); }} />}
          <Button onClick={() => setFrac(0)}>Cut at the floor</Button>
          <span className="font-mono text-sm tabular-nums text-muted">
            cut height <span style={{ color: "var(--accent)" }}>{fmt(h, 3)}</span> · groups <span className="text-ink">{groups}</span>
          </span>
        </div>
      )}
      <div className="grid gap-4 md:grid-cols-2">
        <div className="relative aspect-square w-full overflow-hidden rounded-xl border border-line bg-surface-2">
          <svg viewBox="0 0 400 400" className="absolute inset-0 h-full w-full" role="img" aria-label={desc}>
            <path d="M200,0V400M0,200H400" stroke="var(--ink)" strokeOpacity={0.1} />
            {mode === "tree" && (
              <g {...lMerge.props}>
                {merges.slice(0, applied).map((m, i) => (
                  <line key={i} x1={PX(centroids[m.a].x)} y1={PY(centroids[m.a].y)} x2={PX(centroids[m.b].x)} y2={PY(centroids[m.b].y)} stroke={lMerge.on ? "var(--link-3)" : col(labels[nodeLeaf(m.a, merges, N)])} strokeWidth={lMerge.on ? 2.5 : 1.6} strokeOpacity={0.75} />
                ))}
              </g>
            )}
            {mode === "dbscan" && (
              <g {...lEps.props}>
                {pts.map((p, i) => (
                  <circle key={`e${i}`} cx={PX(p.x)} cy={PY(p.y)} r={eps * 200} fill={db.labels[i] >= 0 ? classColor(db.labels[i]) : "var(--muted)"} fillOpacity={lEps.on ? 0.16 : 0.08} stroke={lEps.on ? "var(--link-1)" : "none"} strokeOpacity={0.5} />
                ))}
              </g>
            )}
            {pts.map((p, i) => {
              if (mode === "tree") return <circle key={i} cx={PX(p.x)} cy={PY(p.y)} r={6} fill={col(labels[i])} stroke="var(--surface)" strokeWidth={1.2} />;
              const l = db.labels[i];
              if (l < 0)
                return (
                  <path key={i} d={`M${PX(p.x) - 5},${PY(p.y) - 5}l10,10m0,-10l-10,10`} stroke={lNoise.on ? "var(--link-4)" : "var(--muted)"} strokeWidth={lNoise.on ? 3.5 : 2.2} {...lNoise.props} />
                );
              return db.core[i] ? (
                <circle key={i} cx={PX(p.x)} cy={PY(p.y)} r={6} fill={classColor(l)} stroke={lCore.on ? "var(--link-2)" : "var(--surface)"} strokeWidth={lCore.on ? 3 : 1.2} {...lCore.props} />
              ) : (
                <circle key={i} cx={PX(p.x)} cy={PY(p.y)} r={5} fill="var(--surface)" stroke={classColor(l)} strokeWidth={2.5} />
              );
            })}
          </svg>
        </div>
        <div>
          {mode === "tree" ? (
            <svg
              ref={dsvg}
              viewBox={`0 0 ${W} ${DH}`}
              className="w-full touch-none select-none"
              role="group"
              aria-label="Dendrogram: each merge is drawn at its height. The orange cut line is a slider."
              onPointerMove={(e) => drag && setFromY(e.clientY)}
              onPointerUp={() => setDrag(false)}
            >
              <text x={6} y={12} fontSize={10} fill="var(--muted)">merge height ↑</text>
              {merges.map((m, i) => {
                const id = N + i;
                const xa = dx(layout.x[m.a]);
                const xb = dx(layout.x[m.b]);
                const below = m.h <= h;
                const c = below ? col(labels[nodeLeaf(m.a, merges, N)]) : "var(--muted)";
                return <path key={id} d={`M${xa},${dy(nodeH(m.a))}V${dy(m.h)}H${xb}V${dy(nodeH(m.b))}`} fill="none" stroke={c} strokeWidth={below ? 2 : 1.2} strokeOpacity={below ? 1 : 0.6} />;
              })}
              {layout.order.map((leaf) => (
                <circle key={leaf} cx={dx(layout.x[leaf])} cy={dy(0) + 5} r={3} fill={col(labels[leaf])} />
              ))}
              <g
                role="slider"
                tabIndex={0}
                aria-label="Cut height"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={Math.round(frac * 100)}
                aria-valuetext={`height ${fmt(h, 3)}, ${groups} groups`}
                className="cursor-ns-resize outline-none [&:focus-visible>line:last-child]:stroke-[var(--ink)]"
                onPointerDown={(e) => {
                  setDrag(true);
                  dsvg.current!.setPointerCapture(e.pointerId);
                }}
                onKeyDown={(e) => {
                  const s = e.shiftKey ? 0.1 : 0.02;
                  if (e.key === "ArrowUp" || e.key === "ArrowRight") setFrac((f) => Math.min(1, f + s));
                  else if (e.key === "ArrowDown" || e.key === "ArrowLeft") setFrac((f) => Math.max(0, f - s));
                  else return;
                  e.preventDefault();
                }}
                {...lCut.props}
              >
                <line x1={0} x2={W} y1={dy(h)} y2={dy(h)} stroke="transparent" strokeWidth={22} />
                <line x1={4} x2={W - 4} y1={dy(h)} y2={dy(h)} stroke="var(--accent)" strokeWidth={lCut.on ? 5 : 3} strokeDasharray="10 5" />
              </g>
              <text x={W - 6} y={dy(h) - 6} fontSize={11} textAnchor="end" fill="var(--accent)">✂ cut</text>
            </svg>
          ) : (
            <div className="rounded-lg border border-line p-3 text-sm text-muted">
              <p>
                <span style={{ color: "var(--link-1)" }}>Bubble radius ε</span> = {fmt(eps)}. A dot with at least <span style={{ color: "var(--link-2)" }}>{minPts}</span> dots in its bubble (itself included) is a <b className="text-ink">core</b> dot (filled).
                Hollow dots are <b className="text-ink">border</b> dots: inside a core dot’s bubble but not core themselves. × marks <b className="text-ink">noise</b>.
              </p>
            </div>
          )}
          <div className="mt-3 grid grid-cols-2 gap-2">
            {mode === "tree" ? (
              <>
                <Stat label="groups (2+ dots)" value={groups} color="var(--accent)" />
                <Stat label="still alone" value={[...sizes.values()].filter((s) => s === 1).length} />
                <Stat label="merges below cut" value={`${applied}/${N - 1}`} color="var(--link-3)" />
                <Stat label="linkage" value={link} />
              </>
            ) : (
              <>
                <Stat label="clusters" value={dbClusters} color="var(--accent)" />
                <Stat label="core dots" value={db.core.filter(Boolean).length} color="var(--link-2)" />
                <Stat label="noise" value={noise} color="var(--link-4)" />
                <Stat label={<span className="normal-case">bubble ε</span>} value={fmt(eps)} color="var(--link-1)" />
              </>
            )}
          </div>
        </div>
      </div>
    </Frame>
  );
}

/** Any leaf under node `id` (its cluster label at a cut below the node's height equals the node's). */
function nodeLeaf(id: number, merges: { a: number }[], N: number): number {
  let x = id;
  while (x >= N) x = merges[x - N].a;
  return x;
}

export const demo: DendrogramCutProps = { preset: "blobs", presets: ["blobs", "bridge", "moons", "density"] };
