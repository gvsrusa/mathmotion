"use client";
// @visual view
// @height 880
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { makeRng } from "@/lib/ml/nn";
import { assign, badInit, bestInertia, dist2, inertia, kmeansPP, makeClusters, randomInit, update, CLUSTER_LABELS, type ClusterSet, type P2 } from "@/lib/ml/cluster";
import { CLASS_NAMES, Heatmap, PX, PY, Pills, classColor, fromPX, fromPY } from "../aiKit";
import { Axes, Stat, lin, polyPts } from "./parts";

type Init = "random" | "plusplus" | "bad";

export type KMeansTeamsProps = {
  /** dataset: blobs | four | uneven | stretched | moons | rings | bridge | density (default "blobs") */
  preset?: ClusterSet;
  presets?: ClusterSet[];
  n?: number;
  seed?: number;
  /** number of teams k (1–5, default 3) */
  k?: number;
  /** how the captains start: "random" data points (default), "plusplus" (k-means++), "bad" (two captains in one group, one between two groups) */
  init?: Init;
  /** show the elbow chart (default true) */
  elbow?: boolean;
  /** start with the points already assigned (default false: the first press is "pick teams") */
  assigned?: boolean;
  title?: string;
  /**
   * Visual exercise. `on`: "inertia" (current within-team sum of squares), "iterations" (update steps done),
   * "k", "converged" (1 when an assign step changes nobody's team, else 0), "points".
   */
  task?: TaskSpec & { on?: "inertia" | "iterations" | "k" | "converged" | "points" };
};

const G = 60;

function startCents(pts: P2[], k: number, init: Init, seed: number): P2[] {
  const rng = makeRng(seed);
  if (init === "plusplus") return kmeansPP(pts, k, rng);
  if (init === "random") return randomInit(pts, k, rng);
  return badInit(pts, k, seed);
}

/**
 * KMeansTeams — k-means as picking teams in the playground. Coloured captains stand on the field; press
 * "1 · Pick teams" and every kid joins the nearest captain (spokes show who picked whom, the field is shaded by
 * whose patch it is); press "2 · Captains move" and each captain walks to the middle of their team (a dotted trail
 * shows the path). Repeat, or Play, until nobody switches teams. Drag a captain anywhere (keyboard: Tab to a
 * captain, arrows move it), click the field to add a kid, change k, or pick a "bad start" to watch k-means get stuck.
 * The elbow chart shows the best score found for each k.
 * Links: "mu" (5 accent, the captains / centroids), "x" (2 green, the kids / points), "dist" (3 yellow, the spokes),
 * "J" (4 pink, the score Σ‖x − μ‖²).
 */
export function KMeansTeams({ preset = "blobs", presets = [], n = 90, seed = 2, k: k0 = 3, init: init0 = "random", elbow = true, assigned = false, title = "Picking teams in the playground", task }: KMeansTeamsProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [name, setName] = useState(preset);
  const [pts, setPts] = useState<P2[]>(() => makeClusters(preset, n, seed));
  const [k, setK] = useState(Math.max(1, Math.min(5, k0)));
  const [init, setInit] = useState<Init>(init0);
  const [restart, setRestart] = useState(0);
  const [cents, setCents] = useState<P2[]>(() => startCents(makeClusters(preset, n, seed), Math.max(1, Math.min(5, k0)), init0, seed));
  const [labels, setLabels] = useState<number[] | null>(() => (assigned ? assign(makeClusters(preset, n, seed), cents) : null));
  const [trail, setTrail] = useState<P2[][]>(() => cents.map((c) => [c]));
  const [iters, setIters] = useState(0);
  const [converged, setConverged] = useState(false);
  const [history, setHistory] = useState<number[]>([]);
  const [anim, setAnim] = useState<{ from: P2[]; to: P2[]; t: number } | null>(null);
  const [playing, setPlaying] = useState(false);
  const [phase, setPhase] = useState<"assign" | "update">(assigned ? "update" : "assign");
  const [drag, setDrag] = useState<number | null>(null);
  const tick = useRef(0);
  const svg = useRef<SVGSVGElement>(null);

  const reset = (p = pts, kk = k, ini = init, r = restart) => {
    const c = startCents(p, kk, ini, seed + r * 17);
    setCents(c);
    setLabels(null);
    setTrail(c.map((q) => [q]));
    setIters(0);
    setConverged(false);
    setHistory([]);
    setAnim(null);
    setPlaying(false);
    setPhase("assign");
  };

  const shown = anim ? anim.from.map((a, i) => ({ x: a.x + (anim.to[i].x - a.x) * ease(anim.t), y: a.y + (anim.to[i].y - a.y) * ease(anim.t) })) : cents;
  const J = labels ? inertia(pts, labels, cents) : NaN;

  const doAssign = () => {
    const next = assign(pts, cents);
    const changed = labels ? next.filter((v, i) => v !== labels[i]).length : pts.length;
    setLabels(next);
    setPhase("update");
    const j = inertia(pts, next, cents);
    setHistory((h) => [...h, j]);
    if (labels && changed === 0) {
      setConverged(true);
      setPlaying(false);
      announce(`Nobody switched teams: k-means has converged after ${iters} moves. Score ${fmt(j, 3)}.`);
    } else announce(`${changed} kid${changed === 1 ? "" : "s"} picked a team. Score ${fmt(j, 3)}.`);
    return changed;
  };
  const doUpdate = () => {
    if (!labels) return doAssign();
    const next = update(pts, labels, cents);
    setTrail((t) => t.map((tr, i) => [...tr, next[i]]));
    if (!reduced) setAnim({ from: cents, to: next, t: 0 });
    setCents(next);
    setPhase("assign");
    setIters((v) => v + 1);
    setHistory((h) => [...h, inertia(pts, labels, next)]);
    announce(`Captains walked to the middle of their teams. Score ${fmt(inertia(pts, labels, next), 3)}.`);
  };
  // alternate assign / update while playing
  const nextIsAssign = !labels || phase === "assign";
  useRaf(playing || !!anim, (dt) => {
    if (anim) {
      const t = Math.min(1, anim.t + dt / 0.55);
      setAnim(t >= 1 ? null : { ...anim, t });
      return;
    }
    tick.current += dt;
    if (tick.current > 0.45) {
      tick.current = 0;
      if (converged) setPlaying(false);
      else if (nextIsAssign) doAssign();
      else doUpdate();
    }
  });

  // Voronoi patches of the (displayed) captains
  const patches = useMemo(() => {
    const g = new Float32Array(G * G);
    for (let j = 0; j < G; j++)
      for (let i = 0; i < G; i++) {
        const p = { x: -1 + (2 * (i + 0.5)) / G, y: 1 - (2 * (j + 0.5)) / G };
        let b = 0;
        shown.forEach((c, q) => {
          if (dist2(p, c) < dist2(p, shown[b])) b = q;
        });
        g[j * G + i] = b + 0.62;
      }
    return g;
  }, [shown]);
  const elbowData = useMemo(() => (elbow ? [1, 2, 3, 4, 5].map((kk) => bestInertia(pts, kk, 4, seed)) : []), [pts, elbow, seed]);

  const tv: Record<string, number> = { inertia: J, iterations: iters, k, converged: converged ? 1 : 0, points: pts.length };
  const done = useTask(task, tv[task?.on ?? "inertia"]);
  const lMu = useLink("mu");
  const lX = useLink("x");
  const lD = useLink("dist");
  const lJ = useLink("J");

  const toPlane = (e: React.PointerEvent): P2 => {
    const r = svg.current!.getBoundingClientRect();
    const c = (v: number) => Math.max(-1, Math.min(1, v));
    return { x: c(fromPX(((e.clientX - r.left) / r.width) * 400)), y: c(fromPY(((e.clientY - r.top) / r.height) * 400)) };
  };
  const moveCaptain = (i: number, p: P2) => {
    setAnim(null);
    setCents((c) => c.map((q, j) => (j === i ? p : q)));
    setTrail((t) => t.map((tr, j) => (j === i ? [p] : tr)));
    setConverged(false);
    setPhase("assign");
  };

  const desc = `${pts.length} kids, ${k} captains. ${labels ? `Team sizes ${Array.from({ length: k }, (_, c) => labels.filter((l) => l === c).length).join(", ")}. Score (sum of squared distances to captains) ${fmt(J, 3)}.` : "No teams picked yet."} ${iters} moves so far${converged ? ", converged" : ""}.`;

  return (
    <Frame
      title={title}
      desc={desc}
      controls={
        <>
          <Slider label="teams k" value={k} min={1} max={5} onChange={(v) => { setK(v); reset(pts, v); }} color="var(--accent)" />
          <Pills label="Captains start" value={init} options={[{ v: "random", label: "random kids" }, { v: "plusplus", label: "k-means++" }, { v: "bad", label: "bad start" }]} onChange={(v) => { setInit(v); reset(pts, k, v); }} />
          {presets.length > 0 && (
            <Pills
              label="Playground"
              value={name}
              options={presets.map((v) => ({ v, label: CLUSTER_LABELS[v] }))}
              onChange={(v) => {
                setName(v);
                const p = makeClusters(v, n, seed);
                setPts(p);
                reset(p);
              }}
            />
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <Button onClick={doAssign}>1 · Pick teams</Button>
        <Button onClick={doUpdate}>2 · Captains move</Button>
        {!reduced && <PlayButton playing={playing} onToggle={() => { if (converged) reset(); setPlaying((p) => !p); }} />}
        <Button onClick={() => { const r = restart + 1; setRestart(r); reset(pts, k, init, r); }}>🎲 New start</Button>
        {converged && <span className="rounded-md border border-ok px-2 py-1 text-sm text-ok">✓ nobody switched: done!</span>}
      </div>
      <div className="grid gap-4 md:grid-cols-[minmax(0,1fr)_14rem]">
        <div className="relative aspect-square w-full overflow-hidden rounded-xl border border-line bg-surface-2">
          <Heatmap grid={patches} n={G} mode="multiclass" strength={0.32} className="absolute inset-0 h-full w-full" />
          <svg
            ref={svg}
            viewBox="0 0 400 400"
            className="absolute inset-0 h-full w-full cursor-crosshair touch-none select-none"
            role="group"
            aria-label={`Playground with ${pts.length} kids and ${k} captains. Click empty ground to add a kid; Tab to a captain and use the arrow keys to move it.`}
            onPointerDown={(e) => {
              if (drag !== null) return;
              const p = toPlane(e);
              setPts((v) => [...v, p]);
              setLabels((l) => (l ? [...l, assign([p], cents)[0]] : l));
              setConverged(false);
              announce(`A new kid joined at ${fmt(p.x)}, ${fmt(p.y)}.`);
            }}
            onPointerMove={(e) => drag !== null && moveCaptain(drag, toPlane(e))}
            onPointerUp={() => setDrag(null)}
          >
            {labels && (
              <g {...lD.props} opacity={lD.on ? 0.95 : 0.45}>
                {pts.map((p, i) => (
                  <line key={i} x1={PX(p.x)} y1={PY(p.y)} x2={PX(shown[labels[i]].x)} y2={PY(shown[labels[i]].y)} stroke={lD.on ? "var(--link-3)" : classColor(labels[i])} strokeWidth={lD.on ? 1.6 : 1} />
                ))}
              </g>
            )}
            {pts.map((p, i) => (
              <circle key={i} cx={PX(p.x)} cy={PY(p.y)} r={5} fill={labels ? classColor(labels[i]) : "var(--muted)"} stroke={lX.on ? "var(--link-2)" : "var(--surface)"} strokeWidth={lX.on ? 2.5 : 1} />
            ))}
            {trail.map((tr, i) =>
              tr.length > 1 ? <polyline key={`tr${i}`} points={tr.map((c) => `${PX(c.x)},${PY(c.y)}`).join(" ")} fill="none" stroke={classColor(i)} strokeWidth={2} strokeDasharray="2 4" /> : null,
            )}
            {shown.map((c, i) => (
              <g
                key={`c${i}`}
                role="slider"
                tabIndex={0}
                aria-label={`Captain ${i + 1} (${CLASS_NAMES[i]})`}
                aria-valuenow={Math.round(c.x * 100)}
                aria-valuemin={-100}
                aria-valuemax={100}
                aria-valuetext={`at ${fmt(c.x)}, ${fmt(c.y)}`}
                className="cursor-grab outline-none [&:focus-visible>circle:first-of-type]:stroke-[var(--ink)]"
                onPointerDown={(e) => {
                  e.stopPropagation();
                  setDrag(i);
                  svg.current!.setPointerCapture(e.pointerId);
                }}
                onKeyDown={(e) => {
                  const s = e.shiftKey ? 0.2 : 0.05;
                  const d: Record<string, [number, number]> = { ArrowLeft: [-s, 0], ArrowRight: [s, 0], ArrowUp: [0, s], ArrowDown: [0, -s] };
                  if (!d[e.key]) return;
                  e.preventDefault();
                  moveCaptain(i, { x: Math.max(-1, Math.min(1, c.x + d[e.key][0])), y: Math.max(-1, Math.min(1, c.y + d[e.key][1])) });
                }}
              >
                <circle cx={PX(c.x)} cy={PY(c.y)} r={lMu.on ? 19 : 16} fill={classColor(i)} stroke="var(--surface)" strokeWidth={3} {...lMu.props} />
                <circle cx={PX(c.x)} cy={PY(c.y)} r={22} fill="none" stroke={lMu.on ? "var(--accent)" : "var(--ink)"} strokeWidth={lMu.on ? 3 : 1.5} strokeDasharray={lMu.on ? undefined : "3 3"} />
                {/* a tiny captain: head + raised arms */}
                <circle cx={PX(c.x)} cy={PY(c.y) - 6} r={3.2} fill="var(--surface)" />
                <path d={`M${PX(c.x)},${PY(c.y) - 3}v9m0,-6l-6,-5m6,5l6,-5m-6,6l-4,6m4,-6l4,6`} stroke="var(--surface)" strokeWidth={2} strokeLinecap="round" fill="none" />
              </g>
            ))}
          </svg>
        </div>
        <div className="space-y-3">
          <div className="grid grid-cols-2 gap-2 md:grid-cols-1">
            <Stat label="score J" value={labels ? fmt(J, 3) : "–"} color="var(--link-4)" note={<span {...lJ.props}>{lJ.on ? "Σ ‖x − μ‖²" : "smaller = tighter teams"}</span>} />
            <Stat label="moves" value={iters} note={converged ? "converged" : labels ? "keep going" : "pick teams first"} />
          </div>
          {history.length > 1 && (
            <svg viewBox="0 0 220 90" className="mx-auto w-full max-w-xs" role="img" aria-label={`Score after each step: ${history.map((v) => fmt(v, 2)).join(", ")}`}>
              <text x={4} y={11} fontSize={10} fill="var(--muted)">score after each step (never goes up)</text>
              <polyline
                points={polyPts(history.map((_, i) => i), history, lin(0, Math.max(1, history.length - 1), 8, 212), lin(0, Math.max(...history) * 1.05, 84, 18))}
                fill="none"
                stroke="var(--link-4)"
                strokeWidth={2}
              />
            </svg>
          )}
          {elbow && (
            <svg viewBox="0 0 220 150" className="mx-auto w-full max-w-xs" role="img" aria-label={`Elbow chart: best score for k = 1 to 5: ${elbowData.map((v) => fmt(v, 2)).join(", ")}`}>
              <Axes sx={lin(1, 5, 34, 212)} sy={lin(0, elbowData[0] * 1.05, 122, 14)} xTicks={[1, 2, 3, 4, 5]} yTicks={[0, +(elbowData[0] / 2).toFixed(1), +elbowData[0].toFixed(1)]} xLabel="k" yLabel="best score" fmtX={(v) => String(v)} />
              <polyline points={polyPts([1, 2, 3, 4, 5], elbowData, lin(1, 5, 34, 212), lin(0, elbowData[0] * 1.05, 122, 14))} fill="none" stroke="var(--muted)" strokeWidth={2} />
              <circle cx={lin(1, 5, 34, 212)(k)} cy={lin(0, elbowData[0] * 1.05, 122, 14)(elbowData[k - 1])} r={5} fill="var(--accent)" />
            </svg>
          )}
        </div>
      </div>
    </Frame>
  );
}

const ease = (t: number) => (t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2);

export const demo: KMeansTeamsProps = { preset: "blobs", presets: ["blobs", "four", "uneven", "moons"], k: 3 };
