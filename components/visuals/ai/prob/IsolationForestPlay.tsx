"use client";
// @visual view
// @height 820
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, fmt, useRaf } from "../../shared";
import { hexRGB, useCanvasColors } from "./parts";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { makeRng } from "@/lib/math/probability";
import { anomalyScore, isolationCuts, isolationForest, meanPath, normalCloud, type Cut, type Pt } from "@/lib/ml/prob";

export type IsolationForestPlayProps = {
  /** Where the stranger (the draggable red point) starts (default [3, −2]). */
  outlier?: [number, number];
  /** Show the anomaly-score heat map from the start (default false). */
  heat?: boolean;
  /** Show the "bring friends" button that adds a small gang of strangers (masking). Default true. */
  gangToggle?: boolean;
  seed?: number;
  title?: string;
  /** on: "cuts" = chops it took to isolate the current target (NaN until alone); "score" = the stranger's anomaly
   *  score; "path" = the stranger's average path length over the forest. */
  task?: TaskSpec & { on?: "cuts" | "score" | "path" };
};

const VIEW: [number, number, number, number] = [-4, 4, -3, 3];
const W = 480;
const H = 360;
const HX = 64;
const HY = 48;

/**
 * IsolationForestPlay — find the odd one out by chopping. A crowd of points and one stranger (red, draggable).
 * "Chop" draws a random fence (random direction, random position inside the current patch) and keeps the patch the
 * target is in; the counter shows how many chops it takes to fence the target in alone. Strangers take a few chops,
 * crowd members many: that short path is the anomaly signal. Tap any point to make it the target. The heat map is
 * a full isolation forest (100 random trees, 64-point subsamples): orange = isolated fast = anomalous,
 * s = 2^(−E[h]/c(ψ)). "Bring friends" adds a little gang of strangers next to the first, which hides it (masking).
 * Links: "cut" (4 pink, the fences), "path" (3 yellow, chop counter / path length), "score" (5 accent, the
 * stranger and the heat map), "crowd" (1 blue, normal points).
 */
export function IsolationForestPlay({ outlier: o0 = [3, -2], heat: h0 = false, gangToggle = true, seed = 8, title = "Who is the odd one out? Chop and see", task }: IsolationForestPlayProps) {
  const announce = useAnnounce();
  const colors = useCanvasColors();
  const crowd = useMemo(() => normalCloud(makeRng(seed), 60), [seed]);
  const [out, setOut] = useState<Pt>(o0);
  const [gang, setGang] = useState(false);
  const [target, setTarget] = useState(-1); // -1 = the stranger, otherwise crowd index
  const [heat, setHeat] = useState(h0);
  const [shown, setShown] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [round, setRound] = useState(0);
  const [record, setRecord] = useState<{ who: string; cuts: number }[]>([]);
  const [drag, setDrag] = useState(false);
  const lCut = useLink("cut");
  const lPath = useLink("path");
  const lScore = useLink("score");
  const lCrowd = useLink("crowd");
  const canvas = useRef<HTMLCanvasElement>(null);
  const clock = useRef(0);

  const gangPts: Pt[] = useMemo(() => (gang ? [[0.35, 0.25], [-0.3, 0.3], [0.25, -0.35], [-0.25, -0.2], [0.05, 0.45]].map(([dx, dy]) => [out[0] + dx, out[1] + dy] as Pt) : []), [gang, out]);
  const pts: Pt[] = useMemo(() => [...crowd, out, ...gangPts], [crowd, out, gangPts]);
  const OUT = crowd.length;
  const tIdx = target < 0 ? OUT : target;
  const cuts: Cut[] = useMemo(() => isolationCuts(pts, tIdx, makeRng(seed * 31 + round), VIEW), [pts, tIdx, seed, round]);
  const forest = useMemo(() => isolationForest(pts, makeRng(seed + 99), 100, 64), [pts, seed]);
  const score = anomalyScore(forest, out);
  const path = meanPath(forest, out);
  const vis = Math.min(shown, cuts.length);
  const alone = vis >= cuts.length;
  const who = target < 0 ? "stranger" : "crowd member";

  useEffect(() => {
    if (alone && cuts.length && vis > 0) {
      /* eslint-disable-next-line react-hooks/set-state-in-effect -- log the finished chop race once */
      setRecord((r) => [...r.slice(-4), { who, cuts: cuts.length }]);
      announce(`The ${who} is alone after ${cuts.length} chops.`);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [alone]);

  useRaf(playing && !alone, (dt) => {
    clock.current += dt;
    if (clock.current > 0.45) {
      clock.current = 0;
      setShown((s) => s + 1);
    }
  });

  // heat map of the forest's anomaly score
  useEffect(() => {
    const ctx = canvas.current?.getContext("2d");
    if (!ctx) return;
    if (!heat) {
      ctx.clearRect(0, 0, HX, HY);
      return;
    }
    const img = ctx.createImageData(HX, HY);
    const a = hexRGB(colors.surface);
    const b = hexRGB(colors.accent);
    const c1 = hexRGB(colors.l1);
    for (let j = 0; j < HY; j++)
      for (let i = 0; i < HX; i++) {
        const x = VIEW[0] + ((i + 0.5) / HX) * (VIEW[1] - VIEW[0]);
        const y = VIEW[3] - ((j + 0.5) / HY) * (VIEW[3] - VIEW[2]);
        const s = anomalyScore(forest, [x, y]);
        // blue below 0.5 (normal), orange above (anomalous)
        const t = Math.max(-1, Math.min(1, (s - 0.5) / 0.25));
        const col = t > 0 ? b : c1;
        const k = 4 * (j * HX + i);
        for (let c = 0; c < 3; c++) img.data[k + c] = a[c] + (col[c] - a[c]) * Math.abs(t) * 0.42;
        img.data[k + 3] = 255;
      }
    ctx.putImageData(img, 0, 0);
  }, [heat, forest, colors]);

  const value = task?.on === "cuts" ? (alone ? cuts.length : NaN) : task?.on === "score" ? (drag ? NaN : score) : task?.on === "path" ? (drag ? NaN : path) : NaN;
  const done = useTask(task, value);

  const sx = (x: number) => ((x - VIEW[0]) / (VIEW[1] - VIEW[0])) * W;
  const sy = (y: number) => H - ((y - VIEW[2]) / (VIEW[3] - VIEW[2])) * H;
  const toWorld = (e: React.PointerEvent<SVGSVGElement>): Pt => {
    const r = e.currentTarget.getBoundingClientRect();
    return [VIEW[0] + ((e.clientX - r.left) / r.width) * (VIEW[1] - VIEW[0]), VIEW[3] - ((e.clientY - r.top) / r.height) * (VIEW[3] - VIEW[2])];
  };
  const restart = () => {
    setShown(0);
    setRound((r) => r + 1);
  };
  const moveOut = (p: Pt) => {
    setOut([Math.max(-3.9, Math.min(3.9, p[0])), Math.max(-2.9, Math.min(2.9, p[1]))]);
    setShown(0);
  };
  const chop = () => {
    if (alone) restart();
    else setShown(vis + 1);
  };

  // the target's current patch after `vis` cuts
  const patch = (() => {
    const c: [number, number, number, number] = [...VIEW];
    for (let k = 0; k < vis; k++) {
      const q = cuts[k];
      const goLeft = pts[tIdx][q.dim] < q.v;
      c[q.dim === 0 ? (goLeft ? 1 : 0) : goLeft ? 3 : 2] = q.v;
    }
    return c;
  })();

  return (
    <Frame
      title={title}
      desc={`Target: the ${who}. ${vis} chops so far, ${alone ? "it is alone" : `${cuts[vis - 1]?.left ?? pts.length} points share its patch`}. Stranger at (${fmt(out[0], 1)}, ${fmt(out[1], 1)}) has anomaly score ${fmt(score)} and average path ${fmt(path, 1)}.`}
      controls={
        <>
          <Button onClick={chop}>{alone ? "↺ chop again" : "chop ▸"}</Button>
          <PlayButton playing={playing} onToggle={() => { if (alone) restart(); setPlaying(!playing); }} />
          <Button pressed={target < 0} onClick={() => { setTarget(-1); setShown(0); }}>target: the stranger</Button>
          <Button pressed={target >= 0} onClick={() => { setTarget(1); setShown(0); }}>target: a crowd member</Button>
          <Button pressed={heat} onClick={() => setHeat(!heat)}>{heat ? "✓ forest score map" : "show forest score map"}</Button>
          {gangToggle && <Button pressed={gang} onClick={() => { setGang(!gang); setShown(0); announce(!gang ? "Five friends joined the stranger. It is harder to isolate now." : "The friends left."); }}>{gang ? "✓ stranger brought friends" : "stranger brings friends"}</Button>}
          <p className="w-full font-mono text-sm tabular-nums" aria-live="off">
            <span {...lPath.props} style={{ color: "var(--link-3)", fontWeight: lPath.on ? 700 : undefined }}>chops: {vis}{alone ? " · alone!" : ""}</span>
            <span {...lScore.props} style={{ color: "var(--accent)", fontWeight: lScore.on ? 700 : undefined }}> · stranger score s = {fmt(score)} (avg path {fmt(path, 1)})</span>
            {record.length > 0 && <span className="text-muted"> · recent: {record.map((r) => `${r.who === "stranger" ? "★" : "●"}${r.cuts}`).join(" ")}</span>}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="relative w-full max-w-2xl select-none" style={{ aspectRatio: `${W} / ${H}` }}>
        <canvas ref={canvas} width={HX} height={HY} aria-hidden className="absolute inset-0 h-full w-full rounded-lg" {...lScore.props} />
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="absolute inset-0 h-full w-full"
          role="group"
          aria-label="Playground of points. The red stranger can be dragged or moved with arrow keys; tap a crowd point to target it."
          onPointerMove={(e) => drag && moveOut(toWorld(e))}
          onPointerUp={() => setDrag(false)}
          onPointerLeave={() => setDrag(false)}
        >
          <rect x={0.5} y={0.5} width={W - 1} height={H - 1} rx={8} fill="none" stroke="var(--line)" />
          {/* the target's current patch */}
          {vis > 0 && <rect x={sx(patch[0])} y={sy(patch[3])} width={sx(patch[1]) - sx(patch[0])} height={sy(patch[2]) - sy(patch[3])} fill="var(--link-3)" fillOpacity={0.1} stroke="var(--link-3)" strokeWidth={lPath.on ? 3 : 1.5} />}
          {/* fences */}
          <g {...lCut.props}>
            {cuts.slice(0, vis).map((q, k) => {
              const [a, b, c, d] = q.cell;
              const fresh = k === vis - 1;
              return q.dim === 0 ? (
                <line key={k} x1={sx(q.v)} x2={sx(q.v)} y1={sy(d)} y2={sy(c)} stroke="var(--link-4)" strokeWidth={fresh ? 4 : lCut.on ? 3 : 2} />
              ) : (
                <line key={k} x1={sx(a)} x2={sx(b)} y1={sy(q.v)} y2={sy(q.v)} stroke="var(--link-4)" strokeWidth={fresh ? 4 : lCut.on ? 3 : 2} />
              );
            })}
          </g>
          {/* crowd */}
          <g {...lCrowd.props}>
            {crowd.map((p, i) => (
              <circle key={i} cx={sx(p[0])} cy={sy(p[1])} r={target === i ? 9 : 6} fill="var(--link-1)" stroke={target === i ? "var(--link-3)" : "none"} strokeWidth={3} className="cursor-pointer" onClick={() => { setTarget(i); setShown(0); }} />
            ))}
          </g>
          {gangPts.map((p, i) => (
            <circle key={`g${i}`} cx={sx(p[0])} cy={sy(p[1])} r={5.5} fill="var(--bad)" fillOpacity={0.75} />
          ))}
          <g {...lScore.props}>
            <circle
              cx={sx(out[0])}
              cy={sy(out[1])}
              r={11}
              fill="var(--bad)"
              stroke={target < 0 ? "var(--link-3)" : "var(--ink)"}
              strokeWidth={3}
              role="button"
              tabIndex={0}
              aria-label={`Stranger at ${fmt(out[0], 1)}, ${fmt(out[1], 1)}. Drag or use arrow keys to move.`}
              className="cursor-grab touch-none outline-none"
              onPointerDown={(e) => { (e.currentTarget as Element).setPointerCapture?.(e.pointerId); setDrag(true); setTarget(-1); }}
              onKeyDown={(e) => {
                const d: Record<string, Pt> = { ArrowLeft: [-0.2, 0], ArrowRight: [0.2, 0], ArrowUp: [0, 0.2], ArrowDown: [0, -0.2] };
                if (d[e.key]) {
                  e.preventDefault();
                  moveOut([out[0] + d[e.key][0], out[1] + d[e.key][1]]);
                }
              }}
            />
            <text x={sx(out[0])} y={sy(out[1]) - 17} textAnchor="middle" fontSize={19} fill="var(--ink)" fontWeight={700}>s = {fmt(score)}</text>
          </g>
        </svg>
      </div>
    </Frame>
  );
}

export const demo: IsolationForestPlayProps = { heat: true };
