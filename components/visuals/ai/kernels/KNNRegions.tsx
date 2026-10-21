"use client";
// @visual view
// @height 820
import { useMemo, useState } from "react";
import { Button, Frame, Slider, fmt } from "../../shared";
import { Mascot } from "../../Mascot";
import { useLink } from "@/components/lesson/LessonContext";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useAnnounce } from "@/components/ui/Providers";
import { makeDataset, makeRng, type DatasetName, type Pt } from "@/lib/ml/nn";
import { knnLooCurve, knnQuery, knnRegionGrid, type Metric } from "@/lib/ml/kernels";
import { CLASS_NAMES, Heatmap, PX, PY, PlaneGrid, PlanePoints, Pills, classColor, contourPath, type EditMode } from "../aiKit";
import { Readout, clamp } from "./parts";

export type KNNRegionsProps = {
  /** neighbours k (default 5) */
  k?: number;
  /** distance l2 | l1 | linf (default "l2") and whether to show the switch (default true) */
  metric?: Metric;
  metrics?: boolean;
  /** dataset preset (default "moons"), explicit points, size, noise, seed, classes (2–3 for blobs) */
  preset?: DatasetName;
  points?: Pt[];
  n?: number;
  noise?: number;
  seed?: number;
  classes?: number;
  /** starting probe position */
  probe?: [number, number];
  /** show the leave-one-out error chart (default true) */
  curve?: boolean;
  title?: string;
  /** on: "k", "loo" (leave-one-out accuracy at the current k), "points", "share" (probe's vote share for orange), "pred" (probe's class) */
  task?: TaskSpec & { on?: "k" | "loo" | "points" | "share" | "pred" };
};

const N = 60;

/** Metric ball of radius r around (x, y) as an SVG path in the 0–400 plane box. */
function ballPath(m: Metric, x: number, y: number, r: number) {
  const cx = PX(x);
  const cy = PY(y);
  const R = r * 200;
  if (m === "l1") return `M${cx},${cy - R}L${cx + R},${cy}L${cx},${cy + R}L${cx - R},${cy}Z`;
  if (m === "linf") return `M${cx - R},${cy - R}h${2 * R}v${2 * R}h${-2 * R}Z`;
  return `M${cx - R},${cy}a${R},${R} 0 1 0 ${2 * R},0a${R},${R} 0 1 0 ${-2 * R},0`;
}

/**
 * KNNRegions — "ask your k closest neighbours". The plane is painted by the k-NN vote at every spot (60×60
 * grid, recomputed live), with the crisp boundary. Drag the white probe star: spokes run to its k nearest
 * points, the yellow metric ball (circle for L2, diamond for L1, square for L∞) reaches the k-th one, and the
 * vote bars show the poll. Slide k: k = 1 paints a jagged island around every point (memorising), large k
 * blurs everything to the majority. "Shuffle labels" flips 15% of the labels to show noise. The mini chart
 * is the leave-one-out error for every k (the U-shaped curve), with the current k marked.
 * Points: drag, add (+ class) and erase as in Dataset2D. Links: "k" (3 yellow, ball and spokes),
 * "votes" (2 green, vote bars), "dist" (4 pink, metric switch), "boundary" (5 accent).
 */
export function KNNRegions({
  k: k0 = 5, metric: m0 = "l2", metrics = true, preset = "moons", points: given, n = 80, noise = 0.25, seed = 3, classes = 2, probe: p0 = [0.15, 0.1], curve = true, title = "Ask the neighbours", task,
}: KNNRegionsProps) {
  const announce = useAnnounce();
  const initial = useMemo(() => given ?? makeDataset(preset, n, noise, seed, classes), [given, preset, n, noise, seed, classes]);
  const K = Math.max(2, classes, ...initial.map((p) => p.label + 1));
  const [pts, setPts] = useState<Pt[]>(initial);
  const [k, setK] = useState(k0);
  const [metric, setMetric] = useState<Metric>(m0);
  const [probe, setProbe] = useState<[number, number]>(p0);
  const [tool, setTool] = useState<EditMode>("move");
  const [cls, setCls] = useState(1);
  const [dragging, setDragging] = useState(false);
  const kMax = Math.max(1, Math.min(pts.length, 41));
  const kk = Math.min(k, kMax);
  const grid = useMemo(() => knnRegionGrid(pts, N, kk, metric, K), [pts, kk, metric, K]);
  const boundary = useMemo(() => (K === 2 ? contourPath(grid, N, 0.5) : ""), [grid, K]);
  const loo = useMemo(() => (curve ? knnLooCurve(pts, Math.min(kMax, 31), metric, K) : []), [pts, kMax, metric, K, curve]);
  const q = knnQuery(pts, probe[0], probe[1], kk, metric, K);
  const looNow = loo[kk - 1];
  const bestK = loo.length ? loo.indexOf(Math.min(...loo)) + 1 : kk;
  const share = q.idx.length ? q.votes[1] / q.idx.length : 0;
  const value = task?.on === "k" ? kk : task?.on === "loo" ? 1 - (looNow ?? 1) : task?.on === "points" ? pts.length : task?.on === "pred" ? q.pred : share;
  const done = useTask(task, value);
  const lK = useLink("k");
  const lV = useLink("votes");
  const lD = useLink("dist");
  const lB = useLink("boundary");

  const moveProbe = (x: number, y: number) => setProbe([clamp(x, -1, 1), clamp(y, -1, 1)]);
  const probeEvent = (e: React.PointerEvent<SVGElement>) => {
    const svg = (e.currentTarget as SVGElement).ownerSVGElement ?? (e.currentTarget as SVGSVGElement);
    const r = svg.getBoundingClientRect();
    moveProbe(((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2);
  };
  const shuffle = () => {
    const r = makeRng(Date.now() % 100000);
    setPts((p) => p.map((pt) => (r() < 0.15 ? { ...pt, label: (pt.label + 1 + Math.floor(r() * (K - 1))) % K } : pt)));
    announce("Flipped about 15% of the labels: noisy data.");
  };

  const dot =
    kk === 1
      ? { pose: "oops" as const, say: "k = 1: every point gets its own island. Perfect on the training dots, jumpy everywhere else." }
      : kk >= Math.min(pts.length, 35)
        ? { pose: "oops" as const, say: "So many neighbours vote that the biggest team wins almost everywhere. Too blurry!" }
        : curve && Math.abs(kk - bestK) <= 2
          ? { pose: "cheer" as const, say: `k = ${kk} is near the bottom of the error curve: smooth, but still follows the shape.` }
          : { pose: "point" as const, say: `The probe asks its ${kk} nearest neighbours: ${q.votes.map((v, c) => `${v} ${CLASS_NAMES[c]}`).join(", ")}. Majority wins.` };

  const desc = `k-nearest neighbours with k = ${kk}, ${metric === "l2" ? "straight-line" : metric === "l1" ? "city-block" : "max-coordinate"} distance. Probe at ${fmt(probe[0])}, ${fmt(probe[1])} votes ${q.votes.join(" to ")} and predicts ${CLASS_NAMES[q.pred]}. Leave-one-out error ${looNow !== undefined ? Math.round(looNow * 100) + "%" : "n/a"}.`;

  const W = 300;
  const Hc = 110;
  const cx = (i: number) => 26 + (i / Math.max(1, loo.length - 1)) * (W - 36);
  const maxE = Math.max(0.05, ...loo);
  const cy = (e: number) => Hc - 22 - (e / maxE) * (Hc - 36);

  return (
    <Frame
      title={title}
      desc={desc}
      controls={
        <>
          <span {...lK.props} className="contents">
            <Slider label="k" value={kk} min={1} max={kMax} step={1} onChange={(v) => { setK(v); }} format={(v) => String(v)} color="var(--link-3)" />
          </span>
          {metrics && (
            <span {...lD.props} className="contents">
              <Pills
                label="Distance"
                value={metric}
                options={[
                  { v: "l2", label: "Straight ◯" },
                  { v: "l1", label: "City-block ◇" },
                  { v: "linf", label: "Max □" },
                ]}
                onChange={setMetric}
              />
            </span>
          )}
          <Pills
            label="Points"
            value={tool === "add" ? `add${cls}` : tool}
            options={[
              { v: "move", label: "Drag" },
              ...Array.from({ length: K }, (_, c) => ({ v: `add${c}`, label: `+ ${CLASS_NAMES[c]}` })),
              { v: "erase", label: "Erase" },
            ]}
            onChange={(v) => {
              if (v.startsWith("add")) {
                setTool("add");
                setCls(Number(v.slice(3)));
              } else setTool(v as EditMode);
            }}
          />
          <Button onClick={shuffle}>Shuffle 15% of labels</Button>
          <Button onClick={() => setPts(initial)}>Reset</Button>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-[1.4fr_1fr]">
        <div className="relative mx-auto aspect-square w-full max-w-[440px] overflow-hidden rounded-lg border border-line">
          <Heatmap grid={grid} n={N} mode={K === 2 ? "binary" : "multiclass"} strength={0.5} className="absolute inset-0 h-full w-full" />
          <PlanePoints points={pts} editable mode={tool} activeClass={cls} classes={K} onClass={setCls} onChange={setPts} label="Training points for k-NN" r={6.5}>
            <PlaneGrid ticks={false} />
            {boundary && <path d={boundary} stroke="var(--accent)" strokeWidth={lB.on ? 5 : 2.5} fill="none" opacity={0.9} {...lB.props} />}
          </PlanePoints>
          {/* probe layer above the points */}
          <svg viewBox="0 0 400 400" className="pointer-events-none absolute inset-0 h-full w-full" role="group" aria-label="Probe">
            <path d={ballPath(metric, probe[0], probe[1], q.radius)} fill="var(--link-3)" fillOpacity={0.08} stroke="var(--link-3)" strokeWidth={lK.on ? 4 : 2} strokeDasharray="6 4" />
            {q.idx.map((i) => (
              <g key={i}>
                <line x1={PX(probe[0])} y1={PY(probe[1])} x2={PX(pts[i].x)} y2={PY(pts[i].y)} stroke="var(--link-3)" strokeWidth={lK.on ? 3 : 1.6} />
                <circle cx={PX(pts[i].x)} cy={PY(pts[i].y)} r={10} fill="none" stroke="var(--link-3)" strokeWidth={2} />
              </g>
            ))}
            <g
              className="pointer-events-auto cursor-grab touch-none outline-none [&:focus-visible>path]:stroke-[var(--link-3)]"
              role="slider"
              tabIndex={0}
              aria-label="Probe position (arrow keys move it)"
              aria-valuemin={-1}
              aria-valuemax={1}
              aria-valuenow={Number(probe[0].toFixed(2))}
              aria-valuetext={`probe at ${fmt(probe[0])}, ${fmt(probe[1])}; predicts ${CLASS_NAMES[q.pred]}`}
              onPointerDown={(e) => {
                setDragging(true);
                (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
              }}
              onPointerMove={(e) => dragging && probeEvent(e)}
              onPointerUp={() => {
                setDragging(false);
                announce(`Probe predicts ${CLASS_NAMES[q.pred]}: ${q.votes.join(" to ")}.`);
              }}
              onKeyDown={(e) => {
                const s = e.shiftKey ? 0.2 : 0.05;
                const d: Record<string, [number, number]> = { ArrowLeft: [-s, 0], ArrowRight: [s, 0], ArrowUp: [0, s], ArrowDown: [0, -s] };
                if (d[e.key]) {
                  e.preventDefault();
                  moveProbe(probe[0] + d[e.key][0], probe[1] + d[e.key][1]);
                }
              }}
            >
              <circle cx={PX(probe[0])} cy={PY(probe[1])} r={22} fill="transparent" />
              <path
                d={`M${PX(probe[0])},${PY(probe[1]) - 15}l4.4,9 9.9,1.4 -7.2,7 1.7,9.9 -8.8,-4.7 -8.8,4.7 1.7,-9.9 -7.2,-7 9.9,-1.4z`}
                fill={classColor(q.pred)}
                stroke="var(--ink)"
                strokeWidth={2.5}
              />
            </g>
          </svg>
        </div>
        <div className="flex flex-col gap-3">
          <div {...lV.props} className="rounded-lg border px-2 py-2" style={{ borderColor: lV.on ? "var(--link-2)" : "var(--line)" }}>
            <div className="mb-1 text-[11px] uppercase tracking-wider text-muted">the probe&apos;s poll (k = {kk})</div>
            {q.votes.map((v, c) => (
              <div key={c} className="mb-1 flex items-center gap-2 text-sm">
                <span className="w-14 shrink-0" style={{ color: classColor(c) }}>
                  {CLASS_NAMES[c]}
                </span>
                <div className="h-4 min-w-0 flex-1 rounded bg-[var(--line)]">
                  <div className="h-4 rounded transition-[width] duration-200" style={{ width: `${(100 * v) / Math.max(1, kk)}%`, background: classColor(c) }} />
                </div>
                <span className="w-8 text-right font-mono tabular-nums">{v}</span>
              </div>
            ))}
            <div className="text-sm">
              → predicts <b style={{ color: classColor(q.pred) }}>{CLASS_NAMES[q.pred]}</b>
            </div>
          </div>
          {curve && loo.length > 1 && (
            <div className="rounded-lg border border-line p-1.5">
              <div className="px-1 text-[11px] uppercase tracking-wider text-muted">leave-one-out error vs k</div>
              <svg viewBox={`0 0 ${W} ${Hc}`} className="w-full" role="img" aria-label={`Leave-one-out error is lowest at k = ${bestK}; at k = ${kk} it is ${Math.round((looNow ?? 0) * 100)}%.`}>
                <line x1={26} x2={W - 10} y1={Hc - 22} y2={Hc - 22} stroke="var(--muted)" />
                <polyline points={loo.map((e, i) => `${cx(i)},${cy(e)}`).join(" ")} fill="none" stroke="var(--ink)" strokeWidth={2} />
                {kk <= loo.length && <circle cx={cx(kk - 1)} cy={cy(loo[kk - 1])} r={6} fill="var(--link-3)" stroke="var(--surface)" strokeWidth={2} />}
                <circle cx={cx(bestK - 1)} cy={cy(loo[bestK - 1])} r={3} fill="var(--ok)" />
                {[1, Math.ceil(loo.length / 2), loo.length].map((v) => (
                  <text key={v} x={cx(v - 1)} y={Hc - 8} textAnchor="middle" fontSize={11} fill="var(--muted)">
                    {v}
                  </text>
                ))}
                <text x={22} y={cy(maxE) + 4} textAnchor="end" fontSize={10} fill="var(--muted)">
                  {Math.round(maxE * 100)}%
                </text>
              </svg>
            </div>
          )}
          {curve && <div className="grid grid-cols-2 gap-1.5 text-sm">
            <Readout label="LOO accuracy" value={looNow !== undefined ? `${Math.round((1 - looNow) * 100)}%` : "—"} color="var(--ink)" />
            <Readout label="best k (LOO)" value={String(bestK)} color="var(--ok)" />
          </div>}
        </div>
      </div>
      <div className="mt-2">
        <Mascot pose={dot.pose} say={dot.say} size={48} />
      </div>
    </Frame>
  );
}

export const demo: KNNRegionsProps = { k: 5 };
