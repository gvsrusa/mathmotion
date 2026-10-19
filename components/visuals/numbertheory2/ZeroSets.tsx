"use client";
// @visual view
// @height 600
import { useMemo, useState } from "react";
import { Frame, Slider, Button, fmt } from "../shared";
import { Grid, scale } from "../limits/plot";
import { Handle, Choice } from "./svgkit";
import { useExprFns2 } from "@/lib/math/useExpr2";
import { intersections, marchingSquares, polyDegree, type F2 } from "@/lib/math/algebraicgeo";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

type Param = { name: string; min: number; max: number; value: number; step?: number };
type Preset = { label: string; curves: string[]; params?: Param[] };

export type ZeroSetsProps = {
  /** One to three polynomials in x, y (mathjs syntax); each curve is { f = 0 }. */
  curves?: string[];
  /** Slider parameters used inside the expressions. */
  params?: Param[];
  /** [xmin, xmax, ymin, ymax], default [−3, 3, −3, 3]. */
  view?: [number, number, number, number];
  /** Example buttons that replace curves + params (e.g. a gallery of conics and cubics). */
  presets?: Preset[];
  /** Shade the sign of the first polynomial (+ / −) so the curve shows as the border. */
  shade?: boolean;
  /** Link ids for the curves (colour slots 1, 2, 3 in order); default ["f", "g", "h"]. Intersections: "meet" (slot 5). */
  links?: string[];
  title?: string;
  /** on: "meet" real intersection points of curves 1 & 2 in view (default) | "probe" |f₁(probe)| | "bezout" deg f·deg g | a parameter name. */
  task?: TaskSpec & { on?: string };
};

const COLORS = ["var(--link-1)", "var(--link-2)", "var(--link-3)"];
const VW = 400;
const VH = 400;
const N = 90;

/**
 * Curves as zero sets: each polynomial f(x, y) is drawn as { f = 0 } by marching squares (the grid
 * cells where f changes sign). Optional shading shows where f > 0 and f < 0. With two curves the
 * real intersection points are found (Newton's method) and compared with Bézout's bound deg f · deg g
 * (degrees found numerically). A probe point reads off f there. Sliders change parameters live.
 * Links: curve ids (default "f" slot 1, "g" slot 2, "h" slot 3), "meet" (slot 5, intersection dots).
 */
export function ZeroSets({ curves: c0 = ["x^2 + y^2 - 4"], params: p0 = [], view = [-3, 3, -3, 3], presets, shade = true, links = ["f", "g", "h"], title, task }: ZeroSetsProps) {
  // if the starting curves are one of the presets, select that preset (no duplicate "start" button)
  const startPreset = presets ? presets.findIndex((p) => p.curves.join("|") === c0.join("|")) : -1;
  const [preset, setPreset] = useState(startPreset);
  const curves = preset >= 0 && presets ? presets[preset].curves : c0;
  const params = preset >= 0 && presets ? (presets[preset].params ?? []) : p0;
  const [vals, setVals] = useState<Record<string, number>>(() => Object.fromEntries([...p0, ...(presets ?? []).flatMap((p) => p.params ?? [])].map((p) => [p.name, p.value])));
  const [probe, setProbe] = useState<[number, number]>([1, 1]);
  const [showShade, setShowShade] = useState(shade);
  const announce = useAnnounce();
  const scope = Object.fromEntries(params.map((p) => [p.name, vals[p.name] ?? p.value]));
  const fns = useExprFns2(curves, ["x", "y"], scope);
  const box = { x: [view[0], view[1]] as [number, number], y: [view[2], view[3]] as [number, number] };
  const s = scale(box, VW, VH);
  const V = { xmin: view[0], xmax: view[1], ymin: view[2], ymax: view[3] };
  const L = [useLink(links[0]), useLink(links[1]), useLink(links[2])];
  const Lm = useLink("meet");

  const geo = useMemo(() => {
    if (!fns || fns.some((f) => !f)) return null;
    const fs = fns as F2[];
    const paths = fs.map((f) =>
      marchingSquares(f, V, N)
        .map(([a, b, c, d]) => `M${s.sx(a).toFixed(1)},${s.sy(b).toFixed(1)}L${s.sx(c).toFixed(1)},${s.sy(d).toFixed(1)}`)
        .join(""),
    );
    const degs = fs.map((f) => polyDegree(f));
    const meet = fs.length >= 2 ? intersections(fs[0], fs[1], V, 70) : [];
    const cells: { x: number; y: number; pos: boolean }[] = [];
    if (fs[0]) {
      const M = 30;
      const dx = (V.xmax - V.xmin) / M;
      const dy = (V.ymax - V.ymin) / M;
      for (let j = 0; j < M; j++) for (let i = 0; i < M; i++) cells.push({ x: i, y: j, pos: fs[0](V.xmin + (i + 0.5) * dx, V.ymin + (j + 0.5) * dy) > 0 });
    }
    return { fs, paths, degs, meet, cells };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [fns, view[0], view[1], view[2], view[3]]);

  const bad = fns ? fns.findIndex((f) => !f) : -1;
  const fProbe = geo ? geo.fs[0](probe[0], probe[1]) : NaN;
  const bez = geo && geo.degs[0] !== null && geo.degs[1] !== null && geo.degs[1] !== undefined ? geo.degs[0]! * geo.degs[1]! : NaN;
  const nMeet = geo?.meet.length ?? 0;
  const value = task?.on === "probe" ? Math.abs(fProbe) : task?.on === "bezout" ? bez : task?.on && task.on !== "meet" ? (vals[task.on] ?? NaN) : nMeet;
  const done = useTask(task, value);
  const step = (view[1] - view[0]) / 60;
  const clampP = (p: [number, number]): [number, number] => [Math.max(view[0], Math.min(view[1], p[0])), Math.max(view[2], Math.min(view[3], p[1]))];

  return (
    <Frame
      title={title ?? "Curves cut out by equations"}
      desc={`Zero sets of ${curves.join(" and ")}.${curves.length > 1 ? ` ${nMeet} real intersection points in view; Bézout bound ${Number.isFinite(bez) ? bez : "unknown"}.` : ""} Probe at (${fmt(probe[0])}, ${fmt(probe[1])}), f = ${fmt(fProbe)}.`}
      controls={
        <>
          {presets && (
            <Choice
              label="example"
              value={preset}
              options={[...(startPreset >= 0 ? [] : [{ id: -1, label: "start" }]), ...presets.map((p, i) => ({ id: i, label: p.label }))]}
              onChange={(i) => {
                setPreset(i);
                announce(i >= 0 ? `Example ${presets[i].label}: ${presets[i].curves.join(", ")}` : "Starting curves");
              }}
            />
          )}
          {params.map((p) => (
            <Slider key={p.name} label={p.name} value={vals[p.name] ?? p.value} min={p.min} max={p.max} step={p.step ?? 0.05} onChange={(v) => setVals((o) => ({ ...o, [p.name]: v }))} format={(v) => fmt(v)} />
          ))}
          <Button pressed={showShade} onClick={() => setShowShade((v) => !v)}>
            ± signs
          </Button>
          <div className="w-full space-y-1 font-mono text-sm">
            {curves.map((c, i) => (
              <p key={i} style={{ color: COLORS[i] }}>
                {c} = 0 {geo && geo.degs[i] !== null ? <span className="text-muted">· degree {geo.degs[i]}</span> : null}
              </p>
            ))}
            {curves.length > 1 && geo && (
              <p>
                <span className="text-accent">{nMeet} real meeting point{nMeet === 1 ? "" : "s"}</span> in view
                {Number.isFinite(bez) && <span className="text-muted"> · Bézout: at most {geo.degs[0]}·{geo.degs[1]} = {bez}</span>}
              </p>
            )}
            <p className="text-muted">
              probe ({fmt(probe[0])}, {fmt(probe[1])}): f = <span className={Math.abs(fProbe) < 0.05 ? "text-accent" : ""}>{fmt(fProbe)}</span>
              {Number.isFinite(fProbe) && (Math.abs(fProbe) < 0.05 ? " — on the curve" : fProbe > 0 ? " > 0" : " < 0")}
            </p>
          </div>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {bad >= 0 && <p className="text-bad">Could not read {curves[bad]}</p>}
      <svg viewBox={`0 0 ${VW} ${VH}`} className="mx-auto w-full max-w-md touch-none select-none" role="group" aria-label="Plane with the zero sets">
        {geo && showShade &&
          geo.cells.map((c) => (
            <rect
              key={`${c.x}-${c.y}`}
              x={(c.x * VW) / 30}
              y={VH - ((c.y + 1) * VH) / 30}
              width={VW / 30 + 0.5}
              height={VH / 30 + 0.5}
              fill={c.pos ? "var(--link-4)" : "var(--link-1)"}
              fillOpacity={0.16}
            />
          ))}
        <Grid s={s} />
        {geo?.paths.map((d, i) => (
          <path key={i} d={d} fill="none" stroke={COLORS[i]} strokeWidth={L[i].on ? 5 : 3} strokeLinecap="round" {...L[i].props} />
        ))}
        {geo?.meet.map(([x, y], i) => (
          <circle key={i} cx={s.sx(x)} cy={s.sy(y)} r={Lm.on ? 8 : 6} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} {...Lm.props} />
        ))}
        {showShade && (
          <g aria-hidden fontSize={14} className="font-mono">
            <text x={VW - 8} y={22} textAnchor="end" fill="var(--muted)">
              shade: <tspan fill="var(--link-4)">f &gt; 0</tspan> <tspan fill="var(--link-1)">f &lt; 0</tspan>
            </text>
          </g>
        )}
        <Handle
          x={s.sx(probe[0])}
          y={s.sy(probe[1])}
          color="var(--ink)"
          label="Probe point (arrow keys move it)"
          valueNow={fProbe}
          valueText={`probe at ${fmt(probe[0])}, ${fmt(probe[1])}; f = ${fmt(fProbe)}`}
          VW={VW}
          VH={VH}
          r={7}
          onDrag={([px, py]) => setProbe(clampP([box.x[0] + (px / VW) * (box.x[1] - box.x[0]), box.y[0] + ((VH - py) / VH) * (box.y[1] - box.y[0])]))}
          onKey={([dx, dy], big) => setProbe((p) => clampP([p[0] + dx * step * (big ? 5 : 1), p[1] + dy * step * (big ? 5 : 1)]))}
        />
      </svg>
    </Frame>
  );
}

export const demo: ZeroSetsProps = {
  curves: ["x^2 + y^2 - r^2", "y - m*x - 0.5"],
  params: [
    { name: "r", min: 0.2, max: 2.8, value: 2 },
    { name: "m", min: -3, max: 3, value: 0.5 },
  ],
};
