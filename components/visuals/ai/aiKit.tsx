"use client";
// Shared pieces for the AI kits (not a visual: no `// @visual` line).
// - class colours (CSS vars + RGB for canvas), the [−1, 1]² plane mapping
// - Heatmap: an n×n prediction grid painted on a small canvas and smoothly upscaled by CSS
// - PlanePoints: labelled points over the plane, draggable / addable / removable, keyboard cursor
// - Spark: a tiny loss line chart (TrainingCurve uses the full CurveChart)
import { useEffect, useRef, useState } from "react";
import { useThemeRGB, type RGB, type ThemeRGB } from "@/components/visuals/chaos/fractalCanvas";
import { useAnnounce } from "@/components/ui/Providers";
import type { Pt } from "@/lib/ml/nn";
import { fmt } from "../shared";

export { useThemeRGB };
export type { RGB, ThemeRGB };

/** Class k → CSS colour variable. 0 blue, 1 accent orange, 2 green, 3 pink, 4 yellow (link slots 1, 5, 2, 4, 3). */
export const CLASS_VARS = ["--link-1", "--accent", "--link-2", "--link-4", "--link-3"] as const;
export const CLASS_LINK_SLOT = [1, 5, 2, 4, 3];
export const classColor = (k: number) => `var(${CLASS_VARS[((k % 5) + 5) % 5]})`;
export const CLASS_NAMES = ["blue", "orange", "green", "pink", "yellow"];
const classRGB = (rgb: ThemeRGB, k: number): RGB => rgb[CLASS_VARS[((k % 5) + 5) % 5]];

/** Plane [−1, 1]² → SVG units [0, 400] (y up). */
export const PX = (x: number) => (x + 1) * 200;
export const PY = (y: number) => (1 - y) * 200;
export const fromPX = (u: number) => u / 200 - 1;
export const fromPY = (v: number) => 1 - v / 200;

const mixc = (a: RGB, b: RGB, t: number): RGB => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

export type HeatMode = "binary" | "multiclass" | "regression" | "activation";

/**
 * Paint a prediction grid into RGBA pixels.
 * binary: p ∈ [0,1] → blue (class 0) … surface … orange (class 1), saturation grows with confidence |p − ½|.
 * multiclass: value = class + confidence (see lib/ml/nn gridEval). regression / activation: value in ≈[−1, 1],
 * negative blue, positive orange (activation maps use the same diverging scale as Playground neurons).
 */
export function paintGrid(px: Uint8ClampedArray, grid: ArrayLike<number>, mode: HeatMode, rgb: ThemeRGB, strength = 0.45) {
  const bg = rgb["--surface"];
  const c0 = classRGB(rgb, 0);
  const c1 = classRGB(rgb, 1);
  for (let k = 0; k < grid.length; k++) {
    const v = grid[k];
    let c: RGB;
    if (mode === "binary") {
      const t = Math.max(0, Math.min(1, v));
      c = mixc(bg, t >= 0.5 ? c1 : c0, Math.min(1, Math.abs(t - 0.5) * 2) * strength);
    } else if (mode === "multiclass") {
      const cls = Math.floor(v);
      const conf = v - cls;
      c = mixc(bg, classRGB(rgb, cls), Math.max(0, Math.min(1, (conf - 0.3) / 0.7)) * strength);
    } else {
      const t = Math.max(-1, Math.min(1, Number.isFinite(v) ? v : 0));
      c = mixc(bg, t >= 0 ? c1 : c0, Math.abs(t) * strength);
    }
    px[4 * k] = c[0];
    px[4 * k + 1] = c[1];
    px[4 * k + 2] = c[2];
    px[4 * k + 3] = 255;
  }
}

/** n×n grid (row-major, top row first) drawn on an n×n canvas; CSS scales it smoothly to the box. */
export function Heatmap({ grid, n, mode, className, strength }: { grid: ArrayLike<number> | null; n: number; mode: HeatMode; className?: string; strength?: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const rgb = useThemeRGB();
  useEffect(() => {
    const cv = ref.current;
    const ctx = cv?.getContext("2d");
    if (!cv || !ctx || !n) return;
    const img = ctx.createImageData(n, n);
    if (grid && grid.length === n * n) paintGrid(img.data, grid, mode, rgb, strength);
    else paintGrid(img.data, new Float32Array(n * n).fill(mode === "binary" ? 0.5 : 0), mode, rgb, strength);
    ctx.putImageData(img, 0, 0);
  }, [grid, n, mode, rgb, strength]);
  return <canvas ref={ref} width={Math.max(1, n)} height={Math.max(1, n)} aria-hidden className={className} style={{ imageRendering: "auto" }} />;
}

/** Faint grid lines + axes for the plane (SVG, in the 0–400 box). */
export function PlaneGrid({ ticks = true }: { ticks?: boolean }) {
  return (
    <g aria-hidden>
      {ticks && [-0.5, 0.5].map((t) => <path key={t} d={`M${PX(t)},0V400M0,${PY(t)}H400`} stroke="var(--ink)" strokeOpacity={0.08} />)}
      <path d="M200,0V400M0,200H400" stroke="var(--ink)" strokeOpacity={0.18} />
    </g>
  );
}

export type EditMode = "add" | "erase" | "move";

/**
 * Labelled points over the plane. Pointer: drag a point to move it; click empty space to add a point of
 * `activeClass` (mode "add") or remove the nearest point (mode "erase"). Keyboard (the group is one Tab stop):
 * arrows move a cursor (Shift = big steps), Enter/Space adds (or erases), G grabs/drops the nearest point so
 * it follows the cursor, Delete removes the nearest point, number keys 1–5 pick the class.
 * `test` points draw hollow (not editable). Renders an <svg> that fills its (square) parent.
 */
export function PlanePoints({
  points, test = [], editable = false, mode = "add", activeClass = 0, classes = 2, onChange, onClass, label = "Data points", regression = false, children, r = 7,
}: {
  points: Pt[];
  test?: Pt[];
  editable?: boolean;
  mode?: EditMode;
  activeClass?: number;
  classes?: number;
  onChange?: (pts: Pt[]) => void;
  onClass?: (k: number) => void;
  label?: string;
  /** colour points by value (label ∈ [−1,1]) instead of class */
  regression?: boolean;
  children?: React.ReactNode;
  r?: number;
}) {
  const announce = useAnnounce();
  const svg = useRef<SVGSVGElement>(null);
  const [drag, setDrag] = useState<number | null>(null);
  const [cursor, setCursor] = useState<[number, number] | null>(null);
  const [grab, setGrab] = useState<number | null>(null);
  const colour = (p: Pt) => (regression ? (p.label >= 0 ? "var(--accent)" : "var(--link-1)") : classColor(p.label));
  const nearest = (x: number, y: number, max = 0.12) => {
    let best = -1;
    let d = max;
    points.forEach((p, i) => {
      const e = Math.hypot(p.x - x, p.y - y);
      if (e < d) {
        d = e;
        best = i;
      }
    });
    return best;
  };
  const toPlane = (e: React.PointerEvent): [number, number] => {
    const rc = svg.current!.getBoundingClientRect();
    const cl = (v: number) => Math.max(-1, Math.min(1, v));
    return [cl(((e.clientX - rc.left) / rc.width) * 2 - 1), cl(1 - ((e.clientY - rc.top) / rc.height) * 2)];
  };
  const add = (x: number, y: number) => {
    onChange?.([...points, { x, y, label: regression ? 0 : activeClass }]);
    announce(`Added a ${CLASS_NAMES[activeClass]} point at ${fmt(x)}, ${fmt(y)}. ${points.length + 1} points.`);
  };
  const remove = (i: number) => {
    if (i < 0) return;
    onChange?.(points.filter((_, j) => j !== i));
    announce(`Removed a point. ${points.length - 1} left.`);
  };
  const onDown = (e: React.PointerEvent) => {
    if (!editable) return;
    const [x, y] = toPlane(e);
    const i = nearest(x, y, 0.07);
    if (mode === "erase") return remove(nearest(x, y));
    if (i >= 0) {
      setDrag(i);
      svg.current!.setPointerCapture(e.pointerId);
    } else if (mode === "add") add(x, y);
  };
  const onMove = (e: React.PointerEvent) => {
    if (drag === null) return;
    const [x, y] = toPlane(e);
    onChange?.(points.map((p, j) => (j === drag ? { ...p, x, y } : p)));
  };
  const onKey = (e: React.KeyboardEvent) => {
    if (!editable) return;
    const c = cursor ?? [0, 0];
    const s = e.shiftKey ? 0.2 : 0.05;
    const d: Record<string, [number, number]> = { ArrowLeft: [-s, 0], ArrowRight: [s, 0], ArrowUp: [0, s], ArrowDown: [0, -s] };
    if (d[e.key]) {
      e.preventDefault();
      const n: [number, number] = [Math.max(-1, Math.min(1, c[0] + d[e.key][0])), Math.max(-1, Math.min(1, c[1] + d[e.key][1]))];
      setCursor(n);
      if (grab !== null) onChange?.(points.map((p, j) => (j === grab ? { ...p, x: n[0], y: n[1] } : p)));
    } else if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      if (mode === "erase") remove(nearest(c[0], c[1], 0.3));
      else add(c[0], c[1]);
    } else if (e.key === "Delete" || e.key === "Backspace") {
      e.preventDefault();
      remove(nearest(c[0], c[1], 0.3));
    } else if (e.key === "g" || e.key === "G") {
      e.preventDefault();
      if (grab !== null) {
        setGrab(null);
        announce("Dropped the point.");
      } else {
        const i = nearest(c[0], c[1], 0.3);
        if (i >= 0) {
          setGrab(i);
          announce("Grabbed the nearest point; arrows move it, G drops it.");
        }
      }
    } else if (/^[1-5]$/.test(e.key) && Number(e.key) <= classes) {
      onClass?.(Number(e.key) - 1);
      announce(`Class ${CLASS_NAMES[Number(e.key) - 1]}`);
    }
  };
  const box = (
    <svg
      ref={svg}
      viewBox="0 0 400 400"
      className={`absolute inset-0 h-full w-full ${editable ? (mode === "erase" ? "cursor-not-allowed" : "cursor-crosshair") : ""} touch-none select-none`}
      aria-hidden
      onPointerDown={onDown}
      onPointerMove={onMove}
      onPointerUp={() => setDrag(null)}
      onPointerCancel={() => setDrag(null)}
    >
      {children}
      {test.map((p, i) => (
        <circle key={`t${i}`} cx={PX(p.x)} cy={PY(p.y)} r={r - 1.5} fill="none" stroke={colour(p)} strokeWidth={2} />
      ))}
      {points.map((p, i) => (
        <circle key={i} cx={PX(p.x)} cy={PY(p.y)} r={i === drag || i === grab ? r + 3 : r} fill={colour(p)} stroke="var(--surface)" strokeWidth={1.5} />
      ))}
      {cursor && editable && (
        <g pointerEvents="none">
          <circle cx={PX(cursor[0])} cy={PY(cursor[1])} r={14} fill="none" stroke="var(--ink)" strokeWidth={2} strokeDasharray="4 3" />
          <path d={`M${PX(cursor[0]) - 20},${PY(cursor[1])}h10m20,0h10M${PX(cursor[0])},${PY(cursor[1]) - 20}v10m0,20v10`} stroke="var(--ink)" strokeWidth={2} />
        </g>
      )}
    </svg>
  );
  if (!editable) return box;
  return (
    <div
      role="group"
      tabIndex={0}
      aria-label={`${label}: ${points.length} points. Arrow keys move a cursor, Enter adds a ${CLASS_NAMES[activeClass]} point, G grabs the nearest point, Delete removes it${classes > 1 ? `, keys 1 to ${classes} pick the class` : ""}.`}
      onKeyDown={onKey}
      onFocus={() => setCursor((c) => c ?? [0, 0])}
      onBlur={() => setGrab(null)}
      className="absolute inset-0 rounded-lg outline-offset-2"
    >
      {box}
    </div>
  );
}

/** Mini line chart of one or two series (SVG). Used inside kits; TrainingCurve is the full chart. */
export function Spark({ a, b, w = 160, h = 44, label }: { a: number[]; b?: number[]; w?: number; h?: number; label: string }) {
  const all = [...a, ...(b ?? [])].filter(Number.isFinite);
  const max = Math.max(1e-6, ...all);
  const path = (s: number[]) => s.map((v, i) => `${i ? "L" : "M"}${((i / Math.max(1, s.length - 1)) * w).toFixed(1)},${(h - (Math.min(v, max) / max) * (h - 4) - 2).toFixed(1)}`).join("");
  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full" role="img" aria-label={label}>
      <path d={`M0,${h - 0.5}H${w}`} stroke="var(--line)" />
      {b && <path d={path(b)} fill="none" stroke="var(--link-1)" strokeWidth={1.5} strokeDasharray="3 2" />}
      <path d={path(a)} fill="none" stroke="var(--accent)" strokeWidth={2} />
    </svg>
  );
}

/** Small pill-style select built from buttons (keyboard: Tab + Enter/Space). */
export function Pills<T extends string | number>({ label, value, options, onChange }: { label: string; value: T; options: { v: T; label: string }[]; onChange: (v: T) => void }) {
  return (
    <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label={label}>
      <span className="mr-1 text-xs text-muted">{label}</span>
      {options.map((o) => (
        <button
          key={String(o.v)}
          type="button"
          aria-pressed={o.v === value}
          onClick={() => onChange(o.v)}
          className="min-h-9 rounded-md border border-line px-2 py-1 text-xs hover:border-accent aria-pressed:border-accent aria-pressed:text-accent"
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

/**
 * Marching squares: the level-set {grid = level} of an n×n grid (row-major, top row first, cell centres)
 * as an SVG path in the 0–400 plane box. Used to draw the crisp p = ½ decision boundary.
 */
export function contourPath(grid: ArrayLike<number>, n: number, level = 0.5): string {
  if (!grid || grid.length !== n * n || n < 2) return "";
  const cell = 400 / n;
  const X = (i: number) => (i + 0.5) * cell;
  const out: string[] = [];
  const lerp = (a: number, b: number) => (Math.abs(b - a) < 1e-12 ? 0.5 : (level - a) / (b - a));
  for (let j = 0; j < n - 1; j++)
    for (let i = 0; i < n - 1; i++) {
      const a = grid[j * n + i]; // top-left
      const b = grid[j * n + i + 1]; // top-right
      const c = grid[(j + 1) * n + i + 1]; // bottom-right
      const d = grid[(j + 1) * n + i]; // bottom-left
      const pts: [number, number][] = [];
      if (a >= level !== b >= level) pts.push([X(i + lerp(a, b)), X(j)]);
      if (b >= level !== c >= level) pts.push([X(i + 1), X(j + lerp(b, c))]);
      if (d >= level !== c >= level) pts.push([X(i + lerp(d, c)), X(j + 1)]);
      if (a >= level !== d >= level) pts.push([X(i), X(j + lerp(a, d))]);
      for (let q = 0; q + 1 < pts.length; q += 2) out.push(`M${pts[q][0].toFixed(1)},${pts[q][1].toFixed(1)}L${pts[q + 1][0].toFixed(1)},${pts[q + 1][1].toFixed(1)}`);
    }
  return out.join("");
}
