"use client";
// @visual ssr
// @height 460
import { useMemo, useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { interiorAngle, regularPolygon, vertexFit, type V2 } from "@/lib/math/geometry";

type Mode = "regular" | "escher";
export type TessellationProps = {
  mode?: Mode;
  sides?: number;
  bump?: [number, number, number, number];
  title?: string;
  task?: TaskSpec & { on?: "sides" | "gap" | "bump" };
};

const SIDES = [3, 4, 5, 6, 7, 8];
const W = 200;
const pts = (p: V2[]) => p.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
const FILLS = ["var(--link-1)", "var(--link-2)", "var(--link-4)"];

/** Tiles of a regular tiling (or 4.8.8 for octagons) covering a W×W box, side s px. */
function tiling(n: number, s: number): { p: V2[]; c: number }[] {
  const out: { p: V2[]; c: number }[] = [];
  if (n === 4)
    for (let i = -1; i * s < W + s; i++) for (let j = -1; j * s < W + s; j++) out.push({ p: regularPolygon(4, s, i * s, j * s), c: (i + j) & 1 });
  if (n === 3) {
    const h = (s * Math.sqrt(3)) / 2;
    for (let r = -1; r * h < W + h; r++)
      for (let i = -2; i * s < W + s; i++) {
        const x = i * s + (r & 1 ? s / 2 : 0);
        out.push({ p: [[x, r * h], [x + s, r * h], [x + s / 2, (r + 1) * h]], c: 0 });
        out.push({ p: [[x + s, r * h], [x + 1.5 * s, (r + 1) * h], [x + s / 2, (r + 1) * h]], c: 1 });
      }
  }
  if (n === 6) {
    const h = Math.sqrt(3) * s;
    for (let q = -1; q * 1.5 * s < W + 2 * s; q++)
      for (let r = -1; r * h < W + h; r++) {
        const cx = q * 1.5 * s;
        const cy = r * h + (q & 1 ? h / 2 : 0);
        out.push({ p: Array.from({ length: 6 }, (_, k) => [cx + s * Math.cos((Math.PI / 3) * k), cy + s * Math.sin((Math.PI / 3) * k)] as V2), c: ((q % 3) + 3 + (r % 3) * 2) % 3 });
      }
  }
  if (n === 8) {
    const a = s / Math.SQRT2;
    const step = s + 2 * a;
    for (let i = -1; i * step < W + step; i++)
      for (let j = -1; j * step < W + step; j++) {
        out.push({ p: regularPolygon(8, s, i * step + a, j * step, 0), c: 0 });
        const [cx, cy] = [i * step, j * step]; // square gap where four octagons meet
        out.push({ p: [[cx, cy - a], [cx + a, cy], [cx, cy + a], [cx - a, cy]], c: 2 });
      }
  }
  return out;
}

/**
 * Tiling the plane. Mode "regular": choose regular polygons with `sides` 3–8. Left: copies packed
 * around one corner, with the leftover gap (or exact fit) in degrees. Right: the tiling — only 3,
 * 4 and 6 work alone; 8 needs square helpers (4.8.8); 5 and 7 leave gaps. Mode "escher": push
 * a bump into one edge of a square and the same bump out of the opposite edge (`bump` =
 * [bottom height, bottom twist, side height, side twist], each −0.35–0.35); the tile still fits.
 * Task `on`: "sides", "gap" (degrees left at a corner), "bump" (total bump size).
 * Links: angle (slot 3, corner angles), gap (slot 4), tile (slot 5, master tile).
 */
export function Tessellation({ mode: m0 = "regular", sides = 6, bump = [0.25, 0.1, -0.2, 0.15], title, task }: TessellationProps) {
  const [mode, setMode] = useState<Mode>(m0);
  const [n, setN] = useState(sides);
  const [b, setB] = useState(bump);
  const announce = useAnnounce();
  const L = { angle: useLink("angle"), gap: useLink("gap"), tile: useLink("tile") };
  const fit = vertexFit(n);
  // rounded: slider steps of 0.05 add up with float error (0.35 + 0.35 + 0.1 = 0.7999…), which would miss an atLeast: 0.8 task
  const bumpSize = Math.round((Math.abs(b[0]) + Math.abs(b[1]) + Math.abs(b[2]) + Math.abs(b[3])) * 1e6) / 1e6;
  const done = useTask(task, { sides: n, gap: fit.gap, bump: bumpSize }[task?.on ?? "sides"]);
  const tiles = useMemo(() => tiling(n, n === 8 ? 26 : n === 3 ? 34 : 30), [n]);

  const pick = (k: number) => {
    setN(k);
    const f = vertexFit(k);
    announce(
      f.exact
        ? `${k} sides: corners are ${fmt(f.angle)}°, ${f.count} fit exactly around a point. It tiles!`
        : `${k} sides: corners are ${fmt(f.angle)}°. ${f.count} fit with ${fmt(f.gap)}° left over — a gap.`,
    );
  };

  // ---- corner check (left panel) ----
  const O: V2 = [100, 100];
  const sCorner = 90 / (Math.sin((Math.floor(n / 2) * Math.PI) / n) / Math.sin(Math.PI / n)); // longest diagonal fits
  const a = (interiorAngle(n) * Math.PI) / 180;
  const around = Array.from({ length: fit.count }, (_, i) => regularPolygon(n, sCorner, O[0], O[1], i * a));
  const gapStart = fit.count * a;
  const arc = (r: number, a0: number, a1: number) => {
    const p0: V2 = [O[0] + r * Math.cos(a0), O[1] + r * Math.sin(a0)];
    const p1: V2 = [O[0] + r * Math.cos(a1), O[1] + r * Math.sin(a1)];
    return `M${O[0]},${O[1]} L${p0[0].toFixed(1)},${p0[1].toFixed(1)} A${r},${r} 0 ${a1 - a0 > Math.PI ? 1 : 0} 1 ${p1[0].toFixed(1)},${p1[1].toFixed(1)} Z`;
  };

  // ---- Escher tile ----
  const U = 52;
  const edgeD = (h: number, tw: number) => [
    [1 / 3, h + tw],
    [2 / 3, h - tw],
  ];
  const tilePath = (ox: number, oy: number) => {
    const [c1, c2] = edgeD(b[0], b[1]);
    const [d1, d2] = edgeD(b[2], b[3]);
    const P = (x: number, y: number) => `${(ox + x * U).toFixed(1)},${(oy - y * U).toFixed(1)}`;
    // bottom (0,0)->(1,0); right = left edge shifted by (1,0); top = bottom shifted by (0,1), reversed; left reversed
    return [
      `M${P(0, 0)}`,
      `C${P(c1[0], c1[1])} ${P(c2[0], c2[1])} ${P(1, 0)}`,
      `C${P(1 + d1[1], d1[0])} ${P(1 + d2[1], d2[0])} ${P(1, 1)}`,
      `C${P(c2[0], 1 + c2[1])} ${P(c1[0], 1 + c1[1])} ${P(0, 1)}`,
      `C${P(d2[1], d2[0])} ${P(d1[1], d1[0])} ${P(0, 0)}`,
      "Z",
    ].join(" ");
  };
  const setBump = (i: number) => (v: number) => {
    const nb = [...b] as typeof b;
    nb[i] = v;
    setB(nb);
    announce("Whatever bulges out of one edge is cut out of the opposite edge, so the tiles still fit.");
  };

  return (
    <Frame
      title={title ?? (mode === "regular" ? "Which shapes tile the plane?" : "Escher's trick: cut and slide")}
      desc={
        mode === "regular"
          ? `Regular ${n}-gon, corner angle ${fmt(fit.angle)} degrees. ${fit.count} fit around a point${fit.exact ? " exactly, so it tiles" : `, leaving a ${fmt(fit.gap)} degree gap`}.`
          : "A square tile with matching bumps on opposite edges, repeated in a grid with no gaps."
      }
      controls={
        <>
          <div className="flex flex-wrap gap-2" role="group" aria-label="Mode">
            <Button pressed={mode === "regular"} onClick={() => setMode("regular")}>Regular polygons</Button>
            <Button pressed={mode === "escher"} onClick={() => setMode("escher")}>Escher tile</Button>
          </div>
          {mode === "regular" ? (
            <>
              <div className="flex flex-wrap gap-2" role="group" aria-label="Number of sides">
                {SIDES.map((k) => (
                  <Button key={k} pressed={n === k} onClick={() => pick(k)}>{k}</Button>
                ))}
              </div>
              <p className="font-mono text-sm tabular-nums">
                {fit.count} × <span style={{ color: "var(--link-3)" }}>{fmt(fit.angle)}°</span> = {fmt(fit.count * fit.angle)}°{" "}
                {fit.exact ? <span className="text-ok">= 360° ✓</span> : <span style={{ color: "var(--link-4)" }}>gap {fmt(fit.gap)}°</span>}
              </p>
            </>
          ) : (
            <>
              <Slider label="bottom bump" value={b[0]} min={-0.35} max={0.35} step={0.05} onChange={setBump(0)} format={(v) => fmt(v)} />
              <Slider label="bottom twist" value={b[1]} min={-0.35} max={0.35} step={0.05} onChange={setBump(1)} format={(v) => fmt(v)} />
              <Slider label="side bump" value={b[2]} min={-0.35} max={0.35} step={0.05} onChange={setBump(2)} format={(v) => fmt(v)} />
              <Slider label="side twist" value={b[3]} min={-0.35} max={0.35} step={0.05} onChange={setBump(3)} format={(v) => fmt(v)} />
              <p className="w-full font-mono text-sm tabular-nums text-muted">total bump size (ignoring − signs) = <span style={{ color: "var(--link-5)" }}>{fmt(bumpSize, 2)}</span> · the tiles still fit</p>
            </>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {mode === "regular" ? (
        <svg viewBox={`0 0 ${2 * W + 10} ${W}`} className="w-full" role="img" aria-label={`Regular ${n}-gons around a corner, and a tiling attempt`}>
          {/* left: around a corner */}
          <rect x={0} y={0} width={W} height={W} rx={10} fill="var(--surface-2)" />
          {around.map((p, i) => (
            <polygon key={i} points={pts(p)} fill={FILLS[i % 3]} fillOpacity={0.35} stroke="var(--ink)" strokeWidth={1.5} />
          ))}
          <g {...L.angle.props}>
            {around.map((_, i) => (
              <path key={i} d={arc(16, i * a, (i + 1) * a)} fill="var(--link-3)" fillOpacity={L.angle.on ? 0.8 : 0.45} stroke="var(--link-3)" strokeWidth={0.8} />
            ))}
          </g>
          {!fit.exact && (
            <g {...L.gap.props}>
              <path d={arc(70, gapStart, 2 * Math.PI)} fill="var(--link-4)" fillOpacity={L.gap.on ? 0.6 : 0.3} stroke="var(--link-4)" strokeDasharray="4 3" />
              <text x={O[0] + 44 * Math.cos((gapStart + 2 * Math.PI) / 2)} y={O[1] + 44 * Math.sin((gapStart + 2 * Math.PI) / 2) + 4} textAnchor="middle" fontSize={14} fill="var(--ink)">
                {fmt(fit.gap)}°
              </text>
            </g>
          )}
          <circle cx={O[0]} cy={O[1]} r={3} fill="var(--accent)" />
          <text x={8} y={W - 8} fontSize={13} fill="var(--muted)">around one corner</text>
          {/* right: the tiling */}
          <g transform={`translate(${W + 10},0)`}>
            <clipPath id={`tess-clip-${n}`}>
              <rect x={0} y={0} width={W} height={W} rx={10} />
            </clipPath>
            <rect x={0} y={0} width={W} height={W} rx={10} fill="var(--surface-2)" />
            {[3, 4, 6, 8].includes(n) ? (
              <g clipPath={`url(#tess-clip-${n})`}>
                {tiles.map((t, i) => (
                  <polygon key={i} points={pts(t.p)} fill={FILLS[t.c]} fillOpacity={n === 8 && t.c === 2 ? 0.55 : 0.3} stroke="var(--ink)" strokeOpacity={0.7} strokeWidth={1} />
                ))}
              </g>
            ) : (
              <text x={W / 2} y={W / 2} textAnchor="middle" fontSize={13} fill="var(--muted)">
                <tspan x={W / 2} dy={-8}>No regular tiling:</tspan>
                <tspan x={W / 2} dy={18}>gaps at every corner</tspan>
              </text>
            )}
            <text x={8} y={W - 8} fontSize={13} fill="var(--ink)" stroke="var(--surface-2)" strokeWidth={3} paintOrder="stroke">
              {n === 8 ? "needs squares: 135+135+90" : [3, 4, 6].includes(n) ? "tiles the plane" : ""}
            </text>
          </g>
        </svg>
      ) : (
        <svg viewBox="0 0 410 260" className="w-full" role="img" aria-label="Interlocking tiles made from a bumped square">
          <clipPath id="escher-clip">
            <rect x={0} y={0} width={410} height={260} rx={10} />
          </clipPath>
          <rect x={0} y={0} width={410} height={260} rx={10} fill="var(--surface-2)" />
          <g clipPath="url(#escher-clip)">
            {Array.from({ length: 10 }, (_, i) =>
              Array.from({ length: 7 }, (_, j) => (
                <path key={`${i}-${j}`} d={tilePath(-30 + i * U, 280 - j * U)} fill={FILLS[(i + j) % 2]} fillOpacity={0.35} stroke="var(--ink)" strokeOpacity={0.6} strokeWidth={1} />
              )),
            )}
            <path d={tilePath(-30 + 4 * U, 280 - 3 * U)} fill="var(--link-5)" fillOpacity={L.tile.on ? 0.7 : 0.45} stroke="var(--link-5)" strokeWidth={L.tile.on ? 4 : 2.5} {...L.tile.props} />
          </g>
        </svg>
      )}
    </Frame>
  );
}

export const demo: TessellationProps = { sides: 5 };
