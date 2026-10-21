"use client";
// @visual view
// @height 640
import { useMemo, useRef, useState } from "react";
import { Button, Frame, fmt } from "../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { makeRng, randn } from "@/lib/ml/nn";
import { decode, toPath, type DecoderSpec } from "@/lib/ml/latent";
import { classColor } from "./aiKit";

export type LatentGridProps = {
  /** what a latent code decodes to: { kind: "shape" | "digit" | "face" | "wave" } (digit takes corners: [bl, br, tl, tr]) */
  decoder?: DecoderSpec;
  /** latent range: each axis spans [−extent, extent] (default 2, i.e. ±2σ of a standard-normal prior) */
  extent?: number;
  /** decoded thumbnails per side in the background grid (default 7; 0 = no grid) */
  cells?: number;
  /** starting cursor [z₁, z₂] */
  cursor?: [number, number];
  /** draw the prior N(0, I) as 1σ and 2σ rings (VAE lessons) */
  prior?: boolean;
  /** labelled points in latent space (embeddings): [{ x, y, label, cls? }] — cls picks the class colour */
  points?: { x: number; y: number; label: string; cls?: number }[];
  /** axis names (default "z₁", "z₂") */
  axes?: [string, string];
  /** allow the "Sample" (z ~ N(0, I)) and "Interpolate" tools (default true) */
  tools?: boolean;
  seed?: number;
  title?: string;
  /**
   * Visual exercise. `on`: "z1" | "z2" (cursor coordinates), "radius" (|z|, distance from the origin),
   * "nearest" (index of the point nearest the cursor), "samples" (Sample presses).
   */
  task?: TaskSpec & { on?: "z1" | "z2" | "radius" | "nearest" | "samples" };
};

/**
 * LatentGrid — a 2D latent space you can walk through. The plane is tiled with what the decoder draws at each
 * spot (faint thumbnails) and the code under the cursor is decoded large on the right: drag the cursor (or use the
 * arrow keys; Shift = big steps) and the picture morphs smoothly, which is what a well-trained VAE latent space
 * looks like. "Sample" draws z ~ N(0, I) (the VAE prior, drawn as 1σ/2σ rings with `prior`); "Interpolate" pins
 * the current code as A, then the strip shows the straight path from A to wherever you move. With `points`, the
 * plane doubles as an embedding map (labelled dots; the nearest one is named). Decoders (lib/ml/latent.ts) are
 * smooth hand-made generators standing in for a trained network: shape (sides × spikiness), digit (morph between
 * four handwritten digits), face (mood × eye size), wave (frequency × amplitude).
 * Links: "latent" (5 accent, the cursor and its coordinates), "decoded" (2 green, the big decoding), "prior"
 * (1 blue, the rings), "grid" (3 yellow, the thumbnail grid), "path" (4 pink, the interpolation).
 */
export function LatentGrid({
  decoder = { kind: "shape" }, extent = 2, cells = 7, cursor: c0 = [0.5, -0.3], prior = false, points = [], axes = ["z₁", "z₂"], tools = true, seed = 1, title = "Walk through latent space", task,
}: LatentGridProps) {
  const announce = useAnnounce();
  const [z, setZ] = useState<[number, number]>(c0);
  const [anchor, setAnchor] = useState<[number, number] | null>(null);
  const [samples, setSamples] = useState(0);
  const rng = useRef(makeRng(seed));
  const svg = useRef<SVGSVGElement>(null);
  const drag = useRef(false);
  const lL = useLink("latent");
  const dL = useLink("decoded");
  const pL = useLink("prior");
  const gL = useLink("grid");
  const iL = useLink("path");
  const E = extent;
  const S = 400;
  const X = (v: number) => ((v + E) / (2 * E)) * S;
  const Y = (v: number) => S - ((v + E) / (2 * E)) * S;
  const decKey = JSON.stringify(decoder);
  const thumbs = useMemo(() => {
    const spec = JSON.parse(decKey) as DecoderSpec;
    if (!cells) return [];
    return Array.from({ length: cells * cells }, (_, k) => {
      const i = k % cells;
      const j = Math.floor(k / cells);
      const zx = -E + ((i + 0.5) / cells) * 2 * E;
      const zy = E - ((j + 0.5) / cells) * 2 * E;
      return { i, j, d: decode(spec, zx, zy, E) };
    });
  }, [decKey, cells, E]);
  const big = decode(decoder, z[0], z[1], E);
  const near = points.length ? points.reduce((b, p, i) => (Math.hypot(p.x - z[0], p.y - z[1]) < Math.hypot(points[b].x - z[0], points[b].y - z[1]) ? i : b), 0) : -1;
  const radius = Math.hypot(z[0], z[1]);
  const tv: Record<string, number> = { z1: z[0], z2: z[1], radius, nearest: near, samples };
  const done = useTask(task, tv[task?.on ?? "radius"] ?? NaN);

  const clampZ = (v: number) => Math.max(-E, Math.min(E, v));
  const fromEvent = (e: React.PointerEvent): [number, number] => {
    const r = svg.current!.getBoundingClientRect();
    return [clampZ(((e.clientX - r.left) / r.width) * 2 * E - E), clampZ(E - ((e.clientY - r.top) / r.height) * 2 * E)];
  };
  const key = (e: React.KeyboardEvent) => {
    const st = (e.shiftKey ? 0.5 : 0.1) * (E / 2);
    const d: Record<string, [number, number]> = { ArrowLeft: [-st, 0], ArrowRight: [st, 0], ArrowUp: [0, st], ArrowDown: [0, -st] };
    if (d[e.key]) {
      e.preventDefault();
      setZ(([a, b]) => [clampZ(a + d[e.key][0]), clampZ(b + d[e.key][1])]);
    } else if (e.key === "Home") {
      e.preventDefault();
      setZ([0, 0]);
    }
  };
  const sample = () => {
    const s: [number, number] = [clampZ(randn(rng.current)), clampZ(randn(rng.current))];
    setZ(s);
    setSamples((n) => n + 1);
    announce(`Sampled z = (${fmt(s[0])}, ${fmt(s[1])}).`);
  };
  const strip = anchor ? Array.from({ length: 7 }, (_, i) => { const t = i / 6; return decode(decoder, anchor[0] + (z[0] - anchor[0]) * t, anchor[1] + (z[1] - anchor[1]) * t, E); }) : [];
  const tw = cells ? S / cells : 0;
  const zText = `${axes[0]} = ${fmt(z[0])}, ${axes[1]} = ${fmt(z[1])}`;

  return (
    <Frame
      title={title}
      desc={`Cursor at ${zText}, distance ${fmt(radius)} from the centre${near >= 0 ? `; nearest point: ${points[near].label}` : ""}.${anchor ? ` Interpolating from (${fmt(anchor[0])}, ${fmt(anchor[1])}).` : ""}`}
      controls={
        tools ? (
          <>
            <Button onClick={sample}>🎲 Sample z ~ N(0, I)</Button>
            <Button pressed={!!anchor} onClick={() => { setAnchor(anchor ? null : z); announce(anchor ? "Interpolation off." : "Pinned A. Move the cursor to see the path from A."); }}>{anchor ? "Clear A" : "Interpolate from here"}</Button>
            <Button onClick={() => setZ([0, 0])}>Centre</Button>
          </>
        ) : undefined
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="grid items-start gap-4 sm:grid-cols-[minmax(0,1fr)_minmax(0,14rem)]">
        <div
          role="slider"
          tabIndex={0}
          aria-label={`Latent cursor. Arrow keys move it (Shift for big steps), Home centres it.`}
          aria-valuemin={E * -1}
          aria-valuemax={E}
          aria-valuenow={Number(z[0].toFixed(2))}
          aria-valuetext={zText}
          onKeyDown={key}
          className="mx-auto w-full max-w-md rounded-xl outline-offset-2"
        >
          <svg
            ref={svg}
            viewBox={`0 0 ${S} ${S}`}
            className="w-full cursor-crosshair touch-none select-none rounded-xl border border-line bg-surface-2"
            aria-hidden
            onPointerDown={(e) => { drag.current = true; svg.current!.setPointerCapture(e.pointerId); setZ(fromEvent(e)); }}
            onPointerMove={(e) => drag.current && setZ(fromEvent(e))}
            onPointerUp={() => { drag.current = false; }}
            onPointerCancel={() => { drag.current = false; }}
          >
            <g {...gL.props} opacity={gL.on ? 0.9 : 0.42}>
              {thumbs.map(({ i, j, d }) => (
                <g key={`${i}-${j}`} transform={`translate(${i * tw + tw * 0.12} ${j * tw + tw * 0.12}) scale(${(tw * 0.76) / 100})`}>
                  {d.paths.map((p, k) => <path key={k} d={toPath(p, d.closed[k])} fill="none" stroke={gL.on ? "var(--link-3)" : "var(--ink)"} strokeWidth={100 / (tw * 0.76) * 1.2} strokeLinecap="round" strokeLinejoin="round" />)}
                </g>
              ))}
            </g>
            <path d={`M${S / 2},0V${S}M0,${S / 2}H${S}`} stroke="var(--ink)" strokeOpacity={0.2} />
            {prior && (
              <g {...pL.props}>
                {[1, 2].map((k) => <circle key={k} cx={S / 2} cy={S / 2} r={(k / (2 * E)) * S} fill="none" stroke="var(--link-1)" strokeWidth={pL.on ? 3 : 1.6} strokeDasharray={k === 2 ? "6 5" : undefined} />)}
                <text x={X(0) + 4} y={Y(1) - 4} fontSize={11} fill="var(--link-1)">1σ</text>
                <text x={X(0) + 4} y={Y(2) + 12} fontSize={11} fill="var(--link-1)">2σ</text>
              </g>
            )}
            {points.map((p, i) => (
              <g key={i}>
                <circle cx={X(p.x)} cy={Y(p.y)} r={i === near ? 7 : 5} fill={classColor(p.cls ?? 0)} stroke="var(--surface)" />
                <text x={X(p.x) + 8} y={Y(p.y) + 4} fontSize={12} fill="var(--ink)" fontWeight={i === near ? 700 : 400}>{p.label}</text>
              </g>
            ))}
            {anchor && (
              <g {...iL.props}>
                <path d={`M${X(anchor[0])},${Y(anchor[1])}L${X(z[0])},${Y(z[1])}`} stroke="var(--link-4)" strokeWidth={iL.on ? 4 : 2.5} strokeDasharray="6 4" />
                <circle cx={X(anchor[0])} cy={Y(anchor[1])} r={7} fill="var(--link-4)" />
                <text x={X(anchor[0]) + 9} y={Y(anchor[1]) - 8} fontSize={13} fill="var(--link-4)" fontWeight={700}>A</text>
              </g>
            )}
            <g {...lL.props}>
              <circle cx={X(z[0])} cy={Y(z[1])} r={lL.on ? 13 : 11} fill="var(--accent)" fillOpacity={0.25} stroke="var(--accent)" strokeWidth={3} />
              <circle cx={X(z[0])} cy={Y(z[1])} r={3} fill="var(--accent)" />
            </g>
            <text x={S - 6} y={S / 2 - 6} fontSize={13} textAnchor="end" fill="var(--muted)">{axes[0]}</text>
            <text x={S / 2 - 6} y={14} fontSize={13} textAnchor="end" fill="var(--muted)">{axes[1]}</text>
          </svg>
        </div>
        <div className="space-y-2">
          <p className="font-mono text-xs" style={{ color: "var(--accent)" }} {...lL.props}>
            z = ({fmt(z[0])}, {fmt(z[1])})
          </p>
          <svg viewBox="0 0 100 100" className="mx-auto w-40 rounded-xl border bg-surface-2 sm:w-full" style={{ borderColor: dL.on ? "var(--link-2)" : "var(--line)" }} role="img" aria-label={`Decoded picture for ${zText}`} {...dL.props}>
            {big.paths.map((p, k) => <path key={k} d={toPath(p, big.closed[k])} fill="none" stroke="var(--link-2)" strokeWidth={dL.on ? 4 : 3} strokeLinecap="round" strokeLinejoin="round" />)}
          </svg>
          <p className="text-center text-xs text-muted">decoder(z)</p>
          {near >= 0 && <p className="text-center font-mono text-xs">nearest: <span style={{ color: classColor(points[near].cls ?? 0) }}>{points[near].label}</span></p>}
        </div>
      </div>
      {anchor && (
        <div className="mt-3" {...iL.props}>
          <p className="mb-1 text-xs" style={{ color: "var(--link-4)" }}>A → cursor, decoded every sixth of the way</p>
          <div className="grid grid-cols-7 gap-1">
            {strip.map((d, i) => (
              <svg key={i} viewBox="0 0 100 100" className="w-full rounded-md border border-line bg-surface-2" aria-hidden>
                {d.paths.map((p, k) => <path key={k} d={toPath(p, d.closed[k])} fill="none" stroke="var(--link-4)" strokeWidth={5} strokeLinecap="round" strokeLinejoin="round" />)}
              </svg>
            ))}
          </div>
        </div>
      )}
    </Frame>
  );
}

export const demo: LatentGridProps = { decoder: { kind: "digit" }, prior: true, cells: 7 };
