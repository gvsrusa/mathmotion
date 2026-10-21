"use client";
// @visual view
// @height 760
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, Slider, fmt } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { useThemeRGB } from "@/components/visuals/chaos/fractalCanvas";
import { SCENES, luma, permutation, renderScene, shufflePixels, type SceneName } from "@/lib/ml/vision";

type Mode = "colour" | "r" | "g" | "b" | "grey" | "split";
const MODES: { v: Mode; label: string }[] = [
  { v: "colour", label: "Colour" },
  { v: "split", label: "RGB split" },
  { v: "r", label: "Red" },
  { v: "g", label: "Green" },
  { v: "b", label: "Blue" },
  { v: "grey", label: "Grey" },
];
const N = 48;

export type PixelZoomProps = {
  scene?: SceneName;
  /** Zoom factor 1–12 (1 = whole picture; ≥ 7 shows the numbers). Default 1. */
  zoom?: number;
  mode?: Mode;
  /** Selected pixel [column, row] in 0–47. */
  pixel?: [number, number];
  /** Show the "shuffle the pixels" button (break it). Default true. */
  shuffle?: boolean;
  title?: string;
  /**
   * on: "zoom", "r" | "g" | "b" (selected pixel's channel value 0–255), "grey" (its BT.601 grey value 0–255),
   * "x" | "y" (selected pixel), "edits" (number of pixels painted).
   */
  task?: TaskSpec & { on?: "zoom" | "r" | "g" | "b" | "grey" | "x" | "y" | "edits" };
};

/**
 * PixelZoom — a picture drawn by code (48×48 pixels) that you zoom into until the pixels become squares and then
 * numbers: three per pixel (red, green, blue, 0–255). Switch to the R, G or B channel (each is its own grid of numbers)
 * or "RGB split" (every pixel drawn as three light bars), see the grey version (BT.601 luma), pick a pixel to read and
 * edit its numbers, or paint pixels with a brush. "Shuffle" keeps all 6,912 numbers but moves the pixels: the picture
 * disappears, which is why vision networks must use where numbers are. Keyboard: arrows move the pixel, + / − zoom,
 * Enter paints when the brush is on. Links: "r" (4 pink), "g" (2 green), "b" (1 blue), "pixel" (3 yellow), "shape" (5 accent).
 */
export function PixelZoom({ scene = "dot", zoom = 1, mode = "colour", pixel = [24, 13], shuffle = true, title = "Zoom into a picture", task }: PixelZoomProps) {
  const announce = useAnnounce();
  const rgb = useThemeRGB();
  const [sc, setSc] = useState<SceneName>(scene);
  const [img, setImg] = useState(() => renderScene(scene, N));
  const [z, setZ] = useState(zoom);
  const [m, setM] = useState<Mode>(mode);
  const [px, setPx] = useState<[number, number]>(pixel);
  const [shuf, setShuf] = useState(false);
  const [brush, setBrush] = useState(false);
  const [edits, setEdits] = useState(0);
  const [brushC, setBrushC] = useState<number[]>([255, 122, 0]);
  const ref = useRef<HTMLCanvasElement>(null);
  const lR = useLink("r");
  const lG = useLink("g");
  const lB = useLink("b");
  const lP = useLink("pixel");
  const lS = useLink("shape");
  const perm = useMemo(() => permutation(N * N, 11), []);
  const shown = useMemo(() => (shuf ? shufflePixels(img, perm) : img), [img, shuf, perm]);

  const view = useMemo(() => {
    const vis = N / z;
    const cx = Math.max(vis / 2, Math.min(N - vis / 2, px[0] + 0.5));
    const cy = Math.max(vis / 2, Math.min(N - vis / 2, px[1] + 0.5));
    return { x0: cx - vis / 2, y0: cy - vis / 2, vis };
  }, [z, px]);

  const at = (i: number) => [shown.d[3 * i], shown.d[3 * i + 1], shown.d[3 * i + 2]];
  const sel = at(px[1] * N + px[0]);
  const grey = luma(sel[0], sel[1], sel[2]);

  useEffect(() => {
    const cv = ref.current;
    const ctx = cv?.getContext("2d");
    if (!cv || !ctx) return;
    const S = cv.width;
    const cell = S / view.vis;
    ctx.fillStyle = `rgb(${rgb["--surface"].join(",")})`;
    ctx.fillRect(0, 0, S, S);
    const xa = Math.floor(view.x0);
    const ya = Math.floor(view.y0);
    const xb = Math.min(N - 1, Math.ceil(view.x0 + view.vis));
    const yb = Math.min(N - 1, Math.ceil(view.y0 + view.vis));
    const gap = cell >= 10 ? Math.max(1, cell * 0.04) : 0;
    for (let y = ya; y <= yb; y++)
      for (let x = xa; x <= xb; x++) {
        const [r, g, b] = at(y * N + x);
        const X = (x - view.x0) * cell;
        const Y = (y - view.y0) * cell;
        if (m === "split") {
          const w3 = (cell - gap) / 3;
          ctx.fillStyle = `rgb(${r},0,0)`;
          ctx.fillRect(X, Y, w3 + 0.5, cell - gap);
          ctx.fillStyle = `rgb(0,${g},0)`;
          ctx.fillRect(X + w3, Y, w3 + 0.5, cell - gap);
          ctx.fillStyle = `rgb(0,0,${b})`;
          ctx.fillRect(X + 2 * w3, Y, w3, cell - gap);
        } else {
          const Yv = Math.round(luma(r, g, b));
          ctx.fillStyle = m === "r" ? `rgb(${r},0,0)` : m === "g" ? `rgb(0,${g},0)` : m === "b" ? `rgb(0,0,${b})` : m === "grey" ? `rgb(${Yv},${Yv},${Yv})` : `rgb(${r},${g},${b})`;
          ctx.fillRect(X, Y, cell - gap + (gap ? 0 : 0.5), cell - gap + (gap ? 0 : 0.5));
        }
        if (cell >= 54) {
          const fs = Math.min(15, cell / (m === "colour" || m === "split" ? 3.6 : 2.6));
          ctx.font = `${fs}px ui-monospace, monospace`;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          const lines = m === "colour" || m === "split" ? [r, g, b] : [m === "r" ? r : m === "g" ? g : m === "b" ? b : Math.round(luma(r, g, b))];
          const bright = m === "split" ? 0 : m === "r" ? r * 0.3 : m === "g" ? g * 0.59 : m === "b" ? b * 0.11 : luma(r, g, b);
          lines.forEach((v, i) => {
            const ty = Y + (cell - gap) / 2 + (i - (lines.length - 1) / 2) * fs * 1.1;
            ctx.lineWidth = 3;
            ctx.strokeStyle = bright > 140 ? "rgba(255,255,255,0.6)" : "rgba(0,0,0,0.65)";
            ctx.strokeText(String(v), X + (cell - gap) / 2, ty);
            ctx.fillStyle = bright > 140 ? "#000" : "#fff";
            ctx.fillText(String(v), X + (cell - gap) / 2, ty);
          });
        }
      }
    // selected pixel
    const sx = (px[0] - view.x0) * cell;
    const sy = (px[1] - view.y0) * cell;
    ctx.strokeStyle = `rgb(${rgb["--link-3"].join(",")})`;
    ctx.lineWidth = lP.on ? 5 : 3;
    ctx.strokeRect(sx - 1, sy - 1, Math.max(4, cell - gap) + 2, Math.max(4, cell - gap) + 2);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- `at` reads `shown`
  }, [shown, view, m, px, rgb, lP.on]);

  const done = useTask(task, { zoom: z, r: sel[0], g: sel[1], b: sel[2], grey, x: px[0], y: px[1], edits }[task?.on ?? "zoom"]);

  const pick = (x: number, y: number, paint = brush) => {
    const p: [number, number] = [Math.max(0, Math.min(N - 1, x)), Math.max(0, Math.min(N - 1, y))];
    setPx(p);
    if (paint && !shuf) {
      const d = img.d.slice();
      d.set(brushC, (p[1] * N + p[0]) * 3);
      setImg({ ...img, d });
      setEdits((e) => e + 1);
    }
  };
  const setChannel = (c: 0 | 1 | 2, v: number) => {
    if (shuf) return;
    const d = img.d.slice();
    d[(px[1] * N + px[0]) * 3 + c] = v;
    setImg({ ...img, d });
    const nb = [...sel];
    nb[c] = v;
    setBrushC(nb);
  };
  const onCanvas = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const x = Math.floor(view.x0 + ((e.clientX - r.left) / r.width) * view.vis);
    const y = Math.floor(view.y0 + ((e.clientY - r.top) / r.height) * view.vis);
    pick(x, y);
  };
  const onKey = (e: React.KeyboardEvent) => {
    const d: Record<string, [number, number]> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
    if (d[e.key]) {
      e.preventDefault();
      pick(px[0] + d[e.key][0], px[1] + d[e.key][1], false);
    } else if (e.key === "+" || e.key === "=") setZ((v) => Math.min(12, v + 1));
    else if (e.key === "-") setZ((v) => Math.max(1, v - 1));
    else if (e.key === "Enter" && brush) {
      e.preventDefault();
      pick(px[0], px[1], true);
    }
  };
  const total = N * N * 3;
  const desc = `${SCENES[sc]} picture, ${N} by ${N} pixels, ${m} view, zoom ${z}×${shuf ? ", pixels shuffled" : ""}. Selected pixel column ${px[0]}, row ${px[1]}: red ${sel[0]}, green ${sel[1]}, blue ${sel[2]}, grey ${Math.round(grey)}.`;

  return (
    <Frame title={title} desc={desc}>
      <TaskBanner task={task} done={done} />
      <div className="grid items-start gap-4 sm:grid-cols-[minmax(0,1fr)_14rem]">
        <div role="group" tabIndex={0} onKeyDown={onKey} aria-label={`Picture. Arrow keys move the selected pixel, plus and minus zoom${brush ? ", Enter paints" : ""}.`} className="rounded-xl outline-offset-4">
          <canvas ref={ref} width={480} height={480} aria-hidden onPointerDown={onCanvas} className="aspect-square w-full cursor-pointer touch-manipulation rounded-xl border border-line" />
        </div>
        <div className="space-y-3 text-sm">
          <div className="flex flex-wrap gap-2" role="group" aria-label="Picture">
            {(Object.keys(SCENES) as SceneName[]).map((s) => (
              <Button key={s} pressed={sc === s} onClick={() => { setSc(s); setImg(renderScene(s, N)); setEdits(0); }}>
                {SCENES[s]}
              </Button>
            ))}
          </div>
          <div className="rounded-xl border border-line p-2" {...lP.props}>
            <div className="flex items-center gap-2">
              <span aria-hidden className="h-8 w-8 shrink-0 rounded border border-line" style={{ background: `rgb(${sel.join(",")})` }} />
              <p className="font-mono text-xs">pixel ({px[0]}, {px[1]})<br />grey = {fmt(grey, 1)}</p>
            </div>
            <div className="mt-2 space-y-1">
              {(["R", "G", "B"] as const).map((c, i) => {
                const L = [lR, lG, lB][i];
                return (
                  <div key={c} {...L.props}>
                    <Slider label={c} value={sel[i]} min={0} max={255} onChange={(v) => setChannel(i as 0 | 1 | 2, v)} color={["var(--link-4)", "var(--link-2)", "var(--link-1)"][i]} />
                  </div>
                );
              })}
            </div>
            <div className="mt-2">
              <Button pressed={brush} onClick={() => { setBrush((b) => !b); setBrushC([...sel]); announce(brush ? "Brush off" : `Brush on: taps paint red ${sel[0]}, green ${sel[1]}, blue ${sel[2]}`); }}>
                Brush{brush ? " on" : ""}
              </Button>
            </div>
          </div>
          <TensorSheets mode={m} onMode={setM} hl={lS.on} />
          <p className="font-mono text-xs" {...lS.props}>
            <span style={{ color: "var(--link-5)" }}>{N} × {N} × 3</span> = {total.toLocaleString("en-US")} numbers
          </p>
        </div>
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-3">
        <Slider label="Zoom" value={z} min={1} max={12} onChange={(v) => { setZ(v); if (v >= 7 && z < 7) announce("Now you can read the numbers in every pixel."); }} format={(v) => `${v}×`} />
        <div className="flex flex-wrap gap-2" role="group" aria-label="View">
          {MODES.map((q) => (
            <Button key={q.v} pressed={m === q.v} onClick={() => setM(q.v)}>
              {q.label}
            </Button>
          ))}
        </div>
        {shuffle && (
          <Button pressed={shuf} onClick={() => { setShuf((s) => !s); announce(shuf ? "Pixels back in place." : "Pixels shuffled: the same numbers, in a different order."); }}>
            {shuf ? "Unshuffle" : "Shuffle the pixels"}
          </Button>
        )}
      </div>
      {shuf && <p className="mt-2 text-sm text-muted">Same {total.toLocaleString("en-US")} numbers, just moved around. The picture lives in <em>where</em> the numbers are.</p>}
    </Frame>
  );
}

/** Three stacked sheets (R, G, B) — the H × W × 3 tensor. Click a sheet to view that channel. */
function TensorSheets({ mode, onMode, hl }: { mode: Mode; onMode: (m: Mode) => void; hl: boolean }) {
  const sheets: { m: Mode; c: string; label: string }[] = [
    { m: "b", c: "var(--link-1)", label: "B" },
    { m: "g", c: "var(--link-2)", label: "G" },
    { m: "r", c: "var(--link-4)", label: "R" },
  ];
  return (
    <svg viewBox="0 0 200 92" className="w-full max-w-[13rem]" role="group" aria-label="The picture as three stacked grids: red, green and blue">
      {sheets.map((s, i) => {
        const dx = 54 - i * 22;
        const dy = 6 + i * 18;
        const on = mode === s.m;
        return (
          <g key={s.m} role="button" tabIndex={0} aria-label={`Show the ${s.label === "R" ? "red" : s.label === "G" ? "green" : "blue"} channel`} aria-pressed={on} onClick={() => onMode(s.m)} onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onMode(s.m); } }} className="cursor-pointer">
            <path d={`M${dx} ${dy} h90 l-30 30 h-90 z`} fill={s.c} fillOpacity={on ? 0.55 : 0.22} stroke={s.c} strokeWidth={on || hl ? 2.5 : 1.2} />
            <text x={dx + 60} y={dy + 13} fontSize={11} fill="var(--ink)">{s.label}</text>
          </g>
        );
      })}
      <text x={150} y={86} fontSize={10} fill="var(--muted)" textAnchor="end">height × width × 3</text>
    </svg>
  );
}

export const demo: PixelZoomProps = { zoom: 8, mode: "split" };
