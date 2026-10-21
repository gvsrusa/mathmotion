"use client";
// @visual view
// @height 760
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, Slider, fmt } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { useThemeRGB } from "@/components/visuals/chaos/fractalCanvas";
import { receptiveFields } from "@/lib/ml/cnn";
import { rasterize, sketchStrokes } from "@/lib/ml/sketches";
import { STACKS, changedFraction, poolGrid, rfMaps, shiftGrid, type StackLayer } from "@/lib/ml/vision";
import { MapCanvas } from "./visionKit";

const START_N: Record<string, number> = { two: 16, pooled: 16, tinyvgg: 28, dilated: 20, strided: 32 };

export type ReceptiveFieldProbeProps = {
  /** "rf": click a unit and light up everything it can see. "pool": max vs average pooling under a shift. */
  panel?: "rf" | "pool";
  /** rf: starting stack — "two", "pooled", "tinyvgg", "dilated", "strided". */
  stack?: keyof typeof STACKS;
  /** rf: shade by number of paths (effective receptive field). Default true. */
  paths?: boolean;
  /** pool: "max" or "avg"; window 2 (stride 2), 3 (stride 2, overlapping) or 4 (stride 4). */
  mode?: "max" | "avg";
  window?: 2 | 3 | 4;
  title?: string;
  /**
   * rf on: "rf" (receptive-field width of the selected unit), "layer" (its layer, 0 = input), "layers" (stack depth),
   * "coverage" (% of the input it sees). pool on: "shift", "changedIn" / "changedOut" (% of pixels that changed when shifted), "out" (output width).
   */
  task?: TaskSpec & { on?: "rf" | "layer" | "layers" | "coverage" | "shift" | "changedIn" | "changedOut" | "out" };
};

/**
 * ReceptiveFieldProbe — panel "rf": a stack of conv / pool layers drawn as grids, input on the left. Click (or arrow
 * key) any unit: every unit below it that can influence it lights up, shaded by how many paths connect them (the
 * effective receptive field — the centre counts most). Build your own stack (3×3 conv, 2×2 pool, dilated conv,
 * stride 2). Readouts: r = r_prev + d(k − 1)·jump. Panel "pool": a doodle's feature map, max or average pooled; shift
 * the input a pixel or two and count how many outputs change. Links: "rf" (5 accent), "unit" (3 yellow),
 * "jump" (2 green), "input" (1 blue).
 */
export function ReceptiveFieldProbe(props: ReceptiveFieldProbeProps) {
  return props.panel === "pool" ? <PoolPanel {...props} /> : <RFPanel {...props} />;
}

function RFPanel({ stack = "pooled", paths: paths0 = true, title = "What can this neuron see?", task }: ReceptiveFieldProbeProps) {
  const announce = useAnnounce();
  const [layers, setLayers] = useState<StackLayer[]>(STACKS[stack].layers);
  const [n, setN] = useState(START_N[stack] ?? 16);
  const [name, setName] = useState<string | null>(stack);
  const info = useMemo(() => receptiveFields(layers, n), [layers, n]);
  const top = layers.length;
  const [sel, setSel] = useState<{ l: number; y: number; x: number }>(() => {
    const m = receptiveFields(STACKS[stack].layers, START_N[stack] ?? 16)[STACKS[stack].layers.length].n;
    return { l: STACKS[stack].layers.length, y: Math.floor(m / 2), x: Math.floor(m / 2) };
  });
  const [paths, setPaths] = useState(paths0);
  const lRF = useLink("rf");
  const lU = useLink("unit");
  const lJ = useLink("jump");
  const lIn = useLink("input");
  const s = { l: Math.min(sel.l, top), y: Math.min(sel.y, info[Math.min(sel.l, top)].n - 1), x: Math.min(sel.x, info[Math.min(sel.l, top)].n - 1) };
  const maps = useMemo(() => rfMaps(layers, n, s.l, s.y, s.x), [layers, n, s.l, s.y, s.x]);
  const pic = useMemo(() => rasterize(sketchStrokes("house", 2, true), { size: n, box: Math.round(n * 0.75), width: Math.max(1.5, n / 14) }), [n]);
  const rf = info[s.l].r;
  let lit = 0;
  for (const v of maps[0]) if (v > 0) lit++;
  const coverage = (100 * lit) / (n * n);

  const load = (key: string) => {
    const L = STACKS[key].layers;
    const nn = START_N[key] ?? 16;
    setLayers(L);
    setN(nn);
    setName(key);
    const m = receptiveFields(L, nn)[L.length].n;
    setSel({ l: L.length, y: Math.floor(m / 2), x: Math.floor(m / 2) });
  };
  const add = (l: StackLayer) => {
    const next = [...layers, l];
    const r = receptiveFields(next, n);
    if (r[next.length].n < 1 || next.length > 6) return announce("That layer does not fit: the grid is too small.");
    setLayers(next);
    setName(null);
    setSel({ l: next.length, y: Math.floor(r[next.length].n / 2), x: Math.floor(r[next.length].n / 2) });
    announce(`Added a layer. The top unit now sees ${r[next.length].r} by ${r[next.length].r} input pixels.`);
  };
  const onKey = (e: React.KeyboardEvent) => {
    const d: Record<string, [number, number]> = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0] };
    if (e.key === "PageUp" || e.key === "PageDown" || e.key === "[" || e.key === "]") {
      e.preventDefault();
      const l = Math.max(0, Math.min(top, s.l + (e.key === "PageUp" || e.key === "]" ? 1 : -1)));
      const m = info[l].n;
      setSel({ l, y: Math.floor(m / 2), x: Math.floor(m / 2) });
      return;
    }
    if (!d[e.key]) return;
    e.preventDefault();
    const m = info[s.l].n;
    setSel({ l: s.l, y: Math.max(0, Math.min(m - 1, s.y + d[e.key][0])), x: Math.max(0, Math.min(m - 1, s.x + d[e.key][1])) });
  };
  const tv: Record<string, number> = { rf, layer: s.l, layers: top, coverage };
  const done = useTask(task, tv[task?.on ?? "rf"]);
  const label = (l: number) => (l === 0 ? "input" : layers[l - 1].kind === "pool" ? `pool ${layers[l - 1].k}×${layers[l - 1].k}` : `conv ${layers[l - 1].k}×${layers[l - 1].k}${(layers[l - 1].d ?? 1) > 1 ? ` d${layers[l - 1].d}` : ""}${(layers[l - 1].s ?? 1) > 1 ? ` s${layers[l - 1].s}` : ""}`);

  const desc = `Stack: ${layers.map((_, i) => label(i + 1)).join(", ")} on a ${n} by ${n} input. Selected unit in layer ${s.l} (${label(s.l)}), row ${s.y + 1}, column ${s.x + 1}: it sees a ${rf} by ${rf} patch, ${fmt(coverage, 0)}% of the input.`;

  return (
    <Frame title={title} desc={desc}>
      <TaskBanner task={task} done={done} />
      <div role="group" tabIndex={0} onKeyDown={onKey} aria-label="Layers. Click a unit, or use arrow keys to move it and Page Up / Page Down (or [ and ]) to change layer." className="rounded-xl outline-offset-4">
        <div className="flex flex-wrap items-end gap-2">
          {info.map((r, l) => (
            <div key={l} className="w-[calc(50%-0.25rem)] min-w-0 sm:w-[calc((100%-0.5rem*var(--cols))/var(--cols))]" style={{ ["--cols" as string]: Math.min(info.length, 4) }}>
              <p className="mb-1 truncate text-[11px]" style={{ color: l === s.l ? "var(--link-3)" : "var(--muted)" }}>
                {l === 0 ? "input" : `${l}: ${label(l)}`} <span className="font-mono">{r.n}×{r.n}</span>
              </p>
              <LayerGrid
                n={r.n}
                counts={l <= s.l ? maps[l] : null}
                paths={paths}
                sel={l === s.l ? [s.y, s.x] : null}
                pic={l === 0 ? pic : null}
                hlRF={lRF.on && l === 0}
                hlU={lU.on}
                hlIn={lIn.on && l === 0}
                onPick={(y, x) => setSel({ l, y, x })}
              />
            </div>
          ))}
        </div>
      </div>
      <p className="mt-3 font-mono text-sm">
        receptive field <span style={{ color: "var(--link-5)" }} {...lRF.props}>{rf}×{rf}</span> pixels · jump <span style={{ color: "var(--link-2)" }} {...lJ.props}>{info[s.l].jump}</span> · sees <span>{fmt(coverage, 0)}%</span> of the input
      </p>
      <p className="mt-1 font-mono text-xs text-muted">
        r: {info.map((r) => r.r).join(" → ")}
      </p>
      <div className="mt-3 flex flex-wrap items-center gap-2">
        {Object.keys(STACKS).map((k) => (
          <Button key={k} pressed={name === k} onClick={() => load(k)}>
            {STACKS[k].label}
          </Button>
        ))}
      </div>
      <div className="mt-2 flex flex-wrap items-center gap-2" role="group" aria-label="Build your own stack">
        <Button onClick={() => add({ kind: "conv", k: 3 })}>+ conv 3×3</Button>
        <Button onClick={() => add({ kind: "pool", k: 2, s: 2 })}>+ pool 2×2</Button>
        <Button onClick={() => add({ kind: "conv", k: 3, s: 2, p: 1 })}>+ conv stride 2</Button>
        <Button onClick={() => add({ kind: "conv", k: 3, d: 2, p: 2 })}>+ dilated conv</Button>
        <Button onClick={() => { if (layers.length > 1) { setLayers(layers.slice(0, -1)); setName(null); setSel((q) => ({ ...q, l: Math.min(q.l, layers.length - 1) })); } }}>Remove top</Button>
        <Button pressed={paths} onClick={() => setPaths((v) => !v)}>Count paths</Button>
      </div>
    </Frame>
  );
}

function LayerGrid({ n, counts, paths, sel, pic, hlRF, hlU, hlIn, onPick }: { n: number; counts: Float64Array | null; paths: boolean; sel: [number, number] | null; pic: Float32Array | null; hlRF: boolean; hlU: boolean; hlIn: boolean; onPick: (y: number, x: number) => void }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const rgb = useThemeRGB();
  useEffect(() => {
    const cv = ref.current;
    const ctx = cv?.getContext("2d");
    if (!cv || !ctx) return;
    const S = cv.width;
    const c = S / n;
    const g = c >= 6 ? Math.max(0.5, c * 0.08) : 0;
    const col = (k: keyof typeof rgb, a: number) => `rgba(${rgb[k].join(",")},${a})`;
    ctx.clearRect(0, 0, S, S);
    let mx = 0;
    if (counts) for (const v of counts) mx = Math.max(mx, v);
    for (let y = 0; y < n; y++)
      for (let x = 0; x < n; x++) {
        ctx.fillStyle = col("--muted", 0.12);
        ctx.fillRect(x * c, y * c, c - g, c - g);
        if (pic && pic[y * n + x] > 0) {
          ctx.fillStyle = col("--link-1", 0.25 + 0.5 * pic[y * n + x]);
          ctx.fillRect(x * c, y * c, c - g, c - g);
        }
        const v = counts ? counts[y * n + x] : 0;
        if (v > 0) {
          ctx.fillStyle = col("--accent", paths ? 0.18 + 0.8 * (v / mx) : 0.75);
          ctx.fillRect(x * c, y * c, c - g, c - g);
        }
      }
    if (counts && (hlRF || hlIn)) {
      let x0 = n, y0 = n, x1 = -1, y1 = -1;
      for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) if (counts[y * n + x] > 0) { x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y); }
      ctx.strokeStyle = col(hlIn ? "--link-1" : "--accent", 1);
      ctx.lineWidth = 4;
      if (hlIn) ctx.strokeRect(2, 2, S - 4, S - 4);
      else if (x1 >= 0) ctx.strokeRect(x0 * c, y0 * c, (x1 - x0 + 1) * c, (y1 - y0 + 1) * c);
    }
    if (sel) {
      ctx.strokeStyle = col("--link-3", 1);
      ctx.lineWidth = hlU ? 5 : 3;
      ctx.strokeRect(sel[1] * c - 1, sel[0] * c - 1, c + 1, c + 1);
    }
  }, [n, counts, paths, sel, pic, rgb, hlRF, hlU, hlIn]);
  return (
    <canvas
      ref={ref}
      width={240}
      height={240}
      aria-hidden
      className="aspect-square w-full cursor-pointer rounded border border-line"
      onPointerDown={(e) => {
        const r = e.currentTarget.getBoundingClientRect();
        onPick(Math.min(n - 1, Math.floor(((e.clientY - r.top) / r.height) * n)), Math.min(n - 1, Math.floor(((e.clientX - r.left) / r.width) * n)));
      }}
    />
  );
}

function PoolPanel({ mode = "max", window: w0 = 2, title = "Pooling: shrink, keep the strongest", task }: ReceptiveFieldProbeProps) {
  const announce = useAnnounce();
  const [mode2, setMode] = useState<"max" | "avg">(mode);
  const [w, setW] = useState<2 | 3 | 4>(w0);
  const [dx, setDx] = useState(0);
  const [shape, setShape] = useState<"star" | "heart" | "lightning">("star");
  const N = 16;
  const base = useMemo(() => {
    const img = rasterize(sketchStrokes(shape, 1, true), { size: N, box: 11, width: 1.6 })!;
    return Array.from({ length: N }, (_, y) => Array.from(img.subarray(y * N, (y + 1) * N)));
  }, [shape]);
  const s = w === 3 ? 2 : w;
  const input = useMemo(() => shiftGrid(base, dx, 0), [base, dx]);
  const out = useMemo(() => poolGrid(input, w, s, mode2), [input, w, s, mode2]);
  const out0 = useMemo(() => poolGrid(base, w, s, mode2), [base, w, s, mode2]);
  const chIn = 100 * changedFraction(base, input, 0.1);
  const chOut = 100 * changedFraction(out0, out, 0.1);
  const lIn = useLink("input");
  const lO = useLink("pooled");
  const tv: Record<string, number> = { shift: dx, changedIn: chIn, changedOut: chOut, out: out.length };
  const done = useTask(task, tv[task?.on ?? "changedOut"]);
  const flat = (g: number[][]) => Float32Array.from(g.flat());
  const desc = `${mode2 === "max" ? "Max" : "Average"} pooling, ${w} by ${w} windows, stride ${s}: ${N} by ${N} input to ${out.length} by ${out.length}. Input shifted ${dx} pixels: ${fmt(chIn, 0)}% of input pixels and ${fmt(chOut, 0)}% of pooled pixels changed.`;
  return (
    <Frame title={title} desc={desc}>
      <TaskBanner task={task} done={done} />
      <div className="grid grid-cols-2 gap-3 sm:gap-6">
        <figure className="m-0" {...lIn.props}>
          <figcaption className="mb-1 text-xs" style={{ color: "var(--link-1)" }}>feature map {N}×{N}{dx ? `, shifted ${dx > 0 ? "+" : ""}${dx}` : ""}</figcaption>
          <div className="relative">
            <MapCanvas v={flat(input)} n={N} mode="ink" className="aspect-square w-full rounded border border-line" />
            <svg viewBox={`0 0 ${N} ${N}`} className="pointer-events-none absolute inset-0 h-full w-full" aria-hidden>
              {Array.from({ length: out.length }, (_, i) => (
                <g key={i}>
                  <line x1={0} x2={N} y1={i * s} y2={i * s} stroke="var(--link-3)" strokeWidth={0.06} strokeOpacity={0.6} />
                  <line y1={0} y2={N} x1={i * s} x2={i * s} stroke="var(--link-3)" strokeWidth={0.06} strokeOpacity={0.6} />
                </g>
              ))}
            </svg>
          </div>
          <p className="mt-1 font-mono text-xs">changed: {fmt(chIn, 0)}%</p>
        </figure>
        <figure className="m-0" {...lO.props}>
          <figcaption className="mb-1 text-xs" style={{ color: "var(--link-5)" }}>{mode2} pool {w}×{w}/{s} → {out.length}×{out.length}</figcaption>
          <MapCanvas v={flat(out)} n={out.length} mode="ink" className="aspect-square w-full rounded border border-line" />
          <p className="mt-1 font-mono text-xs">changed: <span style={{ color: "var(--link-5)" }}>{fmt(chOut, 0)}%</span></p>
        </figure>
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-3">
        <Slider label="Shift" value={dx} min={-3} max={3} onChange={(v) => { setDx(v); }} format={(v) => `${v} px`} />
        <div className="flex flex-wrap gap-2" role="group" aria-label="Pooling type">
          <Button pressed={mode2 === "max"} onClick={() => { setMode("max"); announce("Max pooling"); }}>Max</Button>
          <Button pressed={mode2 === "avg"} onClick={() => { setMode("avg"); announce("Average pooling"); }}>Average</Button>
        </div>
        <div className="flex flex-wrap gap-2" role="group" aria-label="Window">
          <Button pressed={w === 2} onClick={() => setW(2)}>2×2</Button>
          <Button pressed={w === 3} onClick={() => setW(3)}>3×3 overlap</Button>
          <Button pressed={w === 4} onClick={() => setW(4)}>4×4</Button>
        </div>
        <div className="flex flex-wrap gap-2" role="group" aria-label="Doodle">
          {(["star", "heart", "lightning"] as const).map((q) => (
            <Button key={q} pressed={shape === q} onClick={() => setShape(q)}>{q[0].toUpperCase() + q.slice(1)}</Button>
          ))}
        </div>
      </div>
    </Frame>
  );
}

export const demo: ReceptiveFieldProbeProps = { stack: "tinyvgg" };
