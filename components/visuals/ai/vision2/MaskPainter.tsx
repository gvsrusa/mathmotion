"use client";
// @visual view
// @height 900
import { useMemo, useRef, useState } from "react";
import { Button, Frame, Slider, fmt } from "../../shared";
import { Pills, useThemeRGB, type ThemeRGB } from "../aiKit";
import { SEG, SEG_CLASSES, drawShape, segLabels, segScene, segScores, unetForward, unetLayout, type Params, type UNetCache } from "@/lib/ml/vision2";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { Loading, PixelImage, SHAPE_ICON, SHAPE_VARS, className, shapeColor, useModel } from "./parts";

type Tool = 0 | 1 | 2 | 3 | "brush" | "erase";
type Net = "unet" | "noskip" | "pixel";
export type MaskPainterProps = {
  /** which model segments: "unet" (encoder–decoder with skip connections), "noskip" (same, skips removed and retrained), "pixel" (one pixel at a time). Default "unet". */
  net?: Net;
  /** models offered in the picker (default all three) */
  nets?: Net[];
  /** starting scene seed (default 4); 0 = empty canvas */
  seed?: number;
  /** show the U-Net schematic with live feature maps (default true) */
  schematic?: boolean;
  title?: string;
  /** on: "mIoU" (mean IoU against the true mask; NaN after freehand drawing), "pixelAcc", "stamps" (shapes you placed), "classes" (different shape classes the model currently paints) */
  task?: TaskSpec & { on?: "mIoU" | "pixelAcc" | "stamps" | "classes" };
};

const LAYOUTS = { unet: unetLayout(true), noskip: unetLayout(false) };
const N = SEG * SEG;

/**
 * MaskPainter — semantic segmentation live: a tiny U-Net (Ronneberger et al. 2015 shape, ≈9k parameters, trained offline
 * on procedurally drawn 32×32 scenes) labels every pixel as background, ring, square, triangle or plus. Stamp shapes
 * (tap the canvas), draw freehand or erase; the colour mask updates instantly. The schematic shows the encoder
 * (32→16→8 px), the bottleneck and the decoder (8→16→32 px) with skip connections, each with one live feature map.
 * Model picker: "no skips" (same network trained without the skip concatenations: blurrier, blobby edges) and "pixel
 * only" (no context: a single pixel can say "ink" but not which shape). Readouts: pixel accuracy and mean IoU against the
 * true mask (known for stamped shapes). Links: "enc" (1 blue, encoder), "dec" (5 accent, decoder), "skip" (2 green,
 * skip connections), "mask" (4 pink, output mask).
 */
export function MaskPainter(props: MaskPainterProps) {
  const unet = useModel("vision2-unet", LAYOUTS.unet);
  const noskip = useModel("vision2-unet-noskip", LAYOUTS.noskip);
  return (
    <Frame title={props.title ?? "Paint a scene, watch every pixel get a name"} desc="Image segmentation: a U-Net colours every pixel by the shape it belongs to.">
      {unet && noskip ? <Painter unet={unet} noskip={noskip} {...props} /> : <Loading />}
    </Frame>
  );
}

function Painter({ unet, noskip, net: n0 = "unet", nets = ["unet", "noskip", "pixel"], seed: s0 = 4, schematic = true, task }: MaskPainterProps & { unet: Params; noskip: Params }) {
  const announce = useAnnounce();
  const init = () => {
    if (!s0) return { img: new Float32Array(N), truth: new Uint8Array(N) as Uint8Array | null };
    const sc = segScene(s0);
    return { img: sc.img, truth: sc.labels as Uint8Array | null };
  };
  const [state, setState] = useState(init);
  const [seed, setSeed] = useState(s0 || 1);
  const [tool, setTool] = useState<Tool>(1);
  const [size, setSize] = useState(6.5);
  const [net, setNet] = useState<Net>(n0);
  const [stamps, setStamps] = useState(0);
  const [showTruth, setShowTruth] = useState(false);
  const [cursor, setCursor] = useState<[number, number]>([16, 16]);
  const painting = useRef(false);
  const boxRef = useRef<HTMLDivElement>(null);

  const cache = useMemo<UNetCache | null>(() => (net === "pixel" ? null : unetForward(net === "unet" ? unet : noskip, state.img, net === "unet")), [net, unet, noskip, state.img]);
  const pred = useMemo(() => {
    if (cache) return segLabels(cache.logits).lab;
    // pixel only: with no context the best a single pixel can do is "ink → the most common inked class (square)"
    const lab = new Uint8Array(N);
    for (let i = 0; i < N; i++) lab[i] = state.img[i] > 0.35 ? 2 : 0;
    return lab;
  }, [cache, state.img]);
  const scores = state.truth ? segScores(pred, state.truth) : null;
  const classesShown = new Set(Array.from(pred).filter((v) => v > 0)).size;

  const at = (e: React.PointerEvent): [number, number] => {
    const r = boxRef.current!.getBoundingClientRect();
    return [((e.clientX - r.left) / r.width) * SEG, ((e.clientY - r.top) / r.height) * SEG];
  };
  const stamp = (x: number, y: number, kind: number) => {
    const img = Float32Array.from(state.img);
    const truth = state.truth ? Uint8Array.from(state.truth) : null;
    drawShape(img, SEG, SEG, { kind, cx: x, cy: y, r: size, rot: 0, th: 1.8, ink: 1 }, truth ?? undefined);
    setState({ img, truth });
    setStamps((s) => s + 1);
    announce(`Stamped a ${className(kind)}.`);
  };
  const paint = (x: number, y: number, erase: boolean) => {
    setState((st) => {
      const img = Float32Array.from(st.img);
      const truth = erase && st.truth ? Uint8Array.from(st.truth) : null;
      for (let j = Math.floor(y - 2); j <= Math.ceil(y + 2); j++)
        for (let i = Math.floor(x - 2); i <= Math.ceil(x + 2); i++) {
          if (i < 0 || j < 0 || i >= SEG || j >= SEG) continue;
          const d = Math.hypot(i + 0.5 - x, j + 0.5 - y);
          const v = Math.max(0, Math.min(1, (erase ? 2.4 : 1.4) - d));
          if (erase) { img[j * SEG + i] = Math.min(img[j * SEG + i], 1 - v); if (truth && v > 0.5) truth[j * SEG + i] = 0; }
          else img[j * SEG + i] = Math.max(img[j * SEG + i], v);
        }
      return { img, truth };
    });
  };
  const down = (e: React.PointerEvent) => {
    const [x, y] = at(e);
    setCursor([x, y]);
    if (typeof tool === "number") return stamp(x, y, tool);
    painting.current = true;
    (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
    paint(x, y, tool === "erase");
  };
  const mv = (e: React.PointerEvent) => {
    if (!painting.current) return;
    const [x, y] = at(e);
    paint(x, y, tool === "erase");
  };
  const keys = (e: React.KeyboardEvent) => {
    const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (d) {
      e.preventDefault();
      const c: [number, number] = [Math.max(0, Math.min(SEG, cursor[0] + 2 * d[0])), Math.max(0, Math.min(SEG, cursor[1] + 2 * d[1]))];
      setCursor(c);
      if (e.shiftKey && typeof tool !== "number") paint(c[0], c[1], tool === "erase");
    } else if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      if (typeof tool === "number") stamp(cursor[0], cursor[1], tool);
      else paint(cursor[0], cursor[1], tool === "erase");
    }
  };
  const newScene = () => {
    const s = seed + 1;
    setSeed(s);
    const sc = segScene(s);
    setState({ img: sc.img, truth: sc.labels });
  };

  const value = (() => {
    switch (task?.on) {
      case "pixelAcc": return scores?.pixelAcc ?? NaN;
      case "stamps": return stamps;
      case "classes": return classesShown;
      default: return scores?.mIoU ?? NaN;
    }
  })();
  const done = useTask(task, value);
  const lM = useLink("mask");

  return (
    <div>
      <TaskBanner task={task} done={done} />
      <div className="mx-auto grid max-w-2xl grid-cols-2 gap-3">
        <figure className="m-0">
          <div
            ref={boxRef}
            className="relative cursor-crosshair touch-none rounded-md outline-none focus-visible:ring-2 focus-visible:ring-accent"
            tabIndex={0}
            role="application"
            aria-label={`Drawing canvas. Arrow keys move the cursor, Enter ${typeof tool === "number" ? `stamps a ${className(tool)}` : "paints"}.`}
            onPointerDown={down}
            onPointerMove={mv}
            onPointerUp={() => (painting.current = false)}
            onPointerCancel={() => (painting.current = false)}
            onKeyDown={keys}
          >
            <PixelImage img={state.img} W={SEG} H={SEG} label="Your scene" labels={showTruth ? state.truth : null} labelAlpha={0.6} />
            <span aria-hidden className="pointer-events-none absolute h-2 w-2 -translate-x-1 -translate-y-1 rounded-full border border-accent" style={{ left: `${(cursor[0] / SEG) * 100}%`, top: `${(cursor[1] / SEG) * 100}%` }} />
          </div>
          <figcaption className="mt-1 text-center text-xs text-muted">{showTruth ? "true mask" : "your scene: tap to draw"}</figcaption>
        </figure>
        <figure className="m-0" {...lM.props}>
          <PixelImage img={state.img} W={SEG} H={SEG} labels={pred} labelAlpha={0.9} label={`The model's mask: ${summary(pred)}`} style={{ outline: lM.on ? "3px solid var(--link-4)" : undefined }} />
          <figcaption className="mt-1 text-center text-xs text-muted">{net === "unet" ? "U-Net's" : net === "noskip" ? "no-skip net's" : "pixel-only"} mask</figcaption>
        </figure>
      </div>
      <p className="mt-2 flex flex-wrap gap-x-3 gap-y-1 text-xs" aria-hidden>
        {Array.from({ length: SEG_CLASSES - 1 }, (_, k) => (
          <span key={k} className="inline-flex items-center gap-1"><span className="inline-block h-3 w-3 rounded-sm" style={{ background: shapeColor(k) }} /> {className(k)}</span>
        ))}
        <span className="text-muted">uncoloured = background</span>
      </p>
      <p className="mt-1 font-mono text-sm tabular-nums" aria-live="polite">
        {scores ? <>pixels right: {fmt(scores.pixelAcc * 100, 1)}% · mean IoU: <strong>{fmt(scores.mIoU, 2)}</strong></> : <span className="text-muted">Freehand ink has no true mask, so there is no score. Stamp shapes or load a scene to score.</span>}
      </p>

      <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-3">
        <div className="flex flex-wrap gap-1.5" role="group" aria-label="Tool">
          {([0, 1, 2, 3, "brush", "erase"] as Tool[]).map((t) => (
            <button key={String(t)} type="button" aria-pressed={tool === t} onClick={() => setTool(t)} className="min-h-11 min-w-11 rounded-lg border border-line px-2.5 text-sm hover:border-accent aria-pressed:border-accent aria-pressed:text-accent">
              {typeof t === "number" ? <><span style={{ color: shapeColor(t) }}>{SHAPE_ICON[t]}</span> {className(t)}</> : t === "brush" ? "✎ ink" : "⌫ erase"}
            </button>
          ))}
        </div>
        <Slider label="Stamp size" value={size} min={4.5} max={8.5} step={0.5} onChange={setSize} format={(v) => fmt(v * 2, 0) + "px"} />
        <div className="flex flex-wrap gap-2">
          <Button onClick={newScene}>New scene</Button>
          <Button onClick={() => setState({ img: new Float32Array(N), truth: new Uint8Array(N) })}>Clear</Button>
          <Button pressed={showTruth} onClick={() => setShowTruth((s) => !s)} >Show true mask</Button>
        </div>
        {nets.length > 1 && <Pills label="Model" value={net} onChange={setNet} options={nets.map((v) => ({ v, label: v === "unet" ? "U-Net" : v === "noskip" ? "No skip connections" : "One pixel at a time" }))} />}
      </div>
      {schematic && <Schematic cache={cache} net={net} pred={pred} img={state.img} />}
    </div>
  );
}

function summary(lab: Uint8Array) {
  const c = new Array(SEG_CLASSES).fill(0);
  lab.forEach((v) => c[v]++);
  const parts = c.slice(1).map((n, k) => (n ? `${n} ${className(k)} pixels` : "")).filter(Boolean);
  return parts.length ? parts.join(", ") : "all background";
}

// ------------------------------------------------------------- schematic

/** Most varied channel of a C×n×n map, normalised to [0, 1]. */
function pickChannel(a: Float32Array, n: number): Float32Array {
  const C = a.length / (n * n);
  let best = 0, bv = -1;
  for (let c = 0; c < C; c++) {
    let s = 0, s2 = 0;
    for (let i = 0; i < n * n; i++) { const v = a[c * n * n + i]; s += v; s2 += v * v; }
    const v = s2 / (n * n) - (s / (n * n)) ** 2;
    if (v > bv) { bv = v; best = c; }
  }
  const ch = a.subarray(best * n * n, (best + 1) * n * n);
  const mx = Math.max(1e-6, ...Array.from(ch));
  return Float32Array.from(ch, (v) => v / mx);
}
function dataURL(img: ArrayLike<number>, n: number, rgb: ThemeRGB, labels?: ArrayLike<number>): string {
  if (typeof document === "undefined") return "";
  const c = document.createElement("canvas");
  c.width = c.height = n;
  const ctx = c.getContext("2d");
  if (!ctx) return "";
  const d = ctx.createImageData(n, n);
  const bg = rgb["--surface"], ink = rgb["--ink"];
  for (let i = 0; i < n * n; i++) {
    let col = [0, 1, 2].map((k) => bg[k] + (ink[k] - bg[k]) * Math.max(0, Math.min(1, img[i])));
    if (labels && labels[i] > 0) { const a = rgb[SHAPE_VARS[labels[i] - 1]]; col = col.map((v, k) => v + (a[k] - v) * 0.9); }
    d.data.set([col[0], col[1], col[2], 255], 4 * i);
  }
  ctx.putImageData(d, 0, 0);
  return c.toDataURL();
}

function Schematic({ cache, net, pred, img }: { cache: UNetCache | null; net: Net; pred: Uint8Array; img: Float32Array }) {
  const rgb = useThemeRGB();
  const lE = useLink("enc"), lD = useLink("dec"), lS = useLink("skip");
  const maps = useMemo(() => {
    if (!cache) return null;
    return {
      inp: dataURL(img, SEG, rgb),
      e1: dataURL(pickChannel(cache.e1, 32), 32, rgb),
      e2: dataURL(pickChannel(cache.e2, 16), 16, rgb),
      m: dataURL(pickChannel(cache.m2, 8), 8, rgb),
      d2: dataURL(pickChannel(cache.d2, 16), 16, rgb),
      d1: dataURL(pickChannel(cache.d1, 32), 32, rgb),
      out: dataURL(img, SEG, rgb, pred),
    };
  }, [cache, img, pred, rgb]);
  if (!maps) return <p className="mt-4 text-sm text-muted">One pixel at a time has no layers to show: each pixel is judged alone, with no idea what its neighbours look like.</p>;
  const W = 640, H = 300;
  const node = (x: number, y: number, s: number, href: string, label: string, sub: string, color: string, on: boolean) => (
    <g>
      <image href={href} x={x} y={y} width={s} height={s} style={{ imageRendering: "pixelated" }} />
      <rect x={x} y={y} width={s} height={s} fill="none" stroke={color} strokeWidth={on ? 4 : 2} rx={3} />
      <text x={x + s / 2} y={y + s + 16} textAnchor="middle" fontSize={13} fill="var(--ink)">{label}</text>
      <text x={x + s / 2} y={y + s + 31} textAnchor="middle" fontSize={11} fill="var(--muted)">{sub}</text>
    </g>
  );
  const arrow = (x1: number, y1: number, x2: number, y2: number, color: string, dashed = false, w = 2) => (
    <line x1={x1} y1={y1} x2={x2} y2={y2} stroke={color} strokeWidth={w} strokeDasharray={dashed ? "6 5" : undefined} markerEnd="url(#mp-arrow)" />
  );
  const skips = net === "unet";
  return (
    <div className="mt-4 overflow-x-auto" tabIndex={0} aria-label="U-Net schematic with live feature maps">
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full min-w-[30rem]" role="img" aria-label={`Encoder shrinks the scene 32 to 16 to 8 pixels, decoder grows it back${skips ? ", skip connections copy the encoder maps across" : " with no skip connections"}.`}>
        <defs>
          <marker id="mp-arrow" viewBox="0 0 10 10" refX={9} refY={5} markerWidth={6} markerHeight={6} orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="var(--muted)" /></marker>
        </defs>
        <g {...lE.props}>
          {node(10, 20, 72, maps.inp, "input", "32×32×1", "var(--line)", false)}
          {node(110, 20, 72, maps.e1, "encode", "32×32×8", "var(--link-1)", lE.on)}
          {node(200, 110, 54, maps.e2, "encode", "16×16×16", "var(--link-1)", lE.on)}
          {arrow(82, 56, 108, 56, "var(--muted)")}
          {arrow(160, 94, 205, 108, "var(--link-1)")}
          {arrow(240, 166, 282, 196, "var(--link-1)")}
        </g>
        {node(288, 192, 40, maps.m, "bottleneck", "8×8×16", "var(--ink)", false)}
        <g {...lD.props}>
          {node(366, 110, 54, maps.d2, "decode", "16×16×8", "var(--accent)", lD.on)}
          {node(458, 20, 72, maps.d1, "decode", "32×32×8", "var(--accent)", lD.on)}
          {arrow(332, 196, 368, 168, "var(--accent)")}
          {arrow(420, 108, 464, 94, "var(--accent)")}
        </g>
        {node(558, 20, 72, maps.out, "mask", "32×32×5", "var(--link-4)", false)}
        {arrow(530, 56, 556, 56, "var(--muted)")}
        <g {...lS.props} opacity={skips ? 1 : 0.25}>
          {arrow(182, 34, 456, 34, "var(--link-2)", !skips, lS.on ? 4 : 2.5)}
          {arrow(254, 124, 364, 124, "var(--link-2)", !skips, lS.on ? 4 : 2.5)}
          <text x={320} y={26} textAnchor="middle" fontSize={12} fill="var(--link-2)">{skips ? "skip: copy fine detail across" : "skip removed"}</text>
        </g>
        <text x={150} y={290} textAnchor="middle" fontSize={12} fill="var(--link-1)">shrink: see more, less detail</text>
        <text x={470} y={290} textAnchor="middle" fontSize={12} fill="var(--accent)">grow: put detail back</text>
      </svg>
    </div>
  );
}

export const demo: MaskPainterProps = { seed: 4 };
