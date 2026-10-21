"use client";
// @visual view
// @height 760
import { useMemo, useRef, useState } from "react";
import { Button, Frame, Slider, fmt, useRaf } from "../../shared";
import { Pills } from "../aiKit";
import {
  CLS_LAYOUT, anchorsAt, area, boxDeltas, evaluate, intersection, iou, labelAnchors, makeScene, nmsTrace, slidingWindow, type Box, type Det, type Params,
} from "@/lib/ml/vision2";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { Loading, PixelImage, SHAPE_ICON, className, shapeColor, useModel } from "./parts";

type Mode = "iou" | "nms" | "anchors";
export type IoUNMSLabProps = {
  /** which lab: "iou" (drag two boxes), "nms" (detector + step-by-step non-maximum suppression), "anchors" (anchor matching). Default "iou". */
  mode?: Mode;
  /** modes offered in the picker (default all three; one entry hides the picker) */
  modes?: Mode[];
  /** NMS IoU threshold (default 0.3) */
  nmsIou?: number;
  /** NMS: minimum detection score (default 0.6) */
  minScore?: number;
  /** scene seed (default 3) */
  seed?: number;
  title?: string;
  /** on: "iou" (IoU of the two boxes / of the ground truth with the best anchor), "kept" (boxes left after NMS),
   * "steps" (NMS steps taken), "ap" (average precision at IoU 0.5 after NMS), "falsePositives", "positives" (positive anchors in the whole grid) */
  task?: TaskSpec & { on?: "iou" | "kept" | "steps" | "ap" | "falsePositives" | "positives" };
};

const S = 48; // scene side, pixels
const U = 400 / S; // SVG units per pixel

/**
 * IoUNMSLab — the geometry of object detection, three labs in one. IoU: drag (or arrow-key) two boxes; the
 * intersection is shaded, the union outlined, and IoU = |A∩B| / |A∪B| updates live. NMS: a real sliding-window detector
 * (the trained ShapeNet CNN applied to every 16/22/28-px window, stride 2) fires dozens of overlapping boxes on a 48×48
 * scene; greedy non-maximum suppression then runs step by step (keep the best box, delete same-class boxes overlapping it
 * by more than the IoU threshold, repeat). Readouts: candidates, kept, true/false positives at IoU ≥ 0.5, AP. Anchors:
 * a 6×6 feature grid (stride 8) with 3 scales × 3 aspect ratios per cell; drag the ground-truth box and see which
 * anchors become positive (IoU ≥ 0.5 or best), ignored (0.4–0.5) or negative, plus the regression targets.
 * Links: "inter" (2 green, intersection), "union" (5 accent, union outline), "thr" (3 yellow, NMS threshold), "score" (1 blue, score threshold), "anchor" (4 pink, anchors).
 */
export function IoUNMSLab({ mode: m0 = "iou", modes = ["iou", "nms", "anchors"], nmsIou = 0.3, minScore = 0.6, seed = 3, title = "Boxes, overlaps and suppression", task }: IoUNMSLabProps) {
  const [mode, setMode] = useState<Mode>(m0);
  const model = useModel("vision2-cls", CLS_LAYOUT);
  return (
    <Frame title={title} desc={mode === "iou" ? "Two draggable boxes with their intersection over union." : mode === "nms" ? "A sliding-window detector's boxes pruned by non-maximum suppression." : "Anchor boxes matched to a ground-truth box by IoU."}>
      {modes.length > 1 && (
        <div className="mb-3">
          <Pills label="Lab" value={mode} onChange={setMode} options={modes.map((v) => ({ v, label: v === "iou" ? "IoU" : v === "nms" ? "Detector + NMS" : "Anchors" }))} />
        </div>
      )}
      {mode === "iou" && <IoULab task={task} />}
      {mode === "nms" && (model ? <NmsLab model={model} nmsIou={nmsIou} minScore={minScore} seed0={seed} task={task} /> : <Loading what="the detector" />)}
      {mode === "anchors" && <AnchorLab task={task} />}
    </Frame>
  );
}

// ------------------------------------------------------------- draggable boxes

type DragKind = "move" | "resize";
function svgXY(e: React.PointerEvent, svg: SVGSVGElement, W: number, H: number) {
  const r = svg.getBoundingClientRect();
  return [((e.clientX - r.left) / r.width) * W, ((e.clientY - r.top) / r.height) * H] as const;
}
const clampBox = (b: Box, W: number, H: number, min = 12): Box => {
  const w = Math.max(min, Math.min(W, b.x1 - b.x0)), h = Math.max(min, Math.min(H, b.y1 - b.y0));
  const x0 = Math.max(0, Math.min(W - w, b.x0)), y0 = Math.max(0, Math.min(H - h, b.y0));
  return { x0, y0, x1: x0 + w, y1: y0 + h };
};
function useBoxes(init: Box[], W: number, H: number) {
  const [boxes, setBoxes] = useState(init);
  const drag = useRef<{ i: number; kind: DragKind; px: number; py: number; b: Box } | null>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const start = (i: number, kind: DragKind) => (e: React.PointerEvent) => {
    if (!svgRef.current) return;
    e.stopPropagation();
    (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
    const [px, py] = svgXY(e, svgRef.current, W, H);
    drag.current = { i, kind, px, py, b: boxes[i] };
  };
  const move = (e: React.PointerEvent) => {
    const d = drag.current;
    if (!d || !svgRef.current) return;
    const [px, py] = svgXY(e, svgRef.current, W, H);
    const dx = px - d.px, dy = py - d.py;
    const nb = d.kind === "move" ? { x0: d.b.x0 + dx, y0: d.b.y0 + dy, x1: d.b.x1 + dx, y1: d.b.y1 + dy } : { ...d.b, x1: d.b.x1 + dx, y1: d.b.y1 + dy };
    setBoxes((bs) => bs.map((b, k) => (k === d.i ? clampBox(nb, W, H) : b)));
  };
  const end = () => (drag.current = null);
  const key = (i: number, step: number) => (e: React.KeyboardEvent) => {
    const k = e.key;
    const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[k];
    if (!d) return;
    e.preventDefault();
    const [dx, dy] = [d[0] * step, d[1] * step];
    setBoxes((bs) => bs.map((b, j) => (j !== i ? b : clampBox(e.shiftKey ? { ...b, x1: b.x1 + dx, y1: b.y1 + dy } : { x0: b.x0 + dx, y0: b.y0 + dy, x1: b.x1 + dx, y1: b.y1 + dy }, W, H))));
  };
  return { boxes, setBoxes, svgRef, start, move, end, key };
}

function DragBox({ b, i, color, label, on, start, keyH, dashed = false }: { b: Box; i: number; color: string; label: string; on?: boolean; start: (i: number, k: DragKind) => (e: React.PointerEvent) => void; keyH: (e: React.KeyboardEvent) => void; dashed?: boolean }) {
  return (
    <g tabIndex={0} role="button" aria-label={`${label}: arrow keys move it, Shift + arrows resize it`} onKeyDown={keyH} className="cursor-move outline-none focus-visible:[&>rect:first-child]:stroke-[5]">
      <rect x={b.x0} y={b.y0} width={b.x1 - b.x0} height={b.y1 - b.y0} fill={color} fillOpacity={0.08} stroke={color} strokeWidth={on ? 5 : 3} strokeDasharray={dashed ? "8 5" : undefined} onPointerDown={start(i, "move")} style={{ touchAction: "none" }} />
      <rect x={b.x1 - 11} y={b.y1 - 11} width={22} height={22} rx={5} fill={color} onPointerDown={start(i, "resize")} className="cursor-nwse-resize" style={{ touchAction: "none" }} />
      <text x={b.x0 + 6} y={b.y0 + 20} fontSize={16} fontWeight={700} fill={color} pointerEvents="none">{label}</text>
    </g>
  );
}

// ------------------------------------------------------------- IoU

function IoULab({ task }: { task?: IoUNMSLabProps["task"] }) {
  const W = 400, H = 280;
  const { boxes, svgRef, start, move, end, key } = useBoxes([{ x0: 60, y0: 50, x1: 220, y1: 190 }, { x0: 150, y0: 100, x1: 330, y1: 240 }], W, H);
  const [a, b] = boxes;
  const I = intersection(a, b), Uu = area(a) + area(b) - I, v = iou(a, b);
  const ib: Box = { x0: Math.max(a.x0, b.x0), y0: Math.max(a.y0, b.y0), x1: Math.min(a.x1, b.x1), y1: Math.min(a.y1, b.y1) };
  const lI = useLink("inter"), lU = useLink("union");
  const done = useTask(task, v);
  const unit = (n: number) => fmt(n / 100, 0); // 10×10 SVG units = 1 square
  return (
    <div>
      <TaskBanner task={task} done={done} />
      <svg ref={svgRef} viewBox={`0 0 ${W} ${H}`} className="mx-auto block w-full max-w-2xl touch-none select-none rounded-lg border border-line" role="group" aria-label={`Two boxes. IoU ${fmt(v, 2)}.`} onPointerMove={move} onPointerUp={end} onPointerCancel={end}>
        <defs>
          <pattern id="iou-grid" width={20} height={20} patternUnits="userSpaceOnUse"><path d="M20 0H0V20" fill="none" stroke="var(--line)" strokeWidth={0.6} /></pattern>
        </defs>
        <rect width={W} height={H} fill="url(#iou-grid)" />
        <g {...lU.props}>
          <path d={`M${a.x0} ${a.y0}H${a.x1}V${a.y1}H${a.x0}Z M${b.x0} ${b.y0}H${b.x1}V${b.y1}H${b.x0}Z`} fill="var(--accent)" fillOpacity={lU.on ? 0.18 : 0.06} stroke="none" />
        </g>
        {I > 0 && <rect {...lI.props} x={ib.x0} y={ib.y0} width={ib.x1 - ib.x0} height={ib.y1 - ib.y0} fill="var(--link-2)" fillOpacity={lI.on ? 0.75 : 0.5} />}
        <DragBox b={a} i={0} color="var(--link-1)" label="A" start={start} keyH={key(0, 10)} />
        <DragBox b={b} i={1} color="var(--accent)" label="B" start={start} keyH={key(1, 10)} />
      </svg>
      <div className="mt-3 grid gap-2 font-mono text-sm tabular-nums sm:grid-cols-[auto_1fr] sm:items-center sm:gap-4">
        <p className="m-0" aria-live="polite">
          <span style={{ color: "var(--link-2)" }}>overlap {unit(I)}</span> ÷ <span style={{ color: "var(--accent)" }}>together {unit(Uu)}</span> = <strong className="text-lg">IoU {fmt(v, 2)}</strong>
        </p>
        <span className="relative block h-4 overflow-hidden rounded bg-line/50" aria-hidden>
          <span className="absolute inset-y-0 left-0" style={{ width: `${v * 100}%`, background: "var(--link-2)" }} />
          <span className="absolute inset-y-0 border-l-2 border-dashed border-ink" style={{ left: "50%" }} />
        </span>
      </div>
      <p className="mt-1 text-xs text-muted">Areas in grid squares. The dashed line is IoU 0.5, the usual “close enough to count as a hit”.</p>
    </div>
  );
}

// ------------------------------------------------------------- NMS

function NmsLab({ model, nmsIou, minScore, seed0, task }: { model: Params; nmsIou: number; minScore: number; seed0: number; task?: IoUNMSLabProps["task"] }) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const [seed, setSeed] = useState(seed0);
  const [thr, setThr] = useState(nmsIou);
  const [minS, setMinS] = useState(minScore);
  const [agnostic, setAgnostic] = useState(false);
  const [showGT, setShowGT] = useState(false);
  const [stepN, setStepN] = useState(0);
  const [playing, setPlaying] = useState(false);
  const scene = useMemo(() => makeScene(seed * 7 + 1, S, S, 3 + (seed % 2), 6, 10), [seed]);
  const raw = useMemo(() => slidingWindow(model, scene, [16, 22, 28], 2, 0.5, 0.85), [model, scene]);
  const dets = useMemo(() => raw.filter((d) => d.score >= minS), [raw, minS]);
  const trace = useMemo(() => nmsTrace(dets, thr, agnostic), [dets, thr, agnostic]);
  const total = trace.steps.length;
  const n = Math.min(stepN, total);
  const keptSet = new Set(trace.steps.slice(0, n).map((s) => s.keep));
  const goneSet = new Set(trace.steps.slice(0, n).flatMap((s) => s.suppressed));
  const cur = n > 0 ? trace.steps[n - 1] : null;
  const finished = n >= total;
  const kept = trace.kept.slice(0, n).map((i) => dets[i]);
  const evalAll = useMemo(() => evaluate(trace.kept.map((i) => dets[i]), scene.boxes, 0.5), [trace, dets, scene]);
  const ev = finished ? evalAll : evaluate(kept, scene.boxes, 0.5);
  const tpCount = ev.tp.filter(Boolean).length;
  const fp = ev.tp.length - tpCount;
  const lT = useLink("thr"), lS = useLink("score");
  const step = () => {
    if (n >= total) return;
    const s = trace.steps[n];
    setStepN(n + 1);
    const d = dets[s.keep];
    announce(`Kept a ${className(d.cls)} box with score ${fmt(d.score * 100, 0)} percent; removed ${s.suppressed.length} overlapping boxes.`);
  };
  const reset = () => { setStepN(0); setPlaying(false); };
  const timer = useRef(0);
  useRaf(playing && !reduced, (dt) => {
    timer.current += dt;
    if (timer.current < 0.45) return;
    timer.current = 0;
    if (n >= total) { setPlaying(false); return; }
    step();
  });

  const value = (() => {
    switch (task?.on) {
      case "kept": return finished ? kept.length : Infinity;
      case "steps": return n;
      case "ap": return finished ? evalAll.ap : 0;
      case "falsePositives": return finished ? fp : Infinity;
      default: return finished ? evalAll.ap : 0;
    }
  })();
  const done = useTask(task, value);
  const toPx = (v: number) => v * U;
  const boxEl = (d: Det, i: number) => {
    const isKept = keptSet.has(i), isGone = goneSet.has(i), isCur = cur?.keep === i, isSup = cur?.suppressed.includes(i);
    if (isGone && !isSup) return null;
    const c = shapeColor(d.cls);
    return (
      <rect
        key={i}
        x={toPx(d.x0)}
        y={toPx(d.y0)}
        width={toPx(d.x1 - d.x0)}
        height={toPx(d.y1 - d.y0)}
        fill="none"
        stroke={isSup ? "var(--bad)" : c}
        strokeWidth={isCur ? 6 : isKept ? 4 : 1.2}
        strokeOpacity={isKept || isSup ? 1 : 0.25 + 0.5 * d.score}
        strokeDasharray={isSup ? "6 5" : undefined}
      />
    );
  };
  return (
    <div>
      <TaskBanner task={task} done={done} />
      <div className="grid gap-4 md:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)]">
        <div className="relative">
          <PixelImage img={scene.img} W={S} H={S} label={`A scene with ${scene.shapes.length} shapes`} />
          <svg viewBox="0 0 400 400" className="pointer-events-none absolute inset-0 h-full w-full" aria-hidden>
            {dets.map(boxEl)}
            {keptSet.size > 0 && kept.map((d, k) => (
              <text key={k} x={toPx(d.x0) + 4} y={Math.max(14, toPx(d.y0) - 4)} fontSize={13} fontWeight={700} fill={shapeColor(d.cls)}>{SHAPE_ICON[d.cls]} {fmt(d.score * 100, 0)}%</text>
            ))}
            {showGT && scene.boxes.map((b, k) => <rect key={k} x={toPx(b.x0)} y={toPx(b.y0)} width={toPx(b.x1 - b.x0)} height={toPx(b.y1 - b.y0)} fill="none" stroke="var(--ink)" strokeWidth={2} strokeDasharray="3 4" />)}
          </svg>
        </div>
        <div className="min-w-0 font-mono text-sm tabular-nums">
          <p className="m-0" aria-live="polite">
            {n === 0 ? <>The detector fired <strong>{dets.length}</strong> boxes for {scene.shapes.length} shapes. Too many!</> : cur ? <>Step {n}/{total}: keep the best remaining box ({SHAPE_ICON[dets[cur.keep].cls]} {fmt(dets[cur.keep].score * 100, 0)}%), delete <span className="text-bad">{cur.suppressed.length}</span> that overlap it by more than {fmt(thr, 2)}.</> : null}
          </p>
          <ul className="mt-2 list-none space-y-0.5 p-0 text-xs">
            <li>candidate boxes: {dets.length}</li>
            <li>kept so far: {keptSet.size}{finished && n > 0 ? " (done)" : ""}</li>
            <li>removed so far: {goneSet.size}</li>
            {finished && n > 0 && (
              <>
                <li style={{ color: "var(--ok)" }}>hits (IoU ≥ 0.5 with a real shape): {tpCount} of {scene.boxes.length}</li>
                <li className={fp ? "text-bad" : ""}>false alarms: {fp}</li>
                <li>average precision AP₅₀: {fmt(evalAll.ap, 2)}</li>
              </>
            )}
          </ul>
          <div className="mt-3 flex flex-wrap gap-2">
            <Button onClick={step}>Step ▸</Button>
            <Button onClick={() => (reduced ? setStepN(total) : setPlaying((p) => !p))} pressed={playing}>{playing ? "❚❚ Pause" : "▶ Run NMS"}</Button>
            <Button onClick={reset}>↺ Reset</Button>
            <Button onClick={() => { setSeed((s) => s + 1); reset(); }}>New scene</Button>
            <Button pressed={showGT} onClick={() => setShowGT((g) => !g)}>Show true boxes</Button>
          </div>
        </div>
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-3">
        <span className="contents" {...lT.props}><Slider label="NMS overlap limit" value={thr} min={0.05} max={0.95} step={0.05} onChange={(v) => { setThr(v); reset(); }} format={(v) => fmt(v, 2)} color="var(--link-3)" /></span>
        <span className="contents" {...lS.props}><Slider label="Min score" value={minS} min={0.5} max={0.99} step={0.01} onChange={(v) => { setMinS(v); reset(); }} format={(v) => fmt(v, 2)} color="var(--link-1)" /></span>
        <Button pressed={agnostic} onClick={() => { setAgnostic((a) => !a); reset(); }}>{agnostic ? "Class-agnostic NMS" : "Per-class NMS"}</Button>
      </div>
    </div>
  );
}

// ------------------------------------------------------------- anchors

const SCALES = [12, 20, 32], RATIOS = [0.5, 1, 2], STRIDE = 8;
function AnchorLab({ task }: { task?: IoUNMSLabProps["task"] }) {
  const W = 400;
  const k = W / S; // svg units per pixel
  const { boxes, svgRef, start, move, end, key } = useBoxes([{ x0: 14 * k, y0: 10 * k, x1: 34 * k, y1: 22 * k }], W, W);
  const gtPx: Box = { x0: boxes[0].x0 / k, y0: boxes[0].y0 / k, x1: boxes[0].x1 / k, y1: boxes[0].y1 / k };
  const cells = S / STRIDE;
  const cx0 = Math.min(cells - 1, Math.max(0, Math.floor(((gtPx.x0 + gtPx.x1) / 2) / STRIDE)));
  const cy0 = Math.min(cells - 1, Math.max(0, Math.floor(((gtPx.y0 + gtPx.y1) / 2) / STRIDE)));
  const [cell, setCell] = useState<[number, number] | null>(null);
  const [ci, cj] = cell ?? [cx0, cy0];
  const anchors = anchorsAt((ci + 0.5) * STRIDE, (cj + 0.5) * STRIDE, SCALES, RATIOS);
  const ious = anchors.map((a) => iou(a, gtPx));
  // labels over the whole grid (positives = IoU ≥ 0.5 or the single best anchor overall)
  const all = useMemo(() => {
    const out: Box[] = [];
    for (let j = 0; j < cells; j++) for (let i = 0; i < cells; i++) out.push(...anchorsAt((i + 0.5) * STRIDE, (j + 0.5) * STRIDE, SCALES, RATIOS));
    return out;
  }, [cells]);
  const labs = labelAnchors(all, gtPx);
  const pos = labs.filter((v) => v === 1).length, ign = labs.filter((v) => v === -1).length;
  const cellBase = (cj * cells + ci) * 9;
  const best = ious.indexOf(Math.max(...ious));
  const deltas = boxDeltas(anchors[best], gtPx);
  const lA = useLink("anchor");
  const value = task?.on === "positives" ? pos : Math.max(...ious);
  const done = useTask(task, value);
  const pick = (e: React.PointerEvent) => {
    if (!svgRef.current) return;
    const r = svgRef.current.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * S, py = ((e.clientY - r.top) / r.height) * S;
    setCell([Math.min(cells - 1, Math.floor(px / STRIDE)), Math.min(cells - 1, Math.floor(py / STRIDE))]);
  };
  return (
    <div>
      <TaskBanner task={task} done={done} />
      <div className="grid gap-4 md:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)]">
        <svg ref={svgRef} viewBox={`0 0 ${W} ${W}`} className="w-full touch-none select-none rounded-lg border border-line" role="group" aria-label={`Anchor grid. Best anchor IoU ${fmt(Math.max(...ious), 2)}; ${pos} positive anchors.`} onPointerMove={move} onPointerUp={end} onPointerCancel={end} onPointerDown={pick}>
          {Array.from({ length: cells + 1 }, (_, i) => (
            <g key={i} stroke="var(--line)">
              <line x1={i * STRIDE * k} x2={i * STRIDE * k} y1={0} y2={W} />
              <line y1={i * STRIDE * k} y2={i * STRIDE * k} x1={0} x2={W} />
            </g>
          ))}
          {all.map((a, q) => (labs[q] === 1 ? <circle key={q} cx={((a.x0 + a.x1) / 2) * k} cy={((a.y0 + a.y1) / 2) * k} r={5} fill="var(--link-2)" /> : null))}
          <rect x={ci * STRIDE * k} y={cj * STRIDE * k} width={STRIDE * k} height={STRIDE * k} fill="var(--link-4)" fillOpacity={0.15} />
          <g {...lA.props}>
            {anchors.map((a, q) => {
              const lab = labs[cellBase + q];
              return (
                <rect key={q} x={a.x0 * k} y={a.y0 * k} width={(a.x1 - a.x0) * k} height={(a.y1 - a.y0) * k} fill="none" pointerEvents="none"
                  stroke={lab === 1 ? "var(--link-2)" : lab === -1 ? "var(--link-3)" : "var(--link-4)"}
                  strokeOpacity={lab === 0 ? (lA.on ? 0.8 : 0.4) : 1} strokeWidth={lab === 1 ? 4 : 1.5} strokeDasharray={lab === -1 ? "6 4" : undefined} />
              );
            })}
          </g>
          <DragBox b={boxes[0]} i={0} color="var(--accent)" label="object" start={start} keyH={key(0, k)} />
        </svg>
        <div className="min-w-0 font-mono text-xs tabular-nums">
          <p className="m-0 text-sm">Cell ({ci + 1}, {cj + 1}) has 9 anchors: 3 sizes × 3 shapes. Tap a cell to inspect it.</p>
          <ul className="mt-2 list-none space-y-0.5 p-0">
            {anchors.map((a, q) => {
              const lab = labs[cellBase + q];
              return (
                <li key={q} style={{ color: lab === 1 ? "var(--link-2)" : lab === -1 ? "var(--link-3)" : undefined }} className={lab === 0 ? "text-muted" : ""}>
                  {SCALES[Math.floor(q / 3)]}px, {["tall", "square", "wide"][q % 3]}: IoU {fmt(ious[q], 2)} {lab === 1 ? "✓ positive" : lab === -1 ? "· ignored" : ""}
                </li>
              );
            })}
          </ul>
          <p className="mt-2">positive anchors in the whole grid: <strong style={{ color: "var(--link-2)" }}>{pos}</strong> · ignored: {ign} · negative: {labs.length - pos - ign}</p>
          <p className="mt-2 text-muted">The best anchor here is told to shift by (tx, ty) = ({fmt(deltas[0], 2)}, {fmt(deltas[1], 2)}) and stretch by (tw, th) = ({fmt(deltas[2], 2)}, {fmt(deltas[3], 2)}).</p>
        </div>
      </div>
    </div>
  );
}

export const demo: IoUNMSLabProps = { mode: "iou" };
