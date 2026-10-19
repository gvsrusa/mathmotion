"use client";
// @visual view
// @height 700
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { Choice, polyD, svgXY, tempRGB } from "../fourier/kit";
import { HeatEngine, type HeatMsg, type HeatSnap } from "./heatEngine";
import { stableR, total, type HeatBC } from "@/lib/math/pde";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

type Preset2 = "spot" | "split" | "two" | "random" | "flat";
type PresetRod = "spike" | "step" | "sine" | "flat";

export type HeatGridProps = {
  /** "plate" = 2D grid painted with a brush (default); "rod" = 1D rod with a temperature curve you draw. */
  mode?: "plate" | "rod";
  /** Starting temperatures. Plate: "spot" | "split" | "two" | "random" | "flat". Rod: "spike" | "step" | "sine" | "flat". */
  preset?: Preset2 | PresetRod;
  /** Boundary condition: "dirichlet" (edges held at 0), "insulated" (no heat escapes), "periodic" (wrap-around). Default "insulated". */
  bc?: HeatBC;
  /** Show the boundary-condition buttons (default true). */
  bcToggle?: boolean;
  /** Plate columns (default 64; rows = 5/8 of that). Rod cells (default 80). */
  cells?: number;
  /** Start running (default false). */
  autoplay?: boolean;
  title?: string;
  /**
   * on: "time" (simulated time κt/Δx²), "total" (Σ temperatures = total heat), "max" (hottest cell),
   * "spread" (max − min), "paints" (number of brush strokes / drawn curves), "bc" (0 dirichlet, 1 insulated, 2 periodic).
   */
  task?: TaskSpec & { on?: "time" | "total" | "max" | "spread" | "paints" | "bc" };
};

const BCS: { id: HeatBC; label: string }[] = [
  { id: "dirichlet", label: "Edges held at 0" },
  { id: "insulated", label: "Insulated" },
  { id: "periodic", label: "Wrap-around" },
];

function initial(mode: "plate" | "rod", preset: string, w: number, h: number) {
  const u = new Float64Array(w * h);
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) * 2 - 1;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const fx = x / (w - 1);
      if (mode === "rod") {
        if (preset === "spike") u[i] = Math.abs(fx - 0.5) < 0.08 ? 1 : 0;
        else if (preset === "step") u[i] = fx < 0.5 ? 1 : -1;
        else if (preset === "sine") u[i] = Math.sin(Math.PI * fx) * 0.6 + 0.4 * Math.sin(5 * Math.PI * fx);
        continue;
      }
      const dx = x - w / 2;
      const dy = y - h / 2;
      if (preset === "spot") u[i] = Math.hypot(dx, dy) < h * 0.18 ? 1 : 0;
      else if (preset === "split") u[i] = x < w / 2 ? 1 : -1;
      else if (preset === "two") u[i] = Math.hypot(x - w * 0.3, dy) < h * 0.16 ? 1 : Math.hypot(x - w * 0.7, dy) < h * 0.16 ? -1 : 0;
      else if (preset === "random") u[i] = rnd();
    }
  if (mode === "plate" && preset === "random") {
    // smooth the noise a little so it looks like blotches, not static
    const e = new HeatEngine();
    e.handle({ cmd: "init", w, h, u, bc: "periodic", edge: 0, r: 0.24 });
    e.handle({ cmd: "step", n: 6 });
    const s = e.u;
    let m = 0;
    for (let k = 0; k < s.length; k++) m = Math.max(m, Math.abs(s[k]));
    for (let k = 0; k < s.length; k++) u[k] = s[k] / m;
  }
  return u;
}

/** Simulation port: a Web Worker when available, else the same engine on the main thread. */
function useHeatPort(onSnap: (s: HeatSnap) => void) {
  const cb = useRef(onSnap);
  useEffect(() => {
    cb.current = onSnap;
  });
  const st = useRef<{ worker: Worker | null; local: HeatEngine | null; pending: number; last: HeatMsg | null; threaded: boolean }>({
    worker: null,
    local: null,
    pending: 0,
    last: null,
    threaded: false,
  });
  useEffect(() => {
    const s = st.current;
    s.pending = 0;
    try {
      const w = new Worker(new URL("./heat.worker.ts", import.meta.url));
      w.onmessage = (e: MessageEvent<HeatSnap>) => {
        s.pending = Math.max(0, s.pending - 1);
        cb.current(e.data);
      };
      w.onerror = () => {
        w.terminate();
        s.worker = null;
        s.pending = 0;
        s.local = new HeatEngine();
        if (s.last) cb.current(s.local.handle(s.last));
      };
      s.worker = w;
    } catch {
      s.local = new HeatEngine();
    }
    return () => {
      s.worker?.terminate();
      s.worker = null;
      s.pending = 0;
    };
  }, []);
  const post = useCallback((m: HeatMsg) => {
    const s = st.current;
    if (m.cmd === "init") s.last = m;
    if (s.worker) {
      s.pending++;
      s.worker.postMessage(m);
    } else {
      s.local ??= new HeatEngine();
      cb.current(s.local.handle(m));
    }
  }, []);
  const busy = useCallback(() => st.current.pending > 0, []);
  return { post, busy };
}

/**
 * HeatGrid — the heat equation u_t = κ∇²u, live. Plate mode: a 2D grid (orange hot, blue cold) you
 * paint with a Hot/Cold brush (pointer, or keyboard: arrows move the cursor, Space paints, H/C
 * switch brush). Every step each cell moves toward the average of its four neighbours by the
 * explicit finite-difference scheme uᵢⱼ += r(neighbours − 4uᵢⱼ), r = 0.24 (stable for r ≤ ¼), run in
 * a Web Worker (main-thread fallback). Rod mode: a 1D rod with its temperature curve below; drag on
 * the graph to draw a profile (keyboard: ←/→ move, ↑/↓ heat/cool). Boundary buttons: edges held
 * at 0, insulated (total heat conserved), wrap-around. Links: "hot" (5 accent, hot regions / curve),
 * "cold" (1 blue), "edge" (3 yellow, the boundary), "total" (2 green, total-heat readout).
 */
export function HeatGrid({ mode = "plate", preset, bc: bc0 = "insulated", bcToggle = true, cells, autoplay = false, title, task }: HeatGridProps) {
  const rod = mode === "rod";
  const W = cells ?? (rod ? 80 : 64);
  const H = rod ? 1 : Math.round(W * 0.625);
  const p0 = preset ?? (rod ? "spike" : "spot");
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [bc, setBc] = useState<HeatBC>(bc0);
  const [pre, setPre] = useState<string>(p0);
  const [playing, setPlaying] = useState(autoplay);
  const [speed, setSpeed] = useState(rod ? 3 : 2);
  const [brush, setBrush] = useState<1 | -1>(1);
  const [snap, setSnap] = useState<HeatSnap | null>(null);
  const [cursor, setCursor] = useState<[number, number]>([Math.floor(W / 2), Math.floor(H / 2)]);
  const [paints, setPaints] = useState(0);
  const canvas = useRef<HTMLCanvasElement>(null);
  const graph = useRef<SVGSVGElement>(null);
  const painting = useRef<{ on: boolean; last: [number, number] | null }>({ on: false, last: null });
  const lHot = useLink("hot");
  const lCold = useLink("cold");
  const lEdge = useLink("edge");
  const lTot = useLink("total");
  const r = rod ? 0.45 : stableR(2) - 0.01;

  const draw = useCallback(
    (s: HeatSnap) => {
      setSnap(s);
      const cv = canvas.current;
      if (!cv) return;
      const ctx = cv.getContext("2d");
      if (!ctx) return;
      const img = ctx.createImageData(W, H);
      for (let i = 0; i < s.u.length; i++) {
        const [cr, cg, cb] = tempRGB(s.u[i]);
        img.data[4 * i] = cr;
        img.data[4 * i + 1] = cg;
        img.data[4 * i + 2] = cb;
        img.data[4 * i + 3] = 255;
      }
      ctx.putImageData(img, 0, 0);
    },
    [W, H],
  );
  const { post, busy } = useHeatPort(draw);

  const reset = useCallback(
    (p: string, b: HeatBC = bc) => {
      const u = initial(rod ? "rod" : "plate", p, W, H);
      post({ cmd: "init", w: W, h: H, u, bc: b, edge: 0, r });
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [W, H, rod, r, post],
  );
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => reset(p0, bc0), [reset]);

  useRaf(playing, () => {
    if (!busy()) post({ cmd: "step", n: rod ? speed * 2 : speed });
  });

  // reduced motion: no animation loop — offer a big "jump ahead" step instead
  const jump = () => post({ cmd: "step", n: rod ? 400 : 200 });

  const paintAt = (x: number, y: number) => post({ cmd: "paint", x, y, rad: rod ? 2.5 : 3.2, v: brush });

  // ----- plate pointer painting -----
  const cellOf = (e: React.PointerEvent): [number, number] => {
    const rc = (e.currentTarget as HTMLElement).getBoundingClientRect();
    return [Math.max(0, Math.min(W - 1, ((e.clientX - rc.left) / rc.width) * W - 0.5)), Math.max(0, Math.min(H - 1, ((e.clientY - rc.top) / rc.height) * H - 0.5))];
  };
  const plateDown = (e: React.PointerEvent) => {
    (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
    painting.current = { on: true, last: null };
    const c = cellOf(e);
    paintAt(c[0], c[1]);
    setCursor([Math.round(c[0]), Math.round(c[1])]);
  };
  const plateMove = (e: React.PointerEvent) => {
    if (!painting.current.on) return;
    const c = cellOf(e);
    paintAt(c[0], c[1]);
  };
  const plateUp = () => {
    if (!painting.current.on) return;
    painting.current.on = false;
    setPaints((v) => v + 1);
  };
  const plateKey = (e: React.KeyboardEvent) => {
    const mv: Record<string, [number, number]> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
    const k = e.shiftKey ? 4 : 1;
    if (mv[e.key]) {
      e.preventDefault();
      setCursor(([x, y]) => [Math.max(0, Math.min(W - 1, x + mv[e.key][0] * k)), Math.max(0, Math.min(H - 1, y + mv[e.key][1] * k))]);
    } else if (e.key === " " || e.key === "Enter") {
      e.preventDefault();
      paintAt(cursor[0], cursor[1]);
      setPaints((v) => v + 1);
      announce(`Painted ${brush > 0 ? "hot" : "cold"} at column ${cursor[0] + 1}, row ${cursor[1] + 1}.`);
    } else if (e.key === "h" || e.key === "c") {
      setBrush(e.key === "h" ? 1 : -1);
      announce(e.key === "h" ? "Hot brush" : "Cold brush");
    }
  };

  // ----- rod graph -----
  const GW = 800;
  const GH = 300;
  const BAR = 44;
  const gx = (i: number) => 20 + (i / (W - 1)) * (GW - 40);
  const gy = (v: number) => BAR + 26 + ((1 - v) / 2) * (GH - BAR - 46);
  const graphSet = (e: React.PointerEvent) => {
    const [px, py] = svgXY(graph.current!, e);
    const i = Math.round(((px - 20) / (GW - 40)) * (W - 1));
    const v = Math.max(-1, Math.min(1, 1 - ((py - BAR - 26) / (GH - BAR - 46)) * 2));
    const last = painting.current.last;
    // fill every cell between the previous and current pointer position
    if (last) {
      const [i0, v0] = last;
      const n = Math.abs(i - i0);
      for (let k = 1; k <= n; k++) {
        const ii = i0 + Math.sign(i - i0) * k;
        if (ii >= 0 && ii < W) post({ cmd: "paint", x: ii, y: 0, rad: 0.5, v: v0 + ((v - v0) * k) / n });
      }
    }
    if (i >= 0 && i < W) post({ cmd: "paint", x: i, y: 0, rad: 0.5, v });
    painting.current.last = [i, v];
    setCursor([Math.max(0, Math.min(W - 1, i)), 0]);
  };
  const rodKey = (e: React.KeyboardEvent) => {
    const i = cursor[0];
    const cur = snap?.u[i] ?? 0;
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      setCursor([Math.max(0, Math.min(W - 1, i + (e.key === "ArrowLeft" ? -1 : 1) * (e.shiftKey ? 5 : 1))), 0]);
    } else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
      e.preventDefault();
      const v = Math.max(-1, Math.min(1, cur + (e.key === "ArrowUp" ? 0.2 : -0.2)));
      post({ cmd: "paint", x: i, y: 0, rad: 2.5, v });
      setPaints((p) => p + 1);
    }
  };

  const initTotal = useMemo(() => total(initial(rod ? "rod" : "plate", pre, W, H)), [rod, pre, W, H]);
  const u = snap?.u;
  const time = (snap?.steps ?? 0) * r;
  const spread = snap ? snap.max - snap.min : NaN;
  const value = !task || !snap ? NaN : task.on === "total" ? snap.total : task.on === "max" ? snap.max : task.on === "spread" ? spread : task.on === "paints" ? paints : task.on === "bc" ? BCS.findIndex((b) => b.id === bc) : time;
  const done = useTask(task, value);

  const status = snap
    ? `Time ${fmt(time, 1)}. Hottest ${fmt(snap.max)}, coldest ${fmt(snap.min)}. Total heat ${fmt(snap.total, 1)}. Boundary: ${BCS.find((b) => b.id === bc)?.label}.`
    : "Loading heat simulation.";

  const presets = rod
    ? [
        { id: "spike", label: "Hot spot" },
        { id: "step", label: "Hot | cold" },
        { id: "sine", label: "Wiggles" },
        { id: "flat", label: "Blank" },
      ]
    : [
        { id: "spot", label: "Hot spot" },
        { id: "split", label: "Hot | cold" },
        { id: "two", label: "Two blobs" },
        { id: "random", label: "Random" },
        { id: "flat", label: "Blank" },
      ];

  const rodCurve = u ? polyD(Array.from(u, (v, i) => [gx(i), gy(v)] as const)) : "";
  const rodHotFill = u ? `${polyD(Array.from(u, (v, i) => [gx(i), gy(Math.max(0, v))] as const))}L${gx(W - 1)},${gy(0)}L${gx(0)},${gy(0)}Z` : "";
  const rodColdFill = u ? `${polyD(Array.from(u, (v, i) => [gx(i), gy(Math.min(0, v))] as const))}L${gx(W - 1)},${gy(0)}L${gx(0)},${gy(0)}Z` : "";

  return (
    <Frame
      title={title ?? (rod ? "Heat flowing along a rod" : "Paint heat, watch it spread")}
      desc={status}
      controls={
        <>
          <Choice label="Start" value={pre} options={presets} onChange={(p) => { setPre(p); reset(p); setPaints(0); }} />
          {bcToggle && (
            <Choice
              label="Edges"
              value={bc}
              options={BCS}
              onChange={(b) => {
                setBc(b);
                post({ cmd: "cfg", bc: b, edge: 0 });
                announce(b === "insulated" ? "Insulated edges: no heat can escape, so the total stays the same." : b === "dirichlet" ? "Edges held at zero: heat drains out through the sides." : "Wrap-around: heat leaving one side comes back on the other.");
              }}
            />
          )}
          {!rod && <Choice label="Brush" value={brush > 0 ? "hot" : "cold"} options={[{ id: "hot", label: "🔥 Hot" }, { id: "cold", label: "❄ Cold" }]} onChange={(b) => setBrush(b === "hot" ? 1 : -1)} />}
          <PlayButton playing={playing} onToggle={() => setPlaying(!playing)} />
          <Button onClick={() => post({ cmd: "step", n: rod ? 3 : 2 })}>Step</Button>
          {reduced && <Button onClick={jump}>Jump ahead ⏭</Button>}
          <Slider label="Speed" value={speed} min={1} max={10} onChange={setSpeed} />
          <p className="w-full font-mono text-sm tabular-nums" aria-live="off">
            t = {fmt(time, 1)}
            <span {...lTot.props} style={{ color: "var(--link-2)", fontWeight: lTot.on ? 700 : undefined }}>
              {"  "}total heat Σu = {snap ? fmt(snap.total, 1) : "…"}
            </span>
            {bc !== "insulated" && bc !== "periodic" && snap && <span className="text-muted"> (started {fmt(initTotal, 1)})</span>}
            <span style={{ color: "var(--accent)" }}>{"  "}max {snap ? fmt(snap.max) : "…"}</span>
            <span style={{ color: "var(--link-1)" }}>{"  "}min {snap ? fmt(snap.min) : "…"}</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {!rod && (
        <div className="relative w-full overflow-hidden rounded-lg" style={{ aspectRatio: `${W} / ${H}`, outline: `${lEdge.on ? 4 : 2}px ${bc === "periodic" ? "dashed" : "solid"} ${bc === "dirichlet" ? "var(--link-3)" : bc === "insulated" ? "var(--muted)" : "var(--line)"}` }} {...lEdge.props}>
          <canvas ref={canvas} width={W} height={H} aria-hidden className="absolute inset-0 h-full w-full" />
          <div
            role="application"
            tabIndex={0}
            aria-label={`Heat plate, ${W} by ${H} cells. Arrow keys move the brush, Space paints ${brush > 0 ? "hot" : "cold"}, H and C switch brush. ${status}`}
            className="absolute inset-0 touch-none outline-none focus-visible:ring-2 focus-visible:ring-accent"
            style={{ cursor: "crosshair" }}
            onPointerDown={plateDown}
            onPointerMove={plateMove}
            onPointerUp={plateUp}
            onPointerCancel={plateUp}
            onKeyDown={plateKey}
          >
            <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" className="pointer-events-none absolute inset-0 h-full w-full" aria-hidden>
              <g {...lHot.props} />
              <rect x={cursor[0] - 2.7} y={cursor[1] - 2.7} width={5.4} height={5.4} rx={2.7} fill="none" stroke={brush > 0 ? "var(--accent)" : "var(--link-1)"} strokeWidth={0.35} opacity={0.9} />
            </svg>
          </div>
        </div>
      )}
      {rod && (
        <div className="relative">
        <svg
          ref={graph}
          viewBox={`0 0 ${GW} ${GH}`}
          className="w-full touch-none select-none"
          role="group"
          aria-label="Rod temperature graph: drag to draw a temperature profile"
          onPointerDown={(e) => {
            (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
            painting.current = { on: true, last: null };
            graphSet(e);
          }}
          onPointerMove={(e) => painting.current.on && graphSet(e)}
          onPointerUp={() => {
            if (painting.current.on) setPaints((p) => p + 1);
            painting.current = { on: false, last: null };
          }}
        >
          {/* the rod itself, coloured by temperature */}
          <rect x={14} y={8} width={GW - 28} height={BAR - 8} rx={8} fill="none" stroke={bc === "dirichlet" ? "var(--link-3)" : "var(--muted)"} strokeWidth={lEdge.on ? 4 : 2} strokeDasharray={bc === "periodic" ? "6 4" : undefined} {...lEdge.props} />
          {u &&
            Array.from(u, (v, i) => {
              const [cr, cg, cb] = tempRGB(v);
              const x0 = 20 + (i / W) * (GW - 40);
              return <rect key={i} x={x0} y={12} width={(GW - 40) / W + 0.6} height={BAR - 16} fill={`rgb(${cr | 0},${cg | 0},${cb | 0})`} />;
            })}
          {/* temperature graph */}
          <line x1={20} x2={GW - 20} y1={gy(0)} y2={gy(0)} stroke="var(--line)" />
          <line x1={20} x2={GW - 20} y1={gy(1)} y2={gy(1)} stroke="var(--line)" strokeDasharray="2 6" />
          <line x1={20} x2={GW - 20} y1={gy(-1)} y2={gy(-1)} stroke="var(--line)" strokeDasharray="2 6" />
          <path d={rodHotFill} fill="var(--accent)" opacity={lHot.on ? 0.45 : 0.18} {...lHot.props} />
          <path d={rodColdFill} fill="var(--link-1)" opacity={lCold.on ? 0.45 : 0.18} {...lCold.props} />
          <path d={rodCurve} fill="none" stroke="var(--ink)" strokeWidth={2.4} />
          <g
            role="slider"
            tabIndex={0}
            aria-label="Temperature at the cursor (left/right move along the rod, up/down heat or cool)"
            aria-valuemin={-1}
            aria-valuemax={1}
            aria-valuenow={Number((u?.[cursor[0]] ?? 0).toFixed(2))}
            aria-valuetext={`cell ${cursor[0] + 1}: ${fmt(u?.[cursor[0]] ?? 0)}`}
            onKeyDown={rodKey}
            className="outline-none [&:focus-visible>circle]:stroke-[var(--accent)]"
          >
            <line x1={gx(cursor[0])} x2={gx(cursor[0])} y1={gy(1)} y2={gy(-1)} stroke="var(--muted)" strokeDasharray="3 4" />
            <circle cx={gx(cursor[0])} cy={gy(u?.[cursor[0]] ?? 0)} r={9} fill="var(--surface)" stroke="var(--ink)" strokeWidth={2} />
          </g>
        </svg>
        {/* in CSS px so they stay readable on phones */}
        <span aria-hidden className="pointer-events-none absolute right-[3%] text-xs text-muted" style={{ bottom: `${100 - (gy(1) / GH) * 100}%` }}>
          hot
        </span>
        <span aria-hidden className="pointer-events-none absolute right-[3%] text-xs text-muted" style={{ top: `${(gy(-1) / GH) * 100}%` }}>
          cold
        </span>
        </div>
      )}
    </Frame>
  );
}

export const demo: HeatGridProps = { mode: "plate", preset: "two" };
