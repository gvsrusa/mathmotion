"use client";
// @visual view
// @height 860
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { makeRng } from "@/lib/ml/nn";
import { eStep, ellipseOf, gaussAt, logLik, mStep, makeClusters, randomInit, CLUSTER_LABELS, type ClusterSet, type Gauss } from "@/lib/ml/cluster";
import { CLASS_NAMES, CLASS_VARS, PX, PY, Pills, classColor, fromPX, fromPY, useThemeRGB } from "../aiKit";
import { Stat, lin, mixRGB, polyPts } from "./parts";

export type EMEllipsesProps = {
  /** dataset: blobs | four | uneven | stretched | moons | rings | bridge | density (default "stretched") */
  preset?: ClusterSet;
  presets?: ClusterSet[];
  n?: number;
  seed?: number;
  /** number of Gaussians (1–5, default 3) */
  k?: number;
  /** keep a small variance floor so no blob can shrink onto one dot (default true; the learner can switch it off) */
  floor?: boolean;
  title?: string;
  /** Visual exercise. `on`: "iterations" (full EM rounds), "loglik" (average log-likelihood per dot), "k". */
  task?: TaskSpec & { on?: "iterations" | "loglik" | "k" };
};

const FLOOR = 2e-3;
const COLLAPSED = 1e-9;

/**
 * EMEllipses — a Gaussian mixture fitted by expectation–maximisation. Each coloured ellipse is one Gaussian "blob"
 * (inner ring 1σ, outer ring 2σ). E-step: every dot is painted with a blend of the blob colours, in proportion to how
 * much each blob explains it (soft membership). M-step: each blob moves to the weighted middle of its dots and
 * stretches/turns to match their spread. Play alternates the two; the chart shows the log-likelihood rising.
 * Drag a blob's centre (keyboard: Tab to it, arrows). Break it: switch off the variance floor and press
 * "Collapse a blob": a blob that sits on one dot can shrink forever and the likelihood shoots to infinity.
 * Links: "mu" (5 accent, centres), "sigma" (1 blue, the ellipses), "pi" (2 green, mixing weights),
 * "resp" (4 pink, the soft-coloured dots), "ll" (3 yellow, log-likelihood).
 */
export function EMEllipses({ preset = "stretched", presets = [], n = 120, seed = 3, k: k0 = 3, floor: f0 = true, title = "Soft teams: blobs that stretch", task }: EMEllipsesProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const rgb = useThemeRGB();
  const [name, setName] = useState(preset);
  const pts = useMemo(() => makeClusters(name, n, seed), [name, n, seed]);
  const [k, setK] = useState(Math.max(1, Math.min(5, k0)));
  const [restart, setRestart] = useState(0);
  const start = (kk: number, r: number) => gaussAt(randomInit(pts, kk, makeRng(seed * 13 + r * 7 + kk)), 0.18);
  const [comps, setComps] = useState<Gauss[]>(() => start(k, 0));
  const [resp, setResp] = useState<number[][] | null>(null);
  const [phase, setPhase] = useState<"E" | "M">("E");
  const [iters, setIters] = useState(0);
  const [hist, setHist] = useState<number[]>(() => [logLik(pts, comps)]);
  const [floor, setFloor] = useState(f0);
  const [playing, setPlaying] = useState(false);
  const [drag, setDrag] = useState<number | null>(null);
  const tick = useRef(0);
  const svg = useRef<SVGSVGElement>(null);
  const [ptsKey, setPtsKey] = useState(pts);

  const reset = (kk = k, r = restart) => {
    const c = start(kk, r);
    setComps(c);
    setResp(null);
    setPhase("E");
    setIters(0);
    setHist([logLik(pts, c)]);
    setPlaying(false);
  };
  if (ptsKey !== pts) {
    setPtsKey(pts);
    reset();
  }

  const ll = logLik(pts, comps);
  const collapsed = comps.some((g) => g.sxx * g.syy - g.sxy * g.sxy < COLLAPSED);
  const doE = () => {
    setResp(eStep(pts, comps));
    setPhase("M");
  };
  const doM = () => {
    const r = resp ?? eStep(pts, comps);
    const next = mStep(pts, r, comps, floor ? FLOOR : 0);
    setComps(next);
    setResp(eStep(pts, next));
    setPhase("E");
    setIters((v) => v + 1);
    const l = logLik(pts, next);
    setHist((h) => [...h, l]);
    announce(`EM round ${iters + 1}: average log-likelihood ${Number.isFinite(l) ? fmt(l, 3) : "infinite"}.`);
  };
  useRaf(playing, (dt) => {
    tick.current += dt;
    if (tick.current > 0.3) {
      tick.current = 0;
      if (iters >= 200) setPlaying(false);
      else if (phase === "E") doE();
      else doM();
    }
  });
  const collapse = () => {
    const i = Math.floor(pts.length / 2);
    const c = comps.map((g, j) => (j === comps.length - 1 ? { w: Math.max(0.05, g.w), mx: pts[i].x, my: pts[i].y, sxx: 1e-4, sxy: 0, syy: 1e-4 } : g));
    const tot = c.reduce((s, g) => s + g.w, 0);
    setComps(c.map((g) => ({ ...g, w: g.w / tot })));
    setResp(null);
    setPhase("E");
    announce("One blob now sits on a single dot with almost no width. Run EM and watch the likelihood.");
  };

  const toPlane = (e: React.PointerEvent) => {
    const r = svg.current!.getBoundingClientRect();
    const c = (v: number) => Math.max(-1, Math.min(1, v));
    return [c(fromPX(((e.clientX - r.left) / r.width) * 400)), c(fromPY(((e.clientY - r.top) / r.height) * 400))] as const;
  };
  const moveMu = (i: number, x: number, y: number) => {
    setComps((c) => c.map((g, j) => (j === i ? { ...g, mx: x, my: y } : g)));
    setResp(null);
    setPhase("E");
  };

  const tv: Record<string, number> = { iterations: iters, loglik: ll, k };
  const done = useTask(task, tv[task?.on ?? "iterations"]);
  const lMu = useLink("mu");
  const lSig = useLink("sigma");
  const lPi = useLink("pi");
  const lR = useLink("resp");
  const lLL = useLink("ll");
  const cols = CLASS_VARS.map((v) => rgb[v as keyof typeof rgb]);

  const finite = hist.map((v) => (Number.isFinite(v) ? v : NaN));
  const hMin = Math.min(...finite.filter(Number.isFinite));
  const hMax = Math.max(...finite.filter(Number.isFinite));
  const cap = Math.max(hMax, hMin + 0.5);
  const sx = lin(0, Math.max(1, hist.length - 1), 36, 212);
  const sy = lin(hMin - 0.05, cap + 0.05, 100, 16);

  const desc = `${k} Gaussian blobs after ${iters} EM rounds on ${pts.length} dots. Weights ${comps.map((g) => fmt(g.w, 2)).join(", ")}. Average log-likelihood ${Number.isFinite(ll) ? fmt(ll, 3) : "infinite"}${collapsed ? "; one blob has collapsed onto a single dot" : ""}. Next step: ${phase === "E" ? "E (soft membership)" : "M (reshape)"}.`;

  return (
    <Frame
      title={title}
      desc={desc}
      controls={
        <>
          <Slider label="blobs k" value={k} min={1} max={5} onChange={(v) => { setK(v); reset(v); }} color="var(--accent)" />
          <Button pressed={floor} onClick={() => setFloor((f) => !f)}>Variance floor {floor ? "on" : "off"}</Button>
          <Button onClick={collapse}>💥 Collapse a blob</Button>
          {presets.length > 0 && <Pills label="Data" value={name} options={presets.map((v) => ({ v, label: CLUSTER_LABELS[v] }))} onChange={setName} />}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <Button pressed={phase === "E"} onClick={doE}>E · Who belongs where?</Button>
        <Button pressed={phase === "M"} onClick={doM}>M · Reshape the blobs</Button>
        {!reduced && <PlayButton playing={playing} onToggle={() => setPlaying((p) => !p)} />}
        <Button onClick={() => { const r = restart + 1; setRestart(r); reset(k, r); }}>🎲 New start</Button>
      </div>
      <div className="grid gap-4 md:grid-cols-[minmax(0,1fr)_14rem]">
        <div className="relative aspect-square w-full overflow-hidden rounded-xl border border-line bg-surface-2">
          <svg
            ref={svg}
            viewBox="0 0 400 400"
            className="absolute inset-0 h-full w-full touch-none select-none"
            role="group"
            aria-label={`${pts.length} dots and ${k} Gaussian blobs. Tab to a blob centre and use the arrow keys to move it.`}
            onPointerMove={(e) => {
              if (drag === null) return;
              const [x, y] = toPlane(e);
              moveMu(drag, x, y);
            }}
            onPointerUp={() => setDrag(null)}
          >
            <path d="M200,0V400M0,200H400" stroke="var(--ink)" strokeOpacity={0.12} />
            {comps.map((g, i) => {
              const e1 = ellipseOf(g, 1);
              const e2 = ellipseOf(g, 2);
              const rot = (-e1.angle * 180) / Math.PI;
              return (
                <g key={`e${i}`} transform={`translate(${PX(g.mx)} ${PY(g.my)}) rotate(${rot})`} {...lSig.props}>
                  <ellipse rx={Math.max(1, e2.rx * 200)} ry={Math.max(1, e2.ry * 200)} fill="none" stroke={classColor(i)} strokeWidth={lSig.on ? 3 : 1.5} strokeDasharray="5 4" />
                  <ellipse rx={Math.max(1, e1.rx * 200)} ry={Math.max(1, e1.ry * 200)} fill={classColor(i)} fillOpacity={0.12 + 0.25 * g.w} stroke={classColor(i)} strokeWidth={lSig.on ? 4 : 2.5} />
                </g>
              );
            })}
            {pts.map((p, i) => (
              <circle key={i} cx={PX(p.x)} cy={PY(p.y)} r={5} fill={resp ? mixRGB(cols, resp[i]) : "var(--muted)"} stroke={lR.on ? "var(--link-4)" : "var(--surface)"} strokeWidth={lR.on ? 2.5 : 1} />
            ))}
            {comps.map((g, i) => (
              <g
                key={`m${i}`}
                role="slider"
                tabIndex={0}
                aria-label={`Centre of the ${CLASS_NAMES[i]} blob`}
                aria-valuenow={Math.round(g.mx * 100)}
                aria-valuemin={-100}
                aria-valuemax={100}
                aria-valuetext={`at ${fmt(g.mx)}, ${fmt(g.my)}, weight ${fmt(g.w, 2)}`}
                className="cursor-grab outline-none [&:focus-visible>circle:last-child]:stroke-[var(--ink)]"
                onPointerDown={(e) => {
                  setDrag(i);
                  svg.current!.setPointerCapture(e.pointerId);
                }}
                onKeyDown={(e) => {
                  const s = e.shiftKey ? 0.2 : 0.05;
                  const d: Record<string, [number, number]> = { ArrowLeft: [-s, 0], ArrowRight: [s, 0], ArrowUp: [0, s], ArrowDown: [0, -s] };
                  if (!d[e.key]) return;
                  e.preventDefault();
                  moveMu(i, Math.max(-1, Math.min(1, g.mx + d[e.key][0])), Math.max(-1, Math.min(1, g.my + d[e.key][1])));
                }}
                {...lMu.props}
              >
                <circle cx={PX(g.mx)} cy={PY(g.my)} r={16} fill="transparent" />
                <circle cx={PX(g.mx)} cy={PY(g.my)} r={lMu.on ? 10 : 7.5} fill={classColor(i)} stroke="var(--surface)" strokeWidth={2.5} />
              </g>
            ))}
          </svg>
          {collapsed && (
            <p className="pointer-events-none absolute inset-x-3 top-3 rounded-lg border border-bad bg-surface px-3 py-2 text-sm text-bad">
              A blob has squeezed onto one dot: its height there → ∞, so the likelihood → ∞. {floor ? "The floor stops it shrinking further." : "Turn the variance floor on and press New start."}
            </p>
          )}
        </div>
        <div className="space-y-3">
          <Stat label="EM rounds" value={iters} note={`next: ${phase === "E" ? "E-step" : "M-step"}`} />
          <div {...lLL.props}>
            <Stat label="log-likelihood / dot" value={Number.isFinite(ll) ? fmt(ll, 3) : "∞"} color="var(--link-3)" />
            {hist.length > 1 && (
              <svg viewBox="0 0 220 110" className="mx-auto mt-1 w-full max-w-xs" role="img" aria-label={`Log-likelihood after each round: ${hist.map((v) => (Number.isFinite(v) ? fmt(v, 2) : "∞")).join(", ")}`}>
                <text x={4} y={11} fontSize={10} fill="var(--muted)">log-likelihood never goes down</text>
                <line x1={36} x2={212} y1={100} y2={100} stroke="var(--line)" />
                <polyline points={polyPts(hist.map((_, i) => i), finite.map((v) => Math.min(v, cap)), sx, sy)} fill="none" stroke="var(--link-3)" strokeWidth={lLL.on ? 4 : 2.2} />
              </svg>
            )}
          </div>
          <div {...lPi.props}>
            <p className="mb-1 text-[11px] uppercase tracking-wider text-muted">mixing weights <span className="normal-case">π</span></p>
            {comps.map((g, i) => (
              <div key={i} className="mb-1 flex items-center gap-2 font-mono text-xs">
                <span className="w-9 text-right tabular-nums">{fmt(g.w, 2)}</span>
                <span className="h-2.5 rounded-sm" style={{ width: `${Math.max(2, g.w * 100)}%`, background: classColor(i), outline: lPi.on ? "2px solid var(--link-2)" : undefined }} />
              </div>
            ))}
          </div>
        </div>
      </div>
    </Frame>
  );
}

export const demo: EMEllipsesProps = { preset: "stretched", presets: ["stretched", "blobs", "uneven", "moons"], k: 3 };
