"use client";
// @visual view
// @height 640
import { useMemo, useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { enumerateRationals, lebesgueSum, rationalCoverLength, riemannSum, simpson, superlevel } from "@/lib/math/analysis";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { useMinFont } from "./useMinFont";

type Preset = "wave" | "peak" | "spiky" | "dirichlet";
const FNS: Record<Exclude<Preset, "dirichlet">, { f: (x: number) => number; label: string }> = {
  wave: { f: (x) => 0.5 + 0.3 * Math.sin(2 * Math.PI * x) + 0.12 * Math.sin(6 * Math.PI * x), label: "a wave" },
  peak: { f: (x) => 4 * x * (1 - x), label: "4x(1−x)" },
  spiky: { f: (x) => Math.abs(Math.sin(3 * Math.PI * x)), label: "|sin 3πx|" },
};
const LABEL: Record<Preset, string> = { wave: "wave", peak: "4x(1−x)", spiky: "|sin 3πx|", dirichlet: "Dirichlet 1_ℚ" };
const W = 600;
const H = 320;
const X = (x: number) => 30 + (W - 50) * x;
const Y = (y: number) => H - 40 - (H - 70) * y;

export type LebesgueSlicesProps = {
  /** "wave", "peak" 4x(1−x), "spiky" |sin 3πx|, or "dirichlet" (1 on rationals, 0 elsewhere), all on [0, 1]. */
  preset?: Preset;
  /** "riemann" (vertical strips) or "lebesgue" (horizontal layers). */
  mode?: "riemann" | "lebesgue";
  /** Number of strips / layers. */
  n?: number;
  /** Height y of the highlighted level set {f > y} (lebesgue mode). */
  level?: number;
  /** Show the function buttons (default true). */
  switchable?: boolean;
  title?: string;
  /** `on`: "n", "riemann" (Riemann sum), "lebesgue" (layer sum), "error" (|layer sum − ∫f|), "level" (y), "measure" (μ{f > y}; Dirichlet: total cover length). */
  task?: TaskSpec & { on?: "n" | "riemann" | "lebesgue" | "error" | "level" | "measure" };
};

/**
 * Riemann vs Lebesgue: the same area, sliced two ways. Riemann chops the x-axis into n vertical
 * strips (blue) of width Δx. Lebesgue chops the y-axis into n layers of height Δy (yellow) and asks,
 * for each height y, how much of the x-axis has f(x) > y — the measure of the level set
 * E_y = {f > y} (pink bar on the axis, may be several pieces). Area = Σ Δy · μ(E_y).
 * Dirichlet's function (1 on ℚ, 0 elsewhere) breaks Riemann: every strip has upper height 1 and
 * lower height 0. Lebesgue shrugs: E_y = ℚ ∩ [0, 1] is covered by intervals of total length < ε
 * for every ε (shown), so μ(ℚ) = 0 and ∫ = 0.
 * Links: "dx" (1) vertical strips, "dy" (3) horizontal layers, "E" (4) the level set, "f" (5) the graph.
 */
export function LebesgueSlices({ preset = "wave", mode: m0 = "lebesgue", n: n0 = 8, level: y0 = 0.6, switchable = true, title = "Two ways to slice an area", task }: LebesgueSlicesProps) {
  const [pre, setPre] = useState<Preset>(preset);
  const [mode, setMode] = useState(m0);
  const [n, setN] = useState(n0);
  const [y, setY] = useState(y0);
  const [eps, setEps] = useState(0.2);
  const announce = useAnnounce();
  const lk = { dx: useLink("dx"), dy: useLink("dy"), E: useLink("E"), f: useLink("f") };
  const [svgRef, fs] = useMinFont(W, 17);
  const dir = pre === "dirichlet";
  const f = dir ? null : FNS[pre].f;

  const exact = useMemo(() => (f ? simpson(f, 0, 1, 4000) : 0), [f]);
  const rs = useMemo(() => (f ? riemannSum(f, 0, 1, n, "mid") : NaN), [f, n]);
  const ls = useMemo(() => (f ? lebesgueSum(f, 0, 1, n, 1, "lower") : 0), [f, n]);
  const E = useMemo(() => (f ? superlevel(f, 0, 1, y) : { pieces: [], measure: 0 }), [f, y]);
  const layers = useMemo(() => (f ? Array.from({ length: n }, (_, k) => ({ y: (k + 1) / n, E: superlevel(f, 0, 1, (k + 1) / n) })) : []), [f, n]);
  const rats = useMemo(() => enumerateRationals(60), []);
  const coverLen = rationalCoverLength(eps, rats.length);

  const value =
    task?.on === "riemann" ? rs : task?.on === "lebesgue" ? ls : task?.on === "error" ? Math.abs(ls - exact) : task?.on === "level" ? y : task?.on === "measure" ? (dir ? coverLen : E.measure) : n;
  const done = useTask(task, value);

  const curve = useMemo(() => (f ? Array.from({ length: 401 }, (_, i) => `${i ? "L" : "M"}${X(i / 400).toFixed(1)},${Y(f(i / 400)).toFixed(1)}`).join("") : ""), [f]);

  return (
    <Frame
      title={title}
      desc={
        dir
          ? `Dirichlet's function on [0, 1]. Riemann: every strip has upper value 1 and lower value 0, so upper sum 1 and lower sum 0 for any number of strips (${n} shown). Lebesgue: the rationals are covered by intervals of total length ${fmt(coverLen, 4)} < ε = ${fmt(eps, 3)}, so they have measure 0 and the integral is 0.`
          : `f = ${LABEL[pre]} on [0, 1], ∫f = ${fmt(exact, 5)}. ${mode === "riemann" ? `Riemann sum with ${n} strips: ${fmt(rs, 5)}.` : `Lebesgue layer sum with ${n} layers: ${fmt(ls, 5)}. Level set {f > ${fmt(y, 2)}} has measure ${fmt(E.measure, 4)} in ${E.pieces.length} piece(s).`}`
      }
      controls={
        <>
          {switchable && (
            <div className="flex w-full flex-wrap gap-2" role="group" aria-label="Function">
              {(Object.keys(LABEL) as Preset[]).map((p) => (
                <Button key={p} onClick={() => setPre(p)} pressed={pre === p}>
                  {LABEL[p]}
                </Button>
              ))}
            </div>
          )}
          <div className="flex w-full flex-wrap gap-2" role="group" aria-label="Slicing">
            <Button onClick={() => { setMode("riemann"); announce("Riemann: vertical strips"); }} pressed={mode === "riemann"}>Riemann: slice x ↕</Button>
            <Button onClick={() => { setMode("lebesgue"); announce("Lebesgue: horizontal layers"); }} pressed={mode === "lebesgue"}>Lebesgue: slice y ↔</Button>
          </div>
          {!(dir && mode === "lebesgue") && <Slider label={mode === "riemann" ? "strips" : "layers"} value={n} min={1} max={60} onChange={setN} color={mode === "riemann" ? "var(--link-1)" : "var(--link-3)"} />}
          {mode === "lebesgue" && !dir && <Slider label="level y" value={y} min={0} max={1} step={0.01} onChange={setY} format={(v) => fmt(v, 2)} color="var(--link-4)" />}
          {dir && mode === "lebesgue" && <Slider label="ε" value={eps} min={0.01} max={0.5} step={0.01} onChange={setEps} format={(v) => fmt(v, 2)} color="var(--link-4)" />}
          <p className="w-full font-mono text-sm tabular-nums" aria-live="polite">
            {dir ? (
              mode === "riemann" ? (
                <span><span style={{ color: "var(--link-1)" }}>upper sum = 1, lower sum = 0</span> <span className="text-muted">for every partition: no Riemann integral</span></span>
              ) : (
                <span><span style={{ color: "var(--link-4)" }}>{rats.length} rationals covered, total length {fmt(coverLen, 4)} &lt; ε</span> <span className="text-muted">⇒ μ(ℚ) = 0 ⇒ ∫ = 0</span></span>
              )
            ) : (
              <>
                {mode === "riemann" ? <span style={{ color: "var(--link-1)" }} {...lk.dx.props}>Σ f(xᵢ)Δx = {fmt(rs, 5)}</span> : <span style={{ color: "var(--link-3)" }} {...lk.dy.props}>Σ Δy·μ(f &gt; yₖ) = {fmt(ls, 5)}</span>}
                <span className="text-muted"> · ∫f = {fmt(exact, 5)}</span>
                {mode === "lebesgue" && (
                  <>
                    <br />
                    <span style={{ color: "var(--link-4)" }} {...lk.E.props}>μ{"{"}f &gt; {fmt(y, 2)}{"}"} = {fmt(E.measure, 4)}</span>
                    <span className="text-muted"> ({E.pieces.length} piece{E.pieces.length === 1 ? "" : "s"})</span>
                  </>
                )}
              </>
            )}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg ref={svgRef} viewBox={`0 0 ${W} ${H}`} className="w-full rounded-xl border border-line" role="img" aria-label={`${LABEL[pre]} on [0, 1] sliced ${mode === "riemann" ? "vertically" : "horizontally"}`}>
        {[0, 0.5, 1].map((v) => (
          <g key={v}>
            <line x1={X(0)} x2={X(1)} y1={Y(v)} y2={Y(v)} stroke="var(--line)" strokeOpacity={0.7} />
            <text x={6} y={Y(v) + 5} fontSize={fs} fill="var(--muted)" className="font-mono">{fmt(v, 1)}</text>
            <text x={X(v)} y={H - 8} fontSize={fs} textAnchor="middle" fill="var(--muted)" className="font-mono">{fmt(v, 1)}</text>
          </g>
        ))}
        {!dir && mode === "riemann" && (
          <g {...lk.dx.props}>
            {Array.from({ length: n }, (_, i) => {
              const h = f!((i + 0.5) / n);
              return <rect key={i} x={X(i / n)} y={Y(h)} width={X(1 / n) - X(0)} height={Y(0) - Y(h)} fill="var(--link-1)" fillOpacity={lk.dx.on ? 0.55 : 0.32} stroke="var(--link-1)" strokeWidth={1} />;
            })}
          </g>
        )}
        {!dir && mode === "lebesgue" && (
          <g {...lk.dy.props}>
            {layers.map((L, k) =>
              L.E.pieces.map(([p, q], j) => (
                <rect key={`${k}-${j}`} x={X(p)} y={Y(L.y)} width={Math.max(0.5, X(q) - X(p))} height={Y(L.y - 1 / n) - Y(L.y)} fill="var(--link-3)" fillOpacity={lk.dy.on ? 0.5 : 0.28} stroke="var(--link-3)" strokeWidth={0.8} />
              )),
            )}
          </g>
        )}
        {!dir && <path d={curve} fill="none" stroke="var(--accent)" strokeWidth={lk.f.on ? 4.5 : 3} {...lk.f.props} />}
        {!dir && mode === "lebesgue" && (
          <g {...lk.E.props}>
            <line x1={X(0)} x2={X(1)} y1={Y(y)} y2={Y(y)} stroke="var(--link-4)" strokeDasharray="6 4" strokeWidth={1.5} />
            {E.pieces.map(([p, q], j) => (
              <g key={j}>
                <line x1={X(p)} x2={X(q)} y1={Y(0) + 8} y2={Y(0) + 8} stroke="var(--link-4)" strokeWidth={lk.E.on ? 9 : 6} strokeLinecap="round" />
                <line x1={X(p)} x2={X(p)} y1={Y(y)} y2={Y(0) + 8} stroke="var(--link-4)" strokeOpacity={0.5} strokeDasharray="2 3" />
                <line x1={X(q)} x2={X(q)} y1={Y(y)} y2={Y(0) + 8} stroke="var(--link-4)" strokeOpacity={0.5} strokeDasharray="2 3" />
              </g>
            ))}
            <text x={X(1) - 2} y={Y(y) - 6} fontSize={fs} textAnchor="end" fill="var(--link-4)">y = {fmt(y, 2)}</text>
          </g>
        )}
        {dir && (
          <g>
            {mode === "riemann" &&
              Array.from({ length: n }, (_, i) => (
                <rect key={i} x={X(i / n)} y={Y(1)} width={X(1 / n) - X(0)} height={Y(0) - Y(1)} fill="var(--link-1)" fillOpacity={0.18} stroke="var(--link-1)" strokeWidth={1} {...lk.dx.props} />
              ))}
            <line x1={X(0)} x2={X(1)} y1={Y(0)} y2={Y(0)} stroke="var(--accent)" strokeWidth={3} strokeDasharray="2 2" />
            {rats.map(([p, q], k) => {
              const x = Number(p) / Number(q);
              const len = eps / 2 ** (k + 1);
              return (
                <g key={k}>
                  <circle cx={X(x)} cy={Y(1)} r={2.6} fill="var(--accent)" />
                  {mode === "lebesgue" && <rect x={X(x - len / 2)} y={Y(0) + 4} width={Math.max(0.6, X(len) - X(0))} height={10} fill="var(--link-4)" fillOpacity={0.8} {...lk.E.props} />}
                </g>
              );
            })}
            <text x={X(1)} y={Y(1) - 10} fontSize={fs} textAnchor="end" fill="var(--accent)">1 on rationals</text>
            <text x={X(1)} y={Y(0) - 8} fontSize={fs} textAnchor="end" fill="var(--accent)">0 on irrationals</text>
          </g>
        )}
      </svg>
    </Frame>
  );
}

export const demo: LebesgueSlicesProps = {};
