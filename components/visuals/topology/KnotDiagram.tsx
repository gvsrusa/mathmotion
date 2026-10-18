"use client";
// @visual ssr
// @height 640
import { useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, useRaf } from "../shared";
import { Check, Choice } from "../algebra2/kit";
import {
  countTricolourings,
  crossingOk,
  figureEight,
  findCrossings,
  knotArcs,
  reidemeister,
  sampleCurve,
  strandCrossings,
  tangledUnknot,
  torusKnot,
  unknotCircle,
  type Curve3,
  type P3,
} from "@/lib/math/topology";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

type KnotId = "unknot" | "twisted" | "trefoil" | "figure8" | "cinquefoil";
export type KnotDiagramProps = {
  /** "knot" (a preset knot with the tricolouring game) or "moves" (the three Reidemeister moves, animated). */
  mode?: "knot" | "moves";
  modeToggle?: boolean;
  /** Preset: "unknot" | "twisted" (unknot with a kink) | "trefoil" | "figure8" | "cinquefoil". */
  knot?: KnotId;
  /** Which presets the switch offers. */
  knots?: KnotId[];
  title?: string;
  /**
   * on: "valid" (1 for a valid tricolouring that uses more than one colour), "crossings" (crossings in the
   * diagram), "colours" (distinct colours used), "move" (Reidemeister move panel 1–3 on show).
   */
  task?: TaskSpec & { on?: "valid" | "crossings" | "colours" | "move" };
};

const KNOTS: Record<KnotId, { label: string; curve: Curve3; c: number; name: string }> = {
  unknot: { label: "unknot", curve: unknotCircle, c: 0, name: "0₁" },
  twisted: { label: "kinked unknot", curve: tangledUnknot, c: 0, name: "0₁" },
  trefoil: { label: "trefoil", curve: torusKnot(2, 3), c: 3, name: "3₁" },
  figure8: { label: "figure-eight", curve: figureEight, c: 4, name: "4₁" },
  cinquefoil: { label: "cinquefoil", curve: torusKnot(2, 5), c: 5, name: "5₁" },
};
const COLS = ["var(--link-1)", "var(--accent)", "var(--link-2)"];
const N = 600;

/** Draw [a, b] (sample units, may wrap) of a closed sampled curve as SVG points. */
function arcPoints(pts: P3[], a: number, b: number, sc: number) {
  const out: string[] = [];
  const n = pts.length;
  const at = (t: number) => {
    const i = Math.floor(t);
    const f = t - i;
    const p = pts[((i % n) + n) % n];
    const q = pts[(((i + 1) % n) + n) % n];
    return [p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f];
  };
  const steps = Math.max(2, Math.ceil(b - a));
  for (let k = 0; k <= steps; k++) {
    const [x, y] = at(a + ((b - a) * k) / steps);
    out.push(`${(x * sc).toFixed(1)},${(-y * sc).toFixed(1)}`);
  }
  return out.join(" ");
}

/**
 * KnotDiagram — knots as diagrams with over/under crossings, computed from a 3D curve. **Knot mode:**
 * unknot, a kinked unknot, trefoil 3₁, figure-eight 4₁, cinquefoil 5₁, with their crossing count and crossing
 * number. Tap an arc (or Tab + Enter) to cycle its colour; a **tricolouring** needs every crossing to show one
 * colour or all three, using at least two colours overall. The trefoil has one; the figure-eight and the unknot
 * do not — so they are different knots. **Moves mode:** Reidemeister I (twist), II (poke), III (slide) animate
 * back and forth; none of them changes the knot. Links: "cross" (slot 5, crossings), "arc" (slot 1, arcs), "c" (slot 3, crossing number).
 */
export function KnotDiagram({
  mode: m0 = "knot",
  modeToggle = true,
  knot = "trefoil",
  knots = ["unknot", "twisted", "trefoil", "figure8", "cinquefoil"],
  title = "Knot diagrams",
  task,
}: KnotDiagramProps) {
  const [mode, setMode] = useState(m0);
  const [kid, setKid] = useState<KnotId>(knot);
  const [col, setCol] = useState<(number | null)[]>([]);
  const [s, setS] = useState(1);
  const [playing, setPlaying] = useState(false);
  const [dir, setDir] = useState(1);
  const [move, setMove] = useState<1 | 2 | 3>(2);
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const L = { cross: useLink("cross"), arc: useLink("arc"), c: useLink("c") };
  const K = KNOTS[kid];
  const data = useMemo(() => {
    const pts = sampleCurve(K.curve, N);
    const cr = findCrossings(pts);
    const { arcs, at } = knotArcs(pts, cr);
    const R = Math.max(...pts.map((p) => Math.hypot(p[0], p[1])));
    return { pts, cr, arcs, at, sc: 105 / R, total: countTricolourings(arcs.length, at) };
  }, [K]);
  const colours = data.arcs.map((_, i) => col[i] ?? null);
  const allColoured = colours.every((c) => c !== null);
  const used = new Set(colours.filter((c) => c !== null)).size;
  const okAt = data.at.map((_, i) => (data.at[i].every((k) => colours[k] !== null) ? crossingOk(colours as number[], data.at, i) : null));
  const valid = allColoured && okAt.every((x) => x !== false) && used >= 2;

  useRaf(playing && mode === "moves", (dt) => {
    let ns = s + dir * dt * 0.5;
    if (ns > 1 || ns < 0) {
      ns = Math.max(0, Math.min(1, ns));
      setDir(-dir);
    }
    setS(ns);
  });
  const strands = useMemo(() => reidemeister(move, reduced && playing ? 1 : s), [move, s, reduced, playing]);
  const sc = useMemo(() => strandCrossings(strands), [strands]);

  const value = task?.on === "crossings" ? (mode === "knot" ? data.cr.length : sc.points.length) : task?.on === "colours" ? used : task?.on === "move" ? move : valid ? 1 : 0;
  const done = useTask(task, value);

  const cycle = (i: number) => {
    const next = colours.slice();
    next[i] = next[i] === null ? 0 : next[i] === 2 ? null : (next[i] as number) + 1;
    setCol(next);
    const coloured = next.every((c) => c !== null);
    const u = new Set(next.filter((c) => c !== null)).size;
    const good = coloured && data.at.every((_, k) => crossingOk(next as number[], data.at, k)) && u >= 2;
    announce(`Arc ${i + 1}: ${next[i] === null ? "uncoloured" : ["blue", "orange", "green"][next[i] as number]}.${good ? " Valid tricolouring!" : ""}`);
  };
  const gap = 7; // samples skipped either side of an under-crossing

  return (
    <Frame
      title={title}
      desc={
        mode === "knot"
          ? `${K.label} diagram with ${data.cr.length} crossings and ${data.arcs.length} arcs; crossing number ${K.c}. ${valid ? "Valid tricolouring." : `${used} colours used.`}`
          : `Reidemeister move ${move}, stage ${Math.round(s * 100)}%: ${sc.points.length} crossings.`
      }
      controls={
        <>
          {modeToggle && (
            <Choice
              label="Show"
              value={mode}
              onChange={setMode}
              options={[
                { id: "knot", label: "knots" },
                { id: "moves", label: "moves" },
              ]}
            />
          )}
          {mode === "knot" ? (
            <>
              {knots.length > 1 && (
                <Choice
                  label="Knot"
                  value={kid}
                  onChange={(v) => {
                    setKid(v);
                    setCol([]);
                    announce(`${KNOTS[v].label}.`);
                  }}
                  options={knots.map((k) => ({ id: k, label: KNOTS[k].label }))}
                />
              )}
              <Button onClick={() => setCol([])}>Clear colours</Button>
            </>
          ) : (
            <>
              <Choice
                label="Move"
                value={move}
                onChange={setMove}
                options={[
                  { id: 1, label: "I twist" },
                  { id: 2, label: "II poke" },
                  { id: 3, label: "III slide" },
                ]}
              />
              <PlayButton playing={playing} onToggle={() => setPlaying((p) => !p)} />
              <Slider label="stage" value={s} min={0} max={1} step={0.01} onChange={(v) => (setS(v), setPlaying(false))} format={(v) => `${Math.round(v * 100)}%`} />
            </>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {mode === "knot" ? (
        <div className="grid items-center gap-3 md:grid-cols-[3fr_2fr]">
          <svg viewBox="-125 -125 250 250" className="mx-auto w-full max-w-sm select-none" role="group" aria-label={`${K.label} knot diagram; arcs are buttons that change colour`}>
            {data.arcs.map(([a, b], i) => {
              const c = colours[i];
              const one = data.arcs.length === 1 && data.cr.length === 0;
              return (
                <g
                  key={`${kid}-${i}`}
                  role="button"
                  tabIndex={0}
                  aria-label={`Arc ${i + 1}, ${c === null ? "uncoloured" : ["blue", "orange", "green"][c]}`}
                  onClick={() => cycle(i)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      cycle(i);
                    }
                  }}
                  className="cursor-pointer focus-visible:outline-none [&:focus-visible>polyline:last-child]:stroke-[var(--accent)]"
                  {...L.arc.props}
                >
                  <polyline points={arcPoints(data.pts, one ? 0 : a + gap, one ? N : b - gap, data.sc)} fill="none" stroke="transparent" strokeWidth={18} />
                  <polyline
                    points={arcPoints(data.pts, one ? 0 : a + gap, one ? N : b - gap, data.sc)}
                    fill="none"
                    stroke={c === null ? "var(--ink)" : COLS[c]}
                    strokeWidth={L.arc.on ? 8 : 6}
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </g>
              );
            })}
            {data.cr.map((c, i) => (
              <circle
                key={i}
                cx={c.at[0] * data.sc}
                cy={-c.at[1] * data.sc}
                r={L.cross.on ? 14 : 11}
                fill="none"
                stroke={okAt[i] === false ? "var(--bad)" : okAt[i] ? "var(--ok)" : "transparent"}
                strokeWidth={2}
                strokeDasharray={okAt[i] === false ? "3 2" : undefined}
                {...L.cross.props}
              />
            ))}
            {L.cross.on && data.cr.map((c, i) => <circle key={`h${i}`} cx={c.at[0] * data.sc} cy={-c.at[1] * data.sc} r={6} fill="var(--accent)" />)}
          </svg>
          <div className="space-y-1 text-sm">
            <p className="font-semibold">
              {K.label} <span className="font-mono text-muted">{K.name}</span>
            </p>
            <p>
              <span style={{ color: "var(--accent)" }} className={L.cross.on ? "underline" : ""} {...L.cross.props}>
                crossings in this picture: {data.cr.length}
              </span>
            </p>
            <p>
              <span style={{ color: "var(--link-3)" }} className={L.c.on ? "underline" : ""} {...L.c.props}>
                crossing number c = {K.c}
              </span>
            </p>
            <p>
              arcs: {data.arcs.length} · colours used: {used}
            </p>
            <p>
              <Check ok={allColoured ? okAt.every((x) => x) : null}>every crossing: 1 or 3 colours</Check>
            </p>
            <p>
              <Check ok={allColoured ? used >= 2 : null}>at least 2 colours</Check>
            </p>
            <p className={valid ? "text-ok" : "text-muted"} aria-live="polite">
              {valid ? "✓ tricoloured! So this is not the unknot." : "Tap arcs to colour them."}
            </p>
            <p className="text-xs text-muted">
              valid colourings with 3 colours: {data.total} {data.total > 3 ? "(tricolourable)" : "(only the 3 one-colour ones)"}
            </p>
          </div>
        </div>
      ) : (
        <>
          <svg viewBox="-125 -80 250 160" className="mx-auto w-full max-w-md" role="img" aria-label={`Reidemeister move ${move} at ${Math.round(s * 100)}%`}>
            {strands.map((st, k) => {
              const cuts = [...sc.unders[k]].sort((a, b) => a - b);
              const pieces: [number, number][] = [];
              let from = 0;
              for (const u of cuts) {
                pieces.push([from, u - 6]);
                from = u + 6;
              }
              pieces.push([from, st.length - 1]);
              return pieces
                .filter(([a, b]) => b > a)
                .map(([a, b], j) => (
                  <polyline
                    key={`${k}-${j}`}
                    points={st
                      .slice(Math.max(0, Math.floor(a)), Math.min(st.length, Math.ceil(b) + 1))
                      .map((p) => `${(p[0] * 50).toFixed(1)},${(-p[1] * 50).toFixed(1)}`)
                      .join(" ")}
                    fill="none"
                    stroke={COLS[k]}
                    strokeWidth={5}
                    strokeLinecap="round"
                  />
                ));
            })}
            {sc.points.map((p, i) => (
              <circle key={i} cx={p[0] * 50} cy={-p[1] * 50} r={L.cross.on ? 10 : 8} fill="none" stroke="var(--accent)" strokeOpacity={0.6} strokeWidth={1.5} {...L.cross.props} />
            ))}
          </svg>
          <p className="mt-2 text-center font-mono text-sm" aria-live="polite">
            move {["I", "II", "III"][move - 1]} · crossings {sc.points.length} · same knot before and after
          </p>
        </>
      )}
    </Frame>
  );
}

export const demo: KnotDiagramProps = { knot: "trefoil" };
