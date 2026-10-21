"use client";
// @visual view
// @height 900
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { HYPER, bestOf, boTrials, gpPosterior, gridTrials, raceAverage, randomTrials, type HyperName, type Pt } from "@/lib/ml/trust";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

type Panel = "you" | "grid" | "random" | "bo";

export type HyperSearchHeatmapProps = {
  /** "one-matters" (default; Bergstra & Bengio's case), "both-matter", "two-peaks" */
  surface?: HyperName;
  /** show the surface picker (default true) */
  picker?: boolean;
  /** trials per searcher = k², k ∈ 2..5 (default 3 → 9 trials) */
  k?: number;
  /** which panels to show (default all four) */
  panels?: Panel[];
  title?: string;
  /** on: "youBest" (best accuracy you found, 0–1), "youTrials", "trials" (auto searchers' trials so far), "raced" (1 after a race) */
  task?: TaskSpec & { on?: "youBest" | "youTrials" | "trials" | "raced" };
};

const RES = 40; // heatmap cells per side
const PANELS: Record<Panel, { name: string; color: string; link: string }> = {
  you: { name: "You", color: "var(--ink)", link: "you" },
  grid: { name: "Grid", color: "var(--link-1)", link: "grid" },
  random: { name: "Random", color: "var(--link-2)", link: "random" },
  bo: { name: "Bayesian", color: "var(--accent)", link: "bo" },
};
const lrLabel = (u: number) => `1e${fmt(-5 + 4 * u, 1)}`;

/**
 * HyperSearchHeatmap — tuning two knobs (learning rate → horizontal, a second knob ↑) on a toy validation-accuracy map
 * hidden in fog. Four searchers get the same budget of k² trials: You (click or arrow keys + Enter), Grid (k × k),
 * Random (uniform), and Bayesian optimisation (a Gaussian process fitted to the trials so far; its panel shows the GP's
 * guess of the map, and the next trial maximises expected improvement). The strip under each map shows which
 * learning-rate values were tried: a 3 × 3 grid tests only 3, random tests 9 (Bergstra & Bengio 2012). "Race 100
 * times" averages the best accuracy found over 100 seeds. "Reveal the map" lifts the fog. The surfaces are made-up
 * stand-ins for real training runs. Links: "grid" (1 blue), "random" (2 green), "bo" (5 accent), "you" (ink),
 * "rug" (3 yellow, the tried-values strips).
 */
export function HyperSearchHeatmap({ surface: s0 = "one-matters", picker = true, k: k0 = 3, panels = ["you", "grid", "random", "bo"], title = "Tune the knobs in the fog", task }: HyperSearchHeatmapProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const [surface, setSurface] = useState<HyperName>(s0);
  const [k, setK] = useState(k0);
  const [seed, setSeed] = useState(4);
  const [shown, setShown] = useState(0);
  const [you, setYou] = useState<Pt[]>([]);
  const [reveal, setReveal] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [race, setRace] = useState<{ grid: number; random: number; bo: number } | null>(null);
  const f = HYPER[surface].f;
  const N = k * k;
  const plans = useMemo(() => ({ grid: gridTrials(N), random: randomTrials(N, seed), bo: boTrials(f, N, seed) }), [N, seed, f]);
  const top = useMemo(() => {
    let m = 0;
    for (let i = 0; i <= 100; i++) for (let j = 0; j <= 100; j++) m = Math.max(m, f(i / 100, j / 100));
    return m;
  }, [f]);

  const tick = useRef(0);
  useRaf(playing, () => {
    tick.current++;
    if (tick.current % 18) return;
    if (shown + 1 >= N) setPlaying(false);
    setShown(Math.min(N, shown + 1));
  });
  const restart = (opts: { s?: number; kk?: number; surf?: HyperName } = {}) => {
    setShown(0);
    setYou([]);
    setRace(null);
    setPlaying(false);
    if (opts.s !== undefined) setSeed(opts.s);
    if (opts.kk !== undefined) setK(opts.kk);
    if (opts.surf !== undefined) setSurface(opts.surf);
  };
  const runRace = () => {
    const r = raceAverage(f, N, 100, 100);
    setRace(r);
    announce(`Average best over 100 runs: grid ${Math.round(r.grid * 100)}%, random ${Math.round(r.random * 100)}%, Bayesian ${Math.round(r.bo * 100)}%.`);
  };

  const youBest = you.length ? bestOf(f, you) : 0;
  const value = (() => {
    switch (task?.on) {
      case "youTrials": return you.length;
      case "trials": return shown;
      case "raced": return race ? 1 : 0;
      default: return youBest;
    }
  })();
  const done = useTask(task, value);
  const lr = useLink("rug");

  const addYou = (p: Pt) => {
    if (you.length >= N) return;
    const nx = [...you, p];
    setYou(nx);
    announce(`Trial ${nx.length}: learning rate ${lrLabel(p[0])}, accuracy ${Math.round(f(p[0], p[1]) * 100)}%.`);
  };

  return (
    <Frame
      title={`${title} — ${HYPER[surface].label.toLowerCase()}`}
      desc={`${N} trials each. ${panels.map((p) => `${PANELS[p].name}: best ${Math.round((p === "you" ? youBest : shown ? bestOf(f, plans[p].slice(0, shown)) : 0) * 100)}%`).join("; ")}. Best possible ${Math.round(top * 100)}%.`}
      controls={
        <>
          <PlayButton playing={playing} onToggle={() => { if (shown >= N) setShown(0); setPlaying((p) => !p); }} />
          <Button onClick={() => setShown((s) => Math.min(N, s + 1))}>Next trial</Button>
          {reduced && <Button onClick={() => setShown(N)}>All trials</Button>}
          <Button pressed={reveal} onClick={() => setReveal((r) => !r)}>Reveal the map</Button>
          <Button onClick={runRace}>Race 100 times</Button>
          <Button onClick={() => restart({ s: seed + 1 })}>↻ New luck</Button>
          <Slider label="Trials each" value={k} min={2} max={5} step={1} onChange={(v) => restart({ kk: v })} format={(v) => `${v * v}`} />
          {picker && (
            <div className="flex flex-wrap gap-2" role="group" aria-label="Accuracy map">
              {(Object.keys(HYPER) as HyperName[]).map((n) => (
                <Button key={n} pressed={surface === n} onClick={() => { restart({ surf: n }); announce(HYPER[n].note); }}>{HYPER[n].label}</Button>
              ))}
            </div>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mx-auto grid max-w-xl grid-cols-2 gap-2 sm:gap-3">
        {panels.map((p) => (
          <MapPanel
            key={p}
            panel={p}
            pts={p === "you" ? you : plans[p].slice(0, shown)}
            f={f}
            top={top}
            reveal={reveal}
            budget={N}
            onPick={p === "you" ? addYou : undefined}
            rugOn={lr.on}
            rugProps={lr.props}
          />
        ))}
      </div>
      <p className="mt-2 text-xs text-muted">
        Brighter = higher accuracy (made-up map). Horizontal: learning rate from 1e−5 to 1e−1. Vertical: a second knob. {HYPER[surface].note}
      </p>
      {race && (
        <div className="mt-2 grid gap-1 font-mono text-xs tabular-nums" aria-live="polite">
          <p className="text-sm">Average best accuracy over 100 runs of {N} trials (best possible {Math.round(top * 100)}%):</p>
          {(["grid", "random", "bo"] as const).map((m) => (
            <div key={m} className="flex items-center gap-2">
              <span className="w-20 shrink-0" style={{ color: PANELS[m].color }}>{PANELS[m].name}</span>
              <span className="relative block h-3 flex-1 rounded bg-line/50">
                <span className="absolute inset-y-0 left-0 rounded" style={{ width: `${((race[m] - 0.4) / (top - 0.4)) * 100}%`, background: PANELS[m].color }} />
              </span>
              <span className="w-10 text-right">{Math.round(race[m] * 100)}%</span>
            </div>
          ))}
        </div>
      )}
    </Frame>
  );
}

function MapPanel({ panel, pts, f, top, reveal, budget, onPick, rugOn, rugProps }: {
  panel: Panel; pts: Pt[]; f: (u: number, v: number) => number; top: number; reveal: boolean; budget: number; onPick?: (p: Pt) => void; rugOn: boolean; rugProps: object;
}) {
  const P = PANELS[panel];
  const link = useLink(P.link);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [cursor, setCursor] = useState<Pt>([0.5, 0.5]);
  const [focus, setFocus] = useState(false);
  const guess = useMemo(() => {
    if (panel !== "bo" || reveal || pts.length < 1) return null;
    const Q: Pt[] = [];
    for (let j = 0; j < RES; j++) for (let i = 0; i < RES; i++) Q.push([(i + 0.5) / RES, 1 - (j + 0.5) / RES]);
    return gpPosterior(pts, pts.map(([u, v]) => f(u, v)), Q).mean;
  }, [panel, reveal, pts, f]);

  useEffect(() => {
    const c = canvas.current;
    const ctx = c?.getContext("2d");
    if (!c || !ctx) return;
    const cs = getComputedStyle(c);
    const accent = cs.getPropertyValue("--accent").trim() || "#ff7a00";
    const fog = cs.getPropertyValue("--surface").trim() || "#111";
    ctx.fillStyle = fog;
    ctx.fillRect(0, 0, RES, RES);
    const show = reveal || guess;
    if (!show) {
      // drifting-fog texture: smooth value noise in the muted colour
      ctx.fillStyle = cs.getPropertyValue("--muted").trim() || "#888";
      for (let j = 0; j < RES; j++)
        for (let i = 0; i < RES; i++) {
          const n = Math.sin(i * 0.37 + Math.sin(j * 0.21) * 2.1) * Math.cos(j * 0.29 - Math.sin(i * 0.17) * 1.7);
          ctx.globalAlpha = 0.1 + 0.1 * n;
          ctx.fillRect(i, j, 1, 1);
        }
      ctx.globalAlpha = 1;
      return;
    }
    ctx.fillStyle = accent;
    for (let j = 0; j < RES; j++)
      for (let i = 0; i < RES; i++) {
        const val = guess ? guess[j * RES + i] : f((i + 0.5) / RES, 1 - (j + 0.5) / RES);
        ctx.globalAlpha = Math.max(0, Math.min(1, (val - 0.45) / (top - 0.45))) ** 1.5 * (guess ? 0.75 : 1);
        ctx.fillRect(i, j, 1, 1);
      }
    ctx.globalAlpha = 1;
  }, [reveal, guess, f, top]);

  const best = pts.length ? pts.reduce((b, p) => (f(p[0], p[1]) > f(b[0], b[1]) ? p : b), pts[0]) : null;
  const S = 200;
  const pick = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!onPick) return;
    const r = e.currentTarget.getBoundingClientRect();
    const u = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width));
    const v = Math.min(1, Math.max(0, 1 - (e.clientY - r.top) / (r.width)));
    onPick([u, v]);
  };
  const keys = (e: React.KeyboardEvent) => {
    if (!onPick) return;
    const d = 0.05;
    const mv: Record<string, Pt> = { ArrowLeft: [-d, 0], ArrowRight: [d, 0], ArrowUp: [0, d], ArrowDown: [0, -d] };
    if (mv[e.key]) {
      e.preventDefault();
      setCursor(([u, v]) => [Math.min(1, Math.max(0, u + mv[e.key][0])), Math.min(1, Math.max(0, v + mv[e.key][1]))]);
    } else if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      onPick(cursor);
    }
  };
  const distinct = new Set(pts.map((p) => Math.round(p[0] * 1000))).size;
  return (
    <div className="min-w-0" {...link.props}>
      <div className="mb-1 flex items-baseline justify-between gap-1 text-xs">
        <strong style={{ color: P.color }}>{P.name}</strong>
        <span className="font-mono tabular-nums text-muted">{pts.length}/{budget} · {best ? `${Math.round(f(best[0], best[1]) * 100)}%` : "—"}</span>
      </div>
      <div
        className="relative overflow-hidden rounded-lg border"
        style={{ borderColor: link.on || focus ? P.color : "var(--line)", borderWidth: link.on ? 2 : 1 }}
        tabIndex={onPick ? 0 : undefined}
        role={onPick ? "group" : undefined}
        aria-label={onPick ? `Your search map: arrow keys move the cross, Enter tries that spot. ${budget - pts.length} trials left.` : undefined}
        onKeyDown={keys}
        onFocus={() => setFocus(true)}
        onBlur={() => setFocus(false)}
      >
        <canvas ref={canvas} width={RES} height={RES} className="block aspect-square w-full" style={{ imageRendering: "auto" }} aria-hidden />
        <svg viewBox={`0 0 ${S} ${S}`} className="absolute inset-0 h-full w-full touch-none" onPointerDown={pick} style={{ cursor: onPick ? "crosshair" : "default" }} aria-hidden>
          {!reveal && !guess && <text x={S / 2} y={S / 2} fontSize={18} textAnchor="middle" fill="var(--ink)" opacity={0.75}>{pts.length ? "" : onPick ? "tap to dig" : "?"}</text>}
          {pts.map((p, i) => {
            const acc = f(p[0], p[1]);
            const isBest = p === best;
            return (
              <g key={i}>
                <circle cx={p[0] * S} cy={(1 - p[1]) * S} r={isBest ? 8 : 6} fill={P.color} stroke="var(--bg)" strokeWidth={1.5} opacity={0.95} />
                <text x={p[0] * S} y={(1 - p[1]) * S < 22 ? (1 - p[1]) * S + 20 : (1 - p[1]) * S - 10} fontSize={10} textAnchor="middle" fill="var(--ink)" stroke="var(--bg)" strokeWidth={2.5} paintOrder="stroke">{Math.round(acc * 100)}</text>
              </g>
            );
          })}
          {onPick && focus && (
            <g stroke="var(--ink)" strokeWidth={1.5}>
              <line x1={cursor[0] * S - 8} x2={cursor[0] * S + 8} y1={(1 - cursor[1]) * S} y2={(1 - cursor[1]) * S} />
              <line x1={cursor[0] * S} x2={cursor[0] * S} y1={(1 - cursor[1]) * S - 8} y2={(1 - cursor[1]) * S + 8} />
            </g>
          )}
        </svg>
      </div>
      <svg viewBox={`0 0 ${S} 14`} className="mt-1 w-full" aria-hidden {...rugProps}>
        <line x1={0} x2={S} y1={7} y2={7} stroke="var(--line)" />
        {pts.map((p, i) => (
          <line key={i} x1={p[0] * S} x2={p[0] * S} y1={1} y2={13} stroke="var(--link-3)" strokeWidth={rugOn ? 3 : 2} />
        ))}
      </svg>
      <p className="text-[11px] leading-tight text-muted">{pts.length ? `${distinct} different learning rates tried` : " "}</p>
    </div>
  );
}

export const demo: HyperSearchHeatmapProps = { surface: "one-matters", k: 3 };
