"use client";
// @visual view
// @height 780
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { CELLS, GENOME_BITS, LANDSCAPES, NEEDLE_AT, heights, initSearch, searchStep, toBits, type LandscapeName, type SearchState } from "@/lib/ml/trust";
import { makeRng } from "@/lib/math/probability";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

type Method = "hc" | "sa" | "ga";

export type AnnealingLandscapeProps = {
  /** "hills" (default), "smooth" or "needle" */
  landscape?: LandscapeName;
  /** show the landscape picker (default true) */
  picker?: boolean;
  /** which searchers run (default all three) */
  methods?: Method[];
  /** starting temperature for annealing (default 0.5) */
  T?: number;
  /** cool the temperature automatically each step (default true) */
  cool?: boolean;
  /** start position 0–1 for the climber and the annealer (default 0.06) */
  start?: number;
  title?: string;
  /** on: "hcBest" | "saBest" | "gaBest" (best height found, 0–1), "evals" (tries used), "T" (current temperature) */
  task?: TaskSpec & { on?: "hcBest" | "saBest" | "gaBest" | "evals" | "T" };
};

const POP = 12;
const BUDGET = 1200; // evaluations per method
const W = 400;
const H = 218;
const PAD = 8;
const GROUND = 205;

/**
 * AnnealingLandscape — three ways to find the highest mountain in fog, run live on a 1-D landscape of 65,536 spots.
 * Hill climbing (blue) tries a random nearby spot and moves only uphill, so it freezes on the first hill. Simulated
 * annealing (orange, with a heat glow) also accepts downhill moves with probability e^{Δ/T} (Metropolis), and its
 * temperature T cools each step (or hold it with the slider). A genetic algorithm (green) keeps 12 spots, each a 16-bit
 * genome; every generation the fitter parents (tournaments) swap bit-string halves (crossover) and flip bits
 * (mutation); its DNA strip shows the genomes. All three get the same budget of 1,200 height checks. Click the
 * landscape to drop the climbers. Presets: bumpy hills, one smooth hill, needle in a haystack (break it). Links:
 * "T" (3 yellow, temperature), "hc" (1 blue), "sa" (5 accent), "ga" (2 green), "delta" (4 pink, the drop Δ of the
 * annealer's last downhill move).
 */
export function AnnealingLandscape({ landscape: l0 = "hills", picker = true, methods = ["hc", "sa", "ga"], T: T0 = 0.5, cool: c0 = true, start = 0.06, title = "Find the tallest peak in the fog", task }: AnnealingLandscapeProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const [land, setLand] = useState<LandscapeName>(l0);
  const [seed, setSeed] = useState(1);
  const [x0, setX0] = useState(Math.round(start * (CELLS - 1)));
  const [cool, setCool] = useState(c0);
  const [playing, setPlaying] = useState(false);
  const h = heights(land);
  const top = useMemo(() => h.reduce((m, v) => Math.max(m, v), 0), [h]);
  const rng = useRef(makeRng(seed));
  const [st, setSt] = useState<SearchState>(() => initSearch(h, x0, T0, seed, POP));

  const reset = ({ x = x0, s = seed, l = land }: { x?: number; s?: number; l?: LandscapeName } = {}) => {
    rng.current = makeRng(s);
    setSt(initSearch(heights(l), x, T0, s, POP));
  };
  const step = (s: SearchState) => searchStep(h, s, rng.current, { popSize: POP, cool, budget: BUDGET });

  const frame = useRef(0);
  useRaf(playing, () => {
    frame.current++;
    if (frame.current % 5) return;
    const n = step(st);
    setSt(n);
    if (n.evals >= BUDGET) {
      setPlaying(false);
      announce(`Done. Best heights: hill climbing ${fmt(n.best.hc)}, annealing ${fmt(n.best.sa)}, genetic ${fmt(n.best.ga)}. Tallest is ${fmt(top)}.`);
    }
  });

  const value = (() => {
    switch (task?.on) {
      case "hcBest": return st.best.hc;
      case "saBest": return st.best.sa;
      case "gaBest": return st.best.ga;
      case "evals": return st.evals;
      case "T": return st.T;
      default: return NaN;
    }
  })();
  const done = useTask(task, value);

  const lT = useLink("T");
  const lhc = useLink("hc");
  const lsa = useLink("sa");
  const lga = useLink("ga");
  const ld = useLink("delta");
  const X = (c: number) => PAD + (c / (CELLS - 1)) * (W - 2 * PAD);
  const Y = (v: number) => GROUND - v * (GROUND - 18) * 0.98;
  const path = useMemo(() => {
    let d = `M${X(0)},${GROUND}`;
    const spike = Math.round(NEEDLE_AT * (CELLS - 1));
    for (let c = 0; c < CELLS; c += 128) {
      d += ` L${X(c).toFixed(1)},${Y(h[c]).toFixed(1)}`;
      if (land === "needle" && c < spike && c + 128 > spike) d += ` L${X(spike - 4).toFixed(1)},${Y(h[spike - 4]).toFixed(1)} L${X(spike).toFixed(1)},${Y(h[spike]).toFixed(1)} L${X(spike + 4).toFixed(1)},${Y(h[spike + 4]).toFixed(1)}`;
    }
    return d + ` L${X(CELLS - 1)},${Y(h[CELLS - 1])} L${X(CELLS - 1)},${GROUND} Z`;
  }, [h, land]);  

  const svgRef = useRef<SVGSVGElement>(null);
  const drop0 = (e: React.PointerEvent) => {
    const rect = svgRef.current!.getBoundingClientRect();
    const c = Math.round(Math.min(1, Math.max(0, (((e.clientX - rect.left) / rect.width) * W - PAD) / (W - 2 * PAD))) * (CELLS - 1));
    setX0(c);
    reset({ x: c });
    if (!reduced) setPlaying(true);
    announce(`Dropped the climbers at ${Math.round((c / (CELLS - 1)) * 100)}% along, height ${fmt(h[c])}.`);
  };
  const on = (m: Method) => methods.includes(m);
  // log scale for the temperature slider: s ∈ [0, 1] → T = 0.001·1000^s (0.001 … 1)
  const sOfT = (T: number) => Math.log(T / 0.001) / Math.log(1000);
  const glow = 6 + 40 * Math.sqrt(Math.min(1, st.T));

  return (
    <Frame
      title={`${title} — ${LANDSCAPES[land].label.toLowerCase()}`}
      desc={`${st.evals} of ${BUDGET} tries used. Hill climber at height ${fmt(h[st.hc])}, best ${fmt(st.best.hc)}. Annealer at ${fmt(h[st.sa])}, temperature ${fmt(st.T, 3)}, best ${fmt(st.best.sa)}. Genetic population best ${fmt(st.best.ga)}. Tallest peak ${fmt(top)}.`}
      controls={
        <>
          <PlayButton playing={playing} onToggle={() => { if (st.evals >= BUDGET) reset(); setPlaying((p) => !p); }} />
          <Button onClick={() => setSt((s) => step(s))}>+1 step</Button>
          {reduced && <Button onClick={() => setSt((s) => { let n = s; while (n.evals < BUDGET) n = step(n); return n; })}>Run to the end</Button>}
          <Button onClick={() => { const s = seed + 1; setSeed(s); reset({ s }); }}>↻ New luck</Button>
          {on("sa") && (
            <span className="contents" {...lT.props}>
              <Slider label="Temperature T" value={sOfT(st.T)} min={0} max={1} step={0.01} onChange={(v) => setSt((s) => ({ ...s, T: 0.001 * 1000 ** v }))} format={() => fmt(st.T, 3)} color="var(--link-3)" />
            </span>
          )}
          {on("sa") && <Button pressed={cool} onClick={() => setCool((c) => !c)}>Auto-cool</Button>}
          {picker && (
            <div className="flex flex-wrap gap-2" role="group" aria-label="Landscape">
              {(Object.keys(LANDSCAPES) as LandscapeName[]).map((n) => (
                <Button key={n} pressed={land === n} onClick={() => { setLand(n); setPlaying(false); reset({ l: n }); announce(LANDSCAPES[n].note); }}>
                  {LANDSCAPES[n].label}
                </Button>
              ))}
            </div>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg ref={svgRef} viewBox={`0 0 ${W} ${H}`} className="w-full touch-none select-none" role="img" aria-label="Side view of a mountain range with three kinds of searchers on it; click to drop the climbers" onPointerDown={drop0} style={{ cursor: "crosshair" }}>
        <defs>
          <radialGradient id="al-heat">
            <stop offset="0%" stopColor="var(--accent)" stopOpacity={0.55} />
            <stop offset="100%" stopColor="var(--accent)" stopOpacity={0} />
          </radialGradient>
          <linearGradient id="al-rock" x1="0" x2="0" y1="0" y2="1">
            <stop offset="0%" stopColor="var(--muted)" stopOpacity={0.55} />
            <stop offset="100%" stopColor="var(--muted)" stopOpacity={0.08} />
          </linearGradient>
        </defs>
        <path d={path} fill="url(#al-rock)" stroke="var(--ink)" strokeWidth={1.2} />
        <line x1={PAD} x2={W - PAD} y1={Y(top)} y2={Y(top)} stroke="var(--muted)" strokeDasharray="2 5" />
        <text x={W - PAD} y={Y(top) - 4} fontSize={12} textAnchor="end" fill="var(--muted)">tallest</text>
        {on("ga") && (
          <g {...lga.props}>
            {st.pop.map((c, i) => (
              <circle key={i} cx={X(c)} cy={Y(h[c]) - 4} r={lga.on ? 5 : 3.6} fill="var(--link-2)" fillOpacity={0.85} stroke="var(--surface)" strokeWidth={0.8} />
            ))}
            <Flag x={X(st.bestAt.ga)} y={Y(st.best.ga)} color="var(--link-2)" />
          </g>
        )}
        {on("hc") && (
          <g {...lhc.props}>
            <Climber x={X(st.hc) - (Math.abs(st.hc - st.sa) < 900 && on("sa") ? 7 : 0)} y={Y(h[st.hc])} color="var(--link-1)" big={lhc.on} label="H" />
            <Flag x={X(st.bestAt.hc)} y={Y(st.best.hc)} color="var(--link-1)" />
          </g>
        )}
        {on("sa") && (
          <g {...lsa.props}>
            {st.trail.map((c, i) => (
              <circle key={i} cx={X(c)} cy={Y(h[c])} r={1.6} fill="var(--accent)" fillOpacity={(i + 1) / st.trail.length / 1.5} />
            ))}
            <circle cx={X(st.sa)} cy={Y(h[st.sa]) - 8} r={glow} fill="url(#al-heat)" />
            <Climber x={X(st.sa)} y={Y(h[st.sa])} color="var(--accent)" big={lsa.on} label="A" />
            <Flag x={X(st.bestAt.sa)} y={Y(st.best.sa)} color="var(--accent)" />
          </g>
        )}
        <line x1={PAD} x2={W - PAD} y1={GROUND} y2={GROUND} stroke="var(--line)" />
        <rect x={PAD} y={GROUND + 8} width={(W - 2 * PAD) * (st.evals / BUDGET)} height={5} rx={2} fill="var(--muted)" fillOpacity={0.6} />
      </svg>
      <p className="flex flex-wrap justify-between gap-x-4 font-mono text-xs tabular-nums text-muted">
        <span>tries used: {st.evals} / {BUDGET}</span>
        {on("sa") && (
          <span style={{ color: "var(--link-4)", fontWeight: ld.on ? 700 : 400 }} {...ld.props}>last downhill step Δ = {fmt(st.drop, 3)}</span>
        )}
      </p>
      <div className="mt-2 grid gap-1 font-mono text-xs tabular-nums sm:grid-cols-3" aria-live="off">
        {on("hc") && <Score label="H · hill climbing" color="var(--link-1)" v={st.best.hc} top={top} />}
        {on("sa") && <Score label="A · annealing" color="var(--accent)" v={st.best.sa} top={top} />}
        {on("ga") && <Score label="● genetic" color="var(--link-2)" v={st.best.ga} top={top} />}
      </div>
      {on("ga") && <Dna pop={st.pop} h={h} />}
    </Frame>
  );
}

function Climber({ x, y, color, big, label }: { x: number; y: number; color: string; big: boolean; label: string }) {
  const s = big ? 1.3 : 1;
  return (
    <g transform={`translate(${x} ${y}) scale(${s})`}>
      <line x1={0} y1={-2} x2={0} y2={-12} stroke={color} strokeWidth={2} />
      <line x1={0} y1={-2} x2={-3.5} y2={2} stroke={color} strokeWidth={2} />
      <line x1={0} y1={-2} x2={3.5} y2={2} stroke={color} strokeWidth={2} />
      <line x1={0} y1={-9} x2={-4} y2={-6} stroke={color} strokeWidth={2} />
      <line x1={0} y1={-9} x2={4} y2={-12} stroke={color} strokeWidth={2} />
      <circle cx={0} cy={-16} r={4.5} fill={color} />
      <text x={0} y={-13.5} fontSize={6.5} textAnchor="middle" fill="var(--bg)" fontWeight={700}>{label}</text>
    </g>
  );
}

function Flag({ x, y, color }: { x: number; y: number; color: string }) {
  return (
    <g transform={`translate(${x} ${y})`} opacity={0.9}>
      <line x1={0} y1={0} x2={0} y2={-14} stroke={color} strokeWidth={1.2} />
      <path d="M0,-14 L7,-11.5 L0,-9 Z" fill={color} />
    </g>
  );
}

function Score({ label, color, v, top }: { label: string; color: string; v: number; top: number }) {
  return (
    <div className="flex items-center gap-2">
      <span className="shrink-0" style={{ color }}>{label}</span>
      <span className="relative block h-2 flex-1 rounded bg-line/50">
        <span className="absolute inset-y-0 left-0 rounded" style={{ width: `${(v / top) * 100}%`, background: color }} />
      </span>
      <span className={v >= top - 0.005 ? "text-ok" : ""}>{v >= top - 0.005 ? "top ✓" : fmt(v)}</span>
    </div>
  );
}

function Dna({ pop, h }: { pop: number[]; h: ArrayLike<number> }) {
  const sorted = [...pop].sort((a, b) => h[b] - h[a]);
  const cw = 30, ch = 6;
  return (
    <figure className="m-0 mt-3">
      <figcaption className="mb-1 text-xs text-muted">The genetic population&apos;s DNA: 12 genomes (columns, fittest first), 16 bits each. Watch good bit patterns spread.</figcaption>
      <svg viewBox={`0 0 ${POP * cw} ${GENOME_BITS * ch + 2}`} className="w-full max-w-md" aria-hidden>
        {sorted.map((g, i) =>
          toBits(g).map((b, k) => (
            <rect key={`${i}-${k}`} x={i * cw + 2} y={k * ch + 1} width={cw - 4} height={ch - 1} rx={1} fill={b ? "var(--link-2)" : "var(--line)"} fillOpacity={b ? 0.9 : 0.6} />
          )),
        )}
      </svg>
    </figure>
  );
}

export const demo: AnnealingLandscapeProps = { landscape: "hills" };
