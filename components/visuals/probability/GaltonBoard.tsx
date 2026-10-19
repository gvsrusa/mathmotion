"use client";
// @visual ssr
// @height 600
import { useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { Bars, SimButtons, curvePath } from "./parts";
import { useSim } from "./useSim";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { binomialPmf, normalPdf } from "@/lib/math/probability";

export type GaltonBoardProps = {
  /** rows of pegs (2–16) = number of left/right bounces */
  rows?: number;
  /** chance of bouncing right at each peg */
  bias?: number;
  /** show the binomial dots and normal curve at start */
  curve?: boolean;
  seed?: number;
  title?: string;
  /** on: "balls" dropped, "mean" = average bin of the dropped balls, "bias", "rows" */
  task?: TaskSpec & { on?: "balls" | "mean" | "bias" | "rows" };
};

const MAXR = 16;
const TRAILS = 8;
const CX = 210;

/** Galton board: each ball bounces right with probability p at every one of n pegs, so its bin is
 *  Binomial(n, p). Drop 1…10 000 balls (seeded, batched per frame); the pile grows into the binomial shape
 *  (dots) and, for many rows, the normal curve with mean np and sd √(np(1−p)). The last few paths stay drawn.
 *  Links: "bars" (2, the pile), "pmf" (1, expected counts n·P(k)), "normal" (5, the bell curve), "p" (4, bias). */
export function GaltonBoard({ rows: r0 = 10, bias: b0 = 0.5, curve: c0 = true, seed = 11, title = "Galton board", task }: GaltonBoardProps) {
  const [rows, setRows] = useState(Math.max(2, Math.min(MAXR, r0)));
  const [p, setP] = useState(b0);
  const [curve, setCurve] = useState(c0);
  const announce = useAnnounce();
  const lBars = useLink("bars");
  const lPmf = useLink("pmf");
  const lNorm = useLink("normal");
  const lP = useLink("p");
  const sim = useSim({
    seed,
    init: () => ({ counts: new Array(MAXR + 1).fill(0) as number[], trails: [] as number[][], sum: 0 }),
    step: (s, rng) => {
      const path: number[] = [];
      let k = 0;
      for (let i = 0; i < rows; i++) {
        const right = rng.next() < p ? 1 : 0;
        k += right;
        path.push(right);
      }
      s.counts[k]++;
      s.sum += k;
      s.trails.push(path);
      if (s.trails.length > TRAILS) s.trails.shift();
    },
  });
  const N = sim.count;
  const counts = sim.state.counts.slice(0, rows + 1);
  const mean = N ? sim.state.sum / N : NaN;
  const value = task?.on === "mean" ? mean : task?.on === "bias" ? p : task?.on === "rows" ? rows : N;
  const done = useTask(task, value);

  const dx = Math.min(24, 380 / (rows + 1));
  const top = 24;
  const dy = Math.min(14, 170 / rows);
  const pegX = (i: number, j: number) => CX + (j - i / 2) * dx;
  const pegY = (i: number) => top + i * dy;
  const binX = (k: number) => CX + (k - rows / 2) * dx;
  const base = 392;
  const H = 150;
  const mu = rows * p;
  const sigma = Math.sqrt(rows * p * (1 - p));
  const pmfMax = Math.max(...counts.map((_, k) => binomialPmf(rows, k, p)));
  const peak = Math.max(1, ...counts, N * pmfMax);
  const scale = H / peak;
  const change = (nr: number, np: number) => {
    sim.reset();
    announce(`${nr} rows, bias ${fmt(np, 2)}. Expected bin ${fmt(nr * np, 2)}.`);
  };

  return (
    <Frame
      title={title}
      desc={`${rows} rows, right-bounce chance ${fmt(p, 2)}. ${N} balls dropped, average bin ${fmt(mean, 2)} (theory ${fmt(mu, 2)}). Bin counts: ${counts.join(", ")}.`}
      controls={
        <>
          <SimButtons count={N} running={sim.running} onRun={sim.run} onReset={() => sim.reset()} onStop={sim.stop} noun="balls" slow={25} />
          <Slider label="rows n" value={rows} min={2} max={MAXR} onChange={(v) => { setRows(v); change(v, p); }} />
          <Slider label="bias p" value={p} min={0.1} max={0.9} step={0.05} format={(v) => fmt(v, 2)} color="var(--link-4)" onChange={(v) => { setP(v); change(rows, v); }} />
          <Button pressed={curve} onClick={() => setCurve(!curve)}>Binomial &amp; normal overlay</Button>
          <p className="w-full font-mono text-sm tabular-nums">
            mean bin {fmt(mean, 2)} <span className="text-muted">(np = {fmt(mu, 2)})</span> · sd theory √(np(1−p)) = {fmt(sigma, 2)}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox="0 0 420 420" className="w-full max-w-xl">
        {/* funnel */}
        <path d={`M${CX - 40},4 L${CX - 8},${top - 8} M${CX + 40},4 L${CX + 8},${top - 8}`} stroke="var(--muted)" strokeWidth={1.5} fill="none" />
        {/* pegs */}
        {Array.from({ length: rows }, (_, i) =>
          Array.from({ length: i + 1 }, (_, j) => <circle key={`${i}-${j}`} cx={pegX(i, j)} cy={pegY(i)} r={2.2} fill="var(--ink)" />),
        )}
        {/* last paths */}
        {sim.state.trails.map((path, t) => {
          let k = 0;
          let d = `M${CX},${top - 10}`;
          path.forEach((b, i) => {
            d += ` L${pegX(i, k)},${pegY(i) - 3}`;
            k += b;
          });
          d += ` L${binX(k)},${base - 4}`;
          const last = t === sim.state.trails.length - 1;
          return (
            <g key={t}>
              <path d={d} fill="none" stroke="var(--accent)" strokeOpacity={last ? 0.9 : 0.25} strokeWidth={last ? 2 : 1} />
              {last && <circle cx={binX(k)} cy={base - 6} r={4} fill="var(--accent)" />}
            </g>
          );
        })}
        {/* bin walls */}
        {Array.from({ length: rows + 2 }, (_, k) => (
          <line key={k} x1={binX(k) - dx / 2} x2={binX(k) - dx / 2} y1={base - H - 10} y2={base} stroke="var(--line)" />
        ))}
        <line x1={binX(0) - dx / 2} x2={binX(rows) + dx / 2} y1={base} y2={base} stroke="var(--muted)" />
        <g {...lBars.props}>
          <Bars counts={counts} x0={binX(0) - dx / 2} x1={binX(rows) + dx / 2} y={base} scale={scale} fill="var(--link-2)" opacity={lBars.on ? 0.95 : 0.7} gap={2} />
        </g>
        {curve && (
          <>
            <g {...lNorm.props}>
              <path
                d={curvePath((x) => N * normalPdf(x, mu, sigma), -0.5, rows + 0.5, binX, (y) => base - y * scale)}
                fill="none"
                stroke="var(--link-5)"
                strokeWidth={lNorm.on ? 4 : 2.5}
              />
            </g>
            <g {...lPmf.props}>
              {counts.map((_, k) => (
                <circle key={k} cx={binX(k)} cy={base - N * binomialPmf(rows, k, p) * scale} r={lPmf.on ? 4.5 : 3} fill="var(--link-1)" />
              ))}
            </g>
          </>
        )}
        {rows <= 12 &&
          counts.map((_, k) => (
            <text key={k} x={binX(k)} y={base + 14} fontSize={14} fill="var(--muted)" textAnchor="middle" className="font-mono">{k}</text>
          ))}
        <g {...lP.props}>
          <text x={6} y={16} fontSize={14.5} fill="var(--link-4)" className="font-mono">p = {fmt(p, 2)}</text>
        </g>
        <text x={414} y={16} fontSize={14.5} fill="var(--muted)" textAnchor="end" className="font-mono">n = {rows}</text>
      </svg>
    </Frame>
  );
}

export const demo: GaltonBoardProps = { rows: 10, bias: 0.5 };
