"use client";
// @visual ssr
// @height 640
import { useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { Bars, SimButtons, curvePath } from "./parts";
import { useSim } from "./useSim";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { POPULATIONS, normalPdf, type PopulationId } from "@/lib/math/probability";

export type CLTSimProps = {
  population?: PopulationId;
  /** sample size n (1–50) */
  n?: number;
  /** show the normal curve N(μ, σ/√n) at start */
  curve?: boolean;
  seed?: number;
  title?: string;
  /** on: "samples" drawn, "n", "sdMeans" = standard deviation of the sample means so far */
  task?: TaskSpec & { on?: "samples" | "n" | "sdMeans" };
};

const BINS = 60;
const L = 20;
const R = 400;
const POPS: PopulationId[] = ["exponential", "bimodal", "skewed", "uniform", "die"];

/** Central limit theorem, live. Pick a weird population (top), a sample size n, then draw samples: each sample's
 *  mean drops into the histogram below. However odd the population, the means pile up into a bell centred on μ
 *  whose width is σ/√n. Seeded and batched, so 10 000 samples take a moment.
 *  Links: "pop" (1, population curve), "means" (2, histogram of sample means), "normal" (5, N(μ, σ/√n) curve),
 *  "se" (3, the ±σ/√n bracket). */
export function CLTSim({ population = "exponential", n: n0 = 5, curve: c0 = true, seed = 5, title = "Sample means become normal", task }: CLTSimProps) {
  const [popId, setPopId] = useState<PopulationId>(population);
  const [n, setN] = useState(n0);
  const [curve, setCurve] = useState(c0);
  const announce = useAnnounce();
  const lPop = useLink("pop");
  const lMeans = useLink("means");
  const lNorm = useLink("normal");
  const lSe = useLink("se");
  const pop = POPULATIONS[popId];
  const [lo, hi] = pop.range;
  const sim = useSim({
    seed,
    init: () => ({ counts: new Array(256).fill(0) as number[], sum: 0, sumsq: 0, last: [] as number[], lastMean: NaN }),
    step: (s, rng) => {
      const xs: number[] = [];
      let m = 0;
      for (let i = 0; i < n; i++) {
        const x = pop.draw(rng);
        xs.push(x);
        m += x;
      }
      m /= n;
      // a die's sample mean can only be a multiple of 1/n: give each possible value its own bar
      const b = popId === "die" ? Math.round(m * n) - n : Math.min(BINS - 1, Math.max(0, Math.floor(((m - lo) / (hi - lo)) * BINS)));
      s.counts[b]++;
      s.sum += m;
      s.sumsq += m * m;
      s.last = xs;
      s.lastMean = m;
    },
  });
  const N = sim.count;
  const st = sim.state;
  const meanOfMeans = N ? st.sum / N : NaN;
  const sdMeans = N > 1 ? Math.sqrt(Math.max(0, (st.sumsq - (st.sum * st.sum) / N) / (N - 1))) : NaN;
  const se = pop.sd / Math.sqrt(n);
  const value = task?.on === "n" ? n : task?.on === "sdMeans" ? sdMeans : N;
  const done = useTask(task, value);

  const sx = (x: number) => L + ((x - lo) / (hi - lo)) * (R - L);
  const lattice = popId === "die";
  const bw = lattice ? 1 / n : (hi - lo) / BINS; // width of one bar in data units
  const counts = st.counts.slice(0, lattice ? 5 * n + 1 : BINS);
  const barX0 = lattice ? sx(1 - 0.5 / n) : L;
  const barX1 = lattice ? sx(6 + 0.5 / n) : R;
  // top panel: population density
  const pdfMax = popId === "die" ? 1 / 6 : Math.max(...Array.from({ length: 200 }, (_, i) => pop.pdf(lo + ((hi - lo) * (i + 0.5)) / 200)));
  const topY = (y: number) => 112 - (Math.min(y, pdfMax * 1.05) / (pdfMax * 1.05)) * 92;
  // bottom panel: histogram
  const base = 372;
  const H = 170;
  const peak = Math.max(1, ...counts, curve ? N * bw * normalPdf(pop.mean, pop.mean, se) : 0);
  const scale = H / peak;
  const change = (id: PopulationId, k: number) => {
    sim.reset();
    const P = POPULATIONS[id];
    announce(`${P.label} population, samples of ${k}. Sample means should spread about ${fmt(P.sd / Math.sqrt(k), 2)}.`);
  };

  return (
    <Frame
      title={title}
      desc={`Population ${pop.label}: mean ${fmt(pop.mean, 2)}, sd ${fmt(pop.sd, 2)}. Sample size ${n}. ${N} sample means drawn: their average ${fmt(meanOfMeans, 2)}, their sd ${fmt(sdMeans, 3)} versus σ/√n = ${fmt(se, 3)}.`}
      controls={
        <>
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-sm" style={{ color: "var(--link-1)" }}>population:</span>
            {POPS.map((id) => (
              <Button key={id} pressed={popId === id} onClick={() => { setPopId(id); change(id, n); }}>{POPULATIONS[id].label}</Button>
            ))}
          </div>
          <Slider label="sample size n" value={n} min={1} max={50} onChange={(v) => { setN(v); change(popId, v); }} />
          <SimButtons count={N} running={sim.running} onRun={sim.run} onReset={() => sim.reset()} onStop={sim.stop} noun="samples" slow={8} />
          <Button pressed={curve} onClick={() => setCurve(!curve)}>Normal curve</Button>
          <p className="w-full font-mono text-sm tabular-nums">
            μ = {fmt(pop.mean, 2)}, σ = {fmt(pop.sd, 2)} · means: avg {fmt(meanOfMeans, 3)}, sd {fmt(sdMeans, 3)}{" "}
            <span style={{ color: "var(--link-3)" }}>(σ/√n = {fmt(se, 3)})</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox="0 0 420 400" className="w-full max-w-xl">
        <text x={L} y={14} fontSize={14.5} fill="var(--link-1)">population ({pop.label})</text>
        <g {...lPop.props}>
          {popId === "die" ? (
            [1, 2, 3, 4, 5, 6].map((k) => (
              <rect key={k} x={sx(k - 0.4)} y={topY(1 / 6)} width={sx(k + 0.4) - sx(k - 0.4)} height={112 - topY(1 / 6)} fill="var(--link-1)" fillOpacity={lPop.on ? 0.6 : 0.3} stroke="var(--link-1)" />
            ))
          ) : (
            <path d={`${curvePath(pop.pdf, lo + 1e-3, hi - 1e-3, sx, topY, 220)} L${sx(hi)},112 L${sx(lo)},112 Z`} fill="var(--link-1)" fillOpacity={lPop.on ? 0.5 : 0.25} stroke="var(--link-1)" strokeWidth={lPop.on ? 3 : 1.5} />
          )}
        </g>
        <line x1={L} x2={R} y1={112} y2={112} stroke="var(--muted)" />
        <line x1={sx(pop.mean)} x2={sx(pop.mean)} y1={20} y2={112} stroke="var(--ink)" strokeDasharray="3 3" />
        {/* the last sample, and its mean dropping down */}
        {st.last.map((x, i) => (
          <circle key={i} cx={sx(x)} cy={120 + (i % 3) * 5} r={2.6} fill="var(--accent)" fillOpacity={0.85} />
        ))}
        {Number.isFinite(st.lastMean) && (
          <g>
            <line x1={sx(st.lastMean)} x2={sx(st.lastMean)} y1={136} y2={base - H - 6} stroke="var(--accent)" strokeDasharray="2 3" />
            <path d={`M${sx(st.lastMean) - 6},${base - H - 14} L${sx(st.lastMean) + 6},${base - H - 14} L${sx(st.lastMean)},${base - H - 4} Z`} fill="var(--accent)" />
            <text x={Math.min(R - 40, Math.max(L + 40, sx(st.lastMean)))} y={150} fontSize={14} fill="var(--accent)" textAnchor="middle">x̄ = {fmt(st.lastMean, 2)}</text>
          </g>
        )}
        <text x={L} y={base - H - 18} fontSize={14.5} fill="var(--link-2)">means of samples of {n}</text>
        <g {...lMeans.props}>
          <Bars counts={counts} x0={barX0} x1={barX1} y={base} scale={scale} fill="var(--link-2)" opacity={lMeans.on ? 0.95 : 0.7} gap={0.5} />
        </g>
        {curve && N > 0 && (
          <g {...lNorm.props}>
            <path d={curvePath((x) => N * bw * normalPdf(x, pop.mean, se), lo, hi, sx, (y) => base - y * scale, 240)} fill="none" stroke="var(--link-5)" strokeWidth={lNorm.on ? 4 : 2.5} />
          </g>
        )}
        <line x1={L} x2={R} y1={base} y2={base} stroke="var(--muted)" />
        <line x1={sx(pop.mean)} x2={sx(pop.mean)} y1={base - H} y2={base} stroke="var(--ink)" strokeDasharray="3 3" />
        <g {...lSe.props}>
          <path d={`M${sx(pop.mean - se)},${base + 12} L${sx(pop.mean - se)},${base + 6} L${sx(pop.mean + se)},${base + 6} L${sx(pop.mean + se)},${base + 12}`} fill="none" stroke="var(--link-3)" strokeWidth={lSe.on ? 3.5 : 2} />
          <text x={sx(pop.mean)} y={base + 24} fontSize={14} fill="var(--link-3)" textAnchor="middle">±σ/√n</text>
        </g>
        {[lo, (lo + hi) / 2, hi].map((t) => (
          <text key={t} x={sx(t)} y={base + 24} fontSize={14} fill="var(--muted)" textAnchor={t === lo ? "start" : t === hi ? "end" : "middle"} className="font-mono">
            {t === (lo + hi) / 2 ? "" : fmt(t, 1)}
          </text>
        ))}
      </svg>
    </Frame>
  );
}

export const demo: CLTSimProps = { population: "exponential", n: 5 };
