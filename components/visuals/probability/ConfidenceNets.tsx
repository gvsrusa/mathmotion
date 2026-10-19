"use client";
// @visual ssr
// @height 620
import { useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { SimButtons, pct } from "./parts";
import { useSim } from "./useSim";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { meanCI, tCritical, zCritical } from "@/lib/math/probability";

export type ConfidenceNetsProps = {
  /** true population mean μ and sd σ (population is normal) */
  mu?: number;
  sigma?: number;
  /** sample size */
  n?: number;
  /** confidence level, e.g. 0.95 */
  conf?: number;
  /** "z" = σ known (x̄ ± z·σ/√n), "t" = σ estimated by s (x̄ ± t·s/√n) */
  method?: "z" | "t";
  seed?: number;
  title?: string;
  /** on: "coverage" = share of nets that caught μ, "samples", "width" = full width of the latest net (only counted
   *  at the starting confidence level, so the task is solved by changing n) */
  task?: TaskSpec & { on?: "coverage" | "samples" | "width" };
};

const SHOW = 28;
const L = 24;
const R = 396;
const LEVELS = [0.8, 0.9, 0.95, 0.99];
type Net = { lo: number; hi: number; m: number; hit: boolean };

/** Confidence intervals as nets thrown at a hidden true mean μ. Each sample of size n gives x̄ and a net
 *  x̄ ± margin; nets that catch μ are blue, misses are red. The coverage counter settles near the confidence level —
 *  the 95% is about the net-throwing method, not about any one net. Seeded, batched per frame.
 *  Links: "mu" (5, the true mean), "net" (1, intervals), "xbar" (2, sample means), "margin" (3, half-width). */
export function ConfidenceNets({ mu = 50, sigma = 10, n: n0 = 10, conf: c0 = 0.95, method = "z", seed = 21, title = "Nets that catch the true mean", task }: ConfidenceNetsProps) {
  const [n, setN] = useState(n0);
  const [conf, setConf] = useState(c0);
  const announce = useAnnounce();
  const lMu = useLink("mu");
  const lNet = useLink("net");
  const lX = useLink("xbar");
  const lM = useLink("margin");
  const sim = useSim({
    seed,
    init: () => ({ hits: 0, recent: [] as Net[] }),
    step: (s, rng) => {
      const xs = new Array<number>(n);
      for (let i = 0; i < n; i++) xs[i] = mu + sigma * rng.normal();
      const ci = meanCI(xs, conf, method === "z" ? sigma : undefined);
      const hit = ci.lo <= mu && mu <= ci.hi;
      if (hit) s.hits++;
      s.recent.unshift({ lo: ci.lo, hi: ci.hi, m: ci.center, hit });
      if (s.recent.length > SHOW) s.recent.pop();
    },
  });
  const N = sim.count;
  const cov = N ? sim.state.hits / N : NaN;
  const last = sim.state.recent[0];
  const width = last ? last.hi - last.lo : NaN;
  const value = task?.on === "samples" ? N : task?.on === "width" ? (conf === c0 ? width : NaN) : cov;
  const done = useTask(task, value);
  const crit = method === "z" ? zCritical(conf) : tCritical(conf, n - 1);
  const zMargin = (crit * sigma) / Math.sqrt(n);

  const span = 2 * sigma; // fixed axis so nets visibly shrink as n grows (longer nets are clipped)
  const lo = mu - span;
  const hi = mu + span;
  const sx = (x: number) => L + ((Math.max(lo, Math.min(hi, x)) - lo) / (hi - lo)) * (R - L);
  const rowY = (i: number) => 52 + i * 11;
  const change = (k: number, c: number) => {
    sim.reset();
    announce(`Samples of ${k}, ${Math.round(c * 100)} percent nets.`);
  };

  return (
    <Frame
      title={title}
      desc={`True mean ${mu}. ${N} samples of size ${n}, ${Math.round(conf * 100)}% intervals: ${sim.state.hits} caught the mean, coverage ${pct(cov)}.`}
      controls={
        <>
          <SimButtons count={N} running={sim.running} onRun={sim.run} onReset={() => sim.reset()} onStop={sim.stop} noun="samples" steps={[1, 20, 1000, 10000]} slow={10} />
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-sm">confidence:</span>
            {LEVELS.map((c) => (
              <Button key={c} pressed={conf === c} onClick={() => { setConf(c); change(n, c); }}>{Math.round(c * 100)}%</Button>
            ))}
          </div>
          <Slider label="sample size n" value={n} min={2} max={100} onChange={(v) => { setN(v); change(v, conf); }} />
          <p className="w-full font-mono text-sm tabular-nums">
            net = <span style={{ color: "var(--link-2)" }}>x̄</span> ± <span style={{ color: "var(--link-3)" }}>{method === "z" ? `${fmt(crit, 3)}·σ/√n = ${fmt(zMargin, 2)}` : `${fmt(crit, 3)}·s/√n`}</span>
            {" · "}caught {sim.state.hits.toLocaleString("en-US")}/{N.toLocaleString("en-US")} = <b>{pct(cov)}</b>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox="0 0 420 385" className="w-full max-w-xl">
        {/* coverage gauge */}
        <text x={L} y={16} fontSize={14.5} fill="var(--muted)">coverage</text>
        <rect x={L + 64} y={6} width={240} height={14} fill="none" stroke="var(--line)" />
        <rect x={L + 64} y={6} width={240 * (Number.isFinite(cov) ? cov : 0)} height={14} fill="var(--link-1)" fillOpacity={0.7} />
        <line x1={L + 64 + 240 * conf} x2={L + 64 + 240 * conf} y1={2} y2={24} stroke="var(--ink)" strokeWidth={2} />
        <text x={L + 312} y={17} fontSize={14.5} fill="var(--ink)" className="font-mono">{pct(cov)}</text>
        {/* nets */}
        <g {...lNet.props}>
          {sim.state.recent.map((r, i) => (
            <g key={N - i} opacity={1 - i / (SHOW + 6)}>
              <line x1={sx(r.lo)} x2={sx(r.hi)} y1={rowY(i)} y2={rowY(i)} stroke={r.hit ? "var(--link-1)" : "var(--bad)"} strokeWidth={lNet.on ? 4 : i === 0 ? 3 : 2} strokeLinecap="round" />
              <circle cx={sx(r.m)} cy={rowY(i)} r={i === 0 ? 3.5 : 2.5} fill="var(--link-2)" {...(i === 0 ? lX.props : {})} />
            </g>
          ))}
        </g>
        {last && (
          <g {...lM.props}>
            <line x1={sx(last.m)} x2={sx(last.hi)} y1={rowY(0) - 6} y2={rowY(0) - 6} stroke="var(--link-3)" strokeWidth={lM.on ? 3 : 1.5} />
            <text x={(sx(last.m) + sx(last.hi)) / 2} y={rowY(0) - 9} fontSize={14} fill="var(--link-3)" textAnchor="middle">margin</text>
          </g>
        )}
        {!last && (
          <text x={210} y={180} fontSize={14.5} fill="var(--muted)" textAnchor="middle">Take a sample: each one throws a net.</text>
        )}
        {/* true mean */}
        <g {...lMu.props}>
          <line x1={sx(mu)} x2={sx(mu)} y1={34} y2={rowY(SHOW - 1) + 8} stroke="var(--accent)" strokeWidth={lMu.on ? 4 : 2} />
          <text x={sx(mu)} y={rowY(SHOW - 1) + 24} fontSize={14.5} fill="var(--accent)" textAnchor="middle">true μ = {mu}</text>
        </g>
        <line x1={L} x2={R} y1={rowY(SHOW - 1) + 8} y2={rowY(SHOW - 1) + 8} stroke="var(--muted)" />
        {[lo, hi].map((t) => (
          <text key={t} x={sx(t)} y={rowY(SHOW - 1) + 24} fontSize={14} fill="var(--muted)" textAnchor={t === lo ? "start" : "end"} className="font-mono">{Math.round(t)}</text>
        ))}
        {lX.on && last && <circle cx={sx(last.m)} cy={rowY(0)} r={6} fill="none" stroke="var(--link-2)" strokeWidth={2} />}
      </svg>
    </Frame>
  );
}

export const demo: ConfidenceNetsProps = { n: 10, conf: 0.95 };
