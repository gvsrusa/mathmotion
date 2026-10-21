"use client";
// @visual view
// @height 820
import { useMemo, useState } from "react";
import { Frame, Slider, Button, PlayButton, useRaf, fmt } from "../../shared";
import { Mascot } from "../../Mascot";
import { useLink } from "@/components/lesson/LessonContext";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useAnnounce } from "@/components/ui/Providers";
import { ddSweep, grid, makeRng, minNormFit, randomWaves, sampleData, wave, waveRow } from "@/lib/ml/foundations";
import { Axes, Legend, lin, logScale, pts } from "./parts";

export type DoubleDescentSweepProps = {
  /** Starting number of features p (1–120, default 4). */
  p?: number;
  /** Training points n (default 12). */
  n?: number;
  /** Starting ridge strength λ (default 0 = pure minimum-norm interpolation). */
  ridge?: number;
  /** Show the ridge buttons (default true). */
  ridgeControl?: boolean;
  title?: string;
  /** on: "p", "test" (average test error at the current p), "ridge". */
  task?: TaskSpec & { on?: "p" | "test" | "ridge" };
};

const P_MAX = 120;
const BANKS = 8;
const BW = 10;
const RIDGES = [0, 0.001, 0.01, 0.1];

/**
 * DoubleDescentSweep — random-features regression computed live. The model is a sum of p random waves
 * √2·cos(ωx + φ) (frequencies ω ~ N(0, 10²)); with p ≤ n it is fitted by least squares, with p > n by the
 * minimum-norm interpolant (or ridge when λ > 0). Top: the n training points, the hidden rule (dashed) and the fitted
 * curve for the current p (orange). Bottom: test and training error against p averaged over 8 random banks of waves
 * (log scale), with the interpolation threshold p = n marked: error falls, explodes at p = n, then falls again.
 * Play sweeps p; the ridge buttons show how a little regularisation flattens the spike. Links: "p" (5 accent, the
 * sweep marker), "n" (3 yellow, the threshold), "test" (4 pink), "train" (2 green), "norm" (1 blue, ‖w‖).
 */
export function DoubleDescentSweep({ p: p0 = 4, n = 12, ridge: r0 = 0, ridgeControl = true, title = "More knobs than data: the second descent", task }: DoubleDescentSweepProps) {
  const announce = useAnnounce();
  const [p, setP] = useState(p0);
  const [ridge, setRidge] = useState(r0);
  const [playing, setPlaying] = useState(false);
  const [acc, setAcc] = useState(0);
  const data = useMemo(() => sampleData(makeRng(4), n, 0.3), [n]);
  const banks = useMemo(() => Array.from({ length: BANKS }, (_, s) => randomWaves(makeRng(100 + s), P_MAX, BW)), []);
  const testX = useMemo(() => grid(100), []);
  const sweep = useMemo(() => ddSweep(data.x, data.y, banks, P_MAX, ridge, testX), [data, banks, ridge, testX]);
  const cur = sweep[p - 1];

  const gx = useMemo(() => grid(241), []);
  const fit = useMemo(() => {
    const Phi = data.x.map((x) => waveRow(banks[0], x, p));
    const w = minNormFit(Phi, data.y, ridge);
    return gx.map((x) => waveRow(banks[0], x, p).reduce((s, v, j) => s + v * w[j], 0));
  }, [data, banks, p, ridge, gx]);

  useRaf(playing, (dt) => {
    const a = acc + dt;
    const rate = p < n - 3 || p > n + 6 ? 0.05 : 0.25; // slow down through the threshold
    if (a > rate) {
      setAcc(0);
      if (p >= P_MAX) setPlaying(false);
      else setP(p + 1);
    } else setAcc(a);
  });

  const tv = task?.on === "test" ? cur.test : task?.on === "ridge" ? ridge : p;
  const done = useTask(task, tv);
  const lP = useLink("p");
  const lN = useLink("n");
  const lTest = useLink("test");
  const lTrain = useLink("train");
  const lNorm = useLink("norm");

  const phase =
    p < n - 2
      ? { pose: "idle" as const, say: `${p} knobs, ${n} points: can't touch every point yet.` }
      : p <= n + 2
        ? ridge < 0.005
          ? { pose: "oops" as const, say: "Just enough knobs to hit every point, so the curve goes wild!" }
          : { pose: "think" as const, say: "Ridge keeps the knobs small, so no spike this time." }
        : p < 40
          ? { pose: "think" as const, say: "More knobs than points: now it can pick the calmest curve that still hits them all." }
          : { pose: "cheer" as const, say: "Way past the spike: lots of knobs, and it predicts well again!" };

  const W = 360;
  const FH = 210;
  const fx = lin(-1, 1, 26, W - 8);
  const fy = lin(-2.4, 2.4, FH - 18, 8);
  const cut = (v: number) => (Math.abs(v) <= 2.45 ? v : NaN);
  const CH = 220;
  const ps = sweep.map((d) => d.p);
  const cx = logScale(1, P_MAX, 36, W - 10);
  const cy = logScale(0.01, 1000, CH - 34, 10);
  const classicalBest = sweep.slice(0, n).reduce((b, d) => (d.test < b.test ? d : b), sweep[0]);

  const desc = `${p} random waves, ${n} training points${ridge ? `, ridge ${ridge}` : ""}. Average test error ${fmt(cur.test, 3)}, training error ${fmt(cur.train, 4)}.`;

  return (
    <Frame
      title={title}
      desc={desc}
      controls={
        <>
          <Slider label="features p" value={p} min={1} max={P_MAX} step={1} onChange={setP} color="var(--accent)" />
          <PlayButton
            playing={playing}
            onToggle={() => {
              if (!playing && p >= P_MAX) setP(1);
              setPlaying(!playing);
            }}
          />
          {ridgeControl && (
            <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Ridge strength">
              <span className="text-sm text-muted">ridge λ</span>
              {RIDGES.map((r) => (
                <Button
                  key={r}
                  pressed={ridge === r}
                  onClick={() => {
                    setRidge(r);
                    announce(r ? `Ridge ${r}: the spike at p = ${n} shrinks.` : "No ridge: pure interpolation.");
                  }}
                >
                  {r === 0 ? "0" : String(r)}
                </Button>
              ))}
            </div>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox={`0 0 ${W} ${FH}`} className="w-full" role="img" aria-label={`Fit with ${p} random waves through ${n} points`}>
        <Axes sx={fx} sy={fy} xTicks={[-1, 0, 1]} yTicks={[-2, 0, 2]} />
        <polyline points={pts(gx, gx.map(wave), fx, fy)} fill="none" stroke="var(--ink)" strokeWidth={1.8} strokeDasharray="5 4" />
        <polyline points={pts(gx, fit.map(cut), fx, fy)} fill="none" stroke="var(--accent)" strokeWidth={lP.on ? 4 : 2.6} strokeLinejoin="round" {...lP.props} />
        {data.x.map((x, i) => (
          <circle key={i} cx={fx(x)} cy={fy(data.y[i])} r={4.5} fill="var(--link-2)" stroke="var(--surface)" strokeWidth={1.5} />
        ))}
        <text x={W - 8} y={18} textAnchor="end" fontSize={11} fill="var(--accent)">
          p = {p} {p === n ? "= n" : p < n ? "< n" : "> n"}
        </text>
      </svg>
      <Mascot pose={phase.pose} say={phase.say} size={48} />
      <svg viewBox={`0 0 ${W} ${CH}`} className="mt-2 w-full" role="img" aria-label={`Test error against number of features: peak at p = ${n}; best before the peak ${fmt(classicalBest.test, 3)} at p = ${classicalBest.p}; at p = ${P_MAX} it is ${fmt(sweep[P_MAX - 1].test, 3)}`}>
        <rect x={cx(1)} y={cy(1000)} width={cx(n) - cx(1)} height={cy(0.01) - cy(1000)} fill="var(--link-1)" opacity={0.06} />
        <text x={cx(1) + 4} y={cy(1000) + 12} fontSize={10} fill="var(--muted)">
          classical: p &lt; n
        </text>
        <text x={W - 12} y={cy(1000) + 12} textAnchor="end" fontSize={10} fill="var(--muted)">
          modern: p &gt; n
        </text>
        <Axes sx={cx} sy={cy} xTicks={[1, 3, 10, 30, 120]} yTicks={[0.01, 0.1, 1, 10, 100, 1000]} yLog xLabel="number of features p (log scale)" yLabel="error" fmtX={(v) => String(v)} />
        <g {...lN.props}>
          <line x1={cx(n)} x2={cx(n)} y1={cy(0.01)} y2={cy(1000)} stroke="var(--link-3)" strokeWidth={lN.on ? 4 : 2} strokeDasharray="4 3" />
          <text x={cx(n) + 4} y={cy(1000) + 26} fontSize={10} fill="var(--link-3)">
            p = n = {n}
          </text>
        </g>
        <polyline points={pts(ps, sweep.map((d) => Math.max(d.train, 0.0101)), cx, cy)} fill="none" stroke="var(--link-2)" strokeWidth={lTrain.on ? 4 : 2} strokeDasharray="5 3" {...lTrain.props} />
        <polyline points={pts(ps, sweep.map((d) => d.norm), cx, cy)} fill="none" stroke="var(--link-1)" strokeWidth={lNorm.on ? 3.5 : 1.2} strokeOpacity={0.7} {...lNorm.props} />
        <polyline points={pts(ps, sweep.map((d) => d.test), cx, cy)} fill="none" stroke="var(--link-4)" strokeWidth={lTest.on ? 4.5 : 2.6} {...lTest.props} />
        <line x1={cx(p)} x2={cx(p)} y1={cy(0.01)} y2={cy(1000)} stroke="var(--accent)" strokeWidth={lP.on ? 4 : 1.5} />
        <circle cx={cx(p)} cy={cy(cur.test)} r={6} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} />
      </svg>
      <Legend
        items={[
          { label: `test error ${fmt(cur.test, 3)}`, color: "var(--link-4)" },
          { label: `training error ${fmt(cur.train, 3)}`, color: "var(--link-2)", dash: true },
          { label: `size of weights ‖w‖ ${fmt(cur.norm, 1)}`, color: "var(--link-1)" },
        ]}
      />
    </Frame>
  );
}

export const demo: DoubleDescentSweepProps = { p: 4 };
