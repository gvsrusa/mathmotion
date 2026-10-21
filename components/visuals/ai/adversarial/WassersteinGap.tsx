"use client";
// @visual ssr
// @height 520
import { useMemo, useState } from "react";
import { Frame, Slider, fmt } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { gapCurves } from "@/lib/ml/adversarial";

export type WassersteinGapProps = {
  /** starting shift θ of the fake pile (default 1) */
  theta?: number;
  /** width of each pile (default 0.08) */
  width?: number;
  title?: string;
  /** on: "theta", "js" (JS divergence, nats), "w" (earth-mover distance), "slopeJS" (|dJS/dθ| at θ) */
  task?: TaskSpec & { on?: "theta" | "js" | "w" | "slopeJS" };
};

const W = 420;
const TOP = 120;
const PLOT = 150;
const xr = [-1.5, 1.5];
const sx = (x: number) => 20 + ((x - xr[0]) / (xr[1] - xr[0])) * (W - 40);

/**
 * WassersteinGap — the "two piles of sand" example behind WGAN (Arjovsky, Chintala & Bottou 2017, Example 1). A
 * real pile (green) sits at 0; the fake pile (orange) sits at θ. Top: the two piles. Bottom: as functions of θ, the
 * Jensen–Shannon divergence (pink, what the original GAN detective measures, flat at ln 2 once the piles stop
 * overlapping, so it gives no hint which way to move) and the earth-mover distance W₁ = |θ| (blue, slope ±1
 * everywhere). Drag θ with the slider. Links: "js" (4 pink), "w" (1 blue), "theta" (5 accent, the fake pile and
 * the marker), "real" (2 green).
 */
export function WassersteinGap({ theta: t0 = 1, width = 0.08, title = "Two piles of sand", task }: WassersteinGapProps) {
  const [theta, setTheta] = useState(t0);
  const lJ = useLink("js");
  const lW = useLink("w");
  const lT = useLink("theta");
  const lR = useLink("real");
  const curve = useMemo(() => Array.from({ length: 121 }, (_, i) => xr[0] + (i / 120) * (xr[1] - xr[0])).map((t) => ({ t, ...gapCurves(t, width) })), [width]);
  const cur = gapCurves(theta, width);
  const slope = Math.abs(gapCurves(theta + 0.005, width).js - gapCurves(theta - 0.005, width).js) / 0.01;
  const value = task?.on === "js" ? cur.js : task?.on === "w" ? cur.w : task?.on === "slopeJS" ? slope : theta;
  const done = useTask(task, value);
  const pile = (c: number) => {
    let d = "";
    for (let i = 0; i <= 80; i++) {
      const x = c - 4 * width + (8 * width * i) / 80;
      const y = TOP - 80 * Math.exp(-((x - c) ** 2) / (2 * width * width));
      d += `${i ? "L" : "M"}${sx(x).toFixed(1)} ${y.toFixed(1)}`;
    }
    return d + "Z";
  };
  const ymax = 1.6;
  const py = (v: number) => TOP + 30 + PLOT - (v / ymax) * PLOT;
  const line = (k: "js" | "w") => curve.map((p, i) => `${i ? "L" : "M"}${sx(p.t).toFixed(1)} ${py(p[k]).toFixed(1)}`).join("");
  return (
    <Frame
      title={title}
      desc={`Fake pile at θ = ${fmt(theta, 2)}. JS divergence ${fmt(cur.js, 3)} (max ln 2 ≈ 0.693). Earth-mover distance ${fmt(cur.w, 2)}.`}
      controls={<Slider label="move the fake pile θ" value={theta} min={-1.4} max={1.4} step={0.01} onChange={setTheta} format={(v) => fmt(v, 2)} color="var(--accent)" />}
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox={`0 0 ${W} ${TOP + PLOT + 60}`} className="mx-auto w-full max-w-[560px]" role="img" aria-label="Two piles and the two distance curves">
        <line x1={10} x2={W - 10} y1={TOP} y2={TOP} stroke="var(--line)" />
        <path d={pile(0)} fill="var(--link-2)" fillOpacity={lR.on ? 0.8 : 0.5} stroke="var(--link-2)" {...lR.props} />
        <path d={pile(theta)} fill="var(--accent)" fillOpacity={lT.on ? 0.8 : 0.5} stroke="var(--accent)" {...lT.props} />
        <text x={sx(0)} y={TOP + 16} fontSize={12} textAnchor="middle" fill="var(--link-2)">real</text>
        <text x={sx(theta)} y={24} fontSize={12} textAnchor="middle" fill="var(--accent)">fake</text>
        {/* bottom chart */}
        <line x1={sx(0)} x2={sx(0)} y1={TOP + 30} y2={TOP + 30 + PLOT} stroke="var(--line)" />
        <line x1={20} x2={W - 20} y1={TOP + 30 + PLOT} y2={TOP + 30 + PLOT} stroke="var(--line)" />
        <line x1={20} x2={W - 20} y1={py(Math.log(2))} y2={py(Math.log(2))} stroke="var(--link-4)" strokeOpacity={0.4} strokeDasharray="3 3" />
        <text x={W - 22} y={py(Math.log(2)) - 4} fontSize={11} textAnchor="end" fill="var(--link-4)">ln 2</text>
        <path d={line("w")} fill="none" stroke="var(--link-1)" strokeWidth={lW.on ? 4 : 2.2} {...lW.props} />
        <path d={line("js")} fill="none" stroke="var(--link-4)" strokeWidth={lJ.on ? 4 : 2.2} {...lJ.props} />
        <line x1={sx(theta)} x2={sx(theta)} y1={TOP + 30} y2={TOP + 30 + PLOT} stroke="var(--accent)" strokeDasharray="4 3" />
        <circle cx={sx(theta)} cy={py(cur.js)} r={5} fill="var(--link-4)" />
        <circle cx={sx(theta)} cy={py(cur.w)} r={5} fill="var(--link-1)" />
        <text x={W / 2} y={TOP + PLOT + 52} fontSize={12} textAnchor="middle" fill="var(--muted)">position θ of the fake pile →</text>
      </svg>
      <ul className="mt-1 flex flex-wrap gap-x-4 gap-y-1 text-xs">
        <li style={{ color: "var(--link-4)" }}>━ JS divergence = {fmt(cur.js, 3)} (slope {fmt(slope, 2)})</li>
        <li style={{ color: "var(--link-1)" }}>━ earth-mover distance = {fmt(cur.w, 2)} (slope 1)</li>
      </ul>
    </Frame>
  );
}

export const demo: WassersteinGapProps = {};
