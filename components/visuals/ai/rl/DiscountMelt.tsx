"use client";
// @visual view
// @height 420
import { useState } from "react";
import { Frame, Slider, fmt } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type DiscountMeltProps = {
  /** reward streams to compare: rewards[t] is paid on step t + 1 (default: 1 cookie now vs 3 cookies on step 10) */
  rows?: { label: string; rewards: number[] }[];
  /** starting discount γ (default 0.9) */
  gamma?: number;
  /** emoji drawn for a positive reward (default 🍪) */
  icon?: string;
  title?: string;
  /** Visual exercise. `on`: "gamma" (current γ), "gap" (return of the 2nd row minus the 1st), "first" (return of the 1st row). */
  task?: TaskSpec & { on?: "gamma" | "gap" | "first" };
};

/**
 * DiscountMelt — why a cookie now can beat three cookies later. Each future reward is drawn shrinking by γ per
 * step (it "melts"), and the bar on the right is the discounted return G = Σ γ^t r_{t+1}. Slide γ: at 0 only the
 * next reward counts, near 1 the far future counts almost fully. The row with the larger G glows.
 * Links: "gamma" (1 blue, the slider and the shrink factors), "reward" (3 yellow, the cookies), "return" (5 accent, G).
 */
export function DiscountMelt(props: DiscountMeltProps) {
  const {
    rows = [
      { label: "1 cookie now", rewards: [1] },
      { label: "3 cookies on step 10", rewards: [0, 0, 0, 0, 0, 0, 0, 0, 0, 3] },
    ],
    gamma: g0 = 0.9, icon = "🍪", title, task,
  } = props;
  const announce = useAnnounce();
  const [gamma, setGamma] = useState(g0);
  const gL = useLink("gamma");
  const rL = useLink("reward");
  const GL = useLink("return");
  const G = rows.map((r) => r.rewards.reduce((s, x, t) => s + x * gamma ** t, 0));
  const best = G.indexOf(Math.max(...G));
  const N = Math.max(...rows.map((r) => r.rewards.length), 1);
  const maxR = Math.max(1e-9, ...rows.flatMap((r) => r.rewards.map(Math.abs)));
  const maxG = Math.max(1e-9, ...rows.map((r) => r.rewards.reduce((s, x) => s + Math.abs(x), 0)));
  const tv = { gamma, gap: (G[1] ?? 0) - G[0], first: G[0] };
  const done = useTask(task, tv[task?.on ?? "gamma"]);
  const W = 560;
  const cw = (W - 150) / N;
  const rowH = 74;

  return (
    <Frame
      title={title ?? "A treat later is worth less than a treat now"}
      desc={`γ = ${fmt(gamma, 2)}. ${rows.map((r, i) => `${r.label}: worth ${fmt(G[i], 3)}`).join("; ")}. Better: ${rows[best].label}.`}
      controls={
        <span {...gL.props} className="contents">
          <Slider label="γ" value={gamma} min={0} max={1} step={0.01} onChange={(v) => {
            const g = rows.map((r) => r.rewards.reduce((s, x, t) => s + x * v ** t, 0));
            const b = g.indexOf(Math.max(...g));
            if (b !== best) announce(`At γ ${fmt(v, 2)} the better deal is now: ${rows[b].label}.`);
            setGamma(v);
          }} format={(v) => fmt(v, 2)} color="var(--link-1)" />
        </span>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="overflow-x-auto" role="group" tabIndex={0} aria-label="Reward streams, scroll sideways if needed">
        <svg viewBox={`0 0 ${W} ${rows.length * rowH + 30}`} className="w-full min-w-[32rem]" aria-hidden>
          {Array.from({ length: N }, (_, t) => (
            <g key={t} {...gL.props}>
              <text x={8 + t * cw + cw / 2} y={14} fontSize={10} textAnchor="middle" fill={gL.on ? "var(--link-1)" : "var(--muted)"} className="font-mono">{t === 0 ? "now" : `+${t}`}</text>
              <text x={8 + t * cw + cw / 2} y={rows.length * rowH + 26} fontSize={9} textAnchor="middle" fill="var(--link-1)" className="font-mono">×{fmt(gamma ** t, 2)}</text>
            </g>
          ))}
          {rows.map((r, i) => {
            const y0 = 22 + i * rowH;
            return (
              <g key={i}>
                <rect x={2} y={y0} width={W - 4} height={rowH - 8} rx={8} fill="var(--surface-2)" stroke={i === best ? "var(--accent)" : "none"} strokeWidth={2} />
                <text x={10} y={y0 + 14} fontSize={11} fill="var(--ink)">{r.label}</text>
                {r.rewards.map((x, t) => {
                  if (!x) return <circle key={t} cx={8 + t * cw + cw / 2} cy={y0 + 40} r={1.5} fill="var(--muted)" />;
                  const k = Math.max(0.08, (Math.abs(x) / maxR) * gamma ** t);
                  return (
                    <g key={t} {...rL.props} transform={`translate(${8 + t * cw + cw / 2} ${y0 + 42}) scale(${(0.5 + 0.9 * k).toFixed(3)})`} opacity={0.25 + 0.75 * gamma ** t}>
                      <text textAnchor="middle" dominantBaseline="middle" fontSize={20}>{x > 0 ? icon : "💧"}</text>
                      {Math.abs(x) > 1 && <text x={12} y={-10} fontSize={11} fill="var(--link-3)" fontWeight={700}>×{x}</text>}
                    </g>
                  );
                })}
                <g {...GL.props}>
                  <rect x={W - 130} y={y0 + 28} width={110} height={16} rx={4} fill="var(--line)" />
                  <rect x={W - 130} y={y0 + 28} width={Math.max(0, (G[i] / maxG) * 110)} height={16} rx={4} fill="var(--accent)" fillOpacity={GL.on || i === best ? 1 : 0.55} />
                  <text x={W - 75} y={y0 + 62} fontSize={12} textAnchor="middle" fill="var(--accent)" className="font-mono">G = {fmt(G[i], 3)}</text>
                </g>
              </g>
            );
          })}
        </svg>
      </div>
      <p className="mt-1 text-sm">
        Better deal at γ = {fmt(gamma, 2)}: <span className="text-accent">{rows[best].label}</span>
      </p>
    </Frame>
  );
}

export const demo: DiscountMeltProps = {};
