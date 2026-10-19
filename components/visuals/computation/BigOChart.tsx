"use client";
// @visual ssr
// @height 560
import { useId, useState } from "react";
import { Button, Frame, Slider } from "../shared";
import { GROWTH, humanTime, type GrowthId } from "@/lib/math/computation";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLesson } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type BigOChartProps = {
  /** curves shown at first (ids: "1", "logn", "n", "nlogn", "n2", "n3", "2n", "nfact") */
  show?: GrowthId[];
  /** largest n on the axis (10–100) and the cursor's starting n */
  nMax?: number;
  n?: number;
  /** start with a logarithmic y-axis */
  log?: boolean;
  title?: string;
  /** on: "n" = cursor position; "log" = 1 when the log axis is on; a growth id = that count at the cursor */
  task?: TaskSpec & { on?: "n" | "log" | GrowthId };
};

export const GROWTH_COLOR: Record<GrowthId, string> = {
  "1": "var(--muted)",
  logn: "var(--link-3)",
  n: "var(--link-1)",
  nlogn: "var(--link-5)",
  n2: "var(--link-2)",
  n3: "var(--ink)",
  "2n": "var(--link-4)",
  nfact: "var(--bad)",
};

const big = (v: number) => (v < 1e6 ? (Number.isInteger(v) ? v.toLocaleString("en-US") : v.toFixed(1)) : v.toExponential(2).replace("e+", "×10^"));

/** Operation counts against input size n for the classic growth rates, on a linear or logarithmic y-axis.
 *  Drag the n cursor: the table shows each count and how long it would take at 10⁹ operations per second.
 *  On the linear axis the exponential curves leave the chart almost at once; the log axis turns every
 *  power of n into a gentle curve and 2ⁿ into a straight line. Link ids = growth ids with colour slots
 *  logn (3), n (1), nlogn (5), n2 (2), 2n (4). */
export function BigOChart({ show = ["logn", "n", "nlogn", "n2", "2n"], nMax: nm = 40, n: n0 = 20, log: log0 = false, title = "How fast do costs grow?", task }: BigOChartProps) {
  const nMax = Math.max(10, Math.min(100, nm));
  const [n, setN] = useState(Math.max(1, Math.min(nMax, n0)));
  const [log, setLog] = useState(log0);
  const [on, setOn] = useState<GrowthId[]>(show);
  const announce = useAnnounce();
  const clip = useId().replace(/:/g, "");
  const { active, setActive } = useLesson();
  const links = Object.fromEntries(
    GROWTH.map((g) => [g.id, { on: active === g.id, props: { onPointerEnter: () => setActive(g.id), onPointerLeave: () => setActive(null), "data-link-el": g.id } }]),
  ) as Record<GrowthId, { on: boolean; props: object }>;

  const value = !task?.on || task.on === "n" ? n : task.on === "log" ? (log ? 1 : 0) : GROWTH.find((g) => g.id === task.on)!.f(n);
  const done = useTask(task, value);

  const X0 = 56,
    X1 = 392,
    Y0 = 230,
    Y1 = 14;
  const visible = GROWTH.filter((g) => on.includes(g.id));
  const linMax = Math.max(nMax, ...visible.filter((g) => !["2n", "nfact", "n3"].includes(g.id)).map((g) => g.f(nMax))) * 1.05;
  const logTop = Math.max(2, Math.ceil(Math.log10(Math.max(10, ...visible.map((g) => Math.min(1e30, g.f(nMax)))))));
  const x = (m: number) => X0 + ((m - 1) / (nMax - 1)) * (X1 - X0);
  const y = (v: number) => {
    if (log) return Y0 - (Math.log10(Math.max(1, v)) / logTop) * (Y0 - Y1);
    return Y0 - (v / linMax) * (Y0 - Y1);
  };
  const path = (f: (m: number) => number) => {
    let d = "";
    for (let i = 0; i <= 200; i++) {
      const m = 1 + ((nMax - 1) * i) / 200;
      const v = f(m);
      const yy = Math.max(Y1 - 40, Math.min(Y0, y(v)));
      d += `${i ? "L" : "M"}${x(m).toFixed(1)},${yy.toFixed(1)}`;
      if (yy <= Y1 - 40) break;
    }
    return d;
  };
  const ticks = log
    ? Array.from({ length: logTop + 1 }, (_, k) => k).filter((k) => logTop <= 12 || k % 3 === 0).map((k) => ({ v: 10 ** k, label: k <= 3 ? String(10 ** k) : `10^${k}` }))
    : [0, 0.25, 0.5, 0.75, 1].map((f) => ({ v: f * linMax, label: big(Math.round(f * linMax)) }));
  const toggle = (id: GrowthId) => setOn((o) => (o.includes(id) ? o.filter((z) => z !== id) : [...o, id]));
  const fac = GROWTH.find((g) => g.id === "nfact")!;
  const contFact = (m: number) => fac.f(Math.floor(m)) * (Math.floor(m) + 1) ** (m - Math.floor(m)); // smooth between integers

  return (
    <Frame
      title={title}
      desc={`n = ${n}, ${log ? "logarithmic" : "linear"} axis. ${visible.map((g) => `${g.label}: ${big(g.f(n))}`).join(", ")}.`}
      controls={
        <>
          <Slider label="n" value={n} min={1} max={nMax} onChange={setN} />
          <Button
            pressed={log}
            onClick={() => {
              setLog(!log);
              announce(log ? "Linear axis" : "Logarithmic axis: each grid line is ten times the one below");
            }}
          >
            log axis
          </Button>
          <div className="flex flex-wrap gap-2" role="group" aria-label="curves">
            {GROWTH.map((g) => (
              <Button key={g.id} pressed={on.includes(g.id)} onClick={() => toggle(g.id)}>
                <span style={{ color: GROWTH_COLOR[g.id] }}>{g.label}</span>
              </Button>
            ))}
          </div>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox="0 0 400 252" className="w-full">
        <defs>
          <clipPath id={clip}>
            <rect x={X0} y={Y1 - 4} width={X1 - X0 + 2} height={Y0 - Y1 + 4} />
          </clipPath>
        </defs>
        {ticks.map((tk) => (
          <g key={tk.label}>
            <line x1={X0} x2={X1} y1={y(tk.v)} y2={y(tk.v)} stroke="var(--line)" strokeWidth={0.6} />
            <text x={X0 - 4} y={y(tk.v) + 4.5} fontSize={13} textAnchor="end" fill="var(--muted)" className="font-mono">
              {tk.label}
            </text>
          </g>
        ))}
        {[1, Math.round(nMax / 4), Math.round(nMax / 2), Math.round((3 * nMax) / 4), nMax].map((m) => (
          <text key={m} x={x(m)} y={Y0 + 15} fontSize={13} textAnchor="middle" fill="var(--muted)" className="font-mono">
            {m}
          </text>
        ))}
        <text x={X0 - 10} y={Y0 + 15} fontSize={13} textAnchor="end" fill="var(--muted)">n →</text>
        <g clipPath={`url(#${clip})`}>
          {visible.map((g) => {
            const l = links[g.id];
            return (
              <path key={g.id} {...l.props} d={path(g.id === "nfact" ? contFact : g.f)} fill="none" stroke={GROWTH_COLOR[g.id]} strokeWidth={l.on ? 4 : 2} />
            );
          })}
        </g>
        <line x1={x(n)} x2={x(n)} y1={Y0} y2={Y1} stroke="var(--accent)" strokeDasharray="3 3" />
        {visible.map((g) => {
          const v = g.f(n);
          const yy = y(v);
          return yy >= Y1 - 1 ? <circle key={g.id} cx={x(n)} cy={yy} r={3.5} fill={GROWTH_COLOR[g.id]} /> : null;
        })}
      </svg>
      <div className="overflow-x-auto" tabIndex={0} aria-label="operation counts at the cursor">
        <table className="mt-2 w-full font-mono text-xs tabular-nums sm:text-sm">
          <thead>
            <tr className="text-muted">
              <th className="text-left font-normal">growth</th>
              <th className="text-right font-normal">ops at n = {n}</th>
              <th className="text-right font-normal">time at 10⁹/s</th>
            </tr>
          </thead>
          <tbody>
            {visible.map((g) => (
              <tr key={g.id} {...links[g.id].props}>
                <td style={{ color: GROWTH_COLOR[g.id] }}>{g.label}</td>
                <td className="text-right">{big(g.f(n))}</td>
                <td className="text-right">{humanTime(g.f(n))}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Frame>
  );
}

export const demo: BigOChartProps = { n: 20 };
