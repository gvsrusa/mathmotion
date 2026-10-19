"use client";
// @visual ssr
// @height 520
import { useRef, useState } from "react";
import { Button, Frame, fmt } from "../shared";
import { curvePath } from "./parts";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { normalCdf, normalInv, normalPdf, tCdf, tInv, tPdf } from "@/lib/math/probability";

type Tail = "left" | "right" | "two";
export type TailAreaProps = {
  /** observed test statistic */
  z?: number;
  tail?: Tail;
  /** significance level α */
  alpha?: number;
  /** degrees of freedom → Student t null distribution; omit for standard normal */
  df?: number;
  /** let the learner change the tail type */
  tailButtons?: boolean;
  title?: string;
  /** on: "p" = p-value, "z" = observed statistic */
  task?: TaskSpec & { on?: "p" | "z" };
};

const L = 20;
const R = 400;
const XR = 4;
const XMIN = -XR;
const BASE = 220;
const H = 180;
const ALPHAS = [0.1, 0.05, 0.01];

/** Hypothesis test as tail area. The curve is the null distribution of the test statistic (standard normal, or
 *  Student t with `df`). Drag the orange marker (or use arrow keys) to the observed statistic: the shaded area beyond
 *  it — as or more extreme, in the chosen tail(s) — is the p-value. Pink dashed lines mark the α cut-offs; landing
 *  past them means "reject H₀". Links: "p" (5, shaded p-value), "alpha" (4, rejection region), "z" (1, statistic),
 *  "null" (2, null curve). */
export function TailArea({ z: z0 = 1.5, tail: t0 = "two", alpha: a0 = 0.05, df, tailButtons = true, title = "p-value = tail area", task }: TailAreaProps) {
  const [z, setZ] = useState(z0);
  const [tail, setTail] = useState<Tail>(t0);
  const [alpha, setAlpha] = useState(a0);
  const svgRef = useRef<SVGSVGElement>(null);
  const announce = useAnnounce();
  const lP = useLink("p");
  const lA = useLink("alpha");
  const lZ = useLink("z");
  const lN = useLink("null");
  const pdf = (x: number) => (df ? tPdf(x, df) : normalPdf(x));
  const cdf = (x: number) => (df ? tCdf(x, df) : normalCdf(x));
  const inv = (p: number) => (df ? tInv(p, df) : normalInv(p));
  const pOf = (v: number, t: Tail) => (t === "right" ? 1 - cdf(v) : t === "left" ? cdf(v) : 2 * (1 - cdf(Math.abs(v))));
  const p = pOf(z, tail);
  const crit = tail === "two" ? inv(1 - alpha / 2) : tail === "right" ? inv(1 - alpha) : inv(alpha);
  const reject = p <= alpha;
  const value = task?.on === "z" ? z : p;
  const done = useTask(task, value);

  const sx = (x: number) => L + ((x + XR) / (2 * XR)) * (R - L);
  const peak = pdf(0);
  const sy = (y: number) => BASE - (y / peak) * H;
  const area = (a: number, b: number) => `${curvePath(pdf, a, b, sx, sy, 80)} L${sx(b)},${BASE} L${sx(a)},${BASE} Z`;
  const set = (v: number) => {
    const c = Math.round(Math.max(-XR, Math.min(XR, v)) * 100) / 100;
    setZ(c);
    const pp = pOf(c, tail);
    announce(`Statistic ${fmt(c, 2)}: p-value ${fmt(pp, 4)}, ${pp <= alpha ? "reject" : "do not reject"} the null at alpha ${alpha}.`);
  };
  const fromPointer = (e: React.PointerEvent) => {
    const r = svgRef.current!.getBoundingClientRect();
    const x = ((e.clientX - r.left) / r.width) * 420;
    set(((x - L) / (R - L)) * 2 * XR - XR);
  };
  const shaded: [number, number][] =
    tail === "right" ? [[z, XR]] : tail === "left" ? [[-XR, z]] : [[-XR, -Math.abs(z)], [Math.abs(z), XR]];
  const rej: [number, number][] =
    tail === "right" ? [[crit, XR]] : tail === "left" ? [[-XR, crit]] : [[-XR, -crit], [crit, XR]];
  const stat = df ? "t" : "z";

  return (
    <Frame
      title={title}
      desc={`Null distribution ${df ? `t with ${df} degrees of freedom` : "standard normal"}. Observed ${stat} = ${fmt(z, 2)}, ${tail}-tailed p-value ${fmt(p, 4)}. Alpha ${alpha}: ${reject ? "reject" : "do not reject"} the null hypothesis.`}
      controls={
        <>
          {tailButtons && (
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-sm">tail:</span>
              {(["left", "two", "right"] as Tail[]).map((t) => (
                <Button key={t} pressed={tail === t} onClick={() => setTail(t)}>{t === "two" ? "two-sided" : t}</Button>
              ))}
            </div>
          )}
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-sm" style={{ color: "var(--link-4)" }}>α:</span>
            {ALPHAS.map((a) => (
              <Button key={a} pressed={alpha === a} onClick={() => setAlpha(a)}>{a}</Button>
            ))}
          </div>
          <p className="w-full font-mono text-sm tabular-nums">
            <span style={{ color: "var(--link-1)" }}>{stat} = {fmt(z, 2)}</span> ·{" "}
            <span style={{ color: "var(--link-5)" }}>p = {p < 0.0001 ? "<0.0001" : fmt(p, 4)}</span> ·{" "}
            <span style={{ color: "var(--link-4)" }}>α = {alpha}</span> →{" "}
            <b className={reject ? "text-bad" : "text-ok"}>{reject ? "reject H₀" : "not enough evidence"}</b>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg
        ref={svgRef}
        viewBox="0 0 420 270"
        className="w-full max-w-xl touch-none select-none"
        onPointerDown={(e) => {
          (e.target as Element).setPointerCapture?.(e.pointerId);
          fromPointer(e);
        }}
        onPointerMove={(e) => e.buttons && fromPointer(e)}
      >
        <g {...lA.props}>
          {rej.map(([a, b], i) => (
            <g key={i}>
              <path d={area(a, b)} fill="var(--link-4)" fillOpacity={lA.on ? 0.35 : 0.15} />
              <line x1={sx(i === 0 && tail !== "right" ? b : a)} x2={sx(i === 0 && tail !== "right" ? b : a)} y1={BASE - H} y2={BASE} stroke="var(--link-4)" strokeDasharray="4 3" strokeWidth={lA.on ? 3 : 1.5} />
            </g>
          ))}
        </g>
        <g {...lP.props}>
          {shaded.map(([a, b], i) => (b > a ? <path key={i} d={area(a, b)} fill="var(--link-5)" fillOpacity={lP.on ? 0.95 : 0.7} /> : null))}
        </g>
        <g {...lN.props}>
          <path d={curvePath(pdf, -XR, XR, sx, sy, 200)} fill="none" stroke="var(--link-2)" strokeWidth={lN.on ? 4 : 2.5} />
        </g>
        <line x1={L} x2={R} y1={BASE} y2={BASE} stroke="var(--muted)" />
        {[-3, -2, -1, 0, 1, 2, 3].map((t) => (
          <g key={t}>
            <line x1={sx(t)} x2={sx(t)} y1={BASE} y2={BASE + 4} stroke="var(--muted)" />
            <text x={sx(t)} y={BASE + 16} fontSize={14} fill="var(--muted)" textAnchor="middle" className="font-mono">{fmt(t)}</text>
          </g>
        ))}
        <text x={sx(0)} y={BASE - H - 8} fontSize={14.5} fill="var(--link-2)" textAnchor="middle">if H₀ were true</text>
        {/* draggable statistic */}
        <g
          role="slider"
          tabIndex={0}
          aria-label={`Observed ${stat} statistic`}
          aria-valuemin={XMIN}
          aria-valuemax={XR}
          aria-valuenow={z}
          aria-valuetext={`${fmt(z, 2)}, p-value ${fmt(p, 4)}`}
          onKeyDown={(e) => {
            const k = e.key;
            if (k === "ArrowRight" || k === "ArrowUp") set(z + 0.05);
            else if (k === "ArrowLeft" || k === "ArrowDown") set(z - 0.05);
            else if (k === "PageUp") set(z + 0.5);
            else if (k === "PageDown") set(z - 0.5);
            else if (k === "Home") set(-XR);
            else if (k === "End") set(XR);
            else return;
            e.preventDefault();
          }}
          className="cursor-grab outline-none [&:focus-visible>circle]:stroke-[var(--ink)]"
          {...lZ.props}
        >
          <line x1={sx(z)} x2={sx(z)} y1={sy(pdf(z)) - 4} y2={BASE} stroke="var(--link-1)" strokeWidth={lZ.on ? 4 : 2.5} />
          <circle cx={sx(z)} cy={BASE + 34} r={lZ.on ? 11 : 9} fill="var(--accent)" stroke="var(--surface)" strokeWidth={3} />
          <path d={`M${sx(z)},${BASE + 4} L${sx(z) - 5},${BASE + 22} L${sx(z) + 5},${BASE + 22} Z`} fill="var(--accent)" />
          <text x={Math.min(R - 20, Math.max(L + 20, sx(z)))} y={BASE - H + 14} fontSize={14.5} fill="var(--link-1)" textAnchor="middle" className="font-mono font-bold">
            {stat} = {fmt(z, 2)}
          </text>
        </g>
      </svg>
    </Frame>
  );
}

export const demo: TailAreaProps = { z: 1.5, tail: "two", alpha: 0.05 };
