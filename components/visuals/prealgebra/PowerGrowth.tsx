"use client";
// @visual ssr
// @height 480
import { useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type PowerGrowthProps = {
  /** 2 = square (n²), 3 = cube (n³). The learner can switch. */
  power?: 2 | 3;
  /** Starting side length. */
  n?: number;
  /** Largest side length. */
  max?: number;
  /** Slider step (0.1 lets learners hunt for a root). */
  step?: number;
  /** Draw a dashed target with this area (power 2) or volume (power 3): find its root. */
  target?: number;
  title?: string;
  /** on "n": side length; "value": n^power. */
  task?: TaskSpec & { on: "n" | "value" };
};

const COS = Math.cos(Math.PI / 6);

/**
 * Exponents as shapes. A side of length n builds an n-by-n square (n² unit tiles) or an n-by-n-by-n
 * cube (n³ unit blocks). Growing the side by 1 adds a whole new L-shaped border (or shell), which
 * is why powers race ahead. With `target` set, a dashed square/cube of that area/volume appears:
 * slide the side until it fits — that side is the square (or cube) root.
 * Links: "base" (1, blue — side n), "exp" (2, green — the exponent), "value" (5, accent — n^p).
 */
export function PowerGrowth({ power: p0 = 2, n: n0 = 3, max = 6, step = 1, target, title = "Squares and cubes", task }: PowerGrowthProps) {
  const [n, setN] = useState(n0);
  const [p, setP] = useState<2 | 3>(p0);
  const announce = useAnnounce();
  const value = n ** p;
  const done = useTask(task, task?.on === "value" ? value : n);
  const lb = useLink("base");
  const le = useLink("exp");
  const lv = useLink("value");
  const root = target !== undefined ? target ** (1 / p) : undefined;
  const setSide = (v: number) => {
    setN(v);
    const val = v ** p;
    announce(`Side ${fmt(v)}: ${p === 2 ? "area" : "volume"} ${fmt(val, 3)}${target !== undefined ? (Math.abs(val - target) < 1e-9 ? ", exactly the target" : val < target ? ", too small" : ", too big") : ""}.`);
  };
  const W = 600;
  const H = 408;
  const whole = Math.floor(n + 1e-9);

  let figure: React.ReactNode;
  if (p === 2) {
    const u = 300 / Math.max(max, root ?? 0);
    const x0 = 34;
    const y0 = 365;
    const prev = n - 1;
    figure = (
      <g>
        {target !== undefined && (
          <rect x={x0} y={y0 - root! * u} width={root! * u} height={root! * u} fill="none" stroke="var(--ink)" strokeDasharray="6 5" strokeWidth={2} />
        )}
        <rect x={x0} y={y0 - n * u} width={n * u} height={n * u} fill="var(--accent)" fillOpacity={lv.on ? 0.35 : 0.18} stroke="var(--accent)" strokeWidth={2} {...lv.props} />
        {/* the newest L-shaped border (from (n−1)² to n²) */}
        {step === 1 && n > 1 && (
          <path
            d={`M${x0 + prev * u},${y0} h${u} v${-n * u} h${-n * u} v${u} h${prev * u} Z`}
            fill="var(--link-3)"
            fillOpacity={0.25}
          />
        )}
        {Array.from({ length: whole + 1 }, (_, i) => (
          <g key={i} stroke="var(--accent)" strokeOpacity={0.45}>
            <line x1={x0 + i * u} x2={x0 + i * u} y1={y0} y2={y0 - n * u} />
            <line x1={x0} x2={x0 + n * u} y1={y0 - i * u} y2={y0 - i * u} />
          </g>
        ))}
        <g {...lb.props}>
          <line x1={x0} x2={x0 + n * u} y1={y0 + 12} y2={y0 + 12} stroke="var(--link-1)" strokeWidth={lb.on ? 6 : 3} />
          <text x={x0 + (n * u) / 2} y={y0 + 34} textAnchor="middle" fontSize={28} fill="var(--link-1)" className="font-mono">
            {fmt(n)}
          </text>
          <line x1={x0 - 12} x2={x0 - 12} y1={y0} y2={y0 - n * u} stroke="var(--link-1)" strokeWidth={lb.on ? 6 : 3} />
        </g>
        {target !== undefined && (
          <text x={x0} y={y0 - root! * u - 10} fontSize={24} fill="var(--ink)">
            target area {fmt(target)}
          </text>
        )}
      </g>
    );
  } else {
    const u = 125 / Math.max(max, root ?? 0);
    const cx = 175;
    const cy = 240;
    const P = (x: number, y: number, z: number) => [cx + (x - y) * COS * u, cy + (x + y) * 0.5 * u - z * u] as const;
    const poly = (pts: (readonly [number, number])[]) => pts.map((q) => q.join(",")).join(" ");
    const s = n;
    const faces = [
      { pts: [P(0, s, 0), P(s, s, 0), P(s, s, s), P(0, s, s)], op: 0.2 }, // left-front
      { pts: [P(s, 0, 0), P(s, s, 0), P(s, s, s), P(s, 0, s)], op: 0.3 }, // right-front
      { pts: [P(0, 0, s), P(s, 0, s), P(s, s, s), P(0, s, s)], op: 0.42 }, // top
    ];
    const grid: React.ReactNode[] = [];
    for (let i = 1; i <= whole; i++) {
      if (i >= s) break;
      grid.push(
        <polyline key={`a${i}`} points={poly([P(i, s, 0), P(i, s, s), P(i, 0, s)])} />,
        <polyline key={`b${i}`} points={poly([P(s, i, 0), P(s, i, s), P(0, i, s)])} />,
        <polyline key={`c${i}`} points={poly([P(0, s, i), P(s, s, i), P(s, 0, i)])} />,
      );
    }
    const tgt = root !== undefined ? root : 0;
    const T = (x: number, y: number, z: number) => [cx + (x - y) * COS * u, cy + (x + y) * 0.5 * u - z * u] as const;
    figure = (
      <g>
        <g {...lv.props}>
          {faces.map((f, i) => (
            <polygon key={i} points={poly(f.pts)} fill="var(--accent)" fillOpacity={lv.on ? f.op + 0.2 : f.op} stroke="var(--accent)" strokeWidth={2} />
          ))}
        </g>
        <g stroke="var(--accent)" strokeOpacity={0.6} fill="none">
          {grid}
        </g>
        {root !== undefined && (
          <polyline
            points={poly([T(0, tgt, 0), T(tgt, tgt, 0), T(tgt, 0, 0), T(tgt, 0, tgt), T(0, 0, tgt), T(0, tgt, tgt), T(0, tgt, 0), T(0, tgt, tgt), T(tgt, tgt, tgt), T(tgt, 0, tgt), T(tgt, tgt, tgt), T(tgt, tgt, 0)])}
            fill="none"
            stroke="var(--ink)"
            strokeDasharray="6 5"
            strokeWidth={1.5}
          />
        )}
        <g {...lb.props}>
          <line x1={P(0, s, 0)[0]} y1={P(0, s, 0)[1] + 10} x2={P(s, s, 0)[0]} y2={P(s, s, 0)[1] + 10} stroke="var(--link-1)" strokeWidth={lb.on ? 6 : 3} />
          <text x={(P(0, s, 0)[0] + P(s, s, 0)[0]) / 2 - 8} y={(P(0, s, 0)[1] + P(s, s, 0)[1]) / 2 + 30} textAnchor="middle" fontSize={28} fill="var(--link-1)" className="font-mono">
            {fmt(n)}
          </text>
        </g>
      </g>
    );
  }

  const unit = p === 2 ? "tiles" : "blocks";
  return (
    <Frame
      title={title}
      desc={`Side ${fmt(n)}. ${p === 2 ? "Square" : "Cube"}: ${fmt(n)} to the power ${p} is ${fmt(value, 3)}.`}
      controls={
        <>
          <Slider label="side n" value={n} min={step === 1 ? 1 : 0} max={max} step={step} onChange={setSide} format={(v) => fmt(v)} color="var(--link-1)" />
          <Button pressed={p === 2} onClick={() => { setP(2); announce(`Square: ${fmt(n)} squared is ${fmt(n * n, 3)}`); }}>
            square n²
          </Button>
          <Button pressed={p === 3} onClick={() => { setP(3); announce(`Cube: ${fmt(n)} cubed is ${fmt(n ** 3, 3)}`); }}>
            cube n³
          </Button>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <p className="mb-1 text-center font-mono text-lg sm:text-2xl">
        <span style={{ color: "var(--link-1)" }}>{fmt(n)}</span>
        <sup style={{ color: "var(--link-2)" }} className={le.on ? "underline" : ""} {...le.props}>
          {p}
        </sup>
        <span className="mx-2 text-muted">=</span>
        {step === 1 && (
          <span className="text-muted">
            {Array.from({ length: p }, () => fmt(n)).join(" × ")} ={" "}
          </span>
        )}
        <span style={{ color: "var(--accent)" }}>{fmt(value, 3)}</span>
        {step === 1 && <span className="ml-2 text-sm text-muted">{unit}</span>}
      </p>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full select-none" role="img" aria-label={`${p === 2 ? "Square" : "Cube"} with side ${fmt(n)}`}>
        {figure}
        {/* growth table: n, n², n³ for whole sides */}
        <g className="font-mono" fontSize={20} textAnchor="end">
          {["n", "n²", "n³"].map((h, j) => (
            <text key={h} x={430 + j * 64} y={36} fill="var(--muted)">
              {h}
            </text>
          ))}
          {Array.from({ length: Math.min(8, Math.floor(max)) }, (_, i) => i + 1).map((m) => {
            const on = Math.abs(m - n) < 1e-9;
            return [m, m * m, m ** 3].map((v, j) => (
              <text key={`${m}-${j}`} x={430 + j * 64} y={74 + (m - 1) * 40} fill={on ? "var(--accent)" : "var(--ink)"} fontWeight={on ? 700 : 400}>
                {v}
              </text>
            ));
          })}
        </g>
      </svg>
      {step === 1 && n > 1 && p === 2 && (
        <p className="text-center text-xs text-muted">
          <span style={{ color: "var(--link-3)" }}>Yellow</span>: the new border, {fmt(2 * n - 1)} tiles = {fmt(n * n)} − {fmt((n - 1) ** 2)}.
        </p>
      )}
    </Frame>
  );
}

export const demo: PowerGrowthProps = { n: 3, max: 6 };
