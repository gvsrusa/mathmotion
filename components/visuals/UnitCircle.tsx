"use client";
// @visual ssr
import { useRef, useState } from "react";
import { Frame, PlayButton, Slider, fmt, fmtAngle, useRaf } from "./shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

const TAU = Math.PI * 2;
/** Fixed colour slots so LinkedFormula authors can match them: cos=1 sin=2 arc=3 radius=4 theta=5. */
export const UNIT_CIRCLE_SLOTS = { cos: 1, sin: 2, arc: 3, radius: 4, theta: 5 } as const;
const col = (k: keyof typeof UNIT_CIRCLE_SLOTS) => `var(--link-${UNIT_CIRCLE_SLOTS[k]})`;

export type UnitCircleProps = {
  angle?: number;
  units?: "rad" | "deg";
  wave?: "none" | "sin" | "cos" | "both";
  projections?: boolean;
  /** Highlight arc length s = rθ and draw 1-radian ticks. */
  radians?: boolean;
  tan?: boolean;
  autoplay?: boolean;
  title?: string;
  task?: TaskSpec & { on?: "theta" | "sin" | "cos" };
};

export function UnitCircle({
  angle = Math.PI / 4,
  units = "rad",
  wave = "none",
  projections = true,
  radians = false,
  tan = false,
  autoplay = false,
  title = "Unit circle",
  task,
}: UnitCircleProps) {
  const [theta, setTheta] = useState(angle);
  const [playing, setPlaying] = useState(autoplay);
  const svg = useRef<SVGSVGElement>(null);
  const announce = useAnnounce();
  const links = {
    theta: useLink("theta"),
    sin: useLink("sin"),
    cos: useLink("cos"),
    arc: useLink("arc"),
    radius: useLink("radius"),
  };

  const c = Math.cos(theta);
  const s = Math.sin(theta);
  const taskValue = task?.on === "sin" ? s : task?.on === "cos" ? c : theta;
  const done = useTask(task, taskValue);

  useRaf(playing, (dt) => setTheta((t) => (t + dt * 0.9) % TAU));

  const set = (t: number) => {
    const nt = ((t % TAU) + TAU) % TAU;
    setTheta(nt);
    announce(`Angle ${fmtAngle(nt, units)}. cos ${fmt(Math.cos(nt))}, sin ${fmt(Math.sin(nt))}.`);
  };

  const R = 110;
  const cx = 150;
  const cy = 150;
  const px = cx + R * c;
  const py = cy - R * s;
  const showWave = wave !== "none";
  const W0 = 310;
  const WW = 370;
  const wx = (t: number) => W0 + (t / TAU) * WW;
  const wavePath = (fn: (t: number) => number, upto: number) => {
    const pts: string[] = [];
    for (let i = 0; i <= 120; i++) {
      const t = (i / 120) * upto;
      pts.push(`${wx(t).toFixed(1)},${(cy - R * fn(t)).toFixed(1)}`);
    }
    return "M" + pts.join(" L");
  };
  const arcPath = (r: number) =>
    `M${cx + r},${cy} A${r},${r} 0 ${theta > Math.PI ? 1 : 0} 0 ${cx + r * c},${cy - r * s}`;
  const glow = (on: boolean) => (on ? 6 : 3);
  // With the wave the 700-wide viewBox shrinks a lot on phones: CSS font sizes (user units) keep labels ≥ ~11 px there.
  const tickCls = showWave ? "text-[24px] sm:text-[11px]" : "";
  const thetaCls = showWave ? "text-[26px] sm:text-[13px]" : "";

  const onPointer = (e: React.PointerEvent) => {
    const r = svg.current!.getBoundingClientRect();
    const vbW = showWave ? 700 : 300;
    const x = ((e.clientX - r.left) / r.width) * vbW;
    const y = ((e.clientY - r.top) / r.height) * 300;
    if (showWave && x > W0) set(((x - W0) / WW) * TAU);
    else set(Math.atan2(cy - y, x - cx));
  };

  return (
    <Frame
      title={title}
      desc="A point moves around a circle of radius 1. Its horizontal shadow is cosine, its vertical shadow is sine."
      controls={
        <>
          <PlayButton playing={playing} onToggle={() => setPlaying((p) => !p)} />
          <Slider label="θ" value={Number(theta.toFixed(3))} min={0} max={6.283} step={0.001} onChange={set} format={(v) => fmtAngle(v, units)} color={col("theta")} />
          <p className="font-mono text-sm tabular-nums">
            <span style={{ color: col("cos") }}>cos θ = {fmt(c)}</span>
            {"  "}
            <span style={{ color: col("sin") }}>sin θ = {fmt(s)}</span>
            {radians && <span style={{ color: col("arc") }}>{"  "}s = {fmt(theta)}</span>}
            {tan && Math.abs(c) > 1e-3 && <span className="text-accent">{"  "}tan θ = {fmt(s / c)}</span>}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg
        ref={svg}
        viewBox={`0 0 ${showWave ? 700 : 300} 300`}
        className="w-full touch-none select-none"
        onPointerDown={(e) => {
          setPlaying(false);
          (e.target as Element).setPointerCapture?.(e.pointerId);
          onPointer(e);
        }}
        onPointerMove={(e) => e.buttons && onPointer(e)}
      >
        {/* axes */}
        <line x1={cx - R - 20} x2={cx + R + 20} y1={cy} y2={cy} stroke="var(--line)" />
        <line x1={cx} x2={cx} y1={cy - R - 20} y2={cy + R + 20} stroke="var(--line)" />
        <circle cx={cx} cy={cy} r={R} fill="none" stroke="var(--ink)" strokeWidth={1.5} />
        {radians &&
          [1, 2, 3, 4, 5, 6].map((k) => (
            <g key={k}>
              <line x1={cx + (R - 6) * Math.cos(k)} y1={cy - (R - 6) * Math.sin(k)} x2={cx + (R + 6) * Math.cos(k)} y2={cy - (R + 6) * Math.sin(k)} stroke="var(--muted)" />
              <text x={cx + (R + 16) * Math.cos(k)} y={cy - (R + 16) * Math.sin(k) + 4} textAnchor="middle" fontSize={10} fill="var(--muted)" className="font-mono">
                {k}
              </text>
            </g>
          ))}
        {/* angle wedge + arc */}
        <path d={arcPath(26)} fill="none" stroke={col("theta")} strokeWidth={glow(links.theta.on)} {...links.theta.props} />
        <text x={cx + 34 * Math.cos(theta / 2)} y={cy - 34 * Math.sin(theta / 2) + 4} fontSize={13} fill={col("theta")} className={thetaCls}>
          θ
        </text>
        {radians && <path d={arcPath(R)} fill="none" stroke={col("arc")} strokeWidth={glow(links.arc.on) + 1} {...links.arc.props} />}
        {/* radius */}
        <line x1={cx} y1={cy} x2={px} y2={py} stroke={col("radius")} strokeWidth={glow(links.radius.on) - 0.5} {...links.radius.props} />
        {/* projections */}
        {projections && (
          <>
            <line x1={cx} y1={cy} x2={px} y2={cy} stroke={col("cos")} strokeWidth={glow(links.cos.on)} {...links.cos.props} />
            <line x1={px} y1={cy} x2={px} y2={py} stroke={col("sin")} strokeWidth={glow(links.sin.on)} {...links.sin.props} />
          </>
        )}
        {tan && Math.abs(c) > 1e-3 && Math.abs(s / c) < 2.5 && (
          <>
            <line x1={cx + R} y1={cy - R * 1.4} x2={cx + R} y2={cy + R * 1.4} stroke="var(--line)" strokeDasharray="4 4" />
            <line x1={cx} y1={cy} x2={cx + R} y2={cy - R * (s / c)} stroke="var(--accent)" strokeWidth={2} strokeDasharray="6 3" />
            <circle cx={cx + R} cy={cy - R * (s / c)} r={4} fill="var(--accent)" />
          </>
        )}
        {/* wave trace */}
        {showWave && (
          <>
            <line x1={W0} x2={W0 + WW} y1={cy} y2={cy} stroke="var(--line)" />
            {[0.5, 1, 1.5, 2].map((k) => (
              <text key={k} x={wx(k * Math.PI)} y={cy + (showWave ? 26 : 16)} fontSize={10} textAnchor="middle" fill="var(--muted)" className={`font-mono ${tickCls}`}>
                {k === 1 ? "π" : k === 2 ? "2π" : `${k}π`}
              </text>
            ))}
            {(wave === "sin" || wave === "both") && (
              <>
                <path d={wavePath(Math.sin, TAU)} fill="none" stroke={col("sin")} strokeOpacity={0.18} strokeWidth={2} />
                <path d={wavePath(Math.sin, theta)} fill="none" stroke={col("sin")} strokeWidth={glow(links.sin.on)} {...links.sin.props} />
                <line x1={px} y1={py} x2={wx(theta)} y2={py} stroke={col("sin")} strokeDasharray="3 4" strokeOpacity={0.6} />
                <circle cx={wx(theta)} cy={py} r={5} fill={col("sin")} />
              </>
            )}
            {(wave === "cos" || wave === "both") && (
              <>
                <path d={wavePath(Math.cos, TAU)} fill="none" stroke={col("cos")} strokeOpacity={0.18} strokeWidth={2} />
                <path d={wavePath(Math.cos, theta)} fill="none" stroke={col("cos")} strokeWidth={glow(links.cos.on)} {...links.cos.props} />
                <circle cx={wx(theta)} cy={cy - R * c} r={5} fill={col("cos")} />
              </>
            )}
          </>
        )}
        {/* the moving point (keyboard handle) */}
        <circle
          cx={px}
          cy={py}
          r={10}
          fill="var(--accent)"
          stroke="var(--surface)"
          strokeWidth={3}
          role="slider"
          tabIndex={0}
          aria-label="Angle θ"
          aria-valuemin={0}
          aria-valuemax={360}
          aria-valuenow={Math.round((theta * 180) / Math.PI)}
          aria-valuetext={fmtAngle(theta, units)}
          className="cursor-grab"
          onKeyDown={(e) => {
            const d = e.shiftKey ? Math.PI / 180 : Math.PI / 12;
            if (e.key === "ArrowRight" || e.key === "ArrowUp") set(theta + d);
            else if (e.key === "ArrowLeft" || e.key === "ArrowDown") set(theta - d);
            else if (e.key === " ") setPlaying((p) => !p);
            else return;
            e.preventDefault();
          }}
        />
      </svg>
    </Frame>
  );
}

export const demo: UnitCircleProps = { wave: "both", tan: true };
