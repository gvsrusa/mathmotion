"use client";
// @visual ssr
// @height 360
import { useId, useState } from "react";
import { Frame, PlayButton, Slider, fmt, fmtAngle, useRaf } from "../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { tangent } from "@/lib/math/trig";

const TAU = Math.PI * 2;
/** Colour slots: cos=1 sin=2 theta=3 radius(line whose slope is tan)=4 tan=5 (accent). */
export const TANGENT_SLOTS = { cos: 1, sin: 2, theta: 3, radius: 4, tan: 5 } as const;
const col = (k: keyof typeof TANGENT_SLOTS) => `var(--link-${TANGENT_SLOTS[k]})`;

export type TangentCircleProps = {
  /** starting angle in radians */
  angle?: number;
  units?: "rad" | "deg";
  /** draw the graph of y = tan θ to the right of the circle */
  graph?: boolean;
  autoplay?: boolean;
  title?: string;
  /** on: "theta" (radians), "deg" (degrees), "tan" (value of tan θ; ±∞ never matches) */
  task?: TaskSpec & { on?: "theta" | "deg" | "tan" };
};

/**
 * tan θ = sin θ / cos θ on the unit circle. The radius is extended until it hits the vertical
 * tangent line x = 1; the height where it lands is tan θ (similar triangles: sin/cos = tan/1),
 * which is also the slope of the radius. Optional right panel graphs y = tan θ with asymptotes
 * at π/2 and 3π/2. Drag the point (or its graph dot), use arrow keys, or press play.
 * Links: cos(1) sin(2) theta(3) radius(4) tan(5).
 */
export function TangentCircle({ angle = 0.6, units = "rad", graph = true, autoplay = false, title = "tan θ on the circle", task }: TangentCircleProps) {
  const [theta, setTheta] = useState(angle);
  const [playing, setPlaying] = useState(autoplay);
  const clip = useId().replace(/:/g, "");
  const announce = useAnnounce();
  const L = { theta: useLink("theta"), sin: useLink("sin"), cos: useLink("cos"), tan: useLink("tan"), radius: useLink("radius") };

  const c = Math.cos(theta);
  const s = Math.sin(theta);
  const t = tangent(theta);
  const deg = (theta * 180) / Math.PI;
  const done = useTask(task, task?.on === "tan" ? t : task?.on === "deg" ? deg : theta);

  useRaf(playing, (dt) => setTheta((v) => (v + dt * 0.6) % TAU));

  const set = (v: number) => {
    const nv = ((v % TAU) + TAU) % TAU;
    setTheta(nv);
    const tv = tangent(nv);
    announce(`Angle ${fmtAngle(nv, units)}. tan ${Number.isFinite(tv) ? fmt(tv) : "undefined"}.`);
  };

  // left panel: unit circle
  const R = 80, cx = 120, cy = 150;
  const X = (x: number) => cx + R * x;
  const Y = (y: number) => cy - R * y;
  // right panel: graph of tan over [0, 2π]
  const G0 = 280, GW = 400, GS = 36;
  const gx = (th: number) => G0 + (th / TAU) * GW;
  const gy = (v: number) => cy - GS * v;

  const tanPath = (() => {
    const segs: string[] = [];
    let cur: string[] = [];
    for (let i = 0; i <= 400; i++) {
      const th = (i / 400) * TAU;
      const v = tangent(th);
      if (!Number.isFinite(v) || Math.abs(v) > 3.8) {
        if (cur.length > 1) segs.push("M" + cur.join(" L"));
        cur = [];
        continue;
      }
      cur.push(`${gx(th).toFixed(1)},${gy(v).toFixed(1)}`);
    }
    if (cur.length > 1) segs.push("M" + cur.join(" L"));
    return segs.join(" ");
  })();

  // where the extended radius meets x = 1 (cos > 0) or x = −1 is not used: we always use x = 1,
  // extending the line backwards through the centre when the point is on the left half.
  const finite = Number.isFinite(t);
  const tanY = finite ? Y(t) : 0;
  const arc = `M${X(0.3)},${cy} A${R * 0.3},${R * 0.3} 0 ${theta > Math.PI ? 1 : 0} 0 ${X(0.3 * c)},${Y(0.3 * s)}`;
  const w = (on: boolean, base = 3) => (on ? base + 3 : base);

  const GX0 = G0 - 30, GVW = GW + 60; // graph panel viewBox (room for the "2π" label)
  const onPointer = (e: React.PointerEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - r.left) / r.width) * 260;
    const y = ((e.clientY - r.top) / r.height) * 300;
    set(Math.atan2(cy - y, x - cx));
  };
  const onGraph = (e: React.PointerEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const x = GX0 + ((e.clientX - r.left) / r.width) * GVW;
    set(Math.max(0, Math.min(TAU - 1e-3, ((x - G0) / GW) * TAU)));
  };
  const down = (h: (e: React.PointerEvent<SVGSVGElement>) => void) => (e: React.PointerEvent<SVGSVGElement>) => {
    setPlaying(false);
    (e.target as Element).setPointerCapture?.(e.pointerId);
    h(e);
  };

  return (
    <Frame
      title={title}
      desc={`Angle ${fmtAngle(theta, units)}: cos ${fmt(c)}, sin ${fmt(s)}, tan ${finite ? fmt(t) : "undefined (vertical radius)"}.`}
      controls={
        <>
          <PlayButton playing={playing} onToggle={() => setPlaying((p) => !p)} />
          <Slider label="θ" value={Number(theta.toFixed(3))} min={0} max={6.283} step={0.001} onChange={(v) => { setPlaying(false); set(v); }} format={(v) => fmtAngle(v, units)} color={col("theta")} />
          <p className="font-mono text-sm tabular-nums">
            <span style={{ color: col("sin") }}>sin {fmt(s)}</span> <span className="text-muted">÷</span>{" "}
            <span style={{ color: col("cos") }}>cos {fmt(c)}</span> <span className="text-muted">=</span>{" "}
            <span style={{ color: col("tan") }}>tan {finite && Math.abs(t) < 1e4 ? fmt(t) : "undefined"}</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className={graph ? "grid items-center gap-2 sm:grid-cols-[26fr_44fr]" : ""}>
      <svg
        viewBox="0 0 260 300"
        className="mx-auto w-full max-w-sm touch-none select-none"
        onPointerDown={down(onPointer)}
        onPointerMove={(e) => e.buttons && onPointer(e)}
      >
        <defs>
          <clipPath id={`${clip}-l`}>
            <rect x={0} y={8} width={260} height={284} />
          </clipPath>
        </defs>
        <g clipPath={`url(#${clip}-l)`}>
          <line x1={10} x2={250} y1={cy} y2={cy} stroke="var(--line)" />
          <line x1={cx} x2={cx} y1={10} y2={290} stroke="var(--line)" />
          <circle cx={cx} cy={cy} r={R} fill="none" stroke="var(--ink)" strokeWidth={1.5} />
          {/* the tangent line x = 1 */}
          <line x1={X(1)} x2={X(1)} y1={0} y2={300} stroke="var(--muted)" strokeDasharray="4 4" />
          <text x={X(1) + 6} y={286} fontSize={11} fill="var(--muted)" className="font-mono">x = 1</text>
          {/* extended radius: its slope is tan θ */}
          {finite && (
            <line x1={X(Math.min(c, 0) * 1.6)} y1={Y(Math.min(c, 0) * 1.6 * t)} x2={X(1)} y2={tanY} stroke={col("radius")} strokeWidth={w(L.radius.on, 1.5)} strokeDasharray="6 4" {...L.radius.props} />
          )}
          <line x1={cx} y1={cy} x2={X(c)} y2={Y(s)} stroke={col("radius")} strokeWidth={w(L.radius.on, 2.5)} {...L.radius.props} />
          <path d={arc} fill="none" stroke={col("theta")} strokeWidth={w(L.theta.on, 2.5)} {...L.theta.props} />
          {/* small triangle: cos and sin */}
          <line x1={cx} y1={cy} x2={X(c)} y2={cy} stroke={col("cos")} strokeWidth={w(L.cos.on)} {...L.cos.props} />
          <line x1={X(c)} y1={cy} x2={X(c)} y2={Y(s)} stroke={col("sin")} strokeWidth={w(L.sin.on)} {...L.sin.props} />
          {/* big triangle: 1 and tan */}
          {finite && (
            <>
              <line x1={X(1)} y1={cy} x2={X(1)} y2={tanY} stroke={col("tan")} strokeWidth={w(L.tan.on, 4)} {...L.tan.props} />
              <circle cx={X(1)} cy={tanY} r={4.5} fill={col("tan")} />
            </>
          )}
          {finite && Math.abs(t) > 1.75 && (
            <text x={X(1) + 6} y={t > 0 ? 24 : 270} fontSize={12} fill={col("tan")} className="font-mono">
              {t > 0 ? "↑" : "↓"}{fmt(t, 1)}
            </text>
          )}
          {!finite && (
            <text x={X(1) - 6} y={24} textAnchor="end" fontSize={12} fill={col("tan")} className="font-mono">
              never meets!
            </text>
          )}
          <text x={X(0.42 * Math.cos(theta / 2))} y={Y(0.42 * Math.sin(theta / 2)) + 4} fontSize={12} fill={col("theta")} textAnchor="middle">θ</text>
          <circle
            cx={X(c)}
            cy={Y(s)}
            r={9}
            fill="var(--accent)"
            stroke="var(--surface)"
            strokeWidth={3}
            role="slider"
            tabIndex={0}
            aria-label="Angle θ"
            aria-valuemin={0}
            aria-valuemax={360}
            aria-valuenow={Math.round(deg)}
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
        </g>
      </svg>
        {graph && (
          <svg viewBox={`${GX0} 0 ${GVW} 300`} className="w-full touch-none select-none" onPointerDown={down(onGraph)} onPointerMove={(e) => e.buttons && onGraph(e)}>
          <g>
            <line x1={G0} x2={G0 + GW} y1={cy} y2={cy} stroke="var(--line)" />
            <line x1={G0} x2={G0} y1={14} y2={286} stroke="var(--line)" />
            {[-3, -2, -1, 1, 2, 3].map((k) => (
              <text key={k} x={G0 - 5} y={gy(k) + 4} fontSize={14} textAnchor="end" fill="var(--muted)" className="font-mono">
                {k < 0 ? `−${-k}` : k}
              </text>
            ))}
            {[0.5, 1, 1.5, 2].map((k) => (
              <g key={k}>
                {(k === 0.5 || k === 1.5) && <line x1={gx(k * Math.PI)} x2={gx(k * Math.PI)} y1={10} y2={290} stroke="var(--muted)" strokeDasharray="3 5" strokeOpacity={0.7} />}
                <text x={gx(k * Math.PI) + 3} y={cy + 15} fontSize={14} fill="var(--muted)" className="font-mono">
                  {k === 1 ? "π" : k === 2 ? "2π" : k === 0.5 ? "π/2" : "3π/2"}
                </text>
              </g>
            ))}
            <path d={tanPath} fill="none" stroke={col("tan")} strokeOpacity={0.45} strokeWidth={2.5} />
            <line x1={gx(theta)} x2={gx(theta)} y1={cy} y2={finite && Math.abs(t) < 3.8 ? gy(t) : cy} stroke={col("tan")} strokeWidth={w(L.tan.on, 2.5)} {...L.tan.props} />
            {finite && Math.abs(t) < 3.8 && <circle cx={gx(theta)} cy={gy(t)} r={5} fill={col("tan")} />}
            <text x={G0 + GW - 4} y={24} textAnchor="end" fontSize={12} fill={col("tan")} className="font-mono">y = tan θ</text>
          </g>
          </svg>
        )}
      </div>
    </Frame>
  );
}

export const demo: TangentCircleProps = { angle: 0.9 };
