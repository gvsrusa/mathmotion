"use client";
// @visual view
// @height 700
import { useMemo, useRef, useState } from "react";
import { Button, Frame, Slider, fmt } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { makeRng, randn } from "@/lib/ml/nn";
import { axisSplit, cov2, pc1Angle2, powerStep2, type V2 } from "@/lib/ml/repr";

export type PCAShadowSpinProps = {
  title?: string;
  /** number of points (default 36) */
  n?: number;
  /** tilt of the cloud's long direction, degrees (default 28) */
  tilt?: number;
  /** spread [long, short] (default [1.5, 0.45]) */
  spread?: [number, number];
  seed?: number;
  /** starting axis angle, degrees (default 110) */
  axis?: number;
  /** add a draggable "troublemaker" point (outlier) */
  outlier?: boolean;
  /** start with the axis locked to PC1 ("follow PC1") */
  follow?: boolean;
  /** show the "stretch x" units trap button (default false; points may leave the view) */
  stretch?: boolean;
  /**
   * on: "lost" (squared misses as a fraction of the total spread, 0–1) | "kept" (fraction kept) |
   * "angle" (axis, degrees 0–180) | "steps" (power-iteration presses) | "swing" (PC1 angle change caused by the outlier, degrees)
   */
  task?: TaskSpec & { on?: "lost" | "kept" | "angle" | "steps" | "swing" };
};

const S = 400;
const R = 3.2; // plane spans [−R, R]²
const X = (v: number) => ((v + R) / (2 * R)) * S;
const Y = (v: number) => S - ((v + R) / (2 * R)) * S;
const deg = (r: number) => (r * 180) / Math.PI;

/**
 * PCAShadowSpin — PCA as "the best shadow". Spin an axis through the centre of a point cloud: every point casts a
 * shadow onto it (green) and the dashed pink stick from point to shadow is what the 1-number summary loses (the
 * reconstruction error). The bar shows kept + lost = total, always (Pythagoras), so the axis that keeps the most
 * spread is exactly the axis that loses the least: PC1. The dial chart plots the loss for every angle. "Power
 * iteration" runs the real algorithm v ← Cv/‖Cv‖ one press at a time; "Follow PC1" locks the axis to the eigenvector.
 * With `outlier`, one orange-ringed point is draggable (or move it with arrow keys) and swings PC1 (break it);
 * "stretch x ×3" changes the units of x and PC1 swings to follow the bigger numbers (the scaling trap).
 * Links: "axis" (5 accent, the axis), "kept" (2 green, shadows / kept bar), "lost" (4 pink, the misses / lost bar),
 * "total" (1 blue, total spread), "mean" (3 yellow, the centre).
 */
export function PCAShadowSpin({ title = "Spin the shadow line", n = 36, tilt = 28, spread = [1.5, 0.45], seed = 4, axis = 110, outlier = false, follow: follow0 = false, stretch: canStretch = false, task }: PCAShadowSpinProps) {
  const announce = useAnnounce();
  const [theta, setTheta] = useState((axis * Math.PI) / 180);
  const [follow, setFollow] = useState(follow0);
  const [stretch, setStretch] = useState(false);
  const [steps, setSteps] = useState(0);
  const [odd, setOdd] = useState<V2>([1.3, 0.5]);
  const svg = useRef<SVGSVGElement>(null);
  const drag = useRef<"axis" | "odd" | null>(null);
  const aL = useLink("axis");
  const kL = useLink("kept");
  const lL = useLink("lost");
  const tL = useLink("total");
  const mL = useLink("mean");

  const base = useMemo(() => {
    const r = makeRng(seed);
    const t = (tilt * Math.PI) / 180;
    return Array.from({ length: n }, () => {
      const a = randn(r) * spread[0];
      const b = randn(r) * spread[1];
      return [a * Math.cos(t) - b * Math.sin(t), a * Math.sin(t) + b * Math.cos(t)] as V2;
    });
  }, [n, tilt, spread, seed]);
  const sx = stretch ? 2.2 : 1;
  const pts: V2[] = useMemo(() => [...base.map(([x, y]) => [x * sx, y] as V2), ...(outlier ? [odd] : [])], [base, sx, outlier, odd]);
  const C = cov2(pts);
  const pc1 = pc1Angle2(C);
  const pc1Clean = pc1Angle2(cov2(base.map(([x, y]) => [x * sx, y] as V2)));
  const th = follow ? pc1 : theta;
  const sp = axisSplit(pts, th);
  const m = sp.mean;
  const u: V2 = [Math.cos(th), Math.sin(th)];
  const lostFrac = sp.perp / sp.total;
  const angleDeg = ((deg(th) % 180) + 180) % 180;
  let swing = Math.abs(deg(pc1) - deg(pc1Clean)) % 180;
  swing = Math.min(swing, 180 - swing);
  const tv = { lost: lostFrac, kept: 1 - lostFrac, angle: angleDeg, steps, swing };
  const done = useTask(task, tv[task?.on ?? "lost"]);

  const curve = useMemo(() => {
    const vals = Array.from({ length: 61 }, (_, i) => axisSplit(pts, (i / 60) * Math.PI).perp);
    return vals;
  }, [pts]);
  const cMax = Math.max(...curve, 1e-9);

  const toPlane = (e: React.PointerEvent): V2 => {
    const r = svg.current!.getBoundingClientRect();
    return [((e.clientX - r.left) / r.width) * 2 * R - R, R - ((e.clientY - r.top) / r.height) * 2 * R];
  };
  const onDown = (e: React.PointerEvent) => {
    const p = toPlane(e);
    svg.current!.setPointerCapture(e.pointerId);
    if (outlier && Math.hypot(p[0] - odd[0], p[1] - odd[1]) < 0.5) drag.current = "odd";
    else {
      drag.current = "axis";
      if (follow) setFollow(false);
      setTheta(Math.atan2(p[1] - m[1], p[0] - m[0]));
    }
  };
  const onMove = (e: React.PointerEvent) => {
    if (!drag.current) return;
    const p = toPlane(e);
    if (drag.current === "odd") setOdd([Math.max(-R + 0.2, Math.min(R - 0.2, p[0])), Math.max(-R + 0.2, Math.min(R - 0.2, p[1]))]);
    else setTheta(Math.atan2(p[1] - m[1], p[0] - m[0]));
  };
  const announceSplit = (t: number) => {
    const s = axisSplit(pts, t);
    announce(`Axis ${fmt(((deg(t) % 180) + 180) % 180, 0)} degrees: keeps ${fmt((100 * s.along) / s.total, 0)} percent, loses ${fmt((100 * s.perp) / s.total, 0)} percent.`);
  };
  const stepPower = () => {
    const t = powerStep2(C, follow ? pc1 : theta);
    setFollow(false);
    setTheta(t);
    setSteps((k) => k + 1);
    announceSplit(t);
  };
  const L = 2 * R;
  const shadow = (p: V2): V2 => { const a = (p[0] - m[0]) * u[0] + (p[1] - m[1]) * u[1]; return [m[0] + a * u[0], m[1] + a * u[1]]; };
  const keptW = (sp.along / sp.total) * 100;

  return (
    <Frame
      title={title}
      desc={`Axis at ${fmt(angleDeg, 0)} degrees. Shadows keep ${fmt(100 - lostFrac * 100, 0)} percent of the spread and lose ${fmt(lostFrac * 100, 0)} percent. PC1 is at ${fmt(deg(pc1), 0)} degrees.`}
      controls={
        <>
          <Slider label="axis" value={Math.round(angleDeg)} min={0} max={179} step={1} onChange={(v) => { setFollow(false); setTheta((v * Math.PI) / 180); }} format={(v) => `${v}°`} color="var(--accent)" />
          <div className="flex w-full flex-wrap gap-2">
            <Button onClick={stepPower}>Power iteration step ({steps})</Button>
            <Button pressed={follow} onClick={() => { setFollow(!follow); if (!follow) announceSplit(pc1); }}>Follow PC1</Button>
            {canStretch && <Button pressed={stretch} onClick={() => { setStretch(!stretch); announce(stretch ? "x back to normal units." : "x measured in smaller units: every x number is 2.2 times bigger."); }}>Stretch x ×2.2</Button>}
          </div>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="grid items-start gap-4 sm:grid-cols-[minmax(0,1fr)_minmax(0,15rem)]">
        <div
          role="group"
          tabIndex={0}
          aria-label="Point cloud with a spinning axis. Left and right arrow keys turn the axis; with a troublemaker point, W A S D keys move it."
          onKeyDown={(e) => {
            const st = e.shiftKey ? 10 : 2;
            if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
              e.preventDefault();
              const t = th + ((e.key === "ArrowLeft" ? 1 : -1) * st * Math.PI) / 180;
              setFollow(false);
              setTheta(t);
              announceSplit(t);
            }
            const mv: Record<string, V2> = { w: [0, 0.2], s: [0, -0.2], a: [-0.2, 0], d: [0.2, 0] };
            if (outlier && mv[e.key]) { e.preventDefault(); setOdd(([x, y]) => [Math.max(-R + 0.2, Math.min(R - 0.2, x + mv[e.key][0])), Math.max(-R + 0.2, Math.min(R - 0.2, y + mv[e.key][1]))]); }
          }}
          className="mx-auto w-full max-w-md rounded-xl outline-offset-2"
        >
          <svg ref={svg} viewBox={`0 0 ${S} ${S}`} aria-hidden className="w-full cursor-grab touch-none select-none rounded-xl border border-line bg-surface-2"
            onPointerDown={onDown} onPointerMove={onMove} onPointerUp={() => { if (drag.current === "axis") announceSplit(th); drag.current = null; }} onPointerCancel={() => { drag.current = null; }}>
            <path d={`M${S / 2},0V${S}M0,${S / 2}H${S}`} stroke="var(--ink)" strokeOpacity={0.12} />
            <line {...aL.props} x1={X(m[0] - L * u[0])} y1={Y(m[1] - L * u[1])} x2={X(m[0] + L * u[0])} y2={Y(m[1] + L * u[1])} stroke="var(--accent)" strokeWidth={aL.on ? 5 : 3} strokeLinecap="round" />
            <g {...lL.props}>
              {pts.map((p, i) => { const q = shadow(p); return <line key={i} x1={X(p[0])} y1={Y(p[1])} x2={X(q[0])} y2={Y(q[1])} stroke="var(--link-4)" strokeWidth={lL.on ? 2.6 : 1.4} strokeDasharray="3 2" />; })}
            </g>
            <g {...kL.props}>
              {pts.map((p, i) => { const q = shadow(p); return <circle key={i} cx={X(q[0])} cy={Y(q[1])} r={kL.on ? 4.5 : 3.2} fill="var(--link-2)" />; })}
            </g>
            {pts.map((p, i) => (i === base.length ? null : <circle key={i} cx={X(p[0])} cy={Y(p[1])} r={5} fill="var(--ink)" fillOpacity={0.85} />))}
            {outlier && (
              <g>
                <circle cx={X(odd[0])} cy={Y(odd[1])} r={11} fill="var(--accent)" fillOpacity={0.2} stroke="var(--accent)" strokeWidth={2.5} />
                <circle cx={X(odd[0])} cy={Y(odd[1])} r={5} fill="var(--ink)" />
                <text x={X(odd[0]) + 14} y={Y(odd[1]) + 4} fontSize={12} fill="var(--accent)">drag me</text>
              </g>
            )}
            <circle {...mL.props} cx={X(m[0])} cy={Y(m[1])} r={mL.on ? 8 : 6} fill="var(--link-3)" stroke="var(--surface)" strokeWidth={2} />
            <circle cx={X(m[0] + 3 * u[0])} cy={Y(m[1] + 3 * u[1])} r={10} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} />
          </svg>
        </div>
        <div className="space-y-3">
          <div>
            <p className="mb-1 text-xs text-muted">total spread <span {...tL.props} style={{ color: "var(--link-1)" }} className="font-mono">{fmt(sp.total)}</span> = kept + lost</p>
            <div {...tL.props} className="flex h-7 w-full overflow-hidden rounded-md border" style={{ borderColor: tL.on ? "var(--link-1)" : "var(--line)" }}>
              <div {...kL.props} style={{ width: `${keptW}%`, background: "var(--link-2)", opacity: kL.on ? 1 : 0.8 }} />
              <div {...lL.props} style={{ width: `${100 - keptW}%`, background: "var(--link-4)", opacity: lL.on ? 1 : 0.8 }} />
            </div>
            <div className="mt-1 flex justify-between font-mono text-xs tabular-nums">
              <span style={{ color: "var(--link-2)" }}>kept {fmt(sp.along)} ({fmt(keptW, 0)}%)</span>
              <span style={{ color: "var(--link-4)" }}>lost {fmt(sp.perp)} ({fmt(100 - keptW, 0)}%)</span>
            </div>
          </div>
          <div>
            <p className="mb-1 text-xs text-muted">lost, for every angle (dot = you)</p>
            <svg viewBox="0 0 180 70" className="w-full rounded-md border border-line bg-surface-2" role="img" aria-label={`Loss against angle; lowest at ${fmt(deg(pc1), 0)} degrees.`}>
              <path d={curve.map((v, i) => `${i ? "L" : "M"}${(i * 3).toFixed(1)},${(66 - (v / cMax) * 60).toFixed(1)}`).join("")} fill="none" stroke="var(--link-4)" strokeWidth={1.8} />
              <line x1={deg(pc1)} x2={deg(pc1)} y1={2} y2={68} stroke="var(--muted)" strokeDasharray="2 2" />
              <text x={Math.min(150, deg(pc1) + 3)} y={12} fontSize={9} fill="var(--muted)">PC1</text>
              <circle cx={angleDeg} cy={66 - (sp.perp / cMax) * 60} r={4} fill="var(--accent)" />
            </svg>
          </div>
          <p className="font-mono text-xs tabular-nums text-muted">axis {fmt(angleDeg, 0)}° · PC1 {fmt(deg(pc1), 0)}°{outlier ? ` · swing ${fmt(swing, 0)}°` : ""}</p>
        </div>
      </div>
    </Frame>
  );
}

export const demo: PCAShadowSpinProps = { outlier: true };
