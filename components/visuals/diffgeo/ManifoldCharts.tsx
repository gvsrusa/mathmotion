"use client";
// @visual view
// @height 660
import { useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { Curve3, SphereWire, proj, useOrbit, type Cam } from "./proj";
import { fromLatLon, stereo3N, stereo3S, stereoN, stereoS, type V2, type V3 } from "@/lib/math/diffgeo";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type ManifoldChartsProps = {
  title?: string;
  /** "circle" (default): the circle S¹ with two stereographic charts; "sphere": S² with two charts on the plane. */
  space?: "circle" | "sphere";
  /** Show the circle/sphere toggle (default false). */
  toggle?: boolean;
  /** Initial angle θ in degrees (circle) — the point (cos θ, sin θ). */
  angle?: number;
  /** Initial latitude / longitude in degrees (sphere). */
  lat?: number;
  lon?: number;
  /** Show the tangent vector at p and its images in both charts (circle; default true). */
  tangent?: boolean;
  /** on: "tN" | "tS" (chart coordinates) | "theta" (degrees, 0–360) | "speedN" | "speedS" (dt/dθ in each chart) | "lat". */
  task?: TaskSpec & { on?: "tN" | "tS" | "theta" | "speedN" | "speedS" | "lat" };
};

/**
 * An atlas of charts. Circle: the north chart projects from N = (0, 1) through p onto the line y = 0
 * (coordinate t = x/(1 − y)), the south chart from S = (0, −1) (s = x/(1 + y)). Each chart misses
 * one pole; together they cover the circle; on the overlap the transition map is s = 1/t (graph
 * below, a smooth function away from 0). A tangent vector at p maps to a velocity in each chart:
 * dt/dθ = 1/(1 − sin θ), ds/dθ = −1/(1 + sin θ), related by the chain rule. Drag p around the
 * circle (or arrow keys). Sphere: two stereographic charts of S² onto the plane z = 0, transition
 * w ↦ w/|w|²; latitude/longitude sliders; drag or arrow keys turn the globe.
 * Links: "N" (slot 1 blue, north chart & ray), "S" (slot 2 green, south chart & ray),
 * "transition" (slot 3 yellow, s = 1/t), "v" (slot 5 accent, tangent vector & its images).
 */
export function ManifoldCharts({ title, space = "circle", toggle = false, angle = 35, lat = 30, lon = 20, tangent = true, task }: ManifoldChartsProps) {
  const [mode, setMode] = useState(space);
  const body = mode === "circle" ? <CircleCharts angle={angle} tangent={tangent} task={task} /> : <SphereCharts lat={lat} lon={lon} task={task} />;
  return (
    <ChartsFrame title={title ?? (mode === "circle" ? "Two charts cover the circle" : "Two charts cover the sphere")} toggle={toggle} mode={mode} setMode={setMode}>
      {body}
    </ChartsFrame>
  );
}

function ChartsFrame({ title, toggle, mode, setMode, children }: { title: string; toggle: boolean; mode: "circle" | "sphere"; setMode: (m: "circle" | "sphere") => void; children: React.ReactNode }) {
  return (
    <Frame title={title}>
      {toggle && (
        <div className="mb-2 flex flex-wrap gap-2" role="group" aria-label="Manifold">
          <Button pressed={mode === "circle"} onClick={() => setMode("circle")}>Circle S¹</Button>
          <Button pressed={mode === "sphere"} onClick={() => setMode("sphere")}>Sphere S²</Button>
        </div>
      )}
      {children}
    </Frame>
  );
}

const C = { x: 200, y: 125, r: 78 };
const toS = (p: V2): V2 => [C.x + p[0] * C.r, C.y - p[1] * C.r];
/** Counter-clockwise arc of radius r from angle a0 to a1 (degrees, maths orientation). */
const arc = (r: number, a0: number, a1: number) => {
  const pt = (a: number) => `${(C.x + r * Math.cos((a * Math.PI) / 180)).toFixed(1)},${(C.y - r * Math.sin((a * Math.PI) / 180)).toFixed(1)}`;
  return `M${pt(a0)} A${r},${r} 0 ${a1 - a0 > 180 ? 1 : 0} 0 ${pt(a1)}`;
};

function CircleCharts({ angle, tangent, task }: { angle: number; tangent: boolean; task?: ManifoldChartsProps["task"] }) {
  const announce = useAnnounce();
  const [deg, setDeg] = useState(angle);
  const th = (deg * Math.PI) / 180;
  const p: V2 = [Math.cos(th), Math.sin(th)];
  const atN = Math.abs(p[1] - 1) < 1e-6, atS = Math.abs(p[1] + 1) < 1e-6;
  const tN = atN ? Infinity : stereoN(p), tS = atS ? Infinity : stereoS(p);
  const vN = atN ? Infinity : 1 / (1 - p[1]), vS = atS ? -Infinity : -1 / (1 + p[1]);
  const nL = useLink("N"), sL = useLink("S"), trL = useLink("transition"), vL = useLink("v");
  const value = task?.on === "tS" ? tS : task?.on === "theta" ? ((deg % 360) + 360) % 360 : task?.on === "speedN" ? vN : task?.on === "speedS" ? vS : task?.on === "lat" ? 0 : tN;
  const done = useTask(task, value);
  const set = (d: number) => {
    const nd = Math.round(((d % 360) + 360) % 360);
    setDeg(nd);
    if (nd === 90) announce("p is at the north pole: the north chart cannot see it");
    if (nd === 270) announce("p is at the south pole: the south chart cannot see it");
  };
  const P = toS(p);
  const lineY = C.y;
  const clampX = (x: number) => Math.max(8, Math.min(392, x));
  const hitN = Number.isFinite(tN) ? C.x + tN * C.r : NaN, hitS = Number.isFinite(tS) ? C.x + tS * C.r : NaN;
  const ray = (from: V2, hit: number, color: string, link: ReturnType<typeof useLink>, id: string) => {
    if (!Number.isFinite(hit)) return null;
    const F = toS(from);
    // extend the ray to the hit point on y = 0 (clipped to the box)
    return <line x1={F[0]} y1={F[1]} x2={hit} y2={lineY} stroke={color} strokeWidth={link.on ? 4 : 1.8} strokeDasharray="5 4" {...(link.props as React.SVGProps<SVGLineElement>)} data-link-el={id} />;
  };
  // tangent vector at p (unit speed in θ), drawn 0.45 long
  const tv: V2 = [-Math.sin(th), Math.cos(th)];
  const tip = toS([p[0] + tv[0] * 0.45, p[1] + tv[1] * 0.45]);
  const arrow = (x1: number, y1: number, x2: number, y2: number, color: string, w = 3) => {
    const dx = x2 - x1, dy = y2 - y1, l = Math.hypot(dx, dy);
    if (l < 2) return null;
    const ux = dx / l, uy = dy / l, h = 9;
    return (
      <g>
        <line x1={x1} y1={y1} x2={x2 - ux * h} y2={y2 - uy * h} stroke={color} strokeWidth={w} strokeLinecap="round" />
        <polygon points={`${x2},${y2} ${x2 - ux * h - uy * 4.5},${y2 - uy * h + ux * 4.5} ${x2 - ux * h + uy * 4.5},${y2 - uy * h - ux * 4.5}`} fill={color} />
      </g>
    );
  };
  const vScale = 0.25 * C.r;
  const desc = `p at ${deg}°. North chart t = ${Number.isFinite(tN) ? fmt(tN) : "undefined (p = N)"}, south chart s = ${Number.isFinite(tS) ? fmt(tS) : "undefined (p = S)"}${Number.isFinite(tN) && Number.isFinite(tS) && Math.abs(tN) > 1e-9 ? `; s = 1/t = ${fmt(1 / tN)}` : ""}.`;

  // transition graph s = 1/t
  const GW = 400, GH = 150, gs = 22; // px per unit
  const gx = (t: number) => GW / 2 + t * gs * 2, gy = (s: number) => GH / 2 - s * gs;
  const branch = (sign: number) => Array.from({ length: 120 }, (_, i) => sign * (0.17 + (i / 119) * 4.2)).map((t, i) => `${i ? "L" : "M"}${gx(t).toFixed(1)},${gy(1 / t).toFixed(1)}`).join("");

  const onKey = (e: React.KeyboardEvent) => {
    const step = e.shiftKey ? 1 : 5;
    if (e.key === "ArrowRight" || e.key === "ArrowUp") set(deg + step);
    else if (e.key === "ArrowLeft" || e.key === "ArrowDown") set(deg - step);
    else return;
    e.preventDefault();
  };
  const drag = (e: React.PointerEvent<SVGSVGElement>) => {
    if (e.type === "pointermove" && !e.buttons) return;
    const r = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - r.left) / r.width) * 400 - C.x, y = C.y - ((e.clientY - r.top) / r.height) * 260;
    if (Math.hypot(x, y) < 25) return;
    set((Math.atan2(y, x) * 180) / Math.PI);
  };

  return (
    <>
      <TaskBanner task={task} done={done} />
      <svg viewBox="0 0 400 260" className="mx-auto block w-full max-w-xl select-none" style={{ touchAction: "pan-y" }} role="group" aria-label="The circle with two charts" onPointerDown={drag} onPointerMove={drag}>
        <line x1={0} x2={400} y1={lineY} y2={lineY} stroke="var(--muted)" strokeOpacity={0.6} />
        <text x={4} y={lineY - 6} fontSize={14} fill="var(--muted)" className="font-mono">chart line</text>
        {/* chart domains: U_N = circle − N (blue, outer), U_S = circle − S (green, inner) */}
        <g {...(nL.props as React.SVGProps<SVGGElement>)} data-link-el="N">
          <path d={arc(C.r + 5, 90 + 9, 90 - 9 + 360)} fill="none" stroke="var(--link-1)" strokeWidth={nL.on ? 6 : 3.5} strokeLinecap="round" />
        </g>
        <g {...(sL.props as React.SVGProps<SVGGElement>)} data-link-el="S">
          <path d={arc(C.r - 5, -90 + 9, -90 - 9 + 360)} fill="none" stroke="var(--link-2)" strokeWidth={sL.on ? 6 : 3.5} strokeLinecap="round" />
        </g>
        <circle cx={C.x} cy={C.y} r={C.r} fill="none" stroke="var(--ink)" strokeWidth={2} />
        <circle cx={C.x} cy={C.y - C.r} r={5} fill="var(--surface)" stroke="var(--link-1)" strokeWidth={2.5} />
        <circle cx={C.x} cy={C.y + C.r} r={5} fill="var(--surface)" stroke="var(--link-2)" strokeWidth={2.5} />
        <text x={C.x + 10} y={C.y - C.r - 6} fontSize={13} fill="var(--link-1)" className="font-mono">N</text>
        <text x={C.x + 10} y={C.y + C.r + 16} fontSize={13} fill="var(--link-2)" className="font-mono">S</text>
        {ray([0, 1], hitN, "var(--link-1)", nL, "N")}
        {ray([0, -1], hitS, "var(--link-2)", sL, "S")}
        {Number.isFinite(hitN) && <circle cx={clampX(hitN)} cy={lineY} r={6} fill="var(--link-1)" />}
        {Number.isFinite(hitS) && <rect x={clampX(hitS) - 5} y={lineY - 5} width={10} height={10} fill="var(--link-2)" />}
        {Number.isFinite(hitN) && <text x={Math.max(30, Math.min(370, hitN))} y={lineY + 22} textAnchor="middle" fontSize={13} fill="var(--link-1)" className="font-mono" stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">t={fmt(tN)}</text>}
        {Number.isFinite(hitS) && <text x={Math.max(30, Math.min(370, hitS))} y={lineY - 12} textAnchor="middle" fontSize={13} fill="var(--link-2)" className="font-mono" stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">s={fmt(tS)}</text>}
        {tangent && (
          <g {...(vL.props as React.SVGProps<SVGGElement>)} data-link-el="v">
            {arrow(P[0], P[1], tip[0], tip[1], "var(--accent)", vL.on ? 5 : 3)}
            {Number.isFinite(vN) && Number.isFinite(hitN) && Math.abs(vN) < 8 && arrow(clampX(hitN), lineY + 30, clampX(hitN) + vN * vScale, lineY + 30, "var(--link-1)", 2.5)}
            {Number.isFinite(vS) && Number.isFinite(hitS) && Math.abs(vS) < 8 && arrow(clampX(hitS), lineY - 30, clampX(hitS) + vS * vScale, lineY - 30, "var(--link-2)", 2.5)}
          </g>
        )}
        <g role="slider" tabIndex={0} aria-label="Point p on the circle" aria-valuemin={0} aria-valuemax={359} aria-valuenow={deg} aria-valuetext={`${deg} degrees`} onKeyDown={onKey} className="cursor-grab outline-none focus-visible:[&>circle:last-child]:stroke-[var(--ink)]">
          <circle cx={P[0]} cy={P[1]} r={16} fill="transparent" />
          <circle cx={P[0]} cy={P[1]} r={7} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} />
        </g>
        <text x={P[0] + (p[0] >= 0 ? 12 : -12)} y={P[1] - 10} textAnchor={p[0] >= 0 ? "start" : "end"} fontSize={14} fill="var(--accent)" className="font-mono" stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">p</text>
      </svg>
      <svg viewBox={`0 0 ${GW} ${GH}`} className="mx-auto mt-1 block w-full max-w-xl" role="img" aria-label={`Transition map s = 1/t. ${desc}`}>
        <line x1={0} x2={GW} y1={GH / 2} y2={GH / 2} stroke="var(--line)" />
        <line y1={0} y2={GH} x1={GW / 2} x2={GW / 2} stroke="var(--line)" />
        <text x={GW - 4} y={GH / 2 + 14} textAnchor="end" fontSize={14} fill="var(--link-1)" className="font-mono">t (north)</text>
        <text x={GW / 2 - 5} y={14} textAnchor="end" fontSize={14} fill="var(--link-2)" className="font-mono">s (south)</text>
        <g {...(trL.props as React.SVGProps<SVGGElement>)} data-link-el="transition">
          <path d={branch(1)} fill="none" stroke="var(--link-3)" strokeWidth={trL.on ? 4.5 : 2.2} />
          <path d={branch(-1)} fill="none" stroke="var(--link-3)" strokeWidth={trL.on ? 4.5 : 2.2} />
        </g>
        <text x={gx(0.55)} y={gy(1 / 0.55) + 2} fontSize={14} fill="var(--link-3)" className="font-mono">s = 1/t</text>
        {Number.isFinite(tN) && Number.isFinite(tS) && Math.abs(tN) > 0.15 && Math.abs(tN) < 4.4 && <circle cx={gx(tN)} cy={gy(tS)} r={6} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} />}
      </svg>
      <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-3">
        <Slider label="θ" value={deg} min={0} max={359} step={1} onChange={set} format={(v) => `${v}°`} />
        <p className="w-full font-mono text-sm" aria-live="polite">
          <span style={{ color: "var(--link-1)" }}>t = {Number.isFinite(tN) ? fmt(tN, 3) : "— (p = N)"}</span>
          <span className="text-muted"> · </span>
          <span style={{ color: "var(--link-2)" }}>s = {Number.isFinite(tS) ? fmt(tS, 3) : "— (p = S)"}</span>
          {Number.isFinite(tN) && Number.isFinite(tS) && Math.abs(tN) > 1e-9 && <span className="text-muted"> · t·s = {fmt(tN * tS, 3)}</span>}
          {tangent && (
            <>
              <br />
              <span style={{ color: "var(--accent)" }}>velocity</span>
              <span className="text-muted">: </span>
              <span style={{ color: "var(--link-1)" }}>dt/dθ = {Number.isFinite(vN) ? fmt(vN, 3) : "∞"}</span>
              <span className="text-muted"> · </span>
              <span style={{ color: "var(--link-2)" }}>ds/dθ = {Number.isFinite(vS) ? fmt(vS, 3) : "∞"}</span>
            </>
          )}
        </p>
      </div>
      <p className="sr-only">{desc}</p>
    </>
  );
}

function SphereCharts({ lat: lat0, lon: lon0, task }: { lat: number; lon: number; task?: ManifoldChartsProps["task"] }) {
  const [lat, setLat] = useState(lat0);
  const [lon, setLon] = useState(lon0);
  const orbit = useOrbit(-0.5, 0.35, "Sphere with stereographic charts");
  const cam: Cam = { yaw: orbit.yaw, pitch: orbit.pitch, s: 70, cx: 200, cy: 125 };
  const r = Math.PI / 180;
  const p = fromLatLon(lat * r, lon * r);
  const atN = lat >= 89.9, atS = lat <= -89.9;
  const wN = atN ? null : stereo3N(p), wS = atS ? null : stereo3S(p);
  const nL = useLink("N"), sL = useLink("S");
  const value = task?.on === "lat" ? lat : task?.on === "tS" ? (wS ? Math.hypot(...wS) : Infinity) : wN ? Math.hypot(...wN) : Infinity;
  const done = useTask(task, value);
  const N: V3 = [0, 0, 1], S: V3 = [0, 0, -1];
  const plane: V3[] = Array.from({ length: 73 }, (_, i) => [1.9 * Math.cos((i * Math.PI) / 36), 1.9 * Math.sin((i * Math.PI) / 36), 0]);
  const desc = `p at latitude ${lat}°, longitude ${lon}°. North chart (${wN ? `${fmt(wN[0])}, ${fmt(wN[1])}` : "undefined"}), south chart (${wS ? `${fmt(wS[0])}, ${fmt(wS[1])}` : "undefined"}).`;
  const panel = (w: V2 | null, color: string, label: string, south: boolean) => {
    const s = 26;
    const lats = [-60, -30, 0, 30, 60];
    return (
      <figure className="text-center">
        <svg viewBox="-80 -80 160 160" className="mx-auto block w-full max-w-[11rem]" role="img" aria-label={`${label}: ${w ? `(${fmt(w[0])}, ${fmt(w[1])})` : "p is not in this chart"}`}>
          <rect x={-80} y={-80} width={160} height={160} fill="none" stroke={color} strokeOpacity={0.6} />
          {lats.map((la) => {
            const rr = Math.cos(la * r) / (1 + (south ? 1 : -1) * Math.sin(la * r));
            return <circle key={la} r={Math.min(400, rr * s)} fill="none" stroke={la === 0 ? "var(--muted)" : "var(--line)"} strokeWidth={la === 0 ? 1.5 : 1} />;
          })}
          {[0, 45, 90, 135].map((lo) => (
            <line key={lo} x1={-80 * Math.cos(lo * r) * 1.5} y1={80 * Math.sin(lo * r) * 1.5} x2={80 * Math.cos(lo * r) * 1.5} y2={-80 * Math.sin(lo * r) * 1.5} stroke="var(--line)" />
          ))}
          {w && Math.hypot(...w) * s < 110 && <circle cx={w[0] * s} cy={-w[1] * s} r={5.5} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} />}
          {!w && <text y={4} textAnchor="middle" fontSize={11} fill="var(--bad)" className="font-mono">p not in chart</text>}
        </svg>
        <figcaption className="font-mono text-xs" style={{ color }}>
          {label}
          {w ? ` (${fmt(w[0])}, ${fmt(w[1])})` : ""}
        </figcaption>
      </figure>
    );
  };
  const hit = (from: V3, w: V2 | null) => (w ? [from, [w[0], w[1], 0] as V3] : null);
  const rN = hit(N, wN), rS = hit(S, wS);
  return (
    <>
      <TaskBanner task={task} done={done} />
      <div className="grid items-center gap-2 sm:grid-cols-[3fr_2fr]">
        <svg viewBox="0 0 400 250" className="mx-auto block w-full max-w-xl cursor-grab select-none outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]" {...orbit.bind}>
          <path d={plane.map((q, i) => { const s = proj(cam, q); return `${i ? "L" : "M"}${s[0]},${s[1]}`; }).join("") + "Z"} fill="var(--ink)" fillOpacity={0.05} stroke="var(--muted)" strokeOpacity={0.5} />
          <SphereWire c={cam} lats={5} lons={6} />
          {rN && <Curve3 c={cam} pts={rN} color="var(--link-1)" width={nL.on ? 4 : 2} dash="5 4" link="N" />}
          {rS && <Curve3 c={cam} pts={rS} color="var(--link-2)" width={sL.on ? 4 : 2} dash="5 4" link="S" />}
          {wN && <circle cx={proj(cam, [wN[0], wN[1], 0])[0]} cy={proj(cam, [wN[0], wN[1], 0])[1]} r={5} fill="var(--link-1)" />}
          {wS && <rect x={proj(cam, [wS[0], wS[1], 0])[0] - 4.5} y={proj(cam, [wS[0], wS[1], 0])[1] - 4.5} width={9} height={9} fill="var(--link-2)" />}
          <circle cx={proj(cam, N)[0]} cy={proj(cam, N)[1]} r={4.5} fill="var(--link-1)" />
          <circle cx={proj(cam, S)[0]} cy={proj(cam, S)[1]} r={4.5} fill="var(--link-2)" />
          <circle cx={proj(cam, p)[0]} cy={proj(cam, p)[1]} r={6.5} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} />
        </svg>
        <div className="grid grid-cols-2 gap-2">
          {panel(wN, "var(--link-1)", "north chart", false)}
          {panel(wS, "var(--link-2)", "south chart", true)}
        </div>
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-3">
        <Slider label="latitude" value={lat} min={-90} max={90} step={1} onChange={setLat} format={(v) => `${v}°`} />
        <Slider label="longitude" value={lon} min={-180} max={180} step={1} onChange={setLon} format={(v) => `${v}°`} />
        <p className="w-full font-mono text-sm text-muted" aria-live="polite">
          {wN && wS ? `(north distance) × (south distance) = ${fmt(Math.hypot(...wN) * Math.hypot(...wS), 3)}: the transition is w ↦ w/|w|²` : "a pole is missing from one chart"}
        </p>
      </div>
      <p className="sr-only">{desc}</p>
    </>
  );
}

export const demo: ManifoldChartsProps = { toggle: true };
