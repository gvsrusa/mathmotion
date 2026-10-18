"use client";
// Pseudo-3D helpers for the SVG differential-geometry / Lie visuals (not a visual: no @visual tag).
// Orthographic camera with z up: `yaw` turns about z, `pitch` tilts the viewer above the xy-plane.
// SVG coordinates: x right, y down. depth > 0 = towards the viewer.
import { useRef, useState } from "react";
import { useLink } from "@/components/lesson/LessonContext";
import type { V3 } from "@/lib/math/diffgeo";

export type Cam = { yaw: number; pitch: number; s: number; cx: number; cy: number };

/** Project a world point → [svgX, svgY, depth]. */
export function proj(c: Cam, p: V3): [number, number, number] {
  const cy = Math.cos(c.yaw), sy = Math.sin(c.yaw), cp = Math.cos(c.pitch), sp = Math.sin(c.pitch);
  const x1 = p[0] * cy + p[1] * sy;
  const y1 = -p[0] * sy + p[1] * cy;
  const up = y1 * sp + p[2] * cp;
  const depth = -y1 * cp + p[2] * sp;
  return [c.cx + c.s * x1, c.cy - c.s * up, depth];
}
/** Unit vector from the origin towards the viewer (world coordinates). */
export function viewDir(c: Cam): V3 {
  const cy = Math.cos(c.yaw), sy = Math.sin(c.yaw), cp = Math.cos(c.pitch), sp = Math.sin(c.pitch);
  // depth = −y1·cos p + z·sin p with y1 = −x sin(yaw) + y cos(yaw)
  return [sy * cp, -cy * cp, sp];
}

/** Drag / arrow-key orbit state. Spread `bind` on the <svg>. */
export function useOrbit(yaw0 = -0.6, pitch0 = 0.45, label = "3D view") {
  const [yaw, setYaw] = useState(yaw0);
  const [pitch, setPitch] = useState(pitch0);
  const last = useRef<[number, number] | null>(null);
  const clampP = (p: number) => Math.max(-1.45, Math.min(1.45, p));
  const bind = {
    tabIndex: 0,
    role: "group" as const,
    "aria-label": `${label}. Drag or use the arrow keys to turn it.`,
    style: { touchAction: "pan-y" as const },
    onPointerDown: (e: React.PointerEvent<SVGSVGElement>) => {
      last.current = [e.clientX, e.clientY];
    },
    onPointerMove: (e: React.PointerEvent<SVGSVGElement>) => {
      if (!e.buttons || !last.current) return;
      const [x, y] = last.current;
      last.current = [e.clientX, e.clientY];
      setYaw((v) => v - (e.clientX - x) * 0.01);
      if (e.pointerType === "mouse") setPitch((v) => clampP(v + (e.clientY - y) * 0.01));
    },
    onPointerUp: () => {
      last.current = null;
    },
    onKeyDown: (e: React.KeyboardEvent<SVGSVGElement>) => {
      const k = e.key;
      if (k === "ArrowLeft") setYaw((v) => v + 0.15);
      else if (k === "ArrowRight") setYaw((v) => v - 0.15);
      else if (k === "ArrowUp") setPitch((v) => clampP(v + 0.12));
      else if (k === "ArrowDown") setPitch((v) => clampP(v - 0.12));
      else return;
      e.preventDefault();
    },
  };
  return { yaw, pitch, setYaw, setPitch, bind };
}

/** SVG path for a projected polyline. */
export const pathOf = (c: Cam, pts: V3[]) => pts.map((p, i) => { const q = proj(c, p); return `${i ? "L" : "M"}${q[0].toFixed(1)},${q[1].toFixed(1)}`; }).join("");

/**
 * Polyline in 3D. With `occluder` = sphere radius, the hidden part (behind the sphere of that radius
 * centred at the origin) is drawn faint and dashed.
 */
export function Curve3({ c, pts, color, width = 2, dash, opacity = 1, occluder, link, closed }: { c: Cam; pts: V3[]; color: string; width?: number; dash?: string; opacity?: number; occluder?: number; link?: string; closed?: boolean }) {
  const l = useLink(link);
  const w = l.on ? width + 2.5 : width;
  const P = closed ? [...pts, pts[0]] : pts;
  if (!occluder) return <path d={pathOf(c, P)} fill="none" stroke={color} strokeWidth={w} strokeDasharray={dash} strokeOpacity={opacity} strokeLinecap="round" strokeLinejoin="round" {...(l.props as React.SVGProps<SVGPathElement>)} data-link-el={link} />;
  const vd = viewDir(c);
  // split into runs of front/back points
  const runs: { front: boolean; pts: V3[] }[] = [];
  for (const p of P) {
    const d = p[0] * vd[0] + p[1] * vd[1] + p[2] * vd[2];
    const r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
    // a point is hidden when it lies behind the sphere's silhouette disc
    const hidden = d < 0 && r2 - d * d < occluder * occluder * 0.999;
    const front = !hidden;
    const last = runs[runs.length - 1];
    if (last && last.front === front) last.pts.push(p);
    else runs.push({ front, pts: last ? [last.pts[last.pts.length - 1], p] : [p] });
  }
  return (
    <g {...(l.props as React.SVGProps<SVGGElement>)} data-link-el={link}>
      {runs.map((r, i) => (
        <path key={i} d={pathOf(c, r.pts)} fill="none" stroke={color} strokeWidth={r.front ? w : Math.max(1, w * 0.6)} strokeOpacity={r.front ? opacity : opacity * 0.3} strokeDasharray={r.front ? dash : "3 4"} strokeLinecap="round" strokeLinejoin="round" />
      ))}
    </g>
  );
}

/** Arrow between two 3D points with a head drawn in screen space. */
export function Arrow3({ c, from, to, color, width = 3, label, link, opacity = 1 }: { c: Cam; from: V3; to: V3; color: string; width?: number; label?: string; link?: string; opacity?: number }) {
  const l = useLink(link);
  const w = l.on ? width + 2.5 : width;
  const a = proj(c, from), b = proj(c, to);
  const dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy);
  if (L < 1) return <circle cx={b[0]} cy={b[1]} r={w} fill={color} opacity={opacity} />;
  const ux = dx / L, uy = dy / L, h = Math.min(10 + w, L * 0.6), hw = h * 0.45;
  const bx = b[0] - ux * h, by = b[1] - uy * h;
  return (
    <g opacity={opacity} {...(l.props as React.SVGProps<SVGGElement>)} data-link-el={link}>
      <line x1={a[0]} y1={a[1]} x2={bx} y2={by} stroke={color} strokeWidth={w} strokeLinecap="round" />
      <polygon points={`${b[0]},${b[1]} ${bx - uy * hw},${by + ux * hw} ${bx + uy * hw},${by - ux * hw}`} fill={color} />
      {label && (
        <text x={b[0] + ux * 14} y={b[1] + uy * 14 + 5} textAnchor="middle" fontSize={14} fontWeight={600} fill={color} stroke="var(--surface)" strokeWidth={3} paintOrder="stroke" className="font-mono">
          {label}
        </text>
      )}
    </g>
  );
}

/** Sphere of radius R: silhouette disc + latitude/longitude wireframe (back half faint). */
export function SphereWire({ c, R = 1, lats = 5, lons = 8, fill = true }: { c: Cam; R?: number; lats?: number; lons?: number; fill?: boolean }) {
  const lines: V3[][] = [];
  for (let i = 1; i <= lats; i++) {
    const th = (Math.PI * i) / (lats + 1);
    lines.push(Array.from({ length: 73 }, (_, k) => { const ph = (2 * Math.PI * k) / 72; return [R * Math.sin(th) * Math.cos(ph), R * Math.sin(th) * Math.sin(ph), R * Math.cos(th)] as V3; }));
  }
  for (let j = 0; j < lons; j++) {
    const ph = (Math.PI * j) / lons;
    lines.push(Array.from({ length: 73 }, (_, k) => { const th = (2 * Math.PI * k) / 72; return [R * Math.sin(th) * Math.cos(ph), R * Math.sin(th) * Math.sin(ph), R * Math.cos(th)] as V3; }));
  }
  return (
    <g>
      {fill && <circle cx={c.cx} cy={c.cy} r={c.s * R} fill="var(--ink)" fillOpacity={0.04} stroke="var(--muted)" strokeOpacity={0.7} strokeWidth={1.2} />}
      {lines.map((ln, i) => (
        <Curve3 key={i} c={c} pts={ln} color="var(--line)" width={1.2} occluder={R * 1.001} />
      ))}
    </g>
  );
}

/** Text label at a 3D point with a halo. */
export function Label3({ c, at, children, color = "var(--ink)", size = 13, dx = 0, dy = 0 }: { c: Cam; at: V3; children: React.ReactNode; color?: string; size?: number; dx?: number; dy?: number }) {
  const q = proj(c, at);
  return (
    <text x={q[0] + dx} y={q[1] + dy} textAnchor="middle" fontSize={size} fill={color} stroke="var(--surface)" strokeWidth={3} paintOrder="stroke" className="font-mono">
      {children}
    </text>
  );
}

/** A filled 3D polygon (no depth sorting: callers sort). */
export const facePath = (c: Cam, pts: V3[]) => pathOf(c, pts) + "Z";
