"use client";
// @visual view
// @height 520
import { useMemo, useRef, useState } from "react";
import { Canvas } from "@react-three/fiber";
import { Line, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { Frame, Slider, fmt } from "../shared";
import { Arrow } from "./Arrow";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { angleBetween, cross, dot, len, proj, scalarProj, type V2, type V3 } from "@/lib/math/vectors";

const C = (n: number) => `var(--link-${n})`;
const pn = (n: number) => (n < 0 ? `(${fmt(n)})` : fmt(n));
const D = Math.PI / 180;

export type DotCrossProps = {
  /** "dot": 2D projection picture of u·v. "cross": 3D parallelogram and u×v. */
  mode?: "dot" | "cross";
  /** dot mode: integer vectors (draggable tips) */
  u?: V2;
  v?: V2;
  /** cross mode: lengths and the angle from u to v (degrees, 0–360) in the floor plane */
  lenU?: number;
  lenV?: number;
  angle?: number;
  title?: string;
  /**
   * on (dot): "dot" (u·v), "angle" (degrees between u and v), "proj" (signed shadow length of v on u).
   * on (cross): "area" (|u×v|), "angle" (degrees), "z" (height of u×v; negative = pointing down).
   */
  task?: TaskSpec & { on?: "dot" | "angle" | "proj" | "area" | "z" };
};

/**
 * Dot product as a shadow, cross product as an area.
 * Dot mode: drag the tips of u and v (keys too). The shadow of v on u (yellow) has signed
 * length |v|cos θ, and u·v = |u| × that shadow: positive when the angle is acute, 0 at 90°,
 * negative when obtuse.
 * Cross mode (3D, drag to orbit; 2D fallback without WebGL): u and v lie in the floor; u×v
 * stands straight up (or down) with length |u||v| sin θ = the parallelogram's area.
 * Links: u(1) v(2) proj(3, shadow / parallelogram) theta(4, angle) dot(5) / cross(5).
 */
export function DotCross(props: DotCrossProps) {
  return props.mode === "cross" ? <CrossView {...props} /> : <DotView {...props} />;
}

const U = 40, VW = 560, VH = 400; // origin at (280, 240): x ∈ [−7, 7], y ∈ [−4, 6]
const px = (p: V2): [number, number] => [VW / 2 + p[0] * U, VH / 2 + 40 - p[1] * U];

function Tip({ p, name, onMove, color }: { p: V2; name: string; onMove: (p: V2) => void; color: string }) {
  const ref = useRef<SVGCircleElement>(null);
  const [x, y] = px(p);
  const clamp = (q: V2): V2 => [Math.max(-6, Math.min(6, q[0])), Math.max(-3, Math.min(5, q[1]))];
  return (
    <circle
      ref={ref}
      cx={x}
      cy={y}
      r={14}
      fill={color}
      fillOpacity={0.35}
      stroke={color}
      strokeWidth={2}
      role="slider"
      tabIndex={0}
      aria-label={`Tip of vector ${name} (arrow keys move it)`}
      aria-valuenow={p[0]}
      aria-valuetext={`${name} = (${p[0]}, ${p[1]})`}
      className="cursor-grab touch-none"
      onPointerDown={(e) => (e.target as Element).setPointerCapture?.(e.pointerId)}
      onPointerMove={(e) => {
        const svg = ref.current?.ownerSVGElement;
        if (!svg || !e.buttons) return;
        const r = svg.getBoundingClientRect();
        const sx = ((e.clientX - r.left) / r.width) * VW, sy = ((e.clientY - r.top) / r.height) * VH;
        const n = clamp([Math.round((sx - VW / 2) / U), Math.round((VH / 2 + 40 - sy) / U)]);
        if ((n[0] || n[1]) && (n[0] !== p[0] || n[1] !== p[1])) onMove(n);
      }}
      onKeyDown={(e) => {
        const m: Record<string, V2> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] };
        const d = m[e.key];
        if (!d) return;
        e.preventDefault();
        const n = clamp([p[0] + d[0], p[1] + d[1]]);
        if (n[0] || n[1]) onMove(n);
      }}
    />
  );
}

function DotView({ u: u0 = [5, 1], v: v0 = [2, 4], title, task }: DotCrossProps) {
  const [u, setU] = useState<V2>(u0);
  const [v, setV] = useState<V2>(v0);
  const announce = useAnnounce();
  const L = { u: useLink("u"), v: useLink("v"), proj: useLink("proj"), theta: useLink("theta"), dot: useLink("dot") };
  const d = dot(u, v);
  const th = angleBetween(u, v);
  const sp = scalarProj(v, u);
  const P = proj(v, u);
  const done = useTask(task, task?.on === "angle" ? th / D : task?.on === "proj" ? sp : d);
  const w = (on: boolean, b = 3.5) => (on ? b + 2.5 : b);
  const O = px([0, 0]);
  const say = (a: V2, b: V2) => {
    const dd = dot(a, b);
    announce(`u·v = ${fmt(dd)}. ${dd > 0 ? "Acute: shadow points along u." : dd < 0 ? "Obtuse: shadow points backwards." : "Perpendicular: no shadow."}`);
  };
  const sign = Math.abs(d) < 1e-9 ? "zero" : d > 0 ? "pos" : "neg";
  // angle arc
  const a1 = Math.atan2(u[1], u[0]), a2 = Math.atan2(v[1], v[0]);
  let da = a2 - a1;
  while (da > Math.PI) da -= 2 * Math.PI;
  while (da < -Math.PI) da += 2 * Math.PI;
  const R = 34;
  const arc = `M${O[0] + R * Math.cos(a1)},${O[1] - R * Math.sin(a1)} A${R},${R} 0 0 ${da > 0 ? 0 : 1} ${O[0] + R * Math.cos(a1 + da)},${O[1] - R * Math.sin(a1 + da)}`;
  const lu = len(u);
  const ext = (k: number): [number, number] => px([(u[0] / lu) * k, (u[1] / lu) * k]);
  return (
    <Frame
      title={title ?? "The dot product is a shadow"}
      desc={`u = (${u}), v = (${v}). Angle ${Math.round(th / D)} degrees. Shadow of v on u has length ${fmt(sp)}; u·v = ${fmt(d)}.`}
      controls={
        <p className="font-mono text-sm tabular-nums">
          <span style={{ color: C(5) }}>u·v = {pn(u[0])}·{pn(v[0])} + {pn(u[1])}·{pn(v[1])} = {fmt(d)}</span>
          <br />
          <span style={{ color: C(1) }}>|u| {fmt(lu)}</span> × <span style={{ color: C(3) }}>shadow {fmt(sp)}</span> = {fmt(d)}
          <span className="text-muted"> · </span>
          <span style={{ color: C(4) }}>θ = {fmt(th / D, 1)}°</span>{" "}
          <span className={sign === "pos" ? "text-ok" : sign === "neg" ? "text-bad" : "text-muted"}>{sign === "pos" ? "(acute → positive)" : sign === "neg" ? "(obtuse → negative)" : "(right angle → zero)"}</span>
        </p>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox={`0 0 ${VW} ${VH}`} className="mx-auto w-full max-w-xl select-none">
        {Array.from({ length: VW / U + 1 }, (_, i) => <line key={`x${i}`} x1={i * U} x2={i * U} y1={0} y2={VH} stroke="var(--line)" strokeOpacity={i === 7 ? 1 : 0.3} />)}
        {Array.from({ length: VH / U + 1 }, (_, i) => <line key={`y${i}`} x1={0} x2={VW} y1={i * U} y2={i * U} stroke="var(--line)" strokeOpacity={i === 6 ? 1 : 0.3} />)}
        {/* line through u, the "ground" the shadow falls on */}
        <line x1={ext(-14)[0]} y1={ext(-14)[1]} x2={ext(14)[0]} y2={ext(14)[1]} stroke={C(1)} strokeOpacity={0.3} strokeDasharray="4 6" />
        {/* light rays: perpendicular from v's tip to the line */}
        <line x1={px(v)[0]} y1={px(v)[1]} x2={px(P)[0]} y2={px(P)[1]} stroke="var(--muted)" strokeDasharray="3 4" />
        <g {...L.proj.props}>
          <line x1={O[0]} y1={O[1]} x2={px(P)[0]} y2={px(P)[1]} stroke={C(3)} strokeWidth={w(L.proj.on, 9)} strokeOpacity={0.75} strokeLinecap="round" />
        </g>
        <path d={arc} fill="none" stroke={C(4)} strokeWidth={w(L.theta.on, 2)} {...L.theta.props} />
        <g {...L.u.props}><Arrow from={O} to={px(u)} color={C(1)} width={w(L.u.on)} /></g>
        <g {...L.v.props}><Arrow from={O} to={px(v)} color={C(2)} width={w(L.v.on)} /></g>
        <text x={px(u)[0] + 12} y={px(u)[1] + 18} fontSize={22} fill={C(1)} className="font-mono">u</text>
        <text x={px(v)[0] - 16} y={px(v)[1] - 12} fontSize={22} fill={C(2)} className="font-mono">v</text>
        <text x={O[0] + R * Math.cos(a1 + da / 2) * 1.5} y={O[1] - R * Math.sin(a1 + da / 2) * 1.5 + 4} fontSize={22} fill={C(4)} textAnchor="middle">θ</text>
        <circle cx={O[0]} cy={O[1]} r={4} fill="var(--ink)" />
        <Tip p={u} name="u" color={C(1)} onMove={(n) => { setU(n); say(n, v); }} />
        <Tip p={v} name="v" color={C(2)} onMove={(n) => { setV(n); say(u, n); }} />
      </svg>
    </Frame>
  );
}

function supportsWebGL() {
  try {
    const c = document.createElement("canvas");
    return !!(c.getContext("webgl2") || c.getContext("webgl"));
  } catch {
    return false;
  }
}

// three.js coordinates: floor = x/z plane, "up" = +y. Math (x, y, z) ↦ three (x, z, −y).
const T = (p: V3): [number, number, number] => [p[0], p[2], -p[1]];
const HEX = { u: "#56b4e9", v: "#009e73", par: "#f0e442", cross: "#ff7a00", ink: "#888888" };

function Arrow3({ to, color, width = 4 }: { to: V3; color: string; width?: number }) {
  const l = len(to);
  const dir = useMemo(() => new THREE.Vector3(...T(to)).normalize(), [to]);
  const quat = useMemo(() => new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir), [dir]);
  if (l < 1e-3) return null;
  const head = Math.min(0.35, l * 0.4);
  const shaft: V3 = [to[0] * (1 - head / l), to[1] * (1 - head / l), to[2] * (1 - head / l)];
  const hp = T(shaft).map((x, i) => x + dir.getComponent(i) * head * 0.5) as [number, number, number];
  return (
    <>
      <Line points={[[0, 0, 0], T(shaft)]} color={color} lineWidth={width} />
      <mesh position={hp} quaternion={quat}>
        <coneGeometry args={[0.13, head, 20]} />
        <meshBasicMaterial color={color} />
      </mesh>
    </>
  );
}

type Hl = { u: boolean; v: boolean; par: boolean; cross: boolean };
function CrossScene({ u, v, w, hl }: { u: V3; v: V3; w: V3; hl: Hl }) {
  const shape = useMemo(() => {
    const g = new THREE.BufferGeometry();
    const s = u.map((x, i) => x + v[i]) as V3;
    const pts = [[0, 0, 0], T(u), T(s), [0, 0, 0], T(s), T(v)].flat();
    g.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
    return g;
  }, [u, v]);
  const s = u.map((x, i) => x + v[i]) as V3;
  return (
    <>
      <gridHelper args={[8, 8, "#444444", "#2a2a2a"]} />
      <mesh geometry={shape}>
        <meshBasicMaterial color={HEX.par} transparent opacity={hl.par ? 0.55 : 0.28} side={THREE.DoubleSide} />
      </mesh>
      <Line points={[T(u), T(s), T(v)]} color={HEX.par} lineWidth={hl.par ? 3 : 1.5} dashed dashSize={0.15} gapSize={0.1} />
      <Arrow3 to={u} color={HEX.u} width={hl.u ? 8 : 4} />
      <Arrow3 to={v} color={HEX.v} width={hl.v ? 8 : 4} />
      <Arrow3 to={w} color={HEX.cross} width={hl.cross ? 9 : 5} />
    </>
  );
}

function CrossView({ lenU = 3, lenV = 2, angle = 60, title, task }: DotCrossProps) {
  const [a, setA] = useState(lenU);
  const [b, setB] = useState(lenV);
  const [ang, setAng] = useState(angle);
  // view visuals render client-only, so WebGL can be probed during the first render
  const [gl] = useState<boolean | null>(() => (typeof window === "undefined" ? null : supportsWebGL()));
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const L = { u: useLink("u"), v: useLink("v"), proj: useLink("proj"), theta: useLink("theta"), cross: useLink("cross") };
  const u: V3 = [a, 0, 0];
  const v: V3 = [b * Math.cos(ang * D), b * Math.sin(ang * D), 0];
  // scale the cross arrow down so it fits (true length shown in the readout)
  const wTrue = cross(u, v);
  const SC = 0.4;
  const w: V3 = [0, 0, wTrue[2] * SC];
  const area = Math.abs(wTrue[2]);
  const done = useTask(task, task?.on === "angle" ? ang : task?.on === "z" ? wTrue[2] : area);
  const say = (na: number, nb: number, nang: number) => {
    const z = na * nb * Math.sin(nang * D);
    announce(`Area ${fmt(Math.abs(z))}. u×v points ${Math.abs(z) < 1e-9 ? "nowhere: zero vector" : z > 0 ? "up" : "down"}.`);
  };

  // 2D fallback (top view): parallelogram + ⊙/⊗ for out of / into the page
  const S = 40, ox = 140, oy = 220;
  const P = (p: V3) => `${ox + S * p[0]},${oy - S * p[1]}`;
  const sum: V3 = [u[0] + v[0], u[1] + v[1], 0];

  return (
    <Frame
      title={title ?? "Cross product: an arrow as big as the area"}
      desc={`|u| = ${fmt(a)}, |v| = ${fmt(b)}, angle ${ang}°. Parallelogram area ${fmt(area)}; u×v points ${Math.abs(wTrue[2]) < 1e-9 ? "nowhere (zero vector)" : wTrue[2] > 0 ? "up" : "down"}.`}
      controls={
        <>
          <Slider label="|u|" value={a} min={0.5} max={4} step={0.5} onChange={(x) => { setA(x); say(x, b, ang); }} format={(x) => fmt(x)} color={C(1)} />
          <Slider label="|v|" value={b} min={0.5} max={4} step={0.5} onChange={(x) => { setB(x); say(a, x, ang); }} format={(x) => fmt(x)} color={C(2)} />
          <Slider label="θ" value={ang} min={0} max={360} step={5} onChange={(x) => { setAng(x); say(a, b, x); }} format={(x) => `${x}°`} color={C(4)} />
          <p className="font-mono text-sm tabular-nums">
            <span style={{ color: C(5) }} className={L.cross.on ? "underline" : ""} {...L.cross.props}>|u×v|</span> ={" "}
            <span style={{ color: C(1) }} className={L.u.on ? "underline" : ""} {...L.u.props}>{fmt(a)}</span>·
            <span style={{ color: C(2) }} className={L.v.on ? "underline" : ""} {...L.v.props}>{fmt(b)}</span>·sin{" "}
            <span style={{ color: C(4) }} className={L.theta.on ? "underline" : ""} {...L.theta.props}>{ang}°</span> ={" "}
            <span style={{ color: C(3) }} className={L.proj.on ? "underline" : ""} {...L.proj.props}>area {fmt(area)}</span>{" "}
            <span className="text-muted">{Math.abs(wTrue[2]) < 1e-9 ? "(flat: zero vector)" : wTrue[2] > 0 ? "(points up)" : "(points down)"}</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {gl ? (
        <div className="h-72 w-full overflow-hidden rounded-xl bg-black sm:h-96">
          <Canvas camera={{ position: [5.2, 4.4, 6.4], fov: 42 }} dpr={[1, 2]} aria-hidden>
            <OrbitControls target={[1, 0.6, -0.6]} enableZoom={false} enablePan={false} autoRotate={!reduced} autoRotateSpeed={0.6} />
            <CrossScene u={u} v={v} w={w} hl={{ u: L.u.on, v: L.v.on, par: L.proj.on, cross: L.cross.on }} />
          </Canvas>
        </div>
      ) : gl === false ? (
        <svg viewBox="0 0 600 300" className="w-full select-none">
          <path d={`M${P([0, 0, 0])} L${P(u)} L${P(sum)} L${P(v)} Z`} fill={C(3)} fillOpacity={0.2} stroke={C(3)} {...L.proj.props} />
          <g {...L.u.props}><Arrow from={[ox, oy]} to={[ox + S * u[0], oy - S * u[1]]} color={C(1)} /></g>
          <g {...L.v.props}><Arrow from={[ox, oy]} to={[ox + S * v[0], oy - S * v[1]]} color={C(2)} /></g>
          <g transform="translate(480 150)" {...L.cross.props}>
            <circle r={26} fill="none" stroke={C(5)} strokeWidth={3} />
            {wTrue[2] > 1e-9 ? <circle r={6} fill={C(5)} /> : wTrue[2] < -1e-9 ? <path d="M-16,-16 L16,16 M16,-16 L-16,16" stroke={C(5)} strokeWidth={3} /> : null}
            <text y={48} textAnchor="middle" fontSize={22} fill={C(5)} className="font-mono">{wTrue[2] > 1e-9 ? "out of the page" : wTrue[2] < -1e-9 ? "into the page" : "zero"}</text>
          </g>
        </svg>
      ) : (
        <div className="h-72 w-full rounded-xl bg-black sm:h-96" />
      )}
      <p className="mt-2 text-xs text-muted">
        <span style={{ color: C(1) }}>■ u</span> <span style={{ color: C(2) }}>■ v</span> <span style={{ color: C(3) }}>■ parallelogram</span> <span style={{ color: C(5) }}>■ u×v</span> (drawn at {SC}× length)
      </p>
    </Frame>
  );
}

export const demo: DotCrossProps = { mode: "dot" };
