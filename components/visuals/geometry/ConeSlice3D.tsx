"use client";
// @visual view
// @height 640
import { useMemo, useState, useSyncExternalStore } from "react";
import { Canvas } from "@react-three/fiber";
import { Line, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { Button, Frame, PlayButton, Slider, fmt } from "../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { coneSection, conicEccentricity, conicType, type ConicType, type V2, type V3 } from "@/lib/math/geometry";

export type ConeSlice3DProps = {
  tilt?: number;
  height?: number;
  alpha?: number;
  title?: string;
  task?: TaskSpec & { on?: "tilt" | "e" | "height" };
};

const H = 2.2; // half-height of the double cone
const NAMES: Record<ConicType, string> = { circle: "circle", ellipse: "ellipse", parabola: "parabola", hyperbola: "hyperbola" };

let glCache: boolean | undefined;
function supportsWebGL() {
  if (glCache === undefined)
    try {
      const c = document.createElement("canvas");
      glCache = !!(c.getContext("webgl2") || c.getContext("webgl"));
    } catch {
      glCache = false;
    }
  return glCache;
}
const noSubscribe = () => () => {};

// math (x, y, z) with z = cone axis → three.js (x, z, −y)
const to3 = ([x, y, z]: V3): [number, number, number] => [x, z, -y];

function Scene({ alpha, tilt, z0, curves, spin }: { alpha: number; tilt: number; z0: number; curves: V3[][]; spin: boolean }) {
  const k = Math.tan((alpha * Math.PI) / 180);
  const b = (tilt * Math.PI) / 180;
  const coneMat = useMemo(() => new THREE.MeshBasicMaterial({ color: "#9a9a9a", transparent: true, opacity: 0.16, side: THREE.DoubleSide, depthWrite: false }), []);
  const wire = useMemo(() => new THREE.MeshBasicMaterial({ color: "#5a5a5a", wireframe: true, transparent: true, opacity: 0.35 }), []);
  return (
    <>
      <OrbitControls enableZoom={false} enablePan={false} autoRotate={spin} autoRotateSpeed={0.8} />
      {[1, -1].map((s) => (
        <group key={s} position={[0, (s * H) / 2, 0]} rotation={[s === 1 ? Math.PI : 0, 0, 0]}>
          <mesh material={coneMat}>
            <coneGeometry args={[H * k, H, 48, 1, true]} />
          </mesh>
          <mesh material={wire}>
            <coneGeometry args={[H * k, H, 24, 4, true]} />
          </mesh>
        </group>
      ))}
      <Line points={[[0, -H - 0.3, 0], [0, H + 0.3, 0]]} color="#666666" lineWidth={1} dashed dashSize={0.1} gapSize={0.08} />
      {/* cutting plane: spanned by x and (0, sin β, −cos β) in three.js coordinates */}
      <mesh position={[0, z0, 0]} rotation={[b - Math.PI / 2, 0, 0]}>
        <planeGeometry args={[4.6, Math.min(7, 4.6 / Math.cos(b))]} />
        <meshBasicMaterial color="#56b4e9" transparent opacity={0.22} side={THREE.DoubleSide} depthWrite={false} />
      </mesh>
      {curves.map((c, i) => (
        <Line key={i} points={c.map(to3)} color="#ff7a00" lineWidth={4} />
      ))}
    </>
  );
}

/**
 * A double cone (half-angle `alpha`, default 30°) cut by a plane through height `height` on the
 * axis, tilted `tilt` degrees from horizontal (0–85). Tilt 0 gives a circle, less than 90° − α an
 * ellipse, exactly 90° − α a parabola (plane parallel to the side), more a hyperbola (both
 * cones are cut). Shows the 3D scene (drag to orbit; 2D-only if WebGL is missing), a side view and
 * the flat curve in the plane with its eccentricity e = sin(tilt)/cos(α).
 * Task `on`: "tilt", "e", "height". Links: plane (slot 1), cone (slot 3), curve (slot 5).
 */
export function ConeSlice3D({ tilt: t0 = 20, height: h0 = 0.9, alpha = 30, title = "Slice a cone", task }: ConeSlice3DProps) {
  const gl = useSyncExternalStore(noSubscribe, supportsWebGL, () => null);
  const [tilt, setTilt] = useState(t0);
  const [z0, setZ0] = useState(h0);
  const [spin, setSpin] = useState(true);
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const L = { plane: useLink("plane"), cone: useLink("cone"), curve: useLink("curve") };

  const crit = 90 - alpha;
  const type = conicType(alpha, tilt);
  const e = conicEccentricity(alpha, tilt);
  const { curves3, curves2 } = useMemo(() => coneSection(alpha, tilt, z0, H, 480), [alpha, tilt, z0]);
  const value = { tilt, e, height: z0 }[task?.on ?? "tilt"];
  const done = useTask(task, value);

  const setT = (v: number) => {
    setTilt(v);
    const ty = conicType(alpha, v);
    if (ty !== type) announce(`Tilt ${v}°: the cut is a ${NAMES[ty]}.`);
  };
  const preset = (ty: ConicType) => {
    const v = ty === "circle" ? 0 : ty === "ellipse" ? Math.round(crit / 2) : ty === "parabola" ? crit : Math.min(85, crit + 18);
    setTilt(v);
    announce(`Tilt ${v}°: a ${NAMES[ty]}. Eccentricity ${fmt(conicEccentricity(alpha, v), 2)}.`);
  };

  // ---- side view (y horizontal, z vertical) ----
  const SV = 52;
  const sv = (y: number, z: number) => [80 + y * SV, 120 - z * SV] as const;
  const k = Math.tan((alpha * Math.PI) / 180);
  const tb = Math.tan((tilt * Math.PI) / 180);
  const planeEnds = [-1.5, 1.5].map((y) => sv(y, z0 + y * tb));

  // ---- the flat conic (u, v) ----
  const bounds = curves2.flat();
  const ext = Math.max(1, ...bounds.map(([u, v]) => Math.max(Math.abs(u), Math.abs(v))));
  const CS = 100 / ext;
  const cp = ([u, v]: V2) => `${(130 + u * CS).toFixed(1)},${(120 - v * CS).toFixed(1)}`;
  const curveW = L.curve.on ? 5 : 3;

  return (
    <Frame
      title={title}
      desc={`Cone half-angle ${alpha}°, plane tilted ${tilt}° at height ${fmt(z0)}. The cut is a ${NAMES[type]}, eccentricity ${fmt(e, 2)}.`}
      controls={
        <>
          <Slider label="tilt" value={tilt} min={0} max={85} onChange={setT} color="var(--link-1)" format={(v) => `${v}°`} />
          <Slider label="height" value={z0} min={0.2} max={1.5} step={0.05} onChange={setZ0} format={(v) => fmt(v)} />
          <div className="flex flex-wrap gap-2" role="group" aria-label="Jump to a conic">
            {(["circle", "ellipse", "parabola", "hyperbola"] as ConicType[]).map((ty) => (
              <Button key={ty} pressed={type === ty} onClick={() => preset(ty)}>{NAMES[ty]}</Button>
            ))}
          </div>
          {gl && <PlayButton playing={spin && !reduced} onToggle={() => setSpin((s) => !s)} />}
          <p className="font-mono text-sm tabular-nums">
            <span style={{ color: "var(--link-5)" }}>{NAMES[type]}</span> · e = sin {tilt}° / cos {alpha}° = {fmt(e, 3)}
            <span className="text-muted"> · parabola at {crit}°</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {gl && (
        <div className="mb-3 h-64 w-full overflow-hidden rounded-xl bg-black sm:h-80">
          <Canvas camera={{ position: [5.2, 2.6, 5.2], fov: 42 }} dpr={[1, 2]} aria-hidden>
            <Scene alpha={alpha} tilt={tilt} z0={z0} curves={curves3} spin={spin && !reduced} />
          </Canvas>
        </div>
      )}
      <div className="grid grid-cols-[2fr_3fr] items-center gap-2 sm:gap-3">
        <svg viewBox="0 0 160 240" className="mx-auto w-full max-w-[200px]" role="img" aria-label="Side view: two cone edges crossing at the tip, and the cutting plane as a line">
          <rect x={0} y={0} width={160} height={240} rx={10} fill="var(--surface-2)" />
          <g {...L.cone.props}>
            {[1, -1].map((s) => {
              const p0 = sv(-s * k * H, -H);
              const p1 = sv(s * k * H, H);
              return <line key={s} x1={p0[0]} y1={p0[1]} x2={p1[0]} y2={p1[1]} stroke="var(--link-3)" strokeWidth={L.cone.on ? 4 : 2} />;
            })}
          </g>
          <g {...L.plane.props}>
            <line x1={planeEnds[0][0]} y1={planeEnds[0][1]} x2={planeEnds[1][0]} y2={planeEnds[1][1]} stroke="var(--link-1)" strokeWidth={L.plane.on ? 5 : 3} />
          </g>
          <circle cx={80} cy={120} r={2.5} fill="var(--ink)" />
          <text x={8} y={232} fontSize={10} fill="var(--muted)">side view</text>
        </svg>
        <svg viewBox="0 0 260 240" className="w-full" role="img" aria-label={`The cut, laid flat: a ${NAMES[type]}`}>
          <rect x={0} y={0} width={260} height={240} rx={10} fill="var(--surface-2)" />
          <line x1={10} y1={120} x2={250} y2={120} stroke="var(--line)" />
          <line x1={130} y1={10} x2={130} y2={230} stroke="var(--line)" />
          <g {...L.curve.props}>
            {curves2.map((c, i) => (
              <polyline key={i} points={c.map(cp).join(" ")} fill="none" stroke="var(--link-5)" strokeWidth={curveW} strokeLinejoin="round" />
            ))}
          </g>
          {curves2.length === 0 && <circle cx={130} cy={120} r={3} fill="var(--link-5)" />}
          <text x={10} y={22} fontSize={13} fill="var(--link-5)">{NAMES[type]}</text>
          <text x={10} y={232} fontSize={10} fill="var(--muted)">the cut, laid flat</text>
        </svg>
      </div>
    </Frame>
  );
}

export const demo: ConeSlice3DProps = { tilt: 20 };
