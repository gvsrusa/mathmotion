"use client";
// @visual view
// @height 680
import { useEffect, useMemo, useState } from "react";
import { Canvas } from "@react-three/fiber";
import { Line, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { Button, Frame, Slider, fmt } from "../shared";
import { HEX, useCoarsePointer, useWebGL } from "../multivar/common";
import { Arrow3, facePath, proj, useOrbit, type Cam } from "./proj";
import { surface, surfaceCurvature, type SurfaceName, type V3 } from "@/lib/math/diffgeo";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

const ALL: SurfaceName[] = ["sphere", "cylinder", "saddle", "torus", "helicoid", "catenoid"];

export type ParametricSurface3DProps = {
  title?: string;
  /** Starting surface: sphere | cylinder | saddle | torus | helicoid | catenoid | plane | paraboloid. */
  preset?: SurfaceName;
  /** Surface buttons: true = the six main presets, false = none, or a list. */
  presets?: boolean | SurfaceName[];
  /** Size a (sphere radius R, cylinder radius, saddle z = (x² − y²)/(2a), …). */
  size?: number;
  /** Show the size slider (default true). */
  sizeSlider?: boolean;
  /** Colour by "gauss" (K: red +, blue −, grey 0; default), "mean" (H) or "none". */
  color?: "gauss" | "mean" | "none";
  /** Draw unit normals on a grid of points (default false). */
  normals?: boolean;
  /** Probe point with tangent plane, normal and K, H, k₁, k₂ readouts; (u, v) sliders (default true). */
  probe?: boolean;
  /** Initial probe (u, v) as fractions 0–1 of the parameter ranges. */
  at?: [number, number];
  /** Force the SVG renderer (also the automatic no-WebGL fallback). */
  flat?: boolean;
  /** on: "K" | "H" | "k1" | "k2" (at the probe) | "size" | "u" | "v" (fractions 0–1). */
  task?: TaskSpec & { on?: "K" | "H" | "k1" | "k2" | "size" | "u" | "v" };
};

const RED: [number, number, number] = [0.92, 0.22, 0.2];
const BLUE: [number, number, number] = [0.2, 0.5, 0.98];
const GREY: [number, number, number] = [0.6, 0.6, 0.6];
/** Diverging colour for a curvature value: + red, − blue, 0 grey. */
function curvColor(k: number, scale: number): [number, number, number] {
  const t = Math.tanh((2 * (Number.isFinite(k) ? k : 0)) / (scale || 1));
  const c = t >= 0 ? RED : BLUE;
  const s = Math.abs(t);
  return [GREY[0] + (c[0] - GREY[0]) * s, GREY[1] + (c[1] - GREY[1]) * s, GREY[2] + (c[2] - GREY[2]) * s];
}
const rgb = (c: [number, number, number]) => `rgb(${Math.round(c[0] * 255)},${Math.round(c[1] * 255)},${Math.round(c[2] * 255)})`;

type Mesh = { n: number; pos: V3[]; nor: V3[]; K: number[]; H: number[]; scale: number; fit: number; centre: V3 };
function buildMesh(name: SurfaceName, a: number, n: number, mode: "gauss" | "mean" | "none"): Mesh {
  const S = surface(name, a);
  const pos: V3[] = [], nor: V3[] = [], K: number[] = [], H: number[] = [];
  for (let j = 0; j <= n; j++)
    for (let i = 0; i <= n; i++) {
      const u = S.u[0] + ((S.u[1] - S.u[0]) * i) / n;
      const v = S.v[0] + ((S.v[1] - S.v[0]) * j) / n;
      const c = surfaceCurvature(S.X, u, v);
      pos.push(c.p);
      nor.push(c.n);
      K.push(c.K);
      H.push(c.H);
    }
  const vals = (mode === "mean" ? H : K).map(Math.abs).filter(Number.isFinite).sort((x, y) => x - y);
  const scale = Math.max(1e-6, vals[Math.floor(vals.length * 0.9)] ?? 1) * 0.9;
  const lo: V3 = [Infinity, Infinity, Infinity], hi: V3 = [-Infinity, -Infinity, -Infinity];
  for (const p of pos) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], p[k]); hi[k] = Math.max(hi[k], p[k]); }
  const centre: V3 = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
  const ext = Math.max(...pos.map((p) => Math.hypot(p[0] - centre[0], p[1] - centre[1], p[2] - centre[2])));
  // normalise to the frame, but let the size slider still visibly grow/shrink the surface
  return { n, pos, nor, K, H, scale, fit: (2.2 / (ext || 1)) * (0.75 + 0.15 * Math.min(2, a)), centre };
}

/**
 * Parametric surfaces X(u, v) coloured by Gaussian curvature K = (LN − M²)/(EG − F²): red where
 * K > 0 (bowl-like, like a sphere), blue where K < 0 (saddle-like), grey where K = 0 (bendable from
 * flat paper). Optional mean-curvature colouring, unit normals, and a probe point showing its tangent
 * plane, normal n and readouts K, H, k₁, k₂ (computed from the fundamental forms in
 * lib/math/diffgeo.ts). react-three-fiber with orbit; SVG painter's-algorithm fallback without WebGL.
 * Links: "K" (slot 5 accent, K readout & probe), "n" (slot 3 yellow, normal), "plane" (slot 1 blue,
 * tangent plane), "k1" (slot 2 green) and "k2" (slot 4 pink) principal curvature readouts.
 */
export function ParametricSurface3D({
  title = "Surfaces and their curvature",
  preset = "sphere",
  presets = true,
  size = 1,
  sizeSlider = true,
  color = "gauss",
  normals = false,
  probe = true,
  at = [0.35, 0.3],
  flat = false,
  task,
}: ParametricSurface3DProps) {
  const gl = useWebGL();
  const coarse = useCoarsePointer();
  const announce = useAnnounce();
  const [name, setName] = useState<SurfaceName>(preset);
  const [a, setA] = useState(size);
  const [uf, setU] = useState(at[0]);
  const [vf, setV] = useState(at[1]);
  const [showN, setShowN] = useState(normals);
  const [rotate, setRotate] = useState(false);
  const mesh = useMemo(() => buildMesh(name, a, gl && !flat ? 48 : 22, color), [name, a, gl, flat, color]);
  const S = useMemo(() => surface(name, a), [name, a]);
  const u = S.u[0] + (S.u[1] - S.u[0]) * uf, v = S.v[0] + (S.v[1] - S.v[0]) * vf;
  const c = surfaceCurvature(S.X, u, v);
  const kL = useLink("K"), k1L = useLink("k1"), k2L = useLink("k2");
  const value = task?.on === "H" ? c.H : task?.on === "k1" ? c.k1 : task?.on === "k2" ? c.k2 : task?.on === "size" ? a : task?.on === "u" ? uf : task?.on === "v" ? vf : c.K;
  const done = useTask(task, value);
  const sign = Math.abs(c.K) < 1e-3 ? "zero (flat-ish: bendable from paper)" : c.K > 0 ? "positive (bowl-like)" : "negative (saddle-like)";
  const desc = `${S.label}, size ${fmt(a)}. Gaussian curvature at the probe is ${fmt(c.K, 3)}: ${sign}. Mean curvature ${fmt(c.H, 3)}.`;
  const list = presets === true ? ALL : presets === false ? [] : presets;
  const use3D = gl === true && !flat;

  return (
    <Frame
      title={title}
      desc={desc}
      controls={
        <>
          {list.length > 1 && (
            <div className="flex flex-wrap gap-2" role="group" aria-label="Surface">
              {list.map((n) => (
                <Button key={n} pressed={n === name} onClick={() => { setName(n); announce(`${surface(n, a).label}`); }}>
                  {surface(n, 1).label}
                </Button>
              ))}
            </div>
          )}
          {sizeSlider && <Slider label="size" value={a} min={0.5} max={2} step={0.05} onChange={setA} />}
          {probe && (
            <>
              <Slider label="u" value={uf} min={0} max={1} step={0.01} onChange={setU} format={(x) => fmt(x)} />
              <Slider label="v" value={vf} min={0} max={1} step={0.01} onChange={setV} format={(x) => fmt(x)} />
            </>
          )}
          <Button pressed={showN} onClick={() => setShowN((x) => !x)}>Normals</Button>
          {use3D && coarse && <Button pressed={rotate} onClick={() => setRotate((r) => !r)}>✋ Rotate</Button>}
          {probe && (
            <p className="w-full font-mono text-sm" aria-live="polite">
              <span style={{ color: "var(--accent)" }} {...(kL.props as React.HTMLAttributes<HTMLSpanElement>)}>K = {fmt(c.K, 3)}</span>
              <span className="text-muted"> = </span>
              <span style={{ color: "var(--link-2)" }} {...(k1L.props as React.HTMLAttributes<HTMLSpanElement>)}>k₁ {fmt(c.k1, 3)}</span>
              <span className="text-muted"> × </span>
              <span style={{ color: "var(--link-4)" }} {...(k2L.props as React.HTMLAttributes<HTMLSpanElement>)}>k₂ {fmt(c.k2, 3)}</span>
              <span className="text-muted"> · H = {fmt(c.H, 3)}</span>
            </p>
          )}
          <p className="flex w-full flex-wrap items-center gap-3 text-xs text-muted">
            <span><span className="mr-1 inline-block h-3 w-3 rounded-sm align-middle" style={{ background: rgb(RED) }} />{color === "mean" ? "H > 0" : "K > 0 (bowl)"}</span>
            <span><span className="mr-1 inline-block h-3 w-3 rounded-sm align-middle" style={{ background: rgb(GREY) }} />0 (flat / bendable)</span>
            <span><span className="mr-1 inline-block h-3 w-3 rounded-sm align-middle" style={{ background: rgb(BLUE) }} />{color === "mean" ? "H < 0" : "K < 0 (saddle)"}</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {use3D ? (
        <div className="h-72 w-full overflow-hidden rounded-xl bg-black sm:h-96">
          <Canvas camera={{ position: [4.2, 3.2, 4.6], fov: 40 }} dpr={[1, 2]} aria-hidden>
            <Scene mesh={mesh} color={color} probe={probe ? c : null} showN={showN} on={{ K: kL.on }} />
            {(!coarse || rotate) && <OrbitControls makeDefault enableZoom={false} enablePan={false} />}
          </Canvas>
        </div>
      ) : (
        gl !== null || flat ? <FlatSurface mesh={mesh} color={color} probe={probe ? c : null} showN={showN} label={desc} /> : <div className="h-72 sm:h-96" />
      )}
    </Frame>
  );
}

// three.js: math z-up → three y-up
const T3 = (m: Mesh, p: V3): [number, number, number] => [(p[0] - m.centre[0]) * m.fit, (p[2] - m.centre[2]) * m.fit, -(p[1] - m.centre[1]) * m.fit];
const D3 = (p: V3): [number, number, number] => [p[0], p[2], -p[1]];

type Probe = ReturnType<typeof surfaceCurvature>;
function Scene({ mesh, color, probe, showN, on }: { mesh: Mesh; color: "gauss" | "mean" | "none"; probe: Probe | null; showN: boolean; on: { K: boolean } }) {
  const nL = useLink("n");
  const geo = useMemo(() => {
    const { n } = mesh;
    const pos = new Float32Array((n + 1) * (n + 1) * 3), col = new Float32Array((n + 1) * (n + 1) * 3);
    mesh.pos.forEach((p, k) => {
      pos.set(T3(mesh, p), k * 3);
      const cc = color === "none" ? GREY : curvColor(color === "mean" ? mesh.H[k] : mesh.K[k], mesh.scale);
      col.set(cc, k * 3);
    });
    const idx: number[] = [];
    for (let j = 0; j < n; j++)
      for (let i = 0; i < n; i++) {
        const a = j * (n + 1) + i, b = a + 1, c = a + n + 1, d = c + 1;
        idx.push(a, b, c, b, d, c);
      }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("color", new THREE.BufferAttribute(col, 3));
    g.setIndex(idx);
    g.computeVertexNormals();
    const lines: number[] = [];
    const every = Math.max(1, Math.round(n / 12));
    for (let j = 0; j <= n; j += every) for (let i = 0; i < n; i++) lines.push(...pos.slice((j * (n + 1) + i) * 3, (j * (n + 1) + i) * 3 + 6));
    for (let i = 0; i <= n; i += every) for (let j = 0; j < n; j++) lines.push(...pos.slice((j * (n + 1) + i) * 3, (j * (n + 1) + i) * 3 + 3), ...pos.slice(((j + 1) * (n + 1) + i) * 3, ((j + 1) * (n + 1) + i) * 3 + 3));
    const lg = new THREE.BufferGeometry();
    lg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(lines), 3));
    const nl: number[] = [];
    const step = Math.max(1, Math.round(n / 8));
    for (let j = 0; j <= n; j += step)
      for (let i = 0; i <= n; i += step) {
        const k = j * (n + 1) + i, p = T3(mesh, mesh.pos[k]), d = D3(mesh.nor[k]);
        nl.push(...p, p[0] + d[0] * 0.35, p[1] + d[1] * 0.35, p[2] + d[2] * 0.35);
      }
    const ng = new THREE.BufferGeometry();
    ng.setAttribute("position", new THREE.BufferAttribute(new Float32Array(nl), 3));
    return { g, lg, ng };
  }, [mesh, color]);
  useEffect(() => () => { geo.g.dispose(); geo.lg.dispose(); geo.ng.dispose(); }, [geo]);

  let probeEls = null;
  if (probe) {
    const P = T3(mesh, probe.p), N = D3(probe.n);
    // tangent plane square spanned by two unit tangents
    const t1n = new THREE.Vector3(...N).cross(new THREE.Vector3(0, 1, 0));
    if (t1n.length() < 0.1) t1n.set(1, 0, 0);
    t1n.normalize();
    const t2n = new THREE.Vector3(...N).cross(t1n).normalize();
    const s = 0.55;
    const corner = (a: number, b: number): [number, number, number] => [P[0] + (t1n.x * a + t2n.x * b) * s, P[1] + (t1n.y * a + t2n.y * b) * s, P[2] + (t1n.z * a + t2n.z * b) * s];
    const quad = new Float32Array([...corner(-1, -1), ...corner(1, -1), ...corner(1, 1), ...corner(-1, -1), ...corner(1, 1), ...corner(-1, 1)]);
    probeEls = (
      <>
        <mesh position={P}>
          <sphereGeometry args={[on.K ? 0.1 : 0.07, 20, 20]} />
          <meshBasicMaterial color={HEX[5]} />
        </mesh>
        <mesh>
          <bufferGeometry>
            <bufferAttribute attach="attributes-position" args={[quad, 3]} />
          </bufferGeometry>
          <meshBasicMaterial color={HEX[1]} transparent opacity={0.28} side={THREE.DoubleSide} depthWrite={false} />
        </mesh>
        <Line points={[corner(-1, -1), corner(1, -1), corner(1, 1), corner(-1, 1), corner(-1, -1)]} color={HEX[1]} lineWidth={1.5} />
        <Line points={[P, [P[0] + N[0] * 0.8, P[1] + N[1] * 0.8, P[2] + N[2] * 0.8]]} color={HEX[3]} lineWidth={nL.on ? 6 : 3.5} />
      </>
    );
  }
  return (
    <>
      <ambientLight intensity={0.55} />
      <directionalLight position={[3, 6, 4]} intensity={1.7} />
      <directionalLight position={[-4, -2, -3]} intensity={0.5} />
      <mesh geometry={geo.g}>
        <meshStandardMaterial vertexColors side={THREE.DoubleSide} roughness={0.8} metalness={0} />
      </mesh>
      <lineSegments geometry={geo.lg}>
        <lineBasicMaterial color="#000000" transparent opacity={0.3} />
      </lineSegments>
      {showN && (
        <lineSegments geometry={geo.ng}>
          <lineBasicMaterial color={HEX[3]} />
        </lineSegments>
      )}
      {probeEls}
    </>
  );
}

/** SVG fallback: depth-sorted quads under an orthographic orbit camera. */
function FlatSurface({ mesh, color, probe, showN, label }: { mesh: Mesh; color: "gauss" | "mean" | "none"; probe: Probe | null; showN: boolean; label: string }) {
  const orbit = useOrbit(-0.7, 0.5, label);
  const cam: Cam = { yaw: orbit.yaw, pitch: orbit.pitch, s: 62, cx: 200, cy: 165 };
  const W = (p: V3): V3 => [(p[0] - mesh.centre[0]) * mesh.fit, (p[1] - mesh.centre[1]) * mesh.fit, (p[2] - mesh.centre[2]) * mesh.fit];
  const { n } = mesh;
  const faces: { d: string; z: number; fill: string }[] = [];
  for (let j = 0; j < n; j++)
    for (let i = 0; i < n; i++) {
      const ks = [j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i];
      const pts = ks.map((k) => W(mesh.pos[k]));
      const z = pts.reduce((s, p) => s + proj(cam, p)[2], 0) / 4;
      const kv = ks.reduce((s, k) => s + (color === "mean" ? mesh.H[k] : mesh.K[k]), 0) / 4;
      faces.push({ d: facePath(cam, pts), z, fill: rgb(color === "none" ? GREY : curvColor(kv, mesh.scale)) });
    }
  faces.sort((x, y) => x.z - y.z);
  const P = probe ? W(probe.p) : null;
  return (
    <svg viewBox="0 0 400 330" className="mx-auto block w-full max-w-xl cursor-grab select-none outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]" {...orbit.bind}>
      {faces.map((f, i) => (
        <path key={i} d={f.d} fill={f.fill} fillOpacity={0.92} stroke="var(--surface)" strokeOpacity={0.35} strokeWidth={0.6} />
      ))}
      {showN &&
        mesh.pos.map((p, k) => (k % 5 === 0 ? <Arrow3 key={k} c={cam} from={W(p)} to={W([p[0] + mesh.nor[k][0] * 0.3 / mesh.fit, p[1] + mesh.nor[k][1] * 0.3 / mesh.fit, p[2] + mesh.nor[k][2] * 0.3 / mesh.fit])} color="var(--link-3)" width={1.5} /> : null))}
      {P && probe && (
        <>
          <Arrow3 c={cam} from={P} to={[P[0] + probe.n[0] * 0.8, P[1] + probe.n[1] * 0.8, P[2] + probe.n[2] * 0.8]} color="var(--link-3)" label="n" link="n" />
          <circle cx={proj(cam, P)[0]} cy={proj(cam, P)[1]} r={5.5} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} />
        </>
      )}
    </svg>
  );
}

export const demo: ParametricSurface3DProps = { preset: "torus", normals: false };
