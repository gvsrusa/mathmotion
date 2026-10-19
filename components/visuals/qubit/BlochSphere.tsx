"use client";
// @visual view
// @height 640
import { useEffect, useMemo, useRef, useState } from "react";
import { Canvas } from "@react-three/fiber";
import { Line, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { Button, Frame, Slider, fmt, useRaf } from "../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { GATE_ROTATION, entropyBits, rhoEigen, rotateVec, type GateName, type V3 } from "@/lib/math/qubit";
import { mulberry32 } from "@/lib/math/probability";

const C = (n: number) => `var(--link-${n})`;
const D = Math.PI / 180;
const HEX = { 1: "#56b4e9", 2: "#009e73", 3: "#f0e442", 4: "#cc79a7", 5: "#ff7a00", grid: "#5a5a5a", axis: "#9a9a9a" };
const ALL: GateName[] = ["X", "Y", "Z", "H", "S", "T"];
const GATE_TURN: Record<GateName, string> = {
  X: "half turn about x",
  Y: "half turn about y",
  Z: "half turn about z",
  H: "half turn about the x–z diagonal",
  S: "quarter turn about z",
  T: "eighth turn about z",
};

export type BlochSphereProps = {
  /** Initial polar angle θ and azimuth φ in degrees (default 0, 0 = |0⟩). */
  theta?: number;
  phi?: number;
  /** Mixed-state mode: the arrow may shrink inside the Bloch ball; shows ρ, purity, eigenvalues, entropy. */
  mixed?: boolean;
  /** Initial Bloch-vector length (mixed mode only, 0–1; default 1). */
  r?: number;
  /** Which gate buttons to show (default all of X Y Z H S T). Use [] to hide them. */
  gates?: GateName[];
  /** Show measurement buttons and the probability bars (default true). */
  measure?: boolean;
  /** Show the θ and φ sliders (default true). false = gates only (e.g. "use only the gate buttons" tasks). */
  sliders?: boolean;
  title?: string;
  /**
   * on: "p0" (probability of measuring 0), "x" | "y" | "z" (Bloch components), "theta" (degrees),
   * "purity" (tr ρ²), "r" (Bloch length), "gates" (number of gates pressed). Default "p0".
   */
  task?: TaskSpec & { on?: "p0" | "x" | "y" | "z" | "theta" | "purity" | "r" | "gates" };
};

type Anim = { from: V3; to: V3; axis?: V3; angle?: number; t: number };
const ease = (t: number) => (t < 0.5 ? 2 * t * t : 1 - 2 * (1 - t) * (1 - t));
const pathAt = (a: Anim, t: number): V3 =>
  a.axis ? rotateVec(a.from, a.axis, (a.angle ?? 0) * t) : (a.from.map((x, i) => x + (a.to[i] - x) * t) as V3);
const fromAngles = (th: number, ph: number, l: number): V3 => [l * Math.sin(th * D) * Math.cos(ph * D), l * Math.sin(th * D) * Math.sin(ph * D), l * Math.cos(th * D)];
function toAngles(r: V3, keepPh: number) {
  const l = Math.hypot(...r);
  if (l < 1e-9) return { th: 0, ph: keepPh, len: 0 };
  const th = Math.acos(Math.max(-1, Math.min(1, r[2] / l))) / D;
  const flat = Math.hypot(r[0], r[1]) < 1e-9 * Math.max(1, l);
  const ph = flat ? keepPh : ((Math.atan2(r[1], r[0]) / D) % 360 + 360) % 360;
  return { th: Math.round(th * 1e6) / 1e6, ph: Math.round(ph * 1e6) / 1e6 % 360, len: Math.min(1, l) };
}
function stateName(r: V3) {
  const names: [V3, string][] = [[[0, 0, 1], "|0⟩"], [[0, 0, -1], "|1⟩"], [[1, 0, 0], "|+⟩"], [[-1, 0, 0], "|−⟩"], [[0, 1, 0], "|+i⟩"], [[0, -1, 0], "|−i⟩"]];
  for (const [v, n] of names) if (Math.hypot(r[0] - v[0], r[1] - v[1], r[2] - v[2]) < 1e-6) return n;
  if (Math.hypot(...r) < 1e-6) return "the maximally mixed state";
  return null;
}
const fmtC = (re: number, im: number) => {
  if (Math.abs(im) < 5e-3) return fmt(re);
  if (Math.abs(re) < 5e-3) return `${fmt(im)}i`;
  return `${fmt(re)}${im < 0 ? "−" : "+"}${fmt(Math.abs(im))}i`;
};

/**
 * The Bloch sphere: every qubit state |ψ⟩ = cos(θ/2)|0⟩ + e^{iφ} sin(θ/2)|1⟩ is an arrow to a point
 * on a ball (|0⟩ north, |1⟩ south, |±⟩ on ±x, |±i⟩ on ±y). Sliders set θ and φ; gate buttons
 * X Y Z H S T animate the rotation each gate performs (rotation axis drawn dashed grey, path in orange).
 * `sliders={false}` hides the θ/φ sliders so a task can only be solved with gates.
 * Measuring along z: P(0) = (1 + z)/2. "Measure 100" tallies outcomes; "Collapse" measures once
 * and snaps the arrow to a pole. `mixed` lets the arrow shrink inside the ball (ρ = (I + r·σ)/2),
 * adds a length slider and a "Dephase" button, and shows ρ, purity tr ρ² = (1 + |r|²)/2,
 * eigenvalues (1 ± |r|)/2 and entropy. 3D needs WebGL (drag to orbit); an SVG view is the fallback.
 * Links: psi / r (5, state arrow), alpha (1, amplitude of |0⟩ / P(0)), beta (2, amplitude of |1⟩ / P(1)),
 * phi (3, azimuth), theta (4, polar angle).
 */
export function BlochSphere({ theta = 0, phi = 0, mixed = false, r: r0 = 1, gates = ALL, measure = true, sliders = true, title, task }: BlochSphereProps) {
  const [ang, setAng] = useState({ th: theta, ph: phi, len: mixed ? Math.max(0, Math.min(1, r0)) : 1 });
  const [anim, setAnim] = useState<Anim | null>(null);
  const [trail, setTrail] = useState<{ pts: V3[]; axis?: V3 } | null>(null);
  const [counts, setCounts] = useState<[number, number]>([0, 0]);
  const [nGates, setNGates] = useState(0);
  const [lastGate, setLastGate] = useState<string | null>(null);
  const seed = useRef(1);
  const [gl] = useState<boolean | null>(() => (typeof window === "undefined" ? null : supportsWebGL()));
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const L = { psi: useLink("psi"), r: useLink("r"), alpha: useLink("alpha"), beta: useLink("beta"), phi: useLink("phi"), theta: useLink("theta") };
  const arrowOn = L.psi.on || L.r.on;

  const r = fromAngles(ang.th, ang.ph, ang.len);
  const shown: V3 = anim ? pathAt(anim, ease(anim.t)) : r;
  const p0 = (1 + r[2]) / 2;
  const pur = (1 + ang.len * ang.len) / 2;
  const ev = rhoEigen(r);
  const value =
    task?.on === "x" ? r[0] : task?.on === "y" ? r[1] : task?.on === "z" ? r[2] : task?.on === "theta" ? ang.th : task?.on === "purity" ? pur : task?.on === "r" ? ang.len : task?.on === "gates" ? nGates : p0;
  const done = useTask(task, value);

  useRaf(!!anim, (dt) => {
    setAnim((a) => (a ? (a.t + dt / 0.9 >= 1 ? null : { ...a, t: a.t + dt / 0.9 }) : a));
  });

  const describe = (v: V3) => {
    const n = stateName(v);
    return `${n ? `State ${n}. ` : ""}Bloch vector (${fmt(v[0])}, ${fmt(v[1])}, ${fmt(v[2])}). P(0) = ${Math.round(((1 + v[2]) / 2) * 100)}%.`;
  };
  const go = (to: V3, extra: Partial<Anim>, keepTrail: boolean) => {
    const from = r;
    const a: Anim = { from, to, t: 0, ...extra };
    setAng(toAngles(to, ang.ph));
    setAnim(reduced ? null : a);
    setTrail(keepTrail ? { pts: Array.from({ length: 41 }, (_, i) => pathAt(a, i / 40)), axis: a.axis } : null);
  };
  const applyGate = (g: GateName) => {
    const { axis, angle } = GATE_ROTATION[g];
    const to = rotateVec(r, axis, angle);
    const still = Math.hypot(to[0] - r[0], to[1] - r[1], to[2] - r[2]) < 1e-6;
    const note = `Last gate: ${g} (${GATE_TURN[g]})${still ? " — the arrow lies on the turning axis, so it stays put" : ""}.`;
    go(to, { axis, angle }, true);
    setNGates((n) => n + 1);
    setLastGate(note);
    setCounts([0, 0]);
    announce(`Applied ${g}. ${still ? "The arrow lies on the turning axis, so it does not move. " : ""}${describe(to)}`);
  };
  const setFromSlider = (next: { th: number; ph: number; len: number }) => {
    setLastGate(null);
    setAnim(null);
    setTrail(null);
    setCounts([0, 0]);
    setAng(next);
  };
  const measure100 = () => {
    const rnd = mulberry32(seed.current++ * 7919);
    let k = 0;
    for (let i = 0; i < 100; i++) if (rnd() < p0) k++;
    setCounts(([a, b]) => [a + k, b + 100 - k]);
    announce(`Measured 100 copies: ${k} gave 0, ${100 - k} gave 1.`);
  };
  const collapse = () => {
    const rnd = mulberry32(seed.current++ * 104729);
    const out = rnd() < p0 ? 0 : 1;
    const to: V3 = [0, 0, out === 0 ? 1 : -1];
    go(to, {}, false);
    setCounts(([a, b]) => (out === 0 ? [a + 1, b] : [a, b + 1]));
    announce(`Measured ${out}. The state collapsed to |${out}⟩.`);
  };
  const dephase = () => {
    const to: V3 = [r[0] * 0.5, r[1] * 0.5, r[2]];
    go(to, {}, true);
    announce(`Dephased: sideways part halved. Purity ${fmt((1 + Math.hypot(...to) ** 2) / 2)}.`);
  };

  const alpha = Math.cos((ang.th * D) / 2), betaMag = Math.sin((ang.th * D) / 2);
  const tot = counts[0] + counts[1];

  return (
    <Frame
      title={title ?? (mixed ? "Pure states on the skin, mixed states inside" : "The Bloch sphere")}
      desc={`${lastGate ? `${lastGate} ` : ""}${describe(r)} θ = ${fmt(ang.th, 0)}°, φ = ${fmt(ang.ph, 0)}°${mixed ? `, length ${fmt(ang.len)}, purity ${fmt(pur)}` : ""}.`}
      controls={
        <>
          {gates.length > 0 && (
            <div className="flex flex-wrap gap-2" role="group" aria-label="Gates">
              {gates.map((g) => (
                <Button key={g} onClick={() => applyGate(g)}>
                  <span className="font-mono">{g}</span>
                </Button>
              ))}
            </div>
          )}
          {sliders && (
            <>
              <Slider label="θ" value={Math.round(ang.th)} min={0} max={180} step={1} color={C(4)} format={(v) => `${v}°`} onChange={(v) => setFromSlider({ ...ang, th: v })} />
              <Slider label="φ" value={Math.round(ang.ph)} min={0} max={359} step={1} color={C(3)} format={(v) => `${v}°`} onChange={(v) => setFromSlider({ ...ang, ph: v })} />
            </>
          )}
          {mixed && (
            <>
              <Slider label="|r|" value={Math.round(ang.len * 100) / 100} min={0} max={1} step={0.01} color={C(5)} format={(v) => fmt(v)} onChange={(v) => setFromSlider({ ...ang, len: v })} />
              <Button onClick={dephase}>Dephase</Button>
            </>
          )}
          {measure && (
            <div className="flex flex-wrap gap-2">
              <Button onClick={measure100}>Measure 100</Button>
              <Button onClick={collapse}>Collapse</Button>
            </div>
          )}
          <div className="w-full font-mono text-sm tabular-nums">
            {mixed ? (
              <>
                <p>
                  ρ = [[<span style={{ color: C(1) }}>{fmt((1 + r[2]) / 2)}</span>, {fmtC(r[0] / 2, -r[1] / 2)}], [{fmtC(r[0] / 2, r[1] / 2)}, <span style={{ color: C(2) }}>{fmt((1 - r[2]) / 2)}</span>]]
                </p>
                <p>
                  tr ρ² = <span style={{ color: C(5) }}>{fmt(pur, 3)}</span> · eigenvalues {fmt(ev[0])}, {fmt(ev[1])} · entropy {fmt(entropyBits(ev), 2)} bit
                  <span className="text-muted"> ({ang.len > 0.999 ? "pure" : ang.len < 1e-3 ? "maximally mixed" : "mixed"})</span>
                </p>
              </>
            ) : (
              <p>
                |ψ⟩ = <span style={{ color: C(1) }}>{fmt(alpha)}</span>|0⟩ + <span style={{ color: C(2) }}>{fmt(betaMag)}</span>
                {betaMag > 1e-6 && Math.round(ang.ph) % 360 !== 0 && (
                  <>
                    ·e<sup>i<span style={{ color: C(3) }}>{fmt(ang.ph, 0)}°</span></sup>
                  </>
                )}
                |1⟩
              </p>
            )}
            <p className="text-muted">
              r = ({fmt(r[0])}, {fmt(r[1])}, {fmt(r[2])})
            </p>
            {lastGate && gates.length > 0 && <p className="font-sans text-xs text-muted">{lastGate}</p>}
          </div>
          {measure && <ProbBars p0={p0} counts={counts} tot={tot} />}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {gl ? (
        <div className="relative h-72 w-full overflow-hidden rounded-xl bg-black sm:h-96">
          <Canvas frameloop="demand" camera={{ position: [2.9, 1.85, 3.75], fov: 38 }} dpr={[1, 2]} aria-hidden>
            <OrbitControls enableZoom={false} enablePan={false} />
            <Scene r={shown} trail={trail} anim={!!anim} mixed={mixed} thick={arrowOn} />
          </Canvas>
        </div>
      ) : gl === false ? (
        <SvgBloch r={shown} trail={trail} mixed={mixed} thick={arrowOn} />
      ) : (
        <div className="h-72 w-full rounded-xl bg-black sm:h-96" />
      )}
      <p className="mt-2 text-xs text-muted">
        <span style={{ color: C(5) }}>■ state arrow</span> <span style={{ color: C(4) }}>■ θ from the north pole</span> <span style={{ color: C(3) }}>■ φ around the equator</span> {gl ? "· drag to turn the ball" : ""}
      </p>
    </Frame>
  );
}

function ProbBars({ p0, counts, tot }: { p0: number; counts: [number, number]; tot: number }) {
  const a = useLink("alpha"), b = useLink("beta");
  const row = (label: string, p: number, n: number, c: number, l: typeof a) => (
    <div className="flex items-center gap-2" {...l.props}>
      <span className="w-14 shrink-0">{label}</span>
      <svg viewBox="0 0 200 14" preserveAspectRatio="none" className="h-3.5 min-w-0 flex-1" aria-hidden>
        <rect width={200} height={14} rx={3} fill="var(--line)" opacity={0.4} />
        <rect width={200 * p} height={14} rx={3} fill={C(c)} opacity={l.on ? 1 : 0.8} />
        {tot > 0 && <line x1={(200 * n) / tot} x2={(200 * n) / tot} y1={0} y2={14} stroke="var(--ink)" strokeWidth={2.5} />}
      </svg>
      <span className="w-28 shrink-0 text-right">
        {Math.round(p * 100)}%{tot > 0 ? ` · seen ${n}` : ""}
      </span>
    </div>
  );
  return (
    <div className="w-full font-mono text-sm tabular-nums">
      {row("P(0)", p0, counts[0], 1, a)}
      {row("P(1)", 1 - p0, counts[1], 2, b)}
      {tot > 0 && <p className="text-xs text-muted">tick = fraction seen in {tot} measurements</p>}
    </div>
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

// three.js: up = +y. Bloch (x toward viewer, y right, z up) ↦ three (y, z, x).
const T = (p: V3): [number, number, number] => [p[1], p[2], p[0]];
const circle = (f: (t: number) => V3, n = 96) => Array.from({ length: n + 1 }, (_, i) => T(f((i / n) * 2 * Math.PI)));

// Labels are camera-facing sprites drawn from a canvas texture (drei <Html> overlays sometimes
// failed to mount or position, which hid the |0⟩ label). ~0.24 world units tall ≈ 12 px on phones.
function Label({ at, children, color = "#d0d0d0" }: { at: V3; children: string; color?: string }) {
  const sprite = useMemo(() => {
    const W = 256, H = 96;
    const c = document.createElement("canvas");
    c.width = W;
    c.height = H;
    const g = c.getContext("2d");
    if (g) {
      g.font = "600 60px ui-monospace, SFMono-Regular, Menlo, monospace";
      g.textAlign = "center";
      g.textBaseline = "middle";
      g.fillStyle = color;
      g.fillText(children, W / 2, H / 2);
    }
    const tex = new THREE.CanvasTexture(c);
    tex.colorSpace = THREE.SRGBColorSpace;
    return { tex, scale: [0.24 * (W / H), 0.24, 1] as [number, number, number] };
  }, [children, color]);
  useEffect(() => () => sprite.tex.dispose(), [sprite]);
  return (
    <sprite position={T(at)} scale={sprite.scale} renderOrder={10}>
      <spriteMaterial map={sprite.tex} transparent depthTest={false} depthWrite={false} toneMapped={false} />
    </sprite>
  );
}

function Scene({ r, trail, anim, mixed, thick }: { r: V3; trail: { pts: V3[]; axis?: V3 } | null; anim: boolean; mixed: boolean; thick: boolean }) {
  const rings = useMemo(
    () => [circle((t) => [Math.cos(t), Math.sin(t), 0]), circle((t) => [Math.cos(t), 0, Math.sin(t)]), circle((t) => [0, Math.cos(t), Math.sin(t)])],
    [],
  );
  const l = Math.hypot(...r);
  const dir = useMemo(() => new THREE.Vector3(...T(r)).normalize(), [r]);
  const quat = useMemo(() => new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir), [dir]);
  const head = Math.min(0.16, l * 0.5);
  const shaft = r.map((x) => x * (l > 1e-6 ? 1 - head / l : 0)) as V3;
  const foot: V3 = [r[0], r[1], 0];
  return (
    <>
      <ambientLight intensity={0.6} />
      <directionalLight position={[3, 4, 5]} intensity={0.8} />
      <mesh>
        <sphereGeometry args={[1, 48, 32]} />
        <meshStandardMaterial color="#3a6ea5" transparent opacity={mixed ? 0.07 : 0.12} depthWrite={false} />
      </mesh>
      {mixed && l > 0.02 && l < 0.98 && (
        <mesh>
          <sphereGeometry args={[l, 32, 24]} />
          <meshBasicMaterial color={HEX[5]} transparent opacity={0.07} depthWrite={false} wireframe />
        </mesh>
      )}
      {rings.map((pts, i) => (
        <Line key={i} points={pts} color={i === 0 ? "#8a8a8a" : HEX.grid} lineWidth={i === 0 ? 1.4 : 1} />
      ))}
      {([[1, 0, 0], [0, 1, 0], [0, 0, 1]] as V3[]).map((a, i) => (
        <Line key={`a${i}`} points={[T(a.map((x) => -1.25 * x) as V3), T(a.map((x) => 1.25 * x) as V3)]} color={HEX.axis} lineWidth={1} />
      ))}
      <Label at={[0, 0, 1.38]}>|0⟩</Label>
      <Label at={[0, 0, -1.38]}>|1⟩</Label>
      <Label at={[1.45, 0, 0]}>|+⟩</Label>
      <Label at={[-1.4, 0, 0]}>|−⟩</Label>
      <Label at={[0, 1.42, 0]}>|+i⟩</Label>
      <Label at={[0, -1.42, 0]}>|−i⟩</Label>
      {trail?.axis && (
        <Line points={[T(trail.axis.map((x) => -1.4 * x) as V3), T(trail.axis.map((x) => 1.4 * x) as V3)]} color="#e0e0e0" lineWidth={1.6} dashed dashSize={0.08} gapSize={0.06} />
      )}
      {trail && <Line points={trail.pts.map(T)} color={HEX[5]} lineWidth={2} transparent opacity={anim ? 0.9 : 0.45} />}
      {/* θ/φ guides: drop line to the equator and the shadow on it */}
      {Math.hypot(r[0], r[1]) > 0.02 && (
        <>
          <Line points={[T(r), T(foot)]} color={HEX[4]} lineWidth={1} dashed dashSize={0.05} gapSize={0.04} />
          <Line points={[[0, 0, 0], T(foot)]} color={HEX[3]} lineWidth={1.6} />
        </>
      )}
      {l > 1e-3 && (
        <>
          <Line points={[[0, 0, 0], T(shaft)]} color={HEX[5]} lineWidth={thick ? 6 : 4} />
          <mesh position={T(shaft).map((x, i) => x + dir.getComponent(i) * head * 0.5) as [number, number, number]} quaternion={quat}>
            <coneGeometry args={[0.06, head, 20]} />
            <meshBasicMaterial color={HEX[5]} />
          </mesh>
        </>
      )}
      <mesh position={T(r)}>
        <sphereGeometry args={[0.035, 16, 12]} />
        <meshBasicMaterial color={HEX[5]} />
      </mesh>
      {mixed && l < 0.05 && <Label at={[0, 0.25, 0.12]} color={HEX[5]}>I/2</Label>}
    </>
  );
}

// SVG fallback: fixed orthographic view.
const AZ = 25 * D, EL = 18 * D, SC = 110;
function P(v: V3): [number, number] {
  const sx = -v[0] * Math.sin(AZ) + v[1] * Math.cos(AZ);
  const sy = v[2] * Math.cos(EL) - (v[0] * Math.cos(AZ) + v[1] * Math.sin(AZ)) * Math.sin(EL);
  return [sx * SC, -sy * SC];
}
const pathOf = (pts: V3[]) => pts.map((p, i) => `${i ? "L" : "M"}${P(p)[0].toFixed(1)},${P(p)[1].toFixed(1)}`).join(" ");
const ring = (f: (t: number) => V3) => Array.from({ length: 73 }, (_, i) => f((i / 72) * 2 * Math.PI));

function SvgBloch({ r, trail, mixed, thick }: { r: V3; trail: { pts: V3[]; axis?: V3 } | null; mixed: boolean; thick: boolean }) {
  const [x, y] = P(r);
  const l = Math.hypot(...r);
  const labels: [V3, string][] = [[[0, 0, 1.3], "|0⟩"], [[0, 0, -1.3], "|1⟩"], [[1.45, 0, 0], "|+⟩"], [[-1.35, 0, 0], "|−⟩"], [[0, 1.35, 0], "|+i⟩"], [[0, -1.35, 0], "|−i⟩"]];
  return (
    <svg viewBox="-170 -165 340 330" className="mx-auto w-full max-w-md select-none" aria-hidden>
      <circle r={SC} fill="var(--link-1)" fillOpacity={0.08} stroke="var(--line)" />
      {mixed && l > 0.02 && <circle r={SC * l} fill="none" stroke={C(5)} strokeOpacity={0.4} strokeDasharray="3 4" />}
      <path d={pathOf(ring((t) => [Math.cos(t), Math.sin(t), 0]))} fill="none" stroke="var(--muted)" />
      <path d={pathOf(ring((t) => [Math.cos(t), 0, Math.sin(t)]))} fill="none" stroke="var(--line)" />
      {([[1, 0, 0], [0, 1, 0], [0, 0, 1]] as V3[]).map((a, i) => (
        <line key={i} x1={P(a.map((q) => -1.2 * q) as V3)[0]} y1={P(a.map((q) => -1.2 * q) as V3)[1]} x2={P(a.map((q) => 1.2 * q) as V3)[0]} y2={P(a.map((q) => 1.2 * q) as V3)[1]} stroke="var(--muted)" strokeOpacity={0.6} />
      ))}
      {labels.map(([p, s]) => (
        <text key={s} x={P(p)[0]} y={P(p)[1] + 5} textAnchor="middle" fontSize={14} fill="var(--ink)" className="font-mono">
          {s}
        </text>
      ))}
      {trail?.axis && <line x1={P(trail.axis.map((q) => -1.3 * q) as V3)[0]} y1={P(trail.axis.map((q) => -1.3 * q) as V3)[1]} x2={P(trail.axis.map((q) => 1.3 * q) as V3)[0]} y2={P(trail.axis.map((q) => 1.3 * q) as V3)[1]} stroke="var(--ink)" strokeOpacity={0.7} strokeDasharray="5 4" />}
      {trail && <path d={pathOf(trail.pts)} fill="none" stroke={C(5)} strokeOpacity={0.5} strokeWidth={2} />}
      <line x1={x} y1={y} x2={P([r[0], r[1], 0])[0]} y2={P([r[0], r[1], 0])[1]} stroke={C(4)} strokeDasharray="3 3" />
      <line x1={0} y1={0} x2={P([r[0], r[1], 0])[0]} y2={P([r[0], r[1], 0])[1]} stroke={C(3)} strokeWidth={2} />
      <line x1={0} y1={0} x2={x} y2={y} stroke={C(5)} strokeWidth={thick ? 6 : 4} strokeLinecap="round" />
      <circle cx={x} cy={y} r={6} fill={C(5)} />
    </svg>
  );
}

export const demo: BlochSphereProps = { theta: 60, phi: 120 };
