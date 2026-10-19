"use client";
// @visual view
// @height 760
import { useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { HEX, useCoarsePointer, useWebGL } from "../multivar/common";
import { LORENZ, dist3, lorenzEquilibria, lorenzTrajectory, type LorenzParams, type Vec3 } from "@/lib/math/chaos";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

const N = 5000; // steps
const DT = 0.01;
const SPEED = 4; // simulated time units per second
const START: Vec3 = [1, 1, 1];
type ViewName = "angled" | "front" | "top";
const CAMS: Record<ViewName, [number, number, number]> = { angled: [2.2, 0.9, 6.2], front: [0, 0, 6.2], top: [0, 6.2, 0.001] };
const VIEW_LABEL: Record<ViewName, string> = { angled: "Angled", front: "Front (x–z)", top: "Top (x–y)" };

/** Lorenz (x, y, z) → scene coordinates: z is up, scaled to ~±2.5. */
function toScene(t: Float64Array) {
  const out = new Float32Array(t.length);
  for (let i = 0; i < t.length; i += 3) {
    out[i] = t[i] * 0.1;
    out[i + 1] = (t[i + 2] - 25) * 0.1;
    out[i + 2] = t[i + 1] * 0.1;
  }
  return out;
}

export type LorenzAttractorProps = {
  sigma?: number;
  rho?: number;
  beta?: number;
  /** log₁₀ of the nudge ε between the two starts (default −5: the second start is (1 + 10⁻⁵, 1, 1)). */
  nudge?: number;
  /** Show the second (nudged) trajectory and the separation chart. Default true. */
  twin?: boolean;
  autoplay?: boolean;
  /** Force the 2D x–z projection even when WebGL works. */
  flat?: boolean;
  title?: string;
  /** Visual exercise. `on`: "rho" | "sigma" | "beta" | "t" (time simulated) | "sep" (distance between the two runs) | "nudge" (log₁₀ ε). */
  task?: TaskSpec & { on?: "rho" | "sigma" | "beta" | "t" | "sep" | "nudge" };
};

/**
 * LorenzAttractor — the Lorenz system x′ = σ(y − x), y′ = x(ρ − z) − y, z′ = xy − βz integrated with RK4,
 * drawn as a 3D butterfly (react-three-fiber; drag to orbit on desktop, camera presets) or a 2D x–z projection
 * (fallback / `flat`). Two starts a nudge ε apart race side by side; the chart plots their separation on a log
 * scale (a straight climb = exponential divergence, the "butterfly effect"). Sliders σ, ρ, β, ε; play / reset.
 * Links: "a" (5 accent, first run), "b" (1 blue, nudged run), "sep" (3 yellow, separation chart). Slider colours for
 * LinkedFormula: σ = slot 1, ρ = slot 5, β = slot 2; equilibria C± are pink (slot 4).
 */
export function LorenzAttractor({
  sigma: s0 = LORENZ.sigma,
  rho: r0 = LORENZ.rho,
  beta: b0 = LORENZ.beta,
  nudge: n0 = -5,
  twin = true,
  autoplay = true,
  flat = false,
  title = "The Lorenz attractor",
  task,
}: LorenzAttractorProps) {
  const gl = useWebGL();
  const coarse = useCoarsePointer();
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [p, setP] = useState<LorenzParams>({ sigma: s0, rho: r0, beta: b0 });
  const [nudge, setNudge] = useState(n0);
  const [k, setK] = useState(autoplay ? 0 : N);
  const [playing, setPlaying] = useState(autoplay);
  const [view, setView] = useState<ViewName>("angled");
  const [rotate, setRotate] = useState(false);
  const kk = reduced ? N : Math.floor(k);

  const A = useMemo(() => lorenzTrajectory(START, N, DT, p), [p]);
  const B = useMemo(() => lorenzTrajectory([START[0] + 10 ** nudge, START[1], START[2]], N, DT, p), [p, nudge]);
  const sep = useMemo(() => Array.from({ length: N / 10 + 1 }, (_, i) => dist3(A, B, 30 * i)), [A, B]);
  const eq = lorenzEquilibria(p);

  useRaf(playing, (dt) => {
    const nk = Math.min(N, k + (dt * SPEED) / DT);
    setK(nk);
    if (nk >= N) {
      setPlaying(false);
      announce(`Finished: after t = ${fmt(N * DT, 0)} the two runs are ${fmt(dist3(A, B, 3 * N), 2)} apart.`);
    }
  });

  const t = kk * DT;
  const d = dist3(A, B, 3 * kk);
  const on = task?.on ?? "rho";
  const tv: Record<string, number> = { rho: p.rho, sigma: p.sigma, beta: p.beta, t, sep: d, nudge };
  const done = useTask(task, tv[on] ?? NaN);

  const setParam = (name: keyof LorenzParams) => (v: number) => {
    setP((q) => ({ ...q, [name]: v }));
    setK(0);
    if (!reduced) setPlaying(true);
  };
  const desc =
    `σ = ${fmt(p.sigma)}, ρ = ${fmt(p.rho)}, β = ${fmt(p.beta)}. ` +
    (p.rho < 1 ? "With ρ below 1 every path sinks to the origin. " : p.rho < 24.74 ? "With ρ below about 24.7 paths spiral into one of two fixed points. " : "Paths loop around two lobes forever without repeating: a strange attractor. ") +
    `At t = ${fmt(t, 1)} the run started ${fmt(10 ** nudge, 6)} away is ${fmt(d, 3)} apart.`;

  const show3d = gl && !flat;
  const controls = (
    <>
      <div className="flex flex-wrap gap-2" role="group" aria-label="Playback">
        <PlayButton playing={playing} onToggle={() => { if (reduced) return setK(N); if (!playing && k >= N) setK(0); setPlaying((x) => !x); }} />
        <Button onClick={() => { setK(0); setPlaying(!reduced); }}>Restart</Button>
      </div>
      <Slider label="σ" value={p.sigma} min={0.5} max={20} step={0.5} onChange={setParam("sigma")} color="var(--link-1)" />
      <Slider label="ρ" value={p.rho} min={0.5} max={50} step={0.5} onChange={setParam("rho")} color="var(--link-5)" />
      <Slider label="β" value={p.beta} min={0.2} max={5} step={0.05} onChange={setParam("beta")} format={(v) => fmt(v)} color="var(--link-2)" />
      {twin && <Slider label="nudge ε" value={nudge} min={-10} max={-1} step={1} onChange={(v) => { setNudge(v); setK(0); if (!reduced) setPlaying(true); }} format={(v) => `10${String(v).replace("-", "⁻").replace(/\d/g, (d) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[+d])}`} color="var(--link-1)" />}
      {show3d && (
        <div className="flex flex-wrap gap-2" role="group" aria-label="Camera view">
          {(Object.keys(CAMS) as ViewName[]).map((v) => (
            <Button key={v} pressed={view === v} onClick={() => setView(v)}>
              {VIEW_LABEL[v]}
            </Button>
          ))}
          {coarse && (
            <Button pressed={rotate} onClick={() => setRotate((r) => !r)}>
              Drag rotates
            </Button>
          )}
        </div>
      )}
    </>
  );

  return (
    <Frame title={title} desc={desc} controls={controls}>
      <TaskBanner task={task} done={done} />
      <div className="grid gap-3 md:grid-cols-[3fr_2fr]">
        <div className="min-w-0">
          {show3d ? (
            <div className="h-72 w-full overflow-hidden rounded-xl bg-black sm:h-96" style={{ touchAction: coarse && !rotate ? "pan-y" : "none" }}>
              <Canvas camera={{ position: CAMS.angled, fov: 45 }} dpr={[1, 2]} aria-hidden>
                <Rig view={view} />
                <OrbitControls enableZoom={false} enablePan={false} enabled={!coarse || rotate} />
                <Trail pts={A} k={kk} color={HEX[5]} />
                {twin && <Trail pts={B} k={kk} color={HEX[1]} />}
                <Head pts={A} k={kk} color={HEX[5]} />
                {twin && <Head pts={B} k={kk} color={HEX[1]} />}
                {eq.map((e, i) => (
                  <mesh key={i} position={[e[0] * 0.1, (e[2] - 25) * 0.1, e[1] * 0.1]}>
                    <sphereGeometry args={[0.05, 12, 12]} />
                    <meshBasicMaterial color={HEX[4]} />
                  </mesh>
                ))}
              </Canvas>
            </div>
          ) : (
            gl !== null && <Flat A={A} B={twin ? B : null} k={kk} eq={eq} />
          )}
          <p className="mt-1 text-sm">
            <span style={{ color: "var(--link-5)" }}>●</span> start (1, 1, 1){twin && <> · <span style={{ color: "var(--link-1)" }}>●</span> start nudged by {fmt(10 ** nudge, 10)}</>} · t = <span className="font-mono">{fmt(t, 1)}</span>
          </p>
        </div>
        {twin && <SepChart sep={sep} k={kk} d={d} />}
      </div>
    </Frame>
  );
}

function Rig({ view }: { view: ViewName }) {
  const { camera } = useThree();
  const target = useMemo(() => new THREE.Vector3(...CAMS[view]), [view]);
  const arrived = useRef(false);
  useEffect(() => {
    arrived.current = false;
  }, [view]);
  useFrame(() => {
    if (arrived.current) return;
    camera.position.lerp(target, 0.08);
    camera.lookAt(0, 0, 0);
    if (camera.position.distanceTo(target) < 0.01) arrived.current = true;
  });
  return null;
}

function Trail({ pts, k, color }: { pts: Float64Array; k: number; color: string }) {
  const line = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(toScene(pts), 3));
    return new THREE.Line(g, new THREE.LineBasicMaterial({ color }));
  }, [pts, color]);
  useEffect(() => () => {
    line.geometry.dispose();
    (line.material as THREE.Material).dispose();
  }, [line]);
  useFrame(() => line.geometry.setDrawRange(0, k + 1));
  return <primitive object={line} />;
}

function Head({ pts, k, color }: { pts: Float64Array; k: number; color: string }) {
  return (
    <mesh position={[pts[3 * k] * 0.1, (pts[3 * k + 2] - 25) * 0.1, pts[3 * k + 1] * 0.1]}>
      <sphereGeometry args={[0.07, 16, 16]} />
      <meshBasicMaterial color={color} />
    </mesh>
  );
}

/** 2D x–z projection (the classic butterfly view). */
function Flat({ A, B, k, eq }: { A: Float64Array; B: Float64Array | null; k: number; eq: Vec3[] }) {
  const aL = useLink("a");
  const bL = useLink("b");
  const W = 400;
  const H = 300;
  const X = (x: number) => W / 2 + x * 8.5;
  const Y = (z: number) => H - 12 - z * 5.4;
  const path = (t: Float64Array) => {
    const out: string[] = [];
    for (let i = 0; i <= k; i += 2) out.push(`${X(t[3 * i]).toFixed(1)},${Y(t[3 * i + 2]).toFixed(1)}`);
    return out.join(" ");
  };
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full rounded-xl border border-line" role="img" aria-label="Lorenz attractor seen from the front (x across, z up)">
      <polyline points={path(A)} fill="none" stroke="var(--link-5)" strokeWidth={aL.on ? 2.5 : 1} {...aL.props} />
      {B && <polyline points={path(B)} fill="none" stroke="var(--link-1)" strokeWidth={bL.on ? 2.5 : 1} strokeOpacity={0.85} {...bL.props} />}
      {eq.map((e, i) => (
        <circle key={i} cx={X(e[0])} cy={Y(e[2])} r={4} fill="var(--link-4)" />
      ))}
      <circle cx={X(A[3 * k])} cy={Y(A[3 * k + 2])} r={5} fill="var(--link-5)" />
      {B && <circle cx={X(B[3 * k])} cy={Y(B[3 * k + 2])} r={5} fill="var(--link-1)" />}
      <text x={8} y={18} fontSize={12} fill="var(--muted)">z ↑, x →</text>
    </svg>
  );
}

/** log₁₀ of the separation between the two runs against time. */
function SepChart({ sep, k, d }: { sep: number[]; k: number; d: number }) {
  const sL = useLink("sep");
  const W = 300;
  const H = 220;
  const P = 40;
  const lo = -11;
  const hi = 2;
  const X = (i: number) => P + (i / (sep.length - 1)) * (W - P - 8);
  const Y = (v: number) => 8 + ((hi - Math.min(hi, Math.max(lo, Math.log10(Math.max(v, 1e-12))))) / (hi - lo)) * (H - P - 8);
  const upto = Math.floor(k / 10);
  return (
    <div className="min-w-0">
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={`Separation between the two runs on a log scale; now ${fmt(d, 4)}`}>
        {[-10, -8, -6, -4, -2, 0, 2].map((e) => (
          <g key={e}>
            <line x1={P} x2={W - 8} y1={Y(10 ** e)} y2={Y(10 ** e)} stroke="var(--line)" />
            <text x={P - 4} y={Y(10 ** e) + 4} fontSize={10} textAnchor="end" fill="var(--muted)">
              {e === 0 ? "1" : `1e${e}`.replace("-", "−")}
            </text>
          </g>
        ))}
        <polyline points={sep.slice(0, upto + 1).map((v, i) => `${X(i)},${Y(v)}`).join(" ")} fill="none" stroke="var(--link-3)" strokeWidth={sL.on ? 4 : 2} {...sL.props} />
        <text x={W - 8} y={H - 8} fontSize={10} textAnchor="end" fill="var(--muted)">time →</text>
      </svg>
      <p className="text-sm">
        <span style={{ color: "var(--link-3)" }}>gap</span> = <span className="font-mono">{d < 1e-3 ? d.toExponential(1).replace("-", "−") : fmt(d, 3)}</span>
        <span className="text-muted"> — a straight climb on this log scale means the gap multiplies by the same factor in every equal stretch of time.</span>
      </p>
    </div>
  );
}

export const demo: LorenzAttractorProps = { autoplay: false };
