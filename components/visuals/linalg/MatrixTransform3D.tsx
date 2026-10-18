"use client";
// 3×3 mode of MatrixTransform (loaded on demand). Not registered on its own: no @visual tag.
import { useEffect, useMemo, useState } from "react";
import { Canvas, useThree } from "@react-three/fiber";
import { Line } from "@react-three/drei";
import * as THREE from "three";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { MatrixChip, supportsWebGL } from "./kit";
import { apply, det3, identity, lerpMat, rank, type Mat, type Vec } from "@/lib/math/linalg";
import { TaskBanner, useTask } from "@/components/lesson/Task";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import type { MatrixTransformProps } from "./MatrixTransform";

const I3 = identity(3);
const PRESETS3: Record<string, Mat> = {
  Identity: I3,
  "Scale ×2": [[2, 0, 0], [0, 2, 0], [0, 0, 2]],
  Stretch: [[1.5, 0, 0], [0, 1, 0], [0, 0, 0.5]],
  Shear: [[1, 0, 1], [0, 1, 0.5], [0, 0, 1]],
  "Rotate 45°": [[Math.SQRT1_2, -Math.SQRT1_2, 0], [Math.SQRT1_2, Math.SQRT1_2, 0], [0, 0, 1]],
  Reflect: [[1, 0, 0], [0, 1, 0], [0, 0, -1]],
  Flatten: [[1, 0, 0.5], [0, 1, 0.5], [0, 0, 0]],
};
const COLORS = ["#009e73", "#cc79a7", "#f0e442"]; // î ĵ k̂ = link slots 2, 4, 3
const ease = (x: number) => (x < 0.5 ? 2 * x * x : 1 - (-2 * x + 2) ** 2 / 2);
// maths (x, y, z) with z up  →  three.js (x, z, −y) with y up
const toThree = (v: Vec): [number, number, number] => [v[0], v[2], -v[1]];

function lattice(): THREE.BufferGeometry {
  const pts: number[] = [];
  const K = [-1, 0, 1];
  const E = 1.5;
  for (const a of K)
    for (const b of K) {
      pts.push(...toThree([-E, a, b]), ...toThree([E, a, b]));
      pts.push(...toThree([a, -E, b]), ...toThree([a, E, b]));
      pts.push(...toThree([a, b, -E]), ...toThree([a, b, E]));
    }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pts, 3));
  return g;
}

function cubeGeometry() {
  const g = new THREE.BoxGeometry(1, 1, 1);
  g.translate(0.5, 0.5, -0.5); // unit cube [0,1]³ in maths coordinates
  return g;
}

/** 4×4 three.js matrix for the maths 3×3 M, conjugated by the axis swap. */
function threeMatrix(M: Mat) {
  // P maps maths → three: (x, y, z) ↦ (x, z, −y). T = P M P⁻¹.
  const P = [[1, 0, 0], [0, 0, 1], [0, -1, 0]];
  const Pinv = [[1, 0, 0], [0, 0, -1], [0, 1, 0]];
  const mul = (A: Mat, B: Mat) => A.map((r) => B[0].map((_, j) => r.reduce((s, x, k) => s + x * B[k][j], 0)));
  const T = mul(mul(P, M), Pinv);
  const m = new THREE.Matrix4();
  m.set(T[0][0], T[0][1], T[0][2], 0, T[1][0], T[1][1], T[1][2], 0, T[2][0], T[2][1], T[2][2], 0, 0, 0, 0, 1);
  return m;
}

function Cam({ az, el }: { az: number; el: number }) {
  const { camera } = useThree();
  useEffect(() => {
    const r = 9.5;
    camera.position.set(r * Math.cos(el) * Math.sin(az), r * Math.sin(el), r * Math.cos(el) * Math.cos(az));
    camera.lookAt(0, 0, 0);
  }, [az, el, camera]);
  return null;
}

function Scene({ M, flipped }: { M: Mat; flipped: boolean }) {
  const lat = useMemo(() => lattice(), []);
  const cube = useMemo(() => cubeGeometry(), []);
  const edges = useMemo(() => new THREE.EdgesGeometry(cube), [cube]);
  const mat4 = useMemo(() => threeMatrix(M), [M]);
  const cols = [0, 1, 2].map((j) => toThree(M.map((r) => r[j])));
  return (
    <>
      <lineSegments geometry={edges}>
        <lineBasicMaterial color="#888888" transparent opacity={0.6} />
      </lineSegments>
      <group matrixAutoUpdate={false} matrix={mat4}>
        <lineSegments geometry={lat}>
          <lineBasicMaterial color="#56b4e9" transparent opacity={0.4} />
        </lineSegments>
        <mesh geometry={cube}>
          <meshBasicMaterial color={flipped ? "#56b4e9" : "#ff7a00"} transparent opacity={0.35} side={THREE.DoubleSide} depthWrite={false} />
        </mesh>
        <lineSegments geometry={edges}>
          <lineBasicMaterial color={flipped ? "#56b4e9" : "#ff7a00"} />
        </lineSegments>
      </group>
      {cols.map((c, i) => (
        <group key={i}>
          <Line points={[[0, 0, 0], c]} color={COLORS[i]} lineWidth={4} />
          <mesh position={c}>
            <sphereGeometry args={[0.09, 16, 16]} />
            <meshBasicMaterial color={COLORS[i]} />
          </mesh>
        </group>
      ))}
    </>
  );
}

/** SVG fallback without WebGL: same scene drawn with an orthographic projection. */
function Fallback({ M, az, el, flipped }: { M: Mat; az: number; el: number; flipped: boolean }) {
  const pr = (v: Vec): [number, number] => {
    const [x, y, z] = toThree(v);
    const X = x * Math.cos(az) - z * Math.sin(az);
    const Z = x * Math.sin(az) + z * Math.cos(az);
    const Y = y * Math.cos(el) - Z * Math.sin(el);
    return [X * 55, -Y * 55];
  };
  const corners = [0, 1].flatMap((a) => [0, 1].flatMap((b) => [0, 1].map((c) => apply(M, [a, b, c]))));
  const E: [number, number][] = [[0, 1], [0, 2], [0, 4], [1, 3], [1, 5], [2, 3], [2, 6], [3, 7], [4, 5], [4, 6], [5, 7], [6, 7]];
  const col = flipped ? "var(--link-1)" : "var(--accent)";
  return (
    <svg viewBox="-200 -170 400 340" className="mx-auto block w-full max-w-md" aria-hidden>
      {E.map(([a, b], i) => {
        const p = pr(corners[a]);
        const q = pr(corners[b]);
        return <line key={i} x1={p[0]} y1={p[1]} x2={q[0]} y2={q[1]} stroke={col} strokeWidth={2} />;
      })}
      {[0, 1, 2].map((j) => {
        const p = pr(M.map((r) => r[j]));
        return <line key={j} x1={0} y1={0} x2={p[0]} y2={p[1]} stroke={`var(--link-${[2, 4, 3][j]})`} strokeWidth={4} strokeLinecap="round" />;
      })}
    </svg>
  );
}

export function MatrixTransform3D({
  title = "A 3×3 matrix moves all of space",
  matrix = [[1, 0, 0.5], [0, 1, 0], [0, 0, 1.5]],
  editable = true,
  presets = true,
  autoplay = true,
  showArea = true,
  task,
}: MatrixTransformProps) {
  const [webgl] = useState(supportsWebGL); // client-only component, so this runs in the browser
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [A, setA] = useState<Mat>(matrix.map((r) => [...r]));
  const [t, setT] = useState(autoplay && !reduced ? 0 : 1);
  const [playing, setPlaying] = useState(autoplay && !reduced);
  const [az, setAz] = useState(0.6);
  const el = 0.45;
  useRaf(playing, (dt) =>
    setT((x) => {
      const n = x + dt * 0.7;
      if (n >= 1) {
        setPlaying(false);
        return 1;
      }
      return n;
    }),
  );
  const shown = reduced ? 1 : t;
  const M = useMemo(() => lerpMat(I3, A, ease(shown)), [A, shown]);
  const d = det3(A);
  const dM = det3(M);
  const rk = rank(A, 1e-6);
  const done = useTask(task, task?.on === "rank" ? rk : d);
  const set = (m: Mat, animate: boolean) => {
    setA(m);
    if (animate && !reduced) {
      setT(0);
      setPlaying(true);
    } else setT(1);
    const dd = det3(m);
    announce(Math.abs(dd) < 1e-9 ? "Determinant 0: space is flattened, volume 0." : `Determinant ${fmt(dd)}: volumes multiply by ${fmt(Math.abs(dd))}${dd < 0 ? ", and space is mirrored" : ""}.`);
  };
  const presetNames = presets === false ? [] : Object.keys(PRESETS3);
  const desc = `3D: the unit cube becomes a slanted box of volume ${fmt(Math.abs(d))}. Determinant ${fmt(d)}.`;

  return (
    <Frame
      title={title}
      desc={desc}
      controls={
        <>
          <div className="flex w-full flex-wrap items-center gap-2">
            <PlayButton
              playing={playing}
              onToggle={() => {
                if (playing) return setPlaying(false);
                if (t >= 1) setT(0);
                setPlaying(true);
              }}
            />
            {presetNames.map((p) => (
              <Button key={p} onClick={() => set(PRESETS3[p].map((r) => [...r]), true)}>
                {p}
              </Button>
            ))}
          </div>
          <Slider label="view" value={Number(az.toFixed(2))} min={-3.14} max={3.14} step={0.01} onChange={setAz} format={(v) => `${Math.round((v * 180) / Math.PI)}°`} />
          {editable && (
            <fieldset className="grid grid-cols-3 gap-1.5 font-mono text-sm" aria-label="Matrix entries">
              {A.map((r, i) =>
                r.map((x, j) => (
                  <input
                    key={`${i}${j}`}
                    type="number"
                    step={0.5}
                    min={-3}
                    max={3}
                    value={Number(x.toFixed(3))}
                    aria-label={`Row ${i + 1}, column ${j + 1}`}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      if (!Number.isFinite(v)) return;
                      set(A.map((rr, ri) => rr.map((xx, ci) => (ri === i && ci === j ? Math.max(-3, Math.min(3, v)) : xx))), false);
                    }}
                    className="w-16 rounded-md border border-line bg-surface px-1.5 py-1 text-right tabular-nums"
                    style={{ color: `var(--link-${[2, 4, 3][j]})` }}
                  />
                )),
              )}
            </fieldset>
          )}
          <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-sm" aria-live="polite">
            <MatrixChip m={A} name="A" />
            {showArea && (
              <span className="font-mono tabular-nums" style={{ color: d < -1e-9 ? "var(--link-1)" : "var(--accent)" }}>
                volume = |det| = {fmt(Math.abs(d))}
                {d < -1e-9 ? " (mirrored, det < 0)" : ""}
              </span>
            )}
            <span className="font-mono">rank = {rk}</span>
          </div>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="h-80 w-full overflow-hidden rounded-xl bg-black sm:h-96">
        {webgl ? (
          <Canvas camera={{ position: [5, 4, 6], fov: 40 }} dpr={[1, 2]} aria-hidden>
            <Cam az={az} el={el} />
            <Scene M={M} flipped={dM < -1e-9} />
          </Canvas>
        ) : (
          <Fallback M={M} az={az} el={el} flipped={dM < -1e-9} />
        )}
      </div>
    </Frame>
  );
}
