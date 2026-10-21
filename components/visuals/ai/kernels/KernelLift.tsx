"use client";
// @visual view
// @height 900
import { useEffect, useMemo, useState, useSyncExternalStore } from "react";
import { Canvas, useThree } from "@react-three/fiber";
import { Line, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { Button, Frame, Slider, fmt, useRaf } from "../../shared";
import { Mascot } from "../../Mascot";
import { useLink } from "@/components/lesson/LessonContext";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { makeDataset, type Pt } from "@/lib/ml/nn";
import { liftRadial, svmDecision, trainSvm } from "@/lib/ml/kernels";
import { Heatmap, PlaneGrid, PlanePoints, Pills, contourPath, type EditMode } from "../aiKit";
import { HEX, Readout, hasWebGL } from "./parts";

export type KernelLiftProps = {
  /** "lift": the explicit map (x, y) ↦ (x, y, x² + y²) and a flat cutting plane; "rbf": an RBF-kernel SVM whose
   *  decision surface f(x) is the height. Default "lift". */
  mode?: "lift" | "rbf";
  /** show the mode switch (default true) */
  modes?: boolean;
  /** RBF width γ (default 3; slider log-scale 0.1–100) */
  gamma?: number;
  /** SVM penalty (default 10) */
  C?: number;
  /** starting lift 0–1 (default 0: flat) */
  lift?: number;
  /** dataset (default "circle"; "xor" and "moons" also work in rbf mode) */
  preset?: "circle" | "xor" | "moons" | "rings";
  points?: Pt[];
  n?: number;
  noise?: number;
  seed?: number;
  title?: string;
  /** on: "lift" (0–1), "gamma", "accuracy" (training, 0–1), "sv" (support vectors) */
  task?: TaskSpec & { on?: "lift" | "gamma" | "accuracy" | "sv" };
};

let glCache: boolean | null = null;
const glSnapshot = () => (glCache ??= hasWebGL());
const noop = () => () => {};

const G = 34; // 3D surface grid
const N2 = 50; // 2D heat grid
const S = 1.5; // plane half-width in scene units
const H = 0.75; // height of r² = 1
type View = "angled" | "side" | "top";
const CAM: Record<View, [number, number, number]> = { angled: [3.1, 2.4, 3.3], side: [0.01, 0.75, 4.6], top: [0.01, 4.8, 0.02] };

function Rig({ view }: { view: View }) {
  const { camera, controls, invalidate } = useThree() as unknown as { camera: THREE.Camera; controls: { target: THREE.Vector3; update: () => void } | null; invalidate: () => void };
  useEffect(() => {
    camera.position.set(...CAM[view]);
    camera.lookAt(0, 0.35, 0);
    if (controls) {
      controls.target.set(0, 0.35, 0);
      controls.update();
    }
    invalidate();
  }, [view, camera, controls, invalidate]);
  return null;
}

/** Height-field mesh: heights h[j][i] on a G×G grid over [−1,1]², coloured by sign of v. */
function HeightMesh({ h, v, opacity, reveal }: { h: Float32Array; v: Float32Array; opacity: number; reveal: number }) {
  const geo = useMemo(() => {
    const g = new THREE.BufferGeometry();
    const pos = new Float32Array(G * G * 3);
    const col = new Float32Array(G * G * 3);
    const blue = new THREE.Color(HEX.blue);
    const orange = new THREE.Color(HEX.orange);
    const dark = new THREE.Color("#202020");
    for (let j = 0; j < G; j++)
      for (let i = 0; i < G; i++) {
        const k = j * G + i;
        const x = -1 + (2 * i) / (G - 1);
        const y = 1 - (2 * j) / (G - 1);
        pos.set([x * S, h[k], -y * S], 3 * k);
        const c = dark.clone().lerp(v[k] >= 0 ? orange : blue, reveal * (0.35 + 0.5 * Math.min(1, Math.abs(v[k]))));
        col.set([c.r, c.g, c.b], 3 * k);
      }
    const idx: number[] = [];
    for (let j = 0; j < G - 1; j++)
      for (let i = 0; i < G - 1; i++) {
        const a = j * G + i;
        idx.push(a, a + G, a + 1, a + 1, a + G, a + G + 1);
      }
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("color", new THREE.BufferAttribute(col, 3));
    g.setIndex(idx);
    g.computeVertexNormals();
    return g;
  }, [h, v, reveal]);
  useEffect(() => () => geo.dispose(), [geo]);
  return (
    <group>
      <mesh geometry={geo}>
        <meshBasicMaterial vertexColors transparent opacity={opacity} side={THREE.DoubleSide} depthWrite={false} />
      </mesh>
      <mesh geometry={geo}>
        <meshBasicMaterial color="#9a9a9a" wireframe transparent opacity={opacity * 0.25} />
      </mesh>
    </group>
  );
}

function Scene({
  pts, heights, surf, plane, ring, planeOn, reveal, hl, view,
}: {
  pts: Pt[];
  heights: number[];
  surf: { h: Float32Array; v: Float32Array } | null;
  plane: [number, number, number, number, number] | null; // heights at 4 corners + opacity
  ring: [number, number, number][][];
  planeOn: number;
  reveal: number;
  hl: { plane: boolean; boundary: boolean; phi: boolean };
  view: View;
}) {
  const planeGeo = useMemo(() => {
    if (!plane) return null;
    const g = new THREE.BufferGeometry();
    const c = [
      [-S, plane[0], S],
      [S, plane[1], S],
      [S, plane[2], -S],
      [-S, plane[3], -S],
    ].flat();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(c), 3));
    g.setIndex([0, 1, 2, 0, 2, 3]);
    return g;
  }, [plane]);
  useEffect(() => () => planeGeo?.dispose(), [planeGeo]);
  return (
    <>
      <Rig view={view} />
      <gridHelper args={[2 * S, 8, HEX.grid, "#262626"]} />
      <Line points={[[0, 0, 0], [0, 1.6, 0]]} color={HEX.yellow} lineWidth={hl.phi ? 4 : 1.5} dashed dashSize={0.08} gapSize={0.06} />
      {surf && <HeightMesh h={surf.h} v={surf.v} opacity={0.55} reveal={reveal} />}
      {planeGeo && planeOn > 0.02 && (
        <mesh geometry={planeGeo}>
          <meshBasicMaterial color={HEX.green} transparent opacity={(hl.plane ? 0.5 : 0.3) * planeOn} side={THREE.DoubleSide} depthWrite={false} />
        </mesh>
      )}
      {ring.map((r, i) => (r.length > 1 ? <Line key={i} points={r} color={HEX.pink} lineWidth={hl.boundary ? 5 : 3} /> : null))}
      {pts.map((p, i) => (
        <mesh key={i} position={[p.x * S, heights[i], -p.y * S]}>
          <sphereGeometry args={[0.045, 12, 10]} />
          <meshBasicMaterial color={p.label ? HEX.orange : HEX.blue} />
        </mesh>
      ))}
    </>
  );
}

/**
 * KernelLift — why the kernel trick works. Rings that no straight line can split are lifted into 3D:
 * in "lift" mode each point rises to height x² + y² (press Lift, or drag the slider) and a flat green plane,
 * found by a linear SVM in the lifted space, slices blue from orange; the pink ring where the plane meets
 * the bowl drops back to the floor as a circle, the 2D decision boundary. In "rbf" mode the height is the
 * RBF-kernel SVM's decision value f(x) = Σ αᵢyᵢ exp(−γ‖x − xᵢ‖²) + b and the plane is f = 0; the γ slider
 * goes from a smooth hill to a spike under every point (overfitting). A 2D top view (heat map + boundary,
 * draggable points) always sits beside the 3D scene and replaces it when WebGL is unavailable.
 * Links: "phi" (3 yellow, the lift / height axis), "plane" (2 green), "boundary" (4 pink).
 */
export function KernelLift({
  mode: mode0 = "lift", modes = true, gamma: g0 = 3, C = 10, lift = 0, preset = "circle", points: given, n = 90, noise = 0.08, seed = 2, title = "Lift the rings", task,
}: KernelLiftProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const [mode, setMode] = useState(mode0);
  const [logG, setLogG] = useState(Math.log10(g0));
  const [t, setT] = useState(lift);
  const [lifting, setLifting] = useState(false);
  const [view, setView] = useState<View>("angled");
  const gl = useSyncExternalStore(noop, glSnapshot, () => null);
  const [tool, setTool] = useState<EditMode>("move");
  const [cls, setCls] = useState(0);
  const initial = useMemo(() => given ?? makeDataset(preset, n, noise, seed), [given, preset, n, noise, seed]);
  const [pts, setPts] = useState<Pt[]>(initial);
  const gamma = 10 ** logG;

  useRaf(lifting, (dt) => {
    setT((v) => {
      const nv = Math.min(1, v + dt / 1.8);
      if (nv >= 1) {
        setLifting(false);
        announce("Lifted: a flat plane now separates the two colours.");
      }
      return nv;
    });
  });

  const X = useMemo(() => pts.map((p) => [p.x, p.y]), [pts]);
  const y = useMemo(() => pts.map((p) => (p.label ? 1 : -1)), [pts]);
  const model = useMemo(
    () => (mode === "lift" ? trainSvm(X.map(liftRadial), y, C, { kind: "linear" }) : trainSvm(X, y, C, { kind: "rbf", gamma }, { tol: 1e-3 })),
    [mode, X, y, C, gamma],
  );
  const fAt = useMemo(() => (mode === "lift" ? (x: number, yy: number) => svmDecision(model, liftRadial([x, yy])) : (x: number, yy: number) => svmDecision(model, [x, yy])), [mode, model]);
  const acc = pts.filter((p, i) => Math.sign(fAt(p.x, p.y)) === y[i]).length / Math.max(1, pts.length);

  // 2D grid
  const grid2 = useMemo(() => {
    const g = new Float32Array(N2 * N2);
    for (let j = 0; j < N2; j++)
      for (let i = 0; i < N2; i++) {
        const x = -1 + (2 * (i + 0.5)) / N2;
        const yy = 1 - (2 * (j + 0.5)) / N2;
        g[j * N2 + i] = 0.5 + 0.5 * Math.tanh(fAt(x, yy));
      }
    return g;
  }, [fAt]);
  const boundary2 = useMemo(() => contourPath(grid2, N2, 0.5), [grid2]);

  // 3D geometry
  const fz = (f: number) => 0.75 * Math.tanh(f / 1.5);
  const heights = pts.map((p) => (mode === "lift" ? t * H * (p.x * p.x + p.y * p.y) : t * fz(fAt(p.x, p.y))));
  const surf = useMemo(() => {
    const h = new Float32Array(G * G);
    const v = new Float32Array(G * G);
    for (let j = 0; j < G; j++)
      for (let i = 0; i < G; i++) {
        const x = -1 + (2 * i) / (G - 1);
        const yy = 1 - (2 * j) / (G - 1);
        const k = j * G + i;
        const f = fAt(x, yy);
        v[k] = Math.tanh(f);
        h[k] = mode === "lift" ? t * H * (x * x + yy * yy) : t * fz(f);
      }
    return { h, v };
    // fz is stable
     
  }, [fAt, mode, t]);
  const planeOn = mode === "lift" ? Math.max(0, (t - 0.75) / 0.25) : Math.max(0, (t - 0.5) / 0.5);
  const reveal = mode === "lift" ? planeOn : 1;
  const w = model.sv.length && mode === "lift" ? (() => {
    const ww = [0, 0, 0];
    for (const i of model.sv) for (let q = 0; q < 3; q++) ww[q] += model.alpha[i] * model.y[i] * liftRadial(X[i])[q];
    return ww;
  })() : null;
  // plane r² = −(b + w₁x + w₂y)/w₃ → scene height H·r²
  const planeH = (x: number, yy: number) => (w && Math.abs(w[2]) > 1e-9 ? (H * -(model.b + w[0] * x + w[1] * yy)) / w[2] : 0);
  const plane: [number, number, number, number, number] | null =
    mode === "lift" ? (w && Math.abs(w[2]) > 1e-9 ? [planeH(-1, -1), planeH(1, -1), planeH(1, 1), planeH(-1, 1), planeOn] : null) : [0, 0, 0, 0, planeOn];
  // boundary circle: x² + y² + (w₁x + w₂y + b)/w₃ = 0 (lift); or f = 0 contour on the floor (rbf)
  const ring = useMemo(() => {
    if (mode !== "lift" || !w || Math.abs(w[2]) < 1e-9) return [] as [number, number, number][][];
    const cx = -w[0] / (2 * w[2]);
    const cy = -w[1] / (2 * w[2]);
    const r2 = cx * cx + cy * cy - model.b / w[2];
    if (!(r2 > 0)) return [];
    const r = Math.sqrt(r2);
    const loop = (lifted: boolean): [number, number, number][] =>
      Array.from({ length: 97 }, (_, k) => {
        const a = (k / 96) * 2 * Math.PI;
        const x = cx + r * Math.cos(a);
        const yy = cy + r * Math.sin(a);
        return [x * S, lifted ? t * H * (x * x + yy * yy) + 0.005 : 0.005, -yy * S];
      });
    return planeOn > 0.5 ? [loop(true), loop(false)] : planeOn > 0 ? [loop(false)] : [];
  }, [mode, w, model.b, t, planeOn]);

  const value = task?.on === "lift" ? t : task?.on === "gamma" ? gamma : task?.on === "sv" ? model.sv.length : acc;
  const done = useTask(task, value);
  const lPhi = useLink("phi");
  const lPlane = useLink("plane");
  const lB = useLink("boundary");

  const dot =
    mode === "lift"
      ? t < 0.05
        ? { pose: "think" as const, say: "Flat: try any straight line. Blue is trapped inside orange. Now press Lift!" }
        : t < 0.99
          ? { pose: "point" as const, say: "Each point rises by its distance from the centre, squared. Blue stays low, orange floats up…" }
          : { pose: "cheer" as const, say: `A flat sheet now splits them (${Math.round(acc * 100)}% right). Seen from above, the cut is a circle!` }
      : gamma > 30
        ? { pose: "oops" as const, say: "Huge γ: a spike under every point. It memorises the dots and guesses blindly between them." }
        : gamma < 0.3
          ? { pose: "think" as const, say: "Tiny γ: one gentle hill, too smooth to bend around the rings." }
          : { pose: "cheer" as const, say: `The RBF hill rises under orange, dips under blue; the green sheet at height 0 cuts it (${Math.round(acc * 100)}% right).` };

  const desc = `${mode === "lift" ? `Explicit lift to x²+y², lifted ${Math.round(t * 100)}%` : `RBF kernel, gamma ${fmt(gamma, 2)}`}. Training accuracy ${Math.round(acc * 100)}%, ${model.sv.length} support vectors, ${pts.length} points.`;

  const top = (
    <div className="relative aspect-square w-full overflow-hidden rounded-lg border border-line">
      <Heatmap grid={grid2} n={N2} mode="binary" strength={0.45 * reveal} className="absolute inset-0 h-full w-full" />
      <PlanePoints
        points={pts}
        editable
        mode={tool}
        activeClass={cls}
        onClass={setCls}
        onChange={setPts}
        label="Points (top view)"
        r={6}
      >
        <PlaneGrid ticks={false} />
        <path d={boundary2} stroke="var(--link-4)" strokeWidth={lB.on ? 6 : 3.5} fill="none" opacity={reveal} {...lB.props} />
      </PlanePoints>
      <span className="pointer-events-none absolute left-1.5 top-1 rounded bg-surface/80 px-1 text-[11px] text-muted">top view</span>
    </div>
  );

  return (
    <Frame
      title={title}
      desc={desc}
      controls={
        <>
          {modes && (
            <Pills
              label="Height"
              value={mode}
              options={[
                { v: "lift", label: "x² + y²" },
                { v: "rbf", label: "RBF kernel" },
              ]}
              onChange={(v) => {
                setMode(v);
                announce(v === "lift" ? "Height is distance squared." : "Height is the RBF decision value.");
              }}
            />
          )}
          <Button
            onClick={() => {
              if (t >= 1) {
                setT(0);
                setLifting(false);
              } else if (reduced) setT(1);
              else setLifting(true);
            }}
            pressed={t >= 1}
          >
            {t >= 1 ? "↓ Flatten" : "↑ Lift!"}
          </Button>
          <span {...lPhi.props} className="contents">
            <Slider label="lift" value={t} min={0} max={1} step={0.01} onChange={(v) => { setLifting(false); setT(v); }} format={(v) => `${Math.round(v * 100)}%`} color="var(--link-3)" />
          </span>
          {mode === "rbf" && <Slider label="γ" value={logG} min={-1} max={2} step={0.05} onChange={setLogG} format={(v) => fmt(10 ** v, 10 ** v < 1 ? 2 : 1)} />}
          {gl && (
            <Pills
              label="Camera"
              value={view}
              options={[
                { v: "angled", label: "Angled" },
                { v: "side", label: "Side" },
                { v: "top", label: "Top" },
              ]}
              onChange={setView}
            />
          )}
          <Pills
            label="Points"
            value={tool === "add" ? `add${cls}` : tool}
            options={[
              { v: "move", label: "Drag" },
              { v: "add0", label: "+ blue" },
              { v: "add1", label: "+ orange" },
              { v: "erase", label: "Erase" },
            ]}
            onChange={(v) => {
              if (v === "add0" || v === "add1") {
                setTool("add");
                setCls(v === "add0" ? 0 : 1);
              } else setTool(v as EditMode);
            }}
          />
          <Button onClick={() => setPts(initial)}>Reset points</Button>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className={gl === false ? "mx-auto max-w-[420px]" : "grid grid-cols-1 gap-3 sm:grid-cols-[1.45fr_1fr]"}>
        {gl !== false && (
          <div className="h-72 w-full overflow-hidden rounded-xl bg-black sm:h-[22rem]">
            {gl && (
              <Canvas camera={{ position: CAM.angled, fov: 42 }} dpr={[1, 2]} frameloop="demand" aria-hidden>
                <OrbitControls makeDefault enableZoom={false} enablePan={false} target={[0, 0.35, 0]} />
                <Scene pts={pts} heights={heights} surf={surf} plane={plane} ring={ring} planeOn={planeOn} reveal={reveal} hl={{ plane: lPlane.on, boundary: lB.on, phi: lPhi.on }} view={view} />
              </Canvas>
            )}
          </div>
        )}
        <div className="flex flex-col gap-2">
          {top}
          <div className="grid grid-cols-2 gap-1.5 text-sm">
            <Readout label="training accuracy" value={`${Math.round(acc * 100)}%`} color={acc > 0.95 ? "var(--ok)" : "var(--ink)"} />
            <Readout label="support vectors" value={String(model.sv.length)} color="var(--link-3)" />
          </div>
          <p className="text-xs text-muted">
            <span style={{ color: "var(--link-3)" }} {...lPhi.props}>┆ height</span> · <span style={{ color: "var(--link-2)" }} {...lPlane.props}>■ cutting plane</span> · <span style={{ color: "var(--link-4)" }} {...lB.props}>◯ boundary</span>
          </p>
        </div>
      </div>
      <div className="mt-2">
        <Mascot pose={dot.pose} say={dot.say} size={48} />
      </div>
    </Frame>
  );
}

export const demo: KernelLiftProps = { mode: "lift", lift: 1 };
