"use client";
// @visual view
// @height 600
import { useMemo, useState } from "react";
import { Canvas } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { HEX, useCoarsePointer, useWebGL } from "../multivar/common";
import { SurfaceMesh, SurfaceSVG, hexRgb, useOnScreen } from "./kit3d";
import { HANDLE_FRACTION, eulerChar, morphTorus, mug, sampleSurface, type P3, type Surface } from "@/lib/math/topology";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type MugDonutProps = {
  /** Morph parameter: 0 = donut (torus), 1 = coffee mug. */
  t?: number;
  /** Start the back-and-forth animation. */
  autoplay?: boolean;
  /** Force the SVG renderer (no WebGL). */
  flat?: boolean;
  title?: string;
  /** on: "t" (morph parameter, 0–1), "holes" (always 1 — use with a Exercise-style prompt). */
  task?: TaskSpec & { on?: "t" | "holes" };
};

const NU = 200;
const NV = 64;
const H_ROWS = Math.round(NU * HANDLE_FRACTION);
const BODY = hexRgb(HEX[1]);
const HANDLE = hexRgb(HEX[5]);
const ease = (x: number) => x * x * (3 - 2 * x);
const TAU = Math.PI * 2;
/** Sample torus and mug once on the render grid; the morph is then a cheap per-vertex lerp. */
const gridPair = (nu: number, nv: number) => ({ nu, nv, A: sampleSurface(morphTorus, nu, nv), B: sampleSurface(mug, nu, nv) });
function lerpGrid(g: { nu: number; nv: number; A: P3[][]; B: P3[][] }, t: number): Surface {
  return (u, v) => {
    const i = Math.min(g.nu, Math.max(0, Math.round((u / TAU) * g.nu)));
    const j = Math.min(g.nv, Math.max(0, Math.round((v / TAU) * g.nv)));
    const a = g.A[i][j];
    const b = g.B[i][j];
    return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
  };
}

/**
 * MugDonut — a donut (torus) smoothly becomes a coffee mug. Both are the same parametric surface
 * (u, v) ↦ (1 − t)·torus(u, v) + t·mug(u, v): the orange band of the donut becomes the handle, the blue band
 * is pushed into the cup. Nothing is cut or glued, so the hole count (genus 1) and Euler characteristic
 * χ = 2 − 2g = 0 never change. Drag to orbit (✋ Rotate on touch screens); the slider or ▶ runs the morph.
 * Falls back to a flat-shaded SVG renderer without WebGL.
 * Links: "handle" (slot 5, handle band / the hole), "body" (slot 1, the cup band), "genus" (slot 2, readout).
 */
export function MugDonut({ t: t0 = 0, autoplay = false, flat = false, title = "Donut ↔ coffee mug", task }: MugDonutProps) {
  const gl = useWebGL();
  const coarse = useCoarsePointer();
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [t, setT] = useState(t0);
  const [playing, setPlaying] = useState(autoplay);
  const [dir, setDir] = useState(1);
  const [rotate, setRotate] = useState(false);
  const [yaw, setYaw] = useState(0.5);
  const L = { handle: useLink("handle"), body: useLink("body"), genus: useLink("genus") };
  const [box, onScreen] = useOnScreen<HTMLDivElement>();
  useRaf(playing && onScreen, (dt) => {
    let nt = t + dir * dt * 0.35;
    if (nt >= 1 || nt <= 0) {
      nt = Math.min(1, Math.max(0, nt));
      setDir(-dir);
    }
    setT(nt);
  });
  const shown = reduced && playing ? 0.5 : t;
  const useSvg0 = flat || gl === false;
  const grids = useMemo(() => (useSvg0 ? gridPair(64, 18) : gridPair(NU, NV)), [useSvg0]);
  const Sshown = useMemo(() => lerpGrid(grids, ease(shown)), [grids, shown]);
  const value = task?.on === "holes" ? 1 : t;
  const done = useTask(task, value);
  const useSvg = flat || gl === false;
  const colorAt = (i: number) => (i <= H_ROWS ? HANDLE : BODY);
  const stage = t < 0.15 ? "a donut" : t > 0.85 ? "a coffee mug" : "somewhere in between";

  return (
    <Frame
      title={title}
      desc={`Morph ${Math.round(t * 100)}% from donut to mug: ${stage}. Holes: 1. Euler characteristic 0.`}
      controls={
        <>
          <PlayButton playing={playing} onToggle={() => setPlaying((p) => !p)} />
          <Slider
            label="donut → mug"
            value={t}
            min={0}
            max={1}
            step={0.01}
            onChange={(v) => {
              setT(v);
              setPlaying(false);
              if (v === 0 || v === 1) announce(v ? "A coffee mug. Still one hole." : "A donut. One hole.");
            }}
            format={(v) => `${Math.round(v * 100)}%`}
          />
          {useSvg && <Slider label="turn" value={yaw} min={-1.5} max={1.5} step={0.05} onChange={setYaw} format={(v) => fmt(v)} />}
          {!useSvg && coarse && (
            <Button pressed={rotate} onClick={() => setRotate((r) => !r)}>
              ✋ Rotate
            </Button>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="relative" ref={box}>
        {useSvg ? (
          <SurfaceSVG
            S={Sshown}
            nu={64}
            nv={18}
            yaw={yaw}
            pitch={-0.35}
            scale={62}
            fill={(i) => (i <= Math.round(64 * HANDLE_FRACTION) ? "var(--accent)" : "var(--link-1)")}
            label={`Surface ${Math.round(t * 100)}% of the way from donut to mug`}
          />
        ) : (
          <div className="h-72 w-full overflow-hidden rounded-xl bg-black sm:h-96">
            {gl && (
              <Canvas camera={{ position: [0.7, 2.3, 4.1], fov: 42 }} dpr={[1, 1.5]} frameloop="demand" aria-hidden>
                <ambientLight intensity={0.55} />
                <directionalLight position={[3, 4, 5]} intensity={1.6} />
                <directionalLight position={[-4, -2, -3]} intensity={0.5} />
                <group rotation={[0, -0.5, 0]}>
                  <SurfaceMesh S={Sshown} nu={NU} nv={NV} color={(i) => colorAt(i)} />
                </group>
                {(!coarse || rotate) && <OrbitControls makeDefault enableZoom={false} enablePan={false} />}
              </Canvas>
            )}
          </div>
        )}
        <p className="pointer-events-none absolute left-3 top-2 rounded-lg bg-surface/80 px-2 py-1 font-mono text-sm tabular-nums" {...L.genus.props}>
          <span style={{ color: "var(--link-2)" }} className={L.genus.on ? "underline" : ""}>
            holes g = 1 · χ = {eulerChar(1)}
          </span>
        </p>
      </div>
      <p className="mt-2 flex flex-wrap justify-center gap-x-4 gap-y-1 text-sm">
        <span style={{ color: "var(--accent)" }} className={L.handle.on ? "underline" : ""} {...L.handle.props}>
          ■ handle band
        </span>
        <span style={{ color: "var(--link-1)" }} className={L.body.on ? "underline" : ""} {...L.body.props}>
          ■ cup band
        </span>
        <span className="text-muted">{stage} — nothing torn, nothing glued</span>
      </p>
    </Frame>
  );
}

export const demo: MugDonutProps = { t: 0.5 };
