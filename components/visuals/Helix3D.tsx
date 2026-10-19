"use client";
// @visual view
import { useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Line } from "@react-three/drei";
import * as THREE from "three";
import { Button, Frame, PlayButton, Slider, fmt } from "./shared";
import { UnitCircle } from "./UnitCircle";
import { useReducedMotion } from "@/components/ui/Providers";

const TURNS = 2;
const LEN = 8; // length of the time axis
const T_MAX = TURNS * Math.PI * 2;
const X = (t: number) => (t / T_MAX) * LEN - LEN / 2;

type ViewName = "angled" | "end" | "side" | "top";
// The real part (cos) runs along −z and the imaginary part (sin) along +y, so that every camera
// below shows the complex plane the right way round: end-on, +real is to the right and +imaginary
// is up (counter-clockwise turning stays counter-clockwise); from above, +real is up.
const CAMERAS: Record<ViewName, [number, number, number]> = {
  angled: [5, 2.8, 6.2],
  end: [10, 0, 0.001], // looking back down the time axis: a circle
  side: [0, 0, 12], // from the side: sine wave (time runs left → right)
  top: [0, 12, 0.001], // from above: cosine wave
};
const VIEW_TEXT: Record<ViewName, string> = {
  angled: "A helix: e^(iθ) spinning while time moves forward.",
  end: "End-on, time disappears: you see the unit circle.",
  side: "From the side you see only the height: sin θ.",
  top: "From above you see only the left-right part: cos θ.",
};

function supportsWebGL() {
  try {
    const c = document.createElement("canvas");
    return !!(c.getContext("webgl2") || c.getContext("webgl")) && (navigator.hardwareConcurrency ?? 4) >= 4;
  } catch {
    return false;
  }
}

function Rig({ view }: { view: ViewName }) {
  const { camera } = useThree();
  const target = useMemo(() => new THREE.Vector3(...CAMERAS[view]), [view]);
  const reduced = useReducedMotion();
  useFrame(() => {
    camera.position.lerp(target, reduced ? 1 : 0.06);
    camera.lookAt(0, 0, 0);
  });
  return null;
}

function Scene({ theta }: { theta: number }) {
  const helix = useMemo(() => {
    const pts: [number, number, number][] = [];
    for (let i = 0; i <= 400; i++) {
      const t = (i / 400) * T_MAX;
      pts.push([X(t), Math.sin(t), -Math.cos(t)]);
    }
    return pts;
  }, []);
  const traced = helix.slice(0, Math.max(2, Math.round((theta / T_MAX) * 400)));
  const p: [number, number, number] = [X(theta), Math.sin(theta), -Math.cos(theta)];
  const ink = "#ffffff";
  return (
    <>
      <Line points={[[-LEN / 2 - 0.5, 0, 0], [LEN / 2 + 0.5, 0, 0]]} color="#666" lineWidth={1} />
      <Line points={helix} color="#444" lineWidth={1.5} />
      <Line points={traced} color="#ff7a00" lineWidth={3} />
      {/* real part (cos) and imaginary part (sin) as coloured legs */}
      <Line points={[[p[0], 0, 0], [p[0], 0, p[2]]]} color="#56b4e9" lineWidth={3} />
      <Line points={[[p[0], 0, p[2]], p]} color="#009e73" lineWidth={3} />
      <mesh position={p}>
        <sphereGeometry args={[0.12, 24, 24]} />
        <meshBasicMaterial color="#ff7a00" />
      </mesh>
      <mesh position={[p[0], 0, 0]} rotation={[0, Math.PI / 2, 0]}>
        <ringGeometry args={[0.99, 1.01, 64]} />
        <meshBasicMaterial color={ink} transparent opacity={0.25} side={THREE.DoubleSide} />
      </mesh>
    </>
  );
}

export type Helix3DProps = { title?: string; autoplay?: boolean };

/** e^{iθ} through time: a helix whose end view is the circle and side views are sin and cos. */
export function Helix3D({ title = "e^(iθ) as a spiral through time", autoplay = true }: Helix3DProps) {
  const [gl, setGl] = useState<boolean | null>(null);
  const [theta, setTheta] = useState(0);
  const [view, setView] = useState<ViewName>("angled");
  const [playing, setPlaying] = useState(autoplay);
  const reduced = useReducedMotion();
  const last = useRef(0);

  useEffect(() => setGl(supportsWebGL()), []);

  useEffect(() => {
    if (!playing || reduced || !gl) return;
    let raf = requestAnimationFrame(function loop(now) {
      const dt = last.current ? Math.min(0.05, (now - last.current) / 1000) : 0;
      last.current = now;
      setTheta((t) => (t + dt * 1.2) % T_MAX);
      raf = requestAnimationFrame(loop);
    });
    return () => {
      cancelAnimationFrame(raf);
      last.current = 0;
    };
  }, [playing, reduced, gl]);

  if (gl === false) return <UnitCircle wave="both" title={`${title} (2D fallback)`} />;

  const shown = reduced && !playing ? Math.PI * 1.25 : theta;
  return (
    <Frame
      title={title}
      desc={VIEW_TEXT[view]}
      controls={
        <>
          <PlayButton playing={playing} onToggle={() => setPlaying((p) => !p)} />
          <div className="flex flex-wrap gap-2" role="group" aria-label="Camera view">
            {(Object.keys(CAMERAS) as ViewName[]).map((v) => (
              <Button key={v} pressed={view === v} onClick={() => setView(v)}>
                {v === "end" ? "End-on → circle" : v === "side" ? "Side → sin" : v === "top" ? "Top → cos" : "Angled"}
              </Button>
            ))}
          </div>
          <Slider label="θ" value={Number(shown.toFixed(2))} min={0} max={Number(T_MAX.toFixed(2))} step={0.01} onChange={(v) => { setPlaying(false); setTheta(v); }} format={(v) => `${fmt(v / Math.PI)}π`} />
          <p className="text-sm text-muted" aria-live="polite">{VIEW_TEXT[view]}</p>
        </>
      }
    >
      <div className="h-72 w-full overflow-hidden rounded-xl bg-black sm:h-96">
        {gl && (
          <Canvas camera={{ position: CAMERAS.angled, fov: 40 }} dpr={[1, 2]} aria-hidden>
            <Rig view={view} />
            <Scene theta={shown} />
          </Canvas>
        )}
      </div>
    </Frame>
  );
}

export const demo: Helix3DProps = { autoplay: false };
