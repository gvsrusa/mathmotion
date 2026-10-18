"use client";
// @visual view
// @height 620
import { useMemo, useState } from "react";
import { Canvas } from "@react-three/fiber";
import { Line, OrbitControls } from "@react-three/drei";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { Choice } from "../algebra2/kit";
import { HEX, useCoarsePointer, useWebGL } from "../multivar/common";
import { SurfaceMesh, SurfaceSVG, hexRgb, useOnScreen } from "./kit3d";
import { GLUINGS, glueStep, klein, mobius, mobiusNormal, type P2, type P3 } from "@/lib/math/topology";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

type Mode = "mobius" | "klein" | "glue";
export type MobiusKleinProps = {
  /** "mobius" (3D strip with a walking ant), "klein" (Klein bottle immersion), "glue" (square gluing diagrams). */
  mode?: Mode;
  /** Show the mode switch. */
  modeToggle?: boolean;
  /** Gluing diagram to start on: "cylinder" | "mobius" | "torus" | "klein" | "rp2". */
  gluing?: string;
  /** Force the SVG renderer. */
  flat?: boolean;
  autoplay?: boolean;
  title?: string;
  /** on: "laps" (ant laps round the strip), "flips" (mirror flips of the walker in the gluing diagram), "steps" (walker steps). */
  task?: TaskSpec & { on?: "laps" | "flips" | "steps" };
};

const MW = 0.5;
const SR: [number, number] = [-1, 1];
const strip = mobius(MW);
const antAt = (s: number): P3 => {
  const p = strip(s, 0);
  const n = mobiusNormal(s);
  return [p[0] + 0.07 * n[0], p[1] + 0.07 * n[1], p[2] + 0.07 * n[2]];
};
const STRIP_C = hexRgb(HEX[1]);
const STRIP_D = hexRgb("#2c6f99");
const KLEIN_C = hexRgb(HEX[2]);
const KLEIN_D = hexRgb(HEX[4]);

/**
 * MobiusKlein — one-sided surfaces. **Möbius:** an ant (orange) walks along the centre line of a Möbius
 * strip; after one lap it is on the *other side* of the paper at the same spot, after two laps it is home —
 * the strip has one side and one edge. **Klein:** the Klein bottle, a closed one-sided surface, drawn as an
 * immersion in 3D (it must pass through itself; in 4D it would not). **Glue:** the square with edge arrows
 * for cylinder, Möbius strip, torus, Klein bottle and ℝP². Walk the "F" across an edge: through a twisted
 * edge (arrows opposite) it comes back mirror-imaged. Links: "edge" (slot 5, glued edges / the strip's
 * edge), "ant" (slot 4, the walker), "side" (slot 1, the surface).
 */
export function MobiusKlein({ mode: m0 = "mobius", modeToggle = true, gluing = "mobius", flat = false, autoplay = true, title = "One-sided surfaces", task }: MobiusKleinProps) {
  const gl = useWebGL();
  const coarse = useCoarsePointer();
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [mode, setMode] = useState<Mode>(m0);
  const [s, setS] = useState(0); // ant parameter in [0, 4π)
  const [laps, setLaps] = useState(0);
  const [playing, setPlaying] = useState(autoplay);
  const [rotate, setRotate] = useState(false);
  const [yaw, setYaw] = useState(0.3);
  const [gid, setGid] = useState(gluing);
  const [w, setW] = useState<{ p: P2; flip: boolean; flips: number; steps: number; trail: P2[][] }>({ p: [0.3, 0.5], flip: false, flips: 0, steps: 0, trail: [[[0.3, 0.5]]] });
  const L = { edge: useLink("edge"), ant: useLink("ant"), side: useLink("side") };
  const G = GLUINGS.find((g) => g.id === gid) ?? GLUINGS[1];

  const [box, onScreen] = useOnScreen<HTMLDivElement>();
  useRaf(playing && mode === "mobius" && onScreen, (dt) => {
    const ns = s + dt * 1.1;
    if (Math.floor(ns / (2 * Math.PI)) > Math.floor(s / (2 * Math.PI))) {
      setLaps((k) => k + 1);
      const l = laps + 1;
      announce(l % 2 ? "One lap: the ant is on the other side of the paper!" : "Two laps: the ant is home again.");
    }
    setS(ns % (4 * Math.PI));
  });
  const shownS = reduced && playing ? 2 * Math.PI + 0.001 : s;
  const otherSide = Math.floor(shownS / (2 * Math.PI)) % 2 === 1;
  const trail = useMemo(() => {
    const pts: P3[] = [];
    const N = Math.max(2, Math.ceil(shownS * 18));
    for (let i = 0; i <= N; i++) pts.push(antAt((shownS * i) / N));
    return pts;
  }, [shownS]);

  const step = (d: P2) => {
    const r = glueStep(G, w.p, d);
    const nf = r.flipped ? !w.flip : w.flip;
    const wrapped = Math.abs(r.p[0] - (w.p[0] + d[0])) > 1e-9 || Math.abs(r.p[1] - (w.p[1] + d[1])) > 1e-9;
    const trailN = wrapped ? [...w.trail, [r.p]] : [...w.trail.slice(0, -1), [...w.trail[w.trail.length - 1], r.p]];
    setW({ p: r.p, flip: nf, flips: w.flips + (r.flipped ? 1 : 0), steps: w.steps + 1, trail: trailN.slice(-12) });
    if (r.flipped) announce("Crossed a twisted edge: the F is now mirror-imaged.");
    else if (r.blocked) announce("That is a free edge — the walker cannot go further.");
    else if (wrapped) announce("Crossed a glued edge: same orientation.");
  };
  const value = task?.on === "flips" ? w.flips : task?.on === "steps" ? w.steps : laps;
  const done = useTask(task, value);
  const useSvg = flat || gl === false;

  // ---------------- gluing diagram ----------------
  const Q = 180;
  const sq = (p: P2) => [-Q / 2 + p[0] * Q, Q / 2 - p[1] * Q] as const;
  const arrow = (x1: number, y1: number, x2: number, y2: number, heads: 1 | 2, key: string, free: boolean) => {
    if (free) return <line key={key} x1={x1} y1={y1} x2={x2} y2={y2} stroke="var(--muted)" strokeWidth={4} strokeLinecap="round" />;
    const mx = (x1 + x2) / 2;
    const my = (y1 + y2) / 2;
    const ux = (x2 - x1) / Math.hypot(x2 - x1, y2 - y1);
    const uy = (y2 - y1) / Math.hypot(x2 - x1, y2 - y1);
    const head = (o: number) => {
      const hx = mx + ux * o;
      const hy = my + uy * o;
      return `M${hx - ux * 10 - uy * 7},${hy - uy * 10 + ux * 7} L${hx},${hy} L${hx - ux * 10 + uy * 7},${hy - uy * 10 - ux * 7}`;
    };
    return (
      <g key={key} {...L.edge.props}>
        <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="var(--accent)" strokeWidth={L.edge.on ? 5 : 3} />
        <path d={heads === 1 ? head(6) : `${head(0)} ${head(12)}`} fill="none" stroke="var(--accent)" strokeWidth={3} strokeLinejoin="round" />
      </g>
    );
  };
  const h = Q / 2;
  const edges = [
    // left & right: pair a (single arrow). left points up; right up (same) or down (flip)
    arrow(-h, h, -h, -h, 1, "l", G.lr === "none"),
    G.lr === "flip" ? arrow(h, -h, h, h, 1, "r", false) : arrow(h, h, h, -h, 1, "r", G.lr === "none"),
    // bottom & top: pair b (double arrow). bottom points right; top right (same) or left (flip)
    arrow(-h, h, h, h, 2, "b", G.tb === "none"),
    G.tb === "flip" ? arrow(h, -h, -h, -h, 2, "t", false) : arrow(-h, -h, h, -h, 2, "t", G.tb === "none"),
  ];
  const [wx, wy] = sq(w.p);

  return (
    <Frame
      title={title}
      desc={
        mode === "glue"
          ? `${G.label} gluing diagram. Walker at (${fmt(w.p[0])}, ${fmt(w.p[1])}), ${w.flip ? "mirror-imaged" : "normal"}; ${w.flips} flips. ${G.orientable ? "Orientable." : "Not orientable."}`
          : mode === "mobius"
            ? `Möbius strip. The ant has done ${laps} laps and is on the ${otherSide ? "other side" : "starting side"}.`
            : "Klein bottle immersed in 3D, passing through itself."
      }
      controls={
        <>
          {modeToggle && (
            <Choice
              label="Show"
              value={mode}
              onChange={setMode}
              options={[
                { id: "mobius", label: "Möbius" },
                { id: "klein", label: "Klein" },
                { id: "glue", label: "gluing" },
              ]}
            />
          )}
          {mode === "mobius" && <PlayButton playing={playing} onToggle={() => setPlaying((p) => !p)} />}
          {mode !== "glue" && useSvg && <Slider label="turn" value={yaw} min={-1.5} max={1.5} step={0.05} onChange={setYaw} format={(v) => fmt(v)} />}
          {mode !== "glue" && !useSvg && coarse && (
            <Button pressed={rotate} onClick={() => setRotate((r) => !r)}>
              ✋ Rotate
            </Button>
          )}
          {mode === "glue" && (
            <>
              <Choice
                label="Glue"
                value={gid}
                onChange={(v) => {
                  setGid(v);
                  setW({ p: [0.3, 0.5], flip: false, flips: 0, steps: 0, trail: [[[0.3, 0.5]]] });
                }}
                options={GLUINGS.map((g) => ({ id: g.id, label: g.label.replace(" strip", "").replace("Projective plane ", "") }))}
              />
              <div role="group" aria-label="Walk" className="flex gap-1.5">
                {(
                  [
                    ["←", [-0.1, 0]],
                    ["↑", [0, 0.1]],
                    ["↓", [0, -0.1]],
                    ["→", [0.1, 0]],
                  ] as [string, P2][]
                ).map(([lab, d]) => (
                  <Button key={lab} onClick={() => step(d)}>
                    <span aria-hidden>{lab}</span>
                    <span className="sr-only">{`walk ${lab === "←" ? "left" : lab === "→" ? "right" : lab === "↑" ? "up" : "down"}`}</span>
                  </Button>
                ))}
              </div>
            </>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div ref={box}>
        {mode === "glue" ? (
          <div className="grid items-center gap-3 md:grid-cols-[3fr_2fr]">
            <svg
              viewBox="-125 -120 250 240"
              className="mx-auto w-full max-w-sm select-none outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]"
              role="group"
              tabIndex={0}
              aria-label={`${G.label} gluing square. Arrow keys walk the F.`}
              onKeyDown={(e) => {
                const d: Record<string, P2> = { ArrowLeft: [-0.1, 0], ArrowRight: [0.1, 0], ArrowUp: [0, 0.1], ArrowDown: [0, -0.1] };
                if (!d[e.key]) return;
                e.preventDefault();
                step(d[e.key]);
              }}
            >
              <rect x={-h} y={-h} width={Q} height={Q} fill="var(--link-1)" fillOpacity={L.side.on ? 0.3 : 0.12} {...L.side.props} />
              {w.trail.map((seg, i) => (
                <polyline key={i} points={seg.map((p) => sq(p).join(",")).join(" ")} fill="none" stroke="var(--link-4)" strokeWidth={2} strokeDasharray="3 3" opacity={0.7} />
              ))}
              {edges}
              <text x={-h - 14} y={4} fontSize={13} fill="var(--accent)" textAnchor="middle">
                {G.lr === "none" ? "" : "a"}
              </text>
              <text x={h + 14} y={4} fontSize={13} fill="var(--accent)" textAnchor="middle">
                {G.lr === "none" ? "" : "a"}
              </text>
              <text x={0} y={-h - 8} fontSize={13} fill="var(--accent)" textAnchor="middle">
                {G.tb === "none" ? "" : "b"}
              </text>
              <text x={0} y={h + 18} fontSize={13} fill="var(--accent)" textAnchor="middle">
                {G.tb === "none" ? "" : "b"}
              </text>
              <g transform={`translate(${wx},${wy}) scale(${w.flip ? -1 : 1},1)`} {...L.ant.props}>
                <circle r={14} fill="var(--surface)" stroke="var(--link-4)" strokeWidth={L.ant.on ? 4 : 2} />
                <text dy="0.36em" textAnchor="middle" fontSize={18} fontWeight={800} fill="var(--link-4)">
                  F
                </text>
              </g>
            </svg>
            <div className="space-y-1 text-sm">
              <p className="font-semibold">{G.label}</p>
              <p className="text-muted">Matching arrows are glued so the arrows line up.</p>
              <p>
                walker: <span style={{ color: "var(--link-4)" }}>{w.flip ? "mirror-imaged F" : "normal F"}</span> · flips {w.flips}
              </p>
              <p className={G.orientable ? "text-ok" : "text-bad"}>{G.orientable ? "orientable: the F never flips" : "non-orientable: some loop flips the F"}</p>
              <p className="font-mono text-muted">χ = {G.chi}</p>
            </div>
          </div>
        ) : useSvg ? (
          mode === "mobius" ? (
            <SurfaceSVG
              S={strip}
              nu={72}
              nv={6}
              vr={SR}
              yaw={yaw}
              pitch={-0.9}
              scale={80}
              fill={() => "var(--link-1)"}
              label={`Möbius strip with the ant on the ${otherSide ? "other" : "starting"} side`}
              extra={(proj) => {
                const pts = trail.map((p) => proj(p));
                const a = proj(antAt(shownS));
                return (
                  <>
                    <polyline points={pts.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ")} fill="none" stroke="var(--link-4)" strokeWidth={2.5} />
                    <circle cx={a[0]} cy={a[1]} r={6} fill="var(--accent)" stroke="var(--bg)" strokeWidth={1.5} />
                  </>
                );
              }}
            />
          ) : (
            <SurfaceSVG
              S={klein}
              nu={60}
              nv={20}
              yaw={yaw}
              pitch={-0.2}
              scale={58}
              fill={(i) => (i < 30 ? "var(--link-2)" : "var(--link-4)")}
              label="Klein bottle immersed in three dimensions"
            />
          )
        ) : (
          <div className="h-72 w-full overflow-hidden rounded-xl bg-black sm:h-96">
            {gl && (
              <Canvas camera={{ position: mode === "mobius" ? [0, -2.9, 3.1] : [0, 0.3, 7.2], fov: 42 }} dpr={[1, 1.5]} frameloop="demand" aria-hidden>
                <ambientLight intensity={0.55} />
                <directionalLight position={[3, 4, 5]} intensity={1.5} />
                <directionalLight position={[-3, -4, -2]} intensity={0.6} />
                {mode === "mobius" ? (
                  <>
                    <SurfaceMesh key="m" S={strip} nu={120} nv={8} vr={SR} color={(i, j) => (j === 0 || j === 8 ? STRIP_D : STRIP_C)} />
                    <Line points={trail} color={HEX[4]} lineWidth={3} />
                    <mesh position={antAt(shownS)}>
                      <sphereGeometry args={[0.085, 20, 20]} />
                      <meshBasicMaterial color={HEX[5]} />
                    </mesh>
                    <Line
                      points={Array.from({ length: 241 }, (_, i) => strip((4 * Math.PI * i) / 240, 1))}
                      color={L.edge.on ? HEX[5] : "#bbbbbb"}
                      lineWidth={L.edge.on ? 4 : 1.5}
                    />
                  </>
                ) : (
                  <group rotation={[0, 0.4, 0]}>
                    <SurfaceMesh key="k" S={klein} nu={90} nv={30} color={(i) => (i < 45 ? KLEIN_C : KLEIN_D)} opacity={0.8} />
                  </group>
                )}
                {(!coarse || rotate) && <OrbitControls makeDefault enableZoom={false} enablePan={false} />}
              </Canvas>
            )}
          </div>
        )}
      </div>
      {mode === "mobius" && (
        <p className="mt-2 text-center text-sm" aria-live="polite">
          laps {laps} · ant is on the <span style={{ color: otherSide ? "var(--accent)" : "var(--link-1)" }}>{otherSide ? "other side" : "starting side"}</span> — one side, one
          edge
        </p>
      )}
      {mode === "klein" && <p className="mt-2 text-center text-sm text-muted">In 3D the neck must pass through the wall; in 4D it would slip past without touching.</p>}
    </Frame>
  );
}

export const demo: MobiusKleinProps = { mode: "mobius" };
