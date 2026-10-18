"use client";
// @visual ssr
// @height 600
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, useRaf } from "../shared";
import { Choice } from "../algebra2/kit";
import { SurfaceSVG } from "./kit3d";
import { circleLoop, shrinkLoop, torus, torusLoop, windingNumber, wrapSegments, type P2 } from "@/lib/math/topology";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

type Space = "plane" | "punctured" | "torus";
export type LoopShrinkProps = {
  /** "plane" (every loop shrinks), "punctured" (plane with a hole at 0), "torus" (flat square with opposite sides glued). */
  space?: Space;
  /** Show the space switch. */
  spaceToggle?: boolean;
  /** Torus loop class aᵐbⁿ to start with. */
  m?: number;
  n?: number;
  title?: string;
  /**
   * on: "winding" (winding number round the hole), "stuck" (1 when the shrinking loop snagged on the hole),
   * "shrunk" (1 when the loop shrank all the way to a point), "m" / "n" (torus class aᵐbⁿ).
   */
  task?: TaskSpec & { on?: "winding" | "stuck" | "shrunk" | "m" | "n" };
};

const HOLE = { c: [0, 0] as P2, r: 0.16 };
const PRESETS: { id: string; label: string; loop: () => P2[] }[] = [
  { id: "around", label: "round the hole", loop: () => circleLoop([0, 0], 1.2) },
  { id: "beside", label: "beside it", loop: () => circleLoop([1.05, 0.85], 0.55) },
  { id: "twice", label: "twice round", loop: () => circleLoop([0, 0], 1.25, 2, 240).map(([x, y], i) => [x * (1 - 0.18 * (i / 240)), y * (1 - 0.18 * (i / 240))] as P2) },
  { id: "back", label: "backwards", loop: () => circleLoop([0, 0], 1.0, -1) },
];
const rotateTo = (loop: P2[]): P2[] => {
  // start the loop at its rightmost point (base point on the right)
  let k = 0;
  loop.forEach((p, i) => p[0] > loop[k][0] && (k = i));
  return [...loop.slice(k), ...loop.slice(0, k)];
};

/**
 * LoopShrink — the fundamental group as "loops you can or can't shrink". In the **plane** every loop slides
 * down to its base point. In the **punctured plane** a loop round the hole snags on it: its **winding
 * number** (how many times it goes round, with sign) cannot change, so π₁ = ℤ. Draw your own loop with the
 * pointer, or pick a preset, then press ▶ / drag "shrink". On the **torus** (a square with opposite sides
 * glued) a straight loop of class aᵐbⁿ wraps m times across and n times up; only a⁰b⁰ shrinks: π₁ = ℤ².
 * Links: "loop" (slot 1, the loop), "hole" (slot 5, the puncture), "a" (slot 2), "b" (slot 4), "w" (slot 3, winding number).
 */
export function LoopShrink({ space: s0 = "punctured", spaceToggle = true, m: m0 = 1, n: n0 = 0, title = "Can this loop shrink?", task }: LoopShrinkProps) {
  const [space, setSpace] = useState<Space>(s0);
  const [loop, setLoop] = useState<P2[]>(() => rotateTo(PRESETS[0].loop()));
  const [preset, setPreset] = useState("around");
  const [s, setS] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [drawing, setDrawing] = useState<P2[] | null>(null);
  const [m, setM] = useState(m0);
  const [n, setN] = useState(n0);
  const [yaw, setYaw] = useState(0.4);
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const L = { loop: useLink("loop"), hole: useLink("hole"), a: useLink("a"), b: useLink("b"), w: useLink("w") };
  const svgRef = useRef<SVGSVGElement>(null);
  const punct = space === "punctured";

  useRaf(playing, (dt) => {
    const ns = Math.min(1, s + dt * 0.5);
    setS(ns);
    if (ns >= 1) {
      setPlaying(false);
      announceEnd(ns);
    }
  });
  const base = loop[0];
  const res = useMemo(() => shrinkLoop(loop, base, s, punct ? HOLE : undefined), [loop, base, s, punct]);
  const wind = punct ? windingNumber(loop, HOLE.c) : 0;
  const stuck = res.stuck;
  const torusShrinks = m === 0 && n === 0;
  const shrunk = space === "torus" ? torusShrinks && s >= 1 : s >= 1 && !stuck;
  function announceEnd(ns: number) {
    const r = shrinkLoop(loop, base, ns, punct ? HOLE : undefined);
    if (space === "torus") announce(torusShrinks ? "Shrunk to a point." : `a^${m} b^${n} cannot shrink on the torus.`);
    else announce(r.stuck ? `Stuck on the hole: winding number ${wind}.` : "Shrunk to a point.");
  }
  const value = task?.on === "winding" ? wind : task?.on === "stuck" ? (stuck ? 1 : 0) : task?.on === "m" ? m : task?.on === "n" ? n : shrunk ? 1 : 0;
  const done = useTask(task, value);

  // plane view mapping [-2, 2]² → 240×240
  const K = 55;
  const X = (p: P2) => p[0] * K;
  const Y = (p: P2) => -p[1] * K;
  const pts = (ps: P2[]) => ps.map((p) => `${X(p).toFixed(1)},${Y(p).toFixed(1)}`).join(" ");
  const toMath = (e: React.PointerEvent): P2 => {
    const svg = svgRef.current!;
    const pt = svg.createSVGPoint();
    pt.x = e.clientX;
    pt.y = e.clientY;
    const q = pt.matrixTransform(svg.getScreenCTM()!.inverse());
    return [Math.max(-2, Math.min(2, q.x / K)), Math.max(-2, Math.min(2, -q.y / K))];
  };

  // torus: wrapped straight loop and its 3D picture
  const tl = useMemo(() => torusLoop(m, n), [m, n]);
  const segs = useMemo(() => (torusShrinks ? [] : wrapSegments(tl.map(([x, y]) => [x + 0.5 + 1e-7, y + 0.5 + 1e-7] as P2))), [tl, torusShrinks]);
  const T = useMemo(() => torus(1.25, 0.5), []);
  // on the torus the shrink pulls the loop towards the base point only when it is null-homotopic
  const shrinkT = torusShrinks ? s : Math.min(s, 0.02);

  const reset = () => {
    setS(0);
    setPlaying(false);
  };

  return (
    <Frame
      title={title}
      desc={
        space === "torus"
          ? `Torus loop a^${m} b^${n}. ${torusShrinks ? "It shrinks to a point." : "It cannot shrink."}`
          : `${punct ? "Punctured plane" : "Plane"}. Loop with winding number ${wind}. Shrink ${Math.round(s * 100)}%${stuck ? ", stuck on the hole" : ""}.`
      }
      controls={
        <>
          {spaceToggle && (
            <Choice
              label="Space"
              value={space}
              onChange={(v) => {
                setSpace(v);
                reset();
              }}
              options={[
                { id: "plane", label: "plane" },
                { id: "punctured", label: "plane − hole" },
                { id: "torus", label: "torus" },
              ]}
            />
          )}
          <PlayButton
            playing={playing}
            onToggle={() => {
              if (reduced) {
                setS(1);
                announceEnd(1);
                return;
              }
              if (s >= 1) setS(0);
              setPlaying((p) => !p);
            }}
          />
          <Slider
            label="shrink"
            value={s}
            min={0}
            max={1}
            step={0.01}
            onChange={(v) => {
              setS(v);
              setPlaying(false);
              if (v === 1) announceEnd(1);
            }}
            format={(v) => `${Math.round(v * 100)}%`}
          />
          {space !== "torus" ? (
            <Choice
              label="Loop"
              value={preset}
              onChange={(id) => {
                setPreset(id);
                setLoop(rotateTo(PRESETS.find((p) => p.id === id)!.loop()));
                reset();
              }}
              options={[...PRESETS.map(({ id, label }) => ({ id, label })), ...(preset === "drawn" ? [{ id: "drawn", label: "yours" }] : [])]}
            />
          ) : (
            <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Loop class">
              <span className="text-sm" style={{ color: "var(--link-2)" }}>
                m
              </span>
              <Button onClick={() => (setM((x) => Math.max(-3, x - 1)), reset())}>−</Button>
              <span className="w-6 text-center font-mono">{m}</span>
              <Button onClick={() => (setM((x) => Math.min(3, x + 1)), reset())}>+</Button>
              <span className="ml-2 text-sm" style={{ color: "var(--link-4)" }}>
                n
              </span>
              <Button onClick={() => (setN((x) => Math.max(-3, x - 1)), reset())}>−</Button>
              <span className="w-6 text-center font-mono">{n}</span>
              <Button onClick={() => (setN((x) => Math.min(3, x + 1)), reset())}>+</Button>
            </div>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {space !== "torus" ? (
        <>
          <svg
            ref={svgRef}
            viewBox="-120 -120 240 240"
            className="mx-auto w-full max-w-sm touch-none select-none"
            role="img"
            aria-label={`${punct ? "Plane with a hole" : "Plane"}; draw a loop with the pointer`}
            onPointerDown={(e) => {
              (e.target as Element).setPointerCapture?.(e.pointerId);
              setDrawing([toMath(e)]);
              setPlaying(false);
            }}
            onPointerMove={(e) => {
              if (!drawing || !e.buttons) return;
              const q = toMath(e);
              const l = drawing[drawing.length - 1];
              if (Math.hypot(q[0] - l[0], q[1] - l[1]) > 0.04) setDrawing([...drawing, q]);
            }}
            onPointerUp={() => {
              if (drawing && drawing.length > 12) {
                setLoop(drawing);
                setPreset("drawn");
                setS(0);
                announce(`New loop, winding number ${punct ? windingNumber(drawing, HOLE.c) : 0}.`);
              }
              setDrawing(null);
            }}
          >
            {Array.from({ length: 9 }, (_, i) => (i - 4) * 0.5).map((g) => (
              <g key={g}>
                <line x1={X([g, 0])} x2={X([g, 0])} y1={-118} y2={118} stroke="var(--grid)" />
                <line y1={Y([0, g])} y2={Y([0, g])} x1={-118} x2={118} stroke="var(--grid)" />
              </g>
            ))}
            {punct && <circle cx={0} cy={0} r={HOLE.r * K} fill="var(--bg)" stroke="var(--accent)" strokeWidth={L.hole.on ? 5 : 2.5} {...L.hole.props} />}
            {s > 0 && <polygon points={pts(loop)} fill="none" stroke="var(--link-1)" strokeOpacity={0.25} strokeWidth={1.5} strokeDasharray="4 4" />}
            <polygon
              points={pts(res.pts)}
              fill="var(--link-1)"
              fillOpacity={0.08}
              stroke="var(--link-1)"
              strokeWidth={L.loop.on ? 4.5 : 3}
              strokeLinejoin="round"
              {...L.loop.props}
            />
            {drawing && <polyline points={pts(drawing)} fill="none" stroke="var(--link-3)" strokeWidth={2.5} />}
            <circle cx={X(base)} cy={Y(base)} r={5} fill="var(--ink)" />
            <text x={X(base) + 8} y={Y(base) - 8} fontSize={11} fill="var(--ink)">
              base
            </text>
          </svg>
          <p className="mt-2 flex flex-wrap justify-center gap-x-4 gap-y-1 font-mono text-sm" aria-live="polite">
            {punct && (
              <span style={{ color: "var(--link-3)" }} className={L.w.on ? "underline" : ""} {...L.w.props}>
                winding number {wind}
              </span>
            )}
            <span className={stuck ? "text-bad" : shrunk ? "text-ok" : "text-muted"}>
              {stuck ? "✗ snagged on the hole" : shrunk ? "✓ shrank to a point" : `shrinking ${Math.round(s * 100)}%`}
            </span>
            <span className="text-muted">π₁ = {punct ? "ℤ" : "0 (trivial)"}</span>
          </p>
          <p className="mt-1 text-center text-xs text-muted">Draw a closed loop with your finger or mouse.</p>
        </>
      ) : (
        <div className="grid items-center gap-3 md:grid-cols-2">
          <svg viewBox="-115 -115 230 230" className="mx-auto w-full max-w-xs" role="img" aria-label={`Square with opposite sides glued, loop a^${m} b^${n}`}>
            <rect x={-100} y={-100} width={200} height={200} fill="var(--surface-2)" stroke="var(--line)" />
            <line x1={-100} y1={100} x2={100} y2={100} stroke="var(--link-2)" strokeWidth={L.a.on ? 5 : 3} {...L.a.props} />
            <line x1={-100} y1={-100} x2={100} y2={-100} stroke="var(--link-2)" strokeWidth={L.a.on ? 5 : 3} {...L.a.props} />
            <line x1={-100} y1={-100} x2={-100} y2={100} stroke="var(--link-4)" strokeWidth={L.b.on ? 5 : 3} {...L.b.props} />
            <line x1={100} y1={-100} x2={100} y2={100} stroke="var(--link-4)" strokeWidth={L.b.on ? 5 : 3} {...L.b.props} />
            <text x={0} y={113} textAnchor="middle" fontSize={11} fill="var(--link-2)">
              a →
            </text>
            <text x={108} y={4} fontSize={11} fill="var(--link-4)">
              b
            </text>
            {segs.map((sg, i) => (
              <polyline
                key={i}
                points={sg.map(([x, y]) => `${(-100 + x * 200 + (0.5 - x) * 200 * shrinkT).toFixed(1)},${(100 - y * 200 - (0.5 - y) * 200 * shrinkT).toFixed(1)}`).join(" ")}
                fill="none"
                stroke="var(--link-1)"
                strokeWidth={L.loop.on ? 4.5 : 3}
                {...L.loop.props}
              />
            ))}
            {torusShrinks && <circle cx={0} cy={0} r={Math.max(3, 30 * (1 - s))} fill="none" stroke="var(--link-1)" strokeWidth={3} />}
            <circle cx={0} cy={0} r={4} fill="var(--ink)" />
          </svg>
          <div>
            <SurfaceSVG
              S={T}
              nu={48}
              nv={20}
              yaw={yaw}
              pitch={-1.0}
              scale={62}
              fill={() => "var(--muted)"}
              label={`Torus with the loop a^${m} b^${n}`}
              extra={(proj) => {
                if (torusShrinks) return null;
                const curve = Array.from({ length: 361 }, (_, i) => {
                  const t = i / 360;
                  const u = 2 * Math.PI * (n * t) + 0.0001;
                  const v = 2 * Math.PI * (m * t) + Math.PI / 2;
                  const p = T(u, v);
                  return proj([p[0] * 1.02, p[1] * 1.02, p[2] * 1.02]);
                });
                return (
                  <>
                    {curve.slice(1).map((p, i) => (
                      <line
                        key={i}
                        x1={curve[i][0]}
                        y1={curve[i][1]}
                        x2={p[0]}
                        y2={p[1]}
                        stroke="var(--link-1)"
                        strokeWidth={p[2] > -0.1 ? 2.5 : 1}
                        strokeOpacity={p[2] > -0.1 ? 1 : 0.35}
                      />
                    ))}
                  </>
                );
              }}
            />
            <Slider label="turn" value={yaw} min={-1.5} max={1.5} step={0.05} onChange={setYaw} />
          </div>
          <p className="font-mono text-sm md:col-span-2" aria-live="polite">
            class <span style={{ color: "var(--link-2)" }}>a</span>
            <sup>{m}</sup>
            <span style={{ color: "var(--link-4)" }}>b</span>
            <sup>{n}</sup> · {torusShrinks ? <span className="text-ok">✓ shrinks</span> : <span className="text-bad">✗ cannot shrink</span>} · π₁(torus) = ℤ × ℤ, and ab = ba
          </p>
        </div>
      )}
    </Frame>
  );
}

export const demo: LoopShrinkProps = { space: "punctured" };
