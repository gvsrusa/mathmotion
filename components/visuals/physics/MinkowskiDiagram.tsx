"use client";
// @visual view
// @height 640
import { useId, useRef, useState } from "react";
import { Button, Frame, Slider, fmt, useRaf } from "../shared";
import { boost, gammaOf, interval, intervalKind, type Event2 } from "@/lib/math/physics";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

const W = 400;
const C = 200;
const S = 44; // px per unit
const X = (x: number) => C + x * S;
const Y = (t: number) => C - t * S;
const R = 12; // half-length of drawn lines (units)

export type MinkowskiDiagramProps = {
  /** Rocket velocity v as a fraction of c (slider −0.9 … 0.9). Default 0.6. */
  v?: number;
  /** Show the velocity slider. Default true. */
  slider?: boolean;
  /** "simultaneity" (events A, B simultaneous in the lab), "dilation" (clock ticks on both worldlines), "both". Default "both". */
  show?: "simultaneity" | "dilation" | "both";
  /** Show the draggable event P. Default true. */
  drag?: boolean;
  /** Starting lab coordinates of P. Default { t: 2.5, x: 1 }. */
  P?: Event2;
  /** Show the calibration hyperbolas t² − x² = const. Default true. */
  hyperbolas?: boolean;
  /** Initial view: "lab" (lab axes square) or "rocket" (rocket axes square). Default "lab". */
  view?: "lab" | "rocket";
  title?: string;
  /**
   * on: "v" | "gamma" (1/√(1−v²)) | "dt" (t′_A − t′_B, rocket-time gap between A and B) | "Pt" (t′ of P)
   * | "Px" (x′ of P) | "interval" (t² − x² of P) | "tick" (lab time of the rocket clock's first tick = γ).
   */
  task?: TaskSpec & { on?: "v" | "gamma" | "dt" | "Pt" | "Px" | "interval" | "tick" };
};

/**
 * A spacetime (Minkowski) diagram with c = 1: time t up, space x across, light rays at 45° (yellow).
 * A rocket moving at velocity v has its own axes t′ (its worldline x = vt) and x′ (its "now", t = vx)
 * that scissor toward the light line as v grows, and its faint grid of simultaneity lines.
 * Events A and B (simultaneous in the lab) get different rocket times t′ — relativity of
 * simultaneity. Green ticks mark one second of rocket proper time; they reach lab time γ, not 1 —
 * time dilation. Calibration hyperbolas t² − x² = 1, 4, 9 never move. Drag P (or focus it and use
 * the arrow keys) to read its coordinates in both frames and its invariant interval. "View from"
 * animates the active Lorentz boost into the rocket frame, where the rocket's axes are square and
 * the lab's tilt the other way. Links: "light" (3 yellow, light cone), "rocket" (5 accent, t′/x′ axes),
 * "lab" (1 blue, t/x axes), "tick" (2 green, proper-time ticks), "P" (4 pink, event P),
 * "hyper" (3 yellow dashed, invariant hyperbolas).
 */
export function MinkowskiDiagram({ v: v0 = 0.6, slider = true, show = "both", drag = true, P: P0 = { t: 2.5, x: 1 }, hyperbolas = true, view = "lab", title, task }: MinkowskiDiagramProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [v, setV] = useState(v0);
  const [P, setP] = useState<Event2>(P0);
  const [target, setTarget] = useState(view === "rocket" ? 1 : 0);
  const [sAnim, setS] = useState(view === "rocket" ? 1 : 0);
  const s = reduced ? target : sAnim;
  useRaf(Math.abs(s - target) > 1e-4, (dt) => setS((x) => (Math.abs(target - x) < dt * 1.5 ? target : x + Math.sign(target - x) * dt * 1.5)));

  const g = gammaOf(v);
  const vd = Math.tanh(s * Math.atanh(v)); // display boost
  const D = (e: Event2) => boost(vd, e);
  const fromRocket = (e: Event2) => boost(-v, e); // rocket coords → lab coords
  const seg = (a: Event2, b: Event2) => {
    const p = D(a);
    const q = D(b);
    return { x1: X(p.x), y1: Y(p.t), x2: X(q.x), y2: Y(q.t) };
  };
  const at = (e: Event2) => {
    const d = D(e);
    return [X(d.x), Y(d.t)] as const;
  };

  const showSim = show !== "dilation";
  const showDil = show !== "simultaneity";
  const A: Event2 = { t: 2, x: -2 };
  const B: Event2 = { t: 2, x: 2 };
  const Ar = boost(v, A);
  const Br = boost(v, B);
  const Pr = boost(v, P);
  const sP = interval(P);

  const value = { v, gamma: g, dt: Ar.t - Br.t, Pt: Pr.t, Px: Pr.x, interval: sP, tick: g }[task?.on ?? "v"];
  const done = useTask(task, value);
  const lLight = useLink("light");
  const lRocket = useLink("rocket");
  const lLab = useLink("lab");
  const lTick = useLink("tick");
  const lP = useLink("P");
  const lHyp = useLink("hyper");

  const svgRef = useRef<SVGSVGElement>(null);
  const clipId = `mk${useId().replace(/:/g, "")}`;
  const dragging = useRef(false);
  const clampP = (e: Event2): Event2 => ({ t: Math.max(-4, Math.min(4, e.t)), x: Math.max(-4, Math.min(4, e.x)) });
  const pointer = (e: React.PointerEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const dx = ((((e.clientX - r.left) / r.width) * W) - C) / S;
    const dtt = (C - ((e.clientY - r.top) / r.height) * W) / S;
    setP(clampP(boost(-vd, { t: dtt, x: dx })));
  };

  const hyp = (k: number, spacelike = false) =>
    Array.from({ length: 81 }, (_, i) => {
      const a = -2.6 + (5.2 * i) / 80;
      const [t, x] = spacelike ? [k * Math.sinh(a), k * Math.cosh(a)] : [k * Math.cosh(a), k * Math.sinh(a)];
      return `${X(x).toFixed(1)},${Y(t).toFixed(1)}`;
    }).join(" ");
  const grid = [-4, -3, -2, -1, 1, 2, 3, 4];
  const lab = (lit: boolean) => ({ stroke: "var(--link-1)", strokeWidth: lit ? 3.5 : 1.8 });
  const rk = (lit: boolean) => ({ stroke: "var(--accent)", strokeWidth: lit ? 4 : 2.2 });
  const labT = at({ t: 4.1, x: 0 });
  const labX = at({ t: 0, x: 4.1 });
  const edge = (e: Event2) => {
    const d = D(e);
    const k = 3.9 / Math.max(Math.abs(d.t), Math.abs(d.x));
    return [X(d.x * k), Y(d.t * k)] as const;
  };
  const rkT = edge(fromRocket({ t: 1, x: 0 }));
  const rkX = edge(fromRocket({ t: 0, x: 1 }));
  const txt = { fontSize: 16, stroke: "var(--surface)", strokeWidth: 4, paintOrder: "stroke" as const, className: "font-mono" };
  const [px, py] = at(P);

  return (
    <Frame
      title={title ?? "Spacetime diagram"}
      desc={`Rocket velocity v = ${fmt(v)}c, γ = ${fmt(g, 3)}. Viewing from the ${s > 0.5 ? "rocket" : "lab"} frame. ${showSim ? `Events A and B, simultaneous in the lab at t = 2, have rocket times ${fmt(Ar.t)} and ${fmt(Br.t)}. ` : ""}${showDil ? `One tick of the rocket clock happens at lab time ${fmt(g, 3)}. ` : ""}${drag ? `Event P: lab (t ${fmt(P.t)}, x ${fmt(P.x)}), rocket (t′ ${fmt(Pr.t)}, x′ ${fmt(Pr.x)}), interval ${fmt(sP)} (${intervalKind(P)}).` : ""}`}
      controls={
        <>
          {slider && (
            <Slider
              label="rocket v"
              color="var(--accent)"
              value={v}
              min={-0.9}
              max={0.9}
              step={0.05}
              format={(x) => `${fmt(x)}c`}
              onChange={(x) => {
                setV(x);
                announce(`v = ${fmt(x)}c, gamma ${fmt(gammaOf(x), 3)}`);
              }}
            />
          )}
          <Button
            pressed={target === 1}
            onClick={() => {
              setTarget(target === 1 ? 0 : 1);
              announce(target === 1 ? "Viewing from the lab frame" : "Viewing from the rocket frame");
            }}
          >
            View from: {target === 1 ? "rocket" : "lab"} ⇄
          </Button>
          <div className="w-full font-mono text-sm tabular-nums" aria-live="polite">
            <span style={{ color: "var(--accent)" }}>v = {fmt(v)}c</span> · γ = {fmt(g, 3)}
            {showSim && (
              <span>
                {" "}· A: t′ = {fmt(Ar.t)} · B: t′ = {fmt(Br.t)}
              </span>
            )}
            {showDil && <span style={{ color: "var(--link-2)" }}> · rocket tick 1 at lab t = {fmt(g, 3)}</span>}
            {drag && (
              <span className="block" style={{ color: "var(--link-4)" }}>
                P: lab (t {fmt(P.t)}, x {fmt(P.x)}) → rocket (t′ {fmt(Pr.t)}, x′ {fmt(Pr.x)}) · t² − x² = {fmt(sP)} ({intervalKind(P)})
              </span>
            )}
          </div>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg
        ref={svgRef}
        viewBox={`0 0 ${W} ${W}`}
        className="mx-auto block w-full max-w-[30rem] touch-none select-none"
        role="group"
        aria-label="Spacetime diagram: time up, space across"
        onPointerDown={(e) => {
          if (!drag) return;
          dragging.current = true;
          e.currentTarget.setPointerCapture?.(e.pointerId);
          pointer(e);
        }}
        onPointerMove={(e) => drag && dragging.current && pointer(e)}
        onPointerUp={() => (dragging.current = false)}
        onPointerCancel={() => (dragging.current = false)}
      >
        <defs>
          <clipPath id={clipId}>
            <rect x={4} y={4} width={W - 8} height={W - 8} rx={8} />
          </clipPath>
        </defs>
        <g clipPath={`url(#${clipId})`}>
          {/* lab grid */}
          <g stroke="var(--link-1)" strokeOpacity={0.14} strokeWidth={1}>
            {grid.map((k) => (
              <g key={k}>
                <line {...seg({ t: -R, x: k }, { t: R, x: k })} />
                <line {...seg({ t: k, x: -R }, { t: k, x: R })} />
              </g>
            ))}
          </g>
          {/* rocket grid */}
          {v !== 0 && (
            <g stroke="var(--accent)" strokeOpacity={0.2} strokeWidth={1}>
              {grid.map((k) => (
                <g key={k}>
                  <line {...seg(fromRocket({ t: -R, x: k }), fromRocket({ t: R, x: k }))} />
                  <line {...seg(fromRocket({ t: k, x: -R }), fromRocket({ t: k, x: R }))} />
                </g>
              ))}
            </g>
          )}
          {hyperbolas && (
            <g fill="none" stroke="var(--link-3)" strokeDasharray="4 4" strokeOpacity={lHyp.on ? 0.95 : 0.45} strokeWidth={lHyp.on ? 2.5 : 1.2} {...(lHyp.props as React.SVGProps<SVGGElement>)}>
              {[1, 2, 3].map((k) => (
                <polyline key={k} points={hyp(k)} />
              ))}
            </g>
          )}
          {/* light cone */}
          <g stroke="var(--link-3)" strokeWidth={lLight.on ? 4 : 2} {...(lLight.props as React.SVGProps<SVGGElement>)}>
            <line x1={X(-R)} y1={Y(-R)} x2={X(R)} y2={Y(R)} />
            <line x1={X(R)} y1={Y(-R)} x2={X(-R)} y2={Y(R)} />
          </g>
          <polygon points={`${X(0)},${Y(0)} ${X(5)},${Y(5)} ${X(-5)},${Y(5)}`} fill="var(--link-3)" fillOpacity={0.06} />
          {/* lab axes */}
          <g {...lab(lLab.on)} {...(lLab.props as React.SVGProps<SVGGElement>)}>
            <line {...seg({ t: -R, x: 0 }, { t: R, x: 0 })} />
            <line {...seg({ t: 0, x: -R }, { t: 0, x: R })} />
          </g>
          {/* rocket axes */}
          <g {...rk(lRocket.on)} {...(lRocket.props as React.SVGProps<SVGGElement>)}>
            <line {...seg(fromRocket({ t: -R, x: 0 }), fromRocket({ t: R, x: 0 }))} />
            <line {...seg(fromRocket({ t: 0, x: -R }), fromRocket({ t: 0, x: R }))} />
          </g>
          {showSim && (
            <g>
              <line {...seg({ t: 2, x: -R }, { t: 2, x: R })} stroke="var(--link-1)" strokeDasharray="6 4" strokeWidth={1.5} />
              {[Ar, Br].map((e, i) => (
                <line key={i} {...seg(fromRocket({ t: e.t, x: -R }), fromRocket({ t: e.t, x: R }))} stroke="var(--accent)" strokeDasharray="6 4" strokeWidth={1.5} strokeOpacity={0.8} />
              ))}
              {(
                [
                  [A, "A"],
                  [B, "B"],
                ] as const
              ).map(([e, name]) => {
                const [cx, cy] = at(e);
                return (
                  <g key={name}>
                    <circle cx={cx} cy={cy} r={7} fill="var(--ink)" />
                    <text x={cx + 9} y={cy - 9} fill="var(--ink)" {...txt}>
                      {name}
                    </text>
                  </g>
                );
              })}
            </g>
          )}
          {showDil && (
            <g>
              {[1, 2, 3].map((k) => {
                const [lx, ly] = at({ t: k, x: 0 });
                const [rx, ry] = at(fromRocket({ t: k, x: 0 }));
                return (
                  <g key={k}>
                    <circle cx={lx} cy={ly} r={4} fill="var(--link-1)" />
                    <circle cx={rx} cy={ry} r={lTick.on ? 8 : 6} fill="var(--link-2)" {...(lTick.props as React.SVGProps<SVGCircleElement>)} />
                    {k === 1 && (
                      <>
                        <line {...seg(fromRocket({ t: 1, x: 0 }), { t: g, x: 0 })} stroke="var(--link-2)" strokeDasharray="3 3" strokeWidth={1.5} />
                        <text x={rx + 10} y={ry + 16} fill="var(--link-2)" {...txt} fontSize={12}>
                          τ = 1
                        </text>
                      </>
                    )}
                  </g>
                );
              })}
            </g>
          )}
          {drag && (
            <g>
              <line {...seg(P, { t: 0, x: P.x })} stroke="var(--link-1)" strokeOpacity={0.5} strokeDasharray="2 3" />
              <line {...seg(P, fromRocket({ t: Pr.t, x: 0 }))} stroke="var(--accent)" strokeOpacity={0.6} strokeDasharray="2 3" />
              <circle
                cx={px}
                cy={py}
                r={lP.on ? 12 : 10}
                fill="var(--link-4)"
                stroke="var(--surface)"
                strokeWidth={2}
                tabIndex={0}
                role="slider"
                aria-label="Event P (arrow keys move it)"
                aria-valuemin={-4}
                aria-valuemax={4}
                aria-valuenow={Number(P.t.toFixed(2))}
                aria-valuetext={`lab t ${fmt(P.t)}, x ${fmt(P.x)}; rocket t′ ${fmt(Pr.t)}, x′ ${fmt(Pr.x)}`}
                className="cursor-grab focus:outline-none"
                style={{ outline: "none" }}
                onKeyDown={(e) => {
                  const d = e.shiftKey ? 0.5 : 0.1;
                  const m: Record<string, [number, number]> = { ArrowUp: [d, 0], ArrowDown: [-d, 0], ArrowLeft: [0, -d], ArrowRight: [0, d] };
                  const k = m[e.key];
                  if (!k) return;
                  e.preventDefault();
                  setP((p) => clampP({ t: p.t + k[0], x: p.x + k[1] }));
                }}
                {...(lP.props as React.SVGProps<SVGCircleElement>)}
              />
              <text x={px + 12} y={py - 12} fill="var(--link-4)" {...txt}>
                P
              </text>
            </g>
          )}
          <g>
            <text x={labT[0] + 6} y={labT[1] + 4} fill="var(--link-1)" {...txt}>
              t
            </text>
            <text x={labX[0] - 4} y={labX[1] + 18} fill="var(--link-1)" {...txt}>
              x
            </text>
            <text x={rkT[0] + 6} y={rkT[1]} fill="var(--accent)" {...txt}>
              t′
            </text>
            <text x={rkX[0] - 6} y={rkX[1] - 8} fill="var(--accent)" {...txt}>
              x′
            </text>
            <text x={X(3.9)} y={Y(4.25)} fill="var(--link-3)" {...txt} fontSize={12} textAnchor="end">
              light
            </text>
          </g>
        </g>
      </svg>
    </Frame>
  );
}

export const demo: MinkowskiDiagramProps = { v: 0.6 };
