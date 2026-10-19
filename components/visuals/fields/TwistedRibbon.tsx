"use client";
// @visual view
// @height 660
import { useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { Arrow3, Label3, pathOf, proj, useOrbit, viewDir, type Cam } from "../diffgeo/proj";
import { fibreDir, ribbonHolonomy, ribbonPoint, transportPhase, wrapAngle, type V3 } from "@/lib/math/fields";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

type Mode = "ribbon" | "phase";

export type TwistedRibbonProps = {
  title?: string;
  /** "ribbon" (default): a real line bundle (ribbon) over a circle; "phase": a U(1) bundle — a little clock at every point. */
  mode?: Mode;
  /** Show the mode buttons (default true). */
  modes?: boolean;
  /** Half-twists of the ribbon: 0 = cylinder, 1 = Möbius band, 2, 3 (ribbon mode; default 1). */
  halfTwists?: number;
  /** Flux Φ through the loop in degrees (phase mode; default 90). Holonomy = e^{iΦ}. */
  flux?: number;
  /** Gauge wiggle amplitude in degrees (phase mode; default 0): re-labels each clock, holonomy unchanged. */
  gauge?: number;
  /** Start with the lap finished (default false). */
  finished?: boolean;
  /**
   * on: "halfTwists" | "holonomy" (ribbon: +1 or −1) | "progress" (0–1) | "flux" (degrees) |
   * "mismatch" (phase mode: how far the clock is turned after one lap, degrees in (−180, 180]) | "gauge" (degrees).
   */
  task?: TaskSpec & { on?: "halfTwists" | "holonomy" | "progress" | "flux" | "mismatch" | "gauge" };
};

const NAMES = ["cylinder", "Möbius band", "full twist", "three half-twists"];
const RW = 0.42;

/**
 * Fibre bundles over a circle and their holonomy. Ribbon mode: the base space is a circle; above each
 * point sits a fibre (a short line segment); glue the fibres with 0, 1, 2 or 3 half-twists. The two faces
 * are coloured differently (blue / pink), so a Möbius band shows its single side. An arrow (orange) in the
 * fibre is carried once round the loop by the ribbon's own rule ("stay in your fibre, don't flip"): on a
 * cylinder it comes back unchanged, on a Möbius band it comes back reversed — holonomy −1. Phase mode:
 * every fibre is a circle (a clock hand, the phase of a wavefunction); a connection A tells how the hand
 * turns as you move. After one lap the hand is turned by the flux Φ = ∮A (Aharonov–Bohm). The gauge slider
 * re-labels every clock (A → A + dλ): local readings change, the lap mismatch does not. Drag or arrow keys
 * turn the 3D view. Links: "base" (slot 1 blue, base circle), "fibre" (slot 2 green, a fibre),
 * "v" (slot 5 accent, transported arrow/hand), "v0" (slot 4 pink, the starting arrow), "flux" (slot 3 yellow, holonomy).
 */
export function TwistedRibbon({ title, mode: m0 = "ribbon", modes = true, halfTwists: h0 = 1, flux: f0 = 90, gauge: g0 = 0, finished = false, task }: TwistedRibbonProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [mode, setMode] = useState<Mode>(m0);
  const [h, setH] = useState(Math.max(0, Math.min(3, Math.round(h0))));
  const [flux, setFlux] = useState(f0);
  const [gauge, setGauge] = useState(g0);
  const [s, setS] = useState(finished || reduced ? 1 : 0);
  const [playing, setPlaying] = useState(false);
  const orbit = useOrbit(-0.5, 0.55, "Ribbon");
  const cam: Cam = { yaw: orbit.yaw, pitch: orbit.pitch, s: 120, cx: 200, cy: 128 };
  const vd = viewDir(cam);
  useRaf(playing, (dt) =>
    setS((x) => {
      const n = x + dt * 0.16;
      if (n >= 1) { setPlaying(false); return 1; }
      return n;
    }),
  );

  const theta = s * 2 * Math.PI;
  const holo = useMemo(() => ribbonHolonomy(h), [h]);
  // phase mode: A(θ) = Φ/2π + λ'(θ),  λ(θ) = g·sin(2θ)
  const F = (flux * Math.PI) / 180, G = (gauge * Math.PI) / 180;
  const phi = useMemo(() => transportPhase((th) => F / (2 * Math.PI) + 2 * G * Math.cos(2 * th), 360), [F, G]);
  const phiAt = (th: number) => phi[Math.round((th / (2 * Math.PI)) * 360)];
  const mismatch = (wrapAngle(phi[360]) * 180) / Math.PI;

  const value =
    task?.on === "halfTwists" ? h : task?.on === "holonomy" ? holo : task?.on === "progress" ? s : task?.on === "flux" ? flux : task?.on === "gauge" ? gauge : task?.on === "mismatch" ? mismatch : holo;
  const done = useTask(task, value);
  const baseL = useLink("base"), fibL = useLink("fibre"), fluxL = useLink("flux");

  // ribbon faces, depth-sorted, coloured by which side faces the viewer
  const faces = useMemo(() => {
    const n = 120;
    const out: { d: string; depth: number; front: boolean }[] = [];
    for (let i = 0; i < n; i++) {
      const a = (2 * Math.PI * i) / n, b = (2 * Math.PI * (i + 1)) / n;
      const P = [ribbonPoint(a, -1, h, 1, RW), ribbonPoint(b, -1, h, 1, RW), ribbonPoint(b, 1, h, 1, RW), ribbonPoint(a, 1, h, 1, RW)];
      const e1 = P[1].map((x, k) => x - P[0][k]), e2 = P[3].map((x, k) => x - P[0][k]);
      const nrm = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
      const front = nrm[0] * vd[0] + nrm[1] * vd[1] + nrm[2] * vd[2] > 0;
      const depth = P.reduce((acc, p) => acc + proj(cam, p as V3)[2], 0) / 4;
      out.push({ d: pathOf(cam, P as V3[]) + "Z", depth, front });
    }
    return out.sort((x, y) => x.depth - y.depth);
  }, [h, cam.yaw, cam.pitch]); // eslint-disable-line react-hooks/exhaustive-deps

  const edge = (sgn: number, laps: number) => Array.from({ length: 241 * laps }, (_, i) => ribbonPoint((2 * Math.PI * i) / 240, sgn, h, 1, RW));
  const odd = h % 2 === 1;
  const base = Array.from({ length: 121 }, (_, i) => { const a = (2 * Math.PI * i) / 120; return [Math.cos(a), Math.sin(a), -0.75] as V3; });

  const p = ribbonPoint(theta, 0, h, 1, RW);
  const f = fibreDir(theta, h);
  // the arrow keeps its coefficient (+1) relative to the continuously-moving fibre direction
  const tipV: V3 = [p[0] + f[0] * RW * 0.95, p[1] + f[1] * RW * 0.95, p[2] + f[2] * RW * 0.95];
  const f0v = fibreDir(0, h);
  const p0 = ribbonPoint(0, 0, h, 1, RW);
  const tip0: V3 = [p0[0] + f0v[0] * RW * 0.95, p0[1] + f0v[1] * RW * 0.95, p0[2] + f0v[2] * RW * 0.95];
  const back = s >= 0.999;

  // phase-mode clocks (2D top view)
  const PW = 340, PH = 260, PR = 100;
  const clocks = Array.from({ length: 16 }, (_, i) => (2 * Math.PI * i) / 16);

  const desc =
    mode === "ribbon"
      ? `A ${NAMES[h]} over a circle (${h} half-twists). ${Math.round(s * 100)}% of the lap.${back ? ` Back at the start the arrow ${holo < 0 ? "points the opposite way: holonomy −1" : "points the same way: holonomy +1"}.` : ""}`
      : `Phase bundle with flux ${flux}°. After one lap the clock hand is turned by ${fmt(mismatch, 0)}°. Gauge wiggle ${gauge}° changes local readings only.`;

  return (
    <Frame
      title={title ?? (mode === "ribbon" ? "Carry an arrow round the ribbon" : "A clock at every point")}
      desc={desc}
      controls={
        <>
          {modes && (
            <div className="flex flex-wrap gap-2" role="group" aria-label="Bundle">
              <Button pressed={mode === "ribbon"} onClick={() => setMode("ribbon")}>ribbon (± arrow)</Button>
              <Button pressed={mode === "phase"} onClick={() => setMode("phase")}>phase (clock)</Button>
            </div>
          )}
          {mode === "ribbon" && (
            <div className="flex flex-wrap gap-2" role="group" aria-label="Twists">
              {[0, 1, 2, 3].map((k) => (
                <Button key={k} pressed={h === k} onClick={() => { setH(k); announce(`${NAMES[k]}: holonomy ${k % 2 ? "minus one" : "plus one"}`); }}>{NAMES[k]}</Button>
              ))}
            </div>
          )}
          <PlayButton playing={playing} onToggle={() => { if (s >= 1) setS(0); setPlaying((x) => !x); }} />
          <Slider label="trip" value={Number(s.toFixed(3))} min={0} max={1} step={0.005} onChange={(x) => { setPlaying(false); setS(x); if (x === 1) announce(desc); }} format={(x) => `${Math.round(x * 100)}%`} />
          {mode === "phase" && (
            <>
              <Slider label="flux Φ" color="var(--link-3)" value={flux} min={-180} max={360} step={5} onChange={setFlux} format={(v) => `${v}°`} />
              <Slider label="gauge λ" value={gauge} min={0} max={90} step={5} onChange={setGauge} format={(v) => `${v}°`} />
            </>
          )}
          <p className="w-full font-mono text-sm" aria-live="polite">
            {mode === "ribbon" ? (
              <>
                <span className="text-muted">{NAMES[h]} · </span>
                <span style={{ color: "var(--link-3)" }} {...(fluxL.props as React.HTMLAttributes<HTMLSpanElement>)}>holonomy {holo > 0 ? "+1" : "−1"}</span>
                <span className="text-muted"> · {back ? (holo < 0 ? "arrow came back flipped" : "arrow came back unchanged") : "finish the lap"}</span>
              </>
            ) : (
              <>
                <span style={{ color: "var(--link-3)" }} {...(fluxL.props as React.HTMLAttributes<HTMLSpanElement>)}>e^(iΦ): hand turned {fmt(mismatch, 0)}° per lap</span>
                <span className="text-muted"> · here: {fmt((phiAt(theta) * 180) / Math.PI, 0)}°</span>
              </>
            )}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {mode === "ribbon" ? (
        <svg viewBox="0 0 400 270" className="mx-auto block w-full max-w-xl cursor-grab select-none outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]" {...orbit.bind}>
          <path d={pathOf(cam, base)} fill="none" stroke="var(--link-1)" strokeWidth={baseL.on ? 4 : 2} strokeDasharray="5 4" {...(baseL.props as React.SVGProps<SVGPathElement>)} data-link-el="base" />
          <Label3 c={cam} at={[0, -1.15, -0.75]} color="var(--link-1)" size={14}>base circle</Label3>
          {faces.map((fc, i) => (
            <path key={i} d={fc.d} fill={fc.front ? "var(--link-1)" : "var(--link-4)"} fillOpacity={0.32} stroke={fc.front ? "var(--link-1)" : "var(--link-4)"} strokeOpacity={0.35} strokeWidth={0.6} />
          ))}
          {odd ? (
            <path d={pathOf(cam, edge(1, 2))} fill="none" stroke="var(--ink)" strokeWidth={1.4} strokeOpacity={0.7} />
          ) : (
            <>
              <path d={pathOf(cam, edge(1, 1))} fill="none" stroke="var(--ink)" strokeWidth={1.4} strokeOpacity={0.7} />
              <path d={pathOf(cam, edge(-1, 1))} fill="none" stroke="var(--ink)" strokeWidth={1.4} strokeOpacity={0.7} />
            </>
          )}
          {(() => {
            const a = ribbonPoint(theta, -1, h, 1, RW), b = ribbonPoint(theta, 1, h, 1, RW);
            return <path d={pathOf(cam, [a, b])} stroke="var(--link-2)" strokeWidth={fibL.on ? 5 : 3} {...(fibL.props as React.SVGProps<SVGPathElement>)} data-link-el="fibre" />;
          })()}
          <line x1={proj(cam, p)[0]} y1={proj(cam, p)[1]} x2={proj(cam, [Math.cos(theta), Math.sin(theta), -0.75])[0]} y2={proj(cam, [Math.cos(theta), Math.sin(theta), -0.75])[1]} stroke="var(--muted)" strokeDasharray="2 3" />
          <circle cx={proj(cam, [Math.cos(theta), Math.sin(theta), -0.75])[0]} cy={proj(cam, [Math.cos(theta), Math.sin(theta), -0.75])[1]} r={4} fill="var(--link-1)" />
          <Arrow3 c={cam} from={p0} to={tip0} color="var(--link-4)" width={2.5} link="v0" opacity={0.9} />
          <Arrow3 c={cam} from={p} to={tipV} color="var(--accent)" width={3.5} link="v" />
          <circle cx={proj(cam, p)[0]} cy={proj(cam, p)[1]} r={4.5} fill="var(--accent)" />
        </svg>
      ) : (
        <>
        <svg viewBox={`0 0 ${PW} ${PH}`} className="mx-auto block w-full max-w-xl" role="img" aria-label={`Loop with 16 clocks; after one lap the hand is turned by ${fmt(mismatch, 0)} degrees.`}>
          <circle cx={PW / 2} cy={PH / 2} r={PR} fill="none" stroke="var(--link-1)" strokeWidth={baseL.on ? 4 : 2} strokeDasharray="5 4" {...(baseL.props as React.SVGProps<SVGCircleElement>)} data-link-el="base" />
          <g {...(fluxL.props as React.SVGProps<SVGGElement>)} data-link-el="flux">
            <circle cx={PW / 2} cy={PH / 2} r={22} fill="var(--link-3)" fillOpacity={fluxL.on ? 0.45 : 0.2} />
            <text x={PW / 2} y={PH / 2 + 4} textAnchor="middle" fontSize={12} fill="var(--link-3)" className="font-mono">Φ={flux}°</text>
          </g>
          {clocks.map((a, i) => {
            const cx = PW / 2 + PR * Math.cos(a), cy = PH / 2 - PR * Math.sin(a);
            const reached = a <= theta + 1e-9;
            const ang = phiAt(a);
            return (
              <g key={i} opacity={reached ? 1 : 0.3}>
                <circle cx={cx} cy={cy} r={15} fill="var(--surface)" stroke="var(--link-2)" strokeWidth={1.4} />
                <line x1={cx} y1={cy} x2={cx + 13 * Math.sin(ang)} y2={cy - 13 * Math.cos(ang)} stroke="var(--accent)" strokeWidth={2.6} strokeLinecap="round" />
              </g>
            );
          })}
          {(() => {
            const cx = PW / 2 + PR * Math.cos(theta), cy = PH / 2 - PR * Math.sin(theta);
            const ang = phiAt(theta);
            return (
              <g>
                <circle cx={cx} cy={cy} r={19} fill="var(--surface)" stroke="var(--accent)" strokeWidth={2} />
                <line x1={cx} y1={cy} x2={cx} y2={cy - 17} stroke="var(--link-4)" strokeWidth={1.5} strokeDasharray="2 2" />
                <line x1={cx} y1={cy} x2={cx + 17 * Math.sin(ang)} y2={cy - 17 * Math.cos(ang)} stroke="var(--accent)" strokeWidth={3} strokeLinecap="round" data-link-el="v" />
              </g>
            );
          })()}
          <text x={PW / 2 + PR} y={PH / 2 + 34} textAnchor="middle" fontSize={12} fill="var(--muted)" className="font-mono">start</text>
        </svg>
        <p className="text-center font-mono text-xs text-muted">orange hand = carried phase · pink dashes = the clock&apos;s own 12 o&apos;clock</p>
        </>
      )}
    </Frame>
  );
}

export const demo: TwistedRibbonProps = { mode: "ribbon", halfTwists: 1 };
