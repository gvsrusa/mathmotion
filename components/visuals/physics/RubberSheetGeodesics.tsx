"use client";
// @visual view
// @height 660
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { Legend } from "../dynamics/kit";
import { angMom, circularSpeed, deflection, integrateOrbit, lightDeflection, orbitEnergy, perihelionAdvance, sheetHeight, type Gravity, type OrbitState, type P2 } from "@/lib/math/physics";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

const VW = 400;
const RW = 30; // sheet radius (units of G = c = 1)
const K = 175 / RW; // px per unit across
const CX = VW / 2;
const EPS = 3;

export type RubberSheetGeodesicsProps = {
  /** "orbit" (a planet launched sideways) or "light" (rays coming in from the left). Default "orbit". */
  mode?: "orbit" | "light";
  /** Show the orbit ⇄ light toggle. Default true. */
  toggle?: boolean;
  /** Which paths to draw: "gr" (Schwarzschild geodesic), "newton", or "both" (overlay). Default "both". */
  gravity?: Gravity | "both";
  /** Mass M (slider 0.1–0.6, same units as r; horizon at 2M). Default 0.25. */
  M?: number;
  /** Orbit launch radius (slider 5–24). Default 14. */
  r0?: number;
  /** Launch speed as a multiple of the Newtonian circular speed (slider 0.6–1.35). Default 0.9. */
  speed?: number;
  /** Light ray impact parameter b in units of M (slider 3–40; captured below 3√3 ≈ 5.2). Default 12. */
  b?: number;
  /** Morph between the tilted rubber sheet (0) and the flat top-down map of geodesics (1). Default 0. */
  morph?: number;
  /** Start playing (marble rolling). Default true. */
  autoplay?: boolean;
  title?: string;
  /**
   * on: "morph" | "M" | "r0" | "speed" | "b" (sliders) | "precession" (GR perihelion advance per orbit,
   * degrees, measured from the path) | "deflection" (GR bending of the light ray, degrees; 0 if captured)
   * | "captured" (1 if the GR ray falls through the horizon, else 0).
   */
  task?: TaskSpec & { on?: "morph" | "M" | "r0" | "speed" | "b" | "precession" | "deflection" | "captured" };
};

/**
 * The famous rubber-sheet picture of gravity, then the real thing. At morph 0 a mass M sits in a
 * dent of a stretched sheet (depth ∝ the softened Newtonian potential −M/r) and a marble rolls
 * around it. Slide "sheet → map" and the sheet flattens to a top-down map of space
 * where the paths are true Schwarzschild geodesics (orange, G = c = 1), optionally overlaid with
 * Newton's prediction (green dashed). Orbit mode: launch radius and speed set an ellipse; GR's
 * ellipse slowly turns (perihelion precession, measured vs 6πM²/L²). Light mode: rays with impact
 * parameter b bend by about 4M/b in GR (twice Newton's 2M/b); rays with b < 3√3·M fall in. The
 * yellow ring is the horizon r = 2M (dashed: photon sphere 3M). Links: "sheet" (1 blue), "newton"
 * (2 green), "horizon" (3 yellow), "mass" (4 pink), "gr" (5 accent).
 */
export function RubberSheetGeodesics({ mode: mode0 = "orbit", toggle = true, gravity = "both", M: M0 = 0.25, r0: rr0 = 14, speed: sp0 = 0.9, b: b0 = 12, morph: mo0 = 0, autoplay = true, title, task }: RubberSheetGeodesicsProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [mode, setMode] = useState(mode0);
  const [M, setM] = useState(M0);
  const [r0, setR0] = useState(rr0);
  const [speed, setSpeed] = useState(sp0);
  const [b, setB] = useState(b0);
  const [morph, setMorph] = useState(mo0);
  const [playing, setPlaying] = useState(autoplay);
  const [frac, setFrac] = useState(0);
  const fRef = useRef(0);
  const light = mode === "light";
  const showGR = gravity !== "newton";
  const showN = gravity !== "gr";

  const paths = useMemo(() => {
    const run = (g: Gravity, s0: OrbitState, dt: number, n: number) => integrateOrbit(g, s0, M, dt, n, light ? { light, rMax: 60 } : {});
    if (light) {
      const s0: OrbitState = { x: -RW * 1.1, y: b * M, vx: 1, vy: 0 };
      const gr = run("gr", s0, 0.02, 8000);
      const nw = run("newton", s0, 0.02, 8000);
      const fan = [4, 5.4, 7, 10, 16, 26, 40].map((bb) => run("gr", { ...s0, y: bb * M }, 0.03, 4000).pts);
      return { gr, nw, fan, L: angMom(s0), s0 };
    }
    const v = speed * circularSpeed("newton", M, r0);
    const s0: OrbitState = { x: r0, y: 0, vx: 0, vy: v };
    const period = (2 * Math.PI * Math.pow(r0 / Math.max(0.15, 2 - speed * speed), 1.5)) / Math.sqrt(M);
    const dt = period / 5000;
    return { gr: run("gr", s0, dt, 16000), nw: run("newton", s0, dt, 16000), fan: [] as P2[][], L: angMom(s0), s0 };
  }, [light, M, r0, speed, b]);

  useRaf(playing, (dt) => {
    let f = fRef.current + dt / (light ? 4 : 14);
    if (f > 1) f = 0;
    fRef.current = f;
    setFrac(f);
  });
  const shownFrac = reduced || !playing ? 1 : frac;

  // measured GR effects
  const precession = useMemo(() => {
    if (light) return NaN;
    const pts = paths.gr.pts;
    const r = pts.map(([x, y]) => Math.hypot(x, y));
    const mins: number[] = [];
    for (let i = 1; i < r.length - 1; i++) if (r[i] < r[i - 1] && r[i] <= r[i + 1]) mins.push(Math.atan2(pts[i][1], pts[i][0]));
    if (mins.length < 2) return NaN;
    const d = mins[1] - mins[0];
    return (Math.atan2(Math.sin(d), Math.cos(d)) * 180) / Math.PI;
  }, [paths, light]);
  const capturedGR = paths.gr.captured;
  const deflGR = light && !capturedGR ? (Math.abs(deflection(paths.gr.states)) * 180) / Math.PI : 0;
  const deflN = light && !paths.nw.captured ? (Math.abs(deflection(paths.nw.states)) * 180) / Math.PI : 0;
  const lastGR = paths.gr.states[paths.gr.states.length - 1];
  const E0 = orbitEnergy("gr", paths.s0, M, light);
  const E1 = orbitEnergy("gr", lastGR, M, light);

  const value = { morph, M, r0, speed, b, precession, deflection: deflGR, captured: capturedGR ? 1 : 0 }[task?.on ?? "morph"];
  const done = useTask(task, value);
  const lSheet = useLink("sheet");
  const lN = useLink("newton");
  const lGR = useLink("gr");
  const lHz = useLink("horizon");
  const lM = useLink("mass");

  // projection
  const VH = 270 + 90 * morph;
  const CY = 108 + 72 * morph;
  const tilt = (1 - morph) * 1.05;
  const dz = 1 - morph;
  const ca = Math.cos(tilt);
  const sa = Math.sin(tilt);
  const h0 = sheetHeight(1, RW, EPS);
  const zpx = (r: number) => 220 * (0.6 + 2 * M) * (sheetHeight(1, r, EPS) - h0) * dz; // depth grows with M (visual only)
  const proj = (x: number, y: number): P2 => {
    const r = Math.hypot(x, y);
    return [CX + K * x, CY - K * y * ca - zpx(r) * sa];
  };
  const toD = (pts: P2[], stride = 1) => {
    let d = "";
    let pen = false;
    for (let i = 0; i < pts.length; i += stride) {
      const [x, y] = pts[i];
      if (Math.hypot(x, y) > RW * 1.02) {
        pen = false;
        continue;
      }
      const [sx, sy] = proj(x, y);
      d += `${pen ? "L" : "M"}${sx.toFixed(1)} ${sy.toFixed(1)}`;
      pen = true;
    }
    return d;
  };
  const rings = [3, 6, 9, 12, 15, 18, 21, 24, 27, 30];
  const spokes = Array.from({ length: 24 }, (_, i) => (i * Math.PI) / 12);
  const ring = (r: number) => toD(Array.from({ length: 73 }, (_, i): P2 => [r * Math.cos((i * Math.PI) / 36), r * Math.sin((i * Math.PI) / 36)]));
  const spoke = (a: number) => toD(Array.from({ length: 31 }, (_, i): P2 => [(RW * i * Math.cos(a)) / 30, (RW * i * Math.sin(a)) / 30]));

  const cut = (pts: P2[]) => pts.slice(0, Math.max(2, Math.floor(pts.length * shownFrac)));
  const grPts = cut(paths.gr.pts);
  const nPts = cut(paths.nw.pts);
  const marble = grPts[grPts.length - 1];
  const marbleN = nPts[nPts.length - 1];
  const stride = (n: number) => Math.max(1, Math.floor(n / 1500));
  const [mx, my] = proj(0, 0);
  const massR = Math.max(4, 2 * M * K);
  const hz = toD(Array.from({ length: 49 }, (_, i): P2 => [2 * M * Math.cos((i * Math.PI) / 24), 2 * M * Math.sin((i * Math.PI) / 24)]));
  const ps = toD(Array.from({ length: 49 }, (_, i): P2 => [3 * M * Math.cos((i * Math.PI) / 24), 3 * M * Math.sin((i * Math.PI) / 24)]));

  const say = (s: string) => announce(s);
  const view = morph < 0.5 ? "rubber sheet" : "flat map";

  return (
    <Frame
      title={title ?? (light ? "Light passing a mass" : "An orbit around a mass")}
      desc={`${view} view (morph ${fmt(morph)}). Mass M = ${fmt(M)}. ${light ? `Light ray with impact parameter b = ${fmt(b)}M: ${capturedGR ? "captured by the black hole in GR" : `GR bends it ${fmt(deflGR)}°, Newton ${fmt(deflN)}° (weak-field 4M/b = ${fmt((lightDeflection("gr", 1, b) * 180) / Math.PI)}°)`}.` : `Planet launched at r = ${fmt(r0)} with ${fmt(speed)}× circular speed. ${capturedGR ? "It falls through the horizon." : `GR orbit's perihelion advances ${Number.isFinite(precession) ? fmt(precession, 1) : "—"}° per orbit (6πM²/L² ≈ ${fmt((perihelionAdvance(M, paths.L) * 180) / Math.PI, 1)}°); Newton's ellipse closes.`}`}`}
      controls={
        <>
          {!reduced && <PlayButton playing={playing} onToggle={() => setPlaying(!playing)} />}
          {toggle && (
            <Button
              pressed={light}
              onClick={() => {
                setMode(light ? "orbit" : "light");
                say(light ? "Orbit mode" : "Light mode");
              }}
            >
              {light ? "Light rays" : "Orbit"} ⇄
            </Button>
          )}
          <Slider label="sheet → map" color="var(--link-1)" value={morph} min={0} max={1} step={0.05} format={(v) => (v < 0.5 ? "sheet" : "map")} onChange={(v) => { setMorph(v); if ((v >= 0.5) !== (morph >= 0.5)) say(v >= 0.5 ? "Flat map of space: paths are geodesics" : "Rubber sheet picture"); }} />
          <Slider label="mass M" color="var(--link-4)" value={M} min={0.1} max={0.6} step={0.05} format={(v) => fmt(v)} onChange={(v) => setM(v)} />
          {light ? (
            <Slider label="aim b" color="var(--accent)" value={b} min={3} max={40} step={0.1} format={(v) => `${fmt(v, 1)}M`} onChange={(v) => setB(v)} />
          ) : (
            <>
              <Slider label="launch r" color="var(--accent)" value={r0} min={5} max={24} step={0.5} format={(v) => fmt(v, 1)} onChange={(v) => setR0(v)} />
              <Slider label="launch speed" color="var(--accent)" value={speed} min={0.6} max={1.35} step={0.01} format={(v) => `${fmt(v)}×`} onChange={(v) => setSpeed(v)} />
            </>
          )}
          <p className="w-full font-mono text-sm tabular-nums" aria-live="polite">
            {light ? (
              capturedGR ? (
                <span style={{ color: "var(--accent)" }}>GR: captured (b &lt; 3√3·M ≈ 5.2M)</span>
              ) : (
                <>
                  <span style={{ color: "var(--accent)" }}>GR bend {fmt(deflGR)}°</span> · <span style={{ color: "var(--link-2)" }}>Newton {fmt(deflN)}°</span> · 4M/b = {fmt((lightDeflection("gr", 1, b) * 180) / Math.PI)}°
                </>
              )
            ) : capturedGR ? (
              <span style={{ color: "var(--accent)" }}>GR: the planet falls in</span>
            ) : (
              <>
                <span style={{ color: "var(--accent)" }}>GR perihelion shift {Number.isFinite(precession) ? fmt(precession, 1) : "—"}°/orbit</span> · 6πM²/L² = {fmt((perihelionAdvance(M, paths.L) * 180) / Math.PI, 1)}° · <span style={{ color: "var(--link-2)" }}>Newton 0°</span>
              </>
            )}
            {!capturedGR && <span className="text-muted"> · energy drift {(Math.abs(E1 - E0) / Math.max(1e-12, Math.abs(E0))).toExponential(0)}</span>}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox={`0 0 ${VW} ${VH}`} className="mx-auto block w-full max-w-[34rem] select-none" role="img" aria-label={`${view} around a mass, with ${light ? "light rays" : "an orbit"}`}>
        <g fill="none" stroke="var(--link-1)" strokeOpacity={lSheet.on ? 0.7 : 0.28} strokeWidth={lSheet.on ? 1.6 : 1} {...(lSheet.props as React.SVGProps<SVGGElement>)}>
          {rings.map((r) => (
            <path key={r} d={ring(r)} />
          ))}
          {spokes.map((a) => (
            <path key={a} d={spoke(a)} />
          ))}
        </g>
        {light &&
          paths.fan.map((p, i) => <path key={i} d={toD(p, 2)} fill="none" stroke="var(--accent)" strokeOpacity={0.25} strokeWidth={1.2} />)}
        {showN && <path d={toD(nPts, stride(nPts.length))} fill="none" stroke="var(--link-2)" strokeWidth={lN.on ? 4 : 2} strokeDasharray="6 4" strokeLinejoin="round" {...(lN.props as React.SVGProps<SVGPathElement>)} />}
        {showGR && <path d={toD(grPts, stride(grPts.length))} fill="none" stroke="var(--accent)" strokeWidth={lGR.on ? 4.5 : 2.5} strokeLinejoin="round" {...(lGR.props as React.SVGProps<SVGPathElement>)} />}
        <g {...(lHz.props as React.SVGProps<SVGGElement>)}>
          <path d={ps} fill="none" stroke="var(--link-3)" strokeDasharray="3 3" strokeWidth={lHz.on ? 2.5 : 1.2} />
          <path d={hz} fill="var(--surface)" stroke="var(--link-3)" strokeWidth={lHz.on ? 3.5 : 2} />
        </g>
        <ellipse cx={mx} cy={my - massR * 0.5 * (1 - morph)} rx={massR} ry={massR * (morph + (1 - morph) * 0.95)} fill="var(--link-4)" fillOpacity={0.85} stroke="var(--link-4)" strokeWidth={lM.on ? 4 : 1.5} {...(lM.props as React.SVGProps<SVGEllipseElement>)} />
        <text x={mx + massR + 4} y={my - massR - 2} fontSize={13} fill="var(--link-4)" stroke="var(--surface)" strokeWidth={3} paintOrder="stroke" className="font-mono">
          M
        </text>
        {showN && marbleN && Math.hypot(...marbleN) < RW && <circle cx={proj(...marbleN)[0]} cy={proj(...marbleN)[1] - 5 * (1 - morph)} r={5} fill="var(--link-2)" />}
        {showGR && marble && Math.hypot(...marble) < RW && <circle cx={proj(...marble)[0]} cy={proj(...marble)[1] - 6 * (1 - morph)} r={7} fill="var(--accent)" stroke="var(--surface)" strokeWidth={1.5} />}
        <text x={10} y={18} fontSize={12} fill="var(--muted)" className="font-mono">
          {morph < 0.5 ? "rubber-sheet analogy" : "flat map: real geodesics"}
        </text>
      </svg>
      <div className="mt-2">
        <Legend items={[...(showGR ? ([["var(--accent)", "general relativity"]] as [string, string][]) : []), ...(showN ? ([["var(--link-2)", "Newton"]] as [string, string][]) : []), ["var(--link-3)", "horizon 2M (dashed: photon sphere 3M)"], ["var(--link-1)", "space grid"]]} />
      </div>
    </Frame>
  );
}

export const demo: RubberSheetGeodesicsProps = { morph: 0 };
