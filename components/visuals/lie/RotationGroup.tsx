"use client";
// @visual view
// @height 700
import { useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { Arrow3, Curve3, Label3, facePath, proj, useOrbit, viewDir, type Cam } from "../diffgeo/proj";
import type { V3 } from "@/lib/math/diffgeo";
import { I3, apply3, axisAngle, beltFrame, expm3, hat, mul3, quatAxisAngle, toAxisAngle, trace3, type M3 } from "@/lib/math/lie";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

type Mode = "axis" | "commute" | "belt" | "exp";
const LABEL: Record<Mode, string> = { axis: "Axis + angle", commute: "Order matters", belt: "Belt trick", exp: "exp(tX)" };

export type RotationGroupProps = {
  title?: string;
  /** "axis" (default): rotate by an angle about an axis; "commute": 90° about x then y vs y then x; "belt": the SU(2) belt trick; "exp": a Lie-algebra element X generating exp(tX). */
  mode?: Mode;
  /** Mode buttons: true = all, false = none, or a list. */
  modes?: boolean | Mode[];
  /** Axis (azimuth, elevation in degrees) and angle θ in degrees for axis mode. */
  axis?: [number, number];
  angle?: number;
  /** Angular velocity ω = (ωx, ωy, ωz) for exp mode: X = [ω]ₓ. */
  omega?: [number, number, number];
  /**
   * on: "angle" (θ° axis mode) | "trace" (tr R = 1 + 2cos θ) | "belt" (twist, degrees) | "q" (quaternion
   * scalar cos(θ/2) in belt mode) | "untwist" (belt untangled fraction 0–1; 1 = flat) | "t" (exp mode time) | "step" (commute mode).
   */
  task?: TaskSpec & { on?: "angle" | "trace" | "belt" | "q" | "untwist" | "t" | "step" };
};

// a box with coloured faces (so orientation is readable)
const BX = 0.9, BY = 0.6, BZ = 0.35;
const CORNERS: V3[] = [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]].map(([x, y, z]) => [x * BX, y * BY, z * BZ] as V3);
const FACES: { idx: number[]; fill: string; n: V3 }[] = [
  { idx: [1, 2, 6, 5], fill: "var(--accent)", n: [1, 0, 0] },
  { idx: [0, 4, 7, 3], fill: "var(--muted)", n: [-1, 0, 0] },
  { idx: [2, 3, 7, 6], fill: "var(--link-1)", n: [0, 1, 0] },
  { idx: [0, 1, 5, 4], fill: "var(--muted)", n: [0, -1, 0] },
  { idx: [4, 5, 6, 7], fill: "var(--link-2)", n: [0, 0, 1] },
  { idx: [0, 3, 2, 1], fill: "var(--muted)", n: [0, 0, -1] },
];

function Box({ c, R, at = [0, 0, 0], scale = 1, ghost = false }: { c: Cam; R: M3; at?: V3; scale?: number; ghost?: boolean }) {
  const pts = CORNERS.map((p) => { const q = apply3(R, p); return [at[0] + q[0] * scale, at[1] + q[1] * scale, at[2] + q[2] * scale] as V3; });
  const faces = FACES.map((f) => ({ ...f, d: facePath(c, f.idx.map((i) => pts[i])), z: f.idx.reduce((s, i) => s + proj(c, pts[i])[2], 0) / 4 }));
  faces.sort((a, b) => a.z - b.z);
  if (ghost)
    return <g>{faces.map((f, i) => <path key={i} d={f.d} fill="none" stroke="var(--muted)" strokeOpacity={0.5} strokeDasharray="3 3" />)}</g>;
  return <g>{faces.map((f, i) => <path key={i} d={f.d} fill={f.fill} fillOpacity={0.88} stroke="var(--surface)" strokeWidth={1} />)}</g>;
}

function Axes({ c, L = 1.5 }: { c: Cam; L?: number }) {
  return (
    <g>
      {([[L, 0, 0, "x"], [0, L, 0, "y"], [0, 0, L, "z"]] as [number, number, number, string][]).map(([x, y, z, n]) => (
        <g key={n}>
          <Curve3 c={c} pts={[[0, 0, 0], [x, y, z]]} color="var(--line)" width={1.2} />
          <Label3 c={c} at={[x * 1.08, y * 1.08, z * 1.08]} color="var(--muted)" size={14}>{n}</Label3>
        </g>
      ))}
    </g>
  );
}

const Mat = ({ M, name }: { M: number[][]; name?: string }) => (
  <span className="inline-flex items-center gap-1.5 font-mono text-xs tabular-nums sm:text-sm">
    {name && <span>{name} =</span>}
    <span className="inline-grid grid-cols-3 gap-x-2 border-x-2 border-ink px-1.5 leading-tight">
      {M.flatMap((r, i) => r.map((x, j) => <span key={`${i}${j}`} className="text-right">{fmt(x)}</span>))}
    </span>
  </span>
);

/**
 * The rotation group SO(3) and its double cover SU(2). Axis mode: an axis (yellow) and angle θ give
 * a rotation matrix R (trace 1 + 2cos θ); the coloured box shows the result over a dashed ghost of the
 * start. Commute mode: A = 90° about x, B = 90° about y; "A then B" (BA) and "B then A" (AB) end in
 * different poses — rotations do not commute; BA is 120° about (1, 1, −1)/√3. Belt mode: a box tied to
 * a wall by a ribbon; turn it 360° and the ribbon is twisted (SU(2) element q = −1), turn 720° (q = +1)
 * and the two sliders untangle it without moving the box — π₁(SO(3)) = ℤ/2. Exp mode: X = [ω]ₓ ∈ so(3)
 * generates the one-parameter group exp(tX); a point travels a circle with velocity Xp = ω × p.
 * Drag or arrow keys turn the view. Links: "axis" (slot 3 yellow), "R" (slot 5 accent, the rotated box
 * / matrix), "A" (slot 1 blue), "B" (slot 2 green), "q" (slot 4 pink, quaternion), "X" (slot 3, the
 * generator & velocity), "orbit" (slot 1 blue, exp mode path).
 */
export function RotationGroup({ title, mode: mode0 = "axis", modes = true, axis = [30, 35], angle = 60, omega = [0, 0.4, 1], task }: RotationGroupProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [mode, setMode] = useState<Mode>(mode0);
  const [az, setAz] = useState(axis[0]);
  const [el, setEl] = useState(axis[1]);
  const [th, setTh] = useState(angle);
  const [step, setStep] = useState(reduced ? 2 : 0);
  const [belt, setBelt] = useState(0);
  const [lam, setLam] = useState(0);
  const [mu, setMu] = useState(0);
  const [w, setW] = useState<[number, number, number]>(omega);
  const [t, setT] = useState(1.2);
  const [playing, setPlaying] = useState(false);
  const orbit = useOrbit(-0.75, 0.38, "Rotation view");
  const cam: Cam = { yaw: orbit.yaw, pitch: orbit.pitch, s: 82, cx: 200, cy: 150 };
  const r = Math.PI / 180;

  useRaf(playing, (dt) => {
    if (mode === "belt") setBelt((b) => { const nb = Math.min(720, b + dt * 120); if (nb >= 720) setPlaying(false); return nb; });
    else if (mode === "commute") setStep((s) => { const ns = Math.min(2, s + dt * 0.6); if (ns >= 2) setPlaying(false); return ns; });
    else if (mode === "exp") setT((x) => (x + dt * 0.8) % 12);
    else setTh((x) => (x + dt * 60) % 360);
  });

  const n: V3 = [Math.cos(el * r) * Math.cos(az * r), Math.cos(el * r) * Math.sin(az * r), Math.sin(el * r)];
  const R = axisAngle(n, th * r);
  const A = axisAngle([1, 0, 0], Math.PI / 2), B = axisAngle([0, 1, 0], Math.PI / 2);
  const ease = (x: number) => Math.min(1, Math.max(0, x));
  // "A then B" = B·A ; "B then A" = A·B, animated in two halves
  const s1 = ease(step), s2 = ease(step - 1);
  const AthenB = mul3(axisAngle([0, 1, 0], (Math.PI / 2) * s2), axisAngle([1, 0, 0], (Math.PI / 2) * s1));
  const BthenA = mul3(axisAngle([1, 0, 0], (Math.PI / 2) * s2), axisAngle([0, 1, 0], (Math.PI / 2) * s1));
  const BA = mul3(B, A), aaBA = toAxisAngle(BA);
  const X = hat(w);
  const E = expm3(X.map((row) => row.map((x) => x * t)) as M3);
  const beltOn = belt >= 719.5;
  const q = quatAxisAngle([1, 0, 0], belt * r);

  const value =
    task?.on === "trace" ? trace3(R) : task?.on === "belt" ? belt : task?.on === "q" ? q[0] : task?.on === "untwist" ? (beltOn && lam >= 0.999 ? mu : 0) : task?.on === "t" ? t : task?.on === "step" ? step : th;
  const done = useTask(task, value);
  const axL = useLink("axis"), RL = useLink("R"), aL = useLink("A"), bL = useLink("B"), qL = useLink("q"), xL = useLink("X");
  const list: Mode[] = modes === true ? ["axis", "commute", "belt", "exp"] : modes === false ? [] : modes;

  let scene: React.ReactNode = null, readout: React.ReactNode = null, controls: React.ReactNode = null, desc = "";
  if (mode === "axis") {
    desc = `Rotation by ${th}° about the axis (${fmt(n[0])}, ${fmt(n[1])}, ${fmt(n[2])}); trace ${fmt(trace3(R), 3)}.`;
    scene = (
      <>
        <Axes c={cam} />
        <Box c={cam} R={I3} ghost />
        <g {...(RL.props as React.SVGProps<SVGGElement>)} data-link-el="R" opacity={RL.on ? 1 : 0.95}>
          <Box c={cam} R={R} />
        </g>
        <Curve3 c={cam} pts={[[-n[0] * 1.6, -n[1] * 1.6, -n[2] * 1.6], [n[0] * 1.6, n[1] * 1.6, n[2] * 1.6]]} color="var(--link-3)" width={axL.on ? 5 : 2.5} link="axis" />
        <Label3 c={cam} at={[n[0] * 1.75, n[1] * 1.75, n[2] * 1.75]} color="var(--link-3)" size={15}>n</Label3>
      </>
    );
    controls = (
      <>
        <PlayButton playing={playing} onToggle={() => setPlaying((p) => !p)} />
        <Slider label="angle θ" value={Math.round(th)} min={0} max={360} step={1} onChange={(v) => { setPlaying(false); setTh(v); }} format={(v) => `${v}°`} color="var(--accent)" />
        <Slider label="axis turn" value={az} min={-180} max={180} step={5} onChange={setAz} format={(v) => `${v}°`} color="var(--link-3)" />
        <Slider label="axis tilt" value={el} min={-90} max={90} step={5} onChange={setEl} format={(v) => `${v}°`} color="var(--link-3)" />
      </>
    );
    readout = (
      <>
        <Mat M={R} name="R" />
        <span className="font-mono text-sm text-muted">tr R = 1 + 2cos θ = {fmt(trace3(R), 3)} · det R = 1</span>
      </>
    );
  } else if (mode === "commute") {
    desc = `Step ${fmt(step)} of 2. Left: rotate about x then y. Right: about y then x. ${step >= 2 ? "The two boxes end up in different poses." : ""}`;
    const camL: Cam = { ...cam, s: 55, cx: 105, cy: 150 }, camR: Cam = { ...cam, s: 55, cx: 295, cy: 150 };
    scene = (
      <>
        <Axes c={camL} L={1.25} />
        <Axes c={camR} L={1.25} />
        <Box c={camL} R={AthenB} />
        <Box c={camR} R={BthenA} />
        <text x={105} y={28} textAnchor="middle" fontSize={13} className="font-mono" fill="var(--ink)">
          <tspan fill="var(--link-1)">A</tspan> then <tspan fill="var(--link-2)">B</tspan>
        </text>
        <text x={295} y={28} textAnchor="middle" fontSize={13} className="font-mono" fill="var(--ink)">
          <tspan fill="var(--link-2)">B</tspan> then <tspan fill="var(--link-1)">A</tspan>
        </text>
        <line x1={200} x2={200} y1={40} y2={280} stroke="var(--line)" />
      </>
    );
    controls = (
      <>
        <PlayButton playing={playing} onToggle={() => { if (step >= 2) setStep(0); setPlaying((p) => !p); }} />
        <Slider label="step" value={Number(step.toFixed(2))} min={0} max={2} step={0.01} onChange={(v) => { setPlaying(false); setStep(v); if (v >= 2) announce("Different results: rotations do not commute"); }} />
      </>
    );
    readout = (
      <>
        <span className="font-mono text-sm">
          <span style={{ color: "var(--link-1)" }} {...(aL.props as React.HTMLAttributes<HTMLSpanElement>)}>A = 90° about x</span>
          <span className="text-muted"> · </span>
          <span style={{ color: "var(--link-2)" }} {...(bL.props as React.HTMLAttributes<HTMLSpanElement>)}>B = 90° about y</span>
        </span>
        <Mat M={BA} name="BA" />
        <Mat M={mul3(A, B)} name="AB" />
        <span className="font-mono text-sm text-muted">BA = {fmt((aaBA.angle * 180) / Math.PI, 1)}° about ({fmt(aaBA.axis[0])}, {fmt(aaBA.axis[1])}, {fmt(aaBA.axis[2])})</span>
      </>
    );
  } else if (mode === "belt") {
    const LAM = beltOn ? lam : 0, MU = beltOn && lam >= 0.999 ? mu : 0;
    const steps = 40;
    // belt coordinates: twist axis z → world x; belt x → world z; belt y → world y
    const toWorld = (v: V3): V3 => [v[2], v[1], v[0]];
    const frames = Array.from({ length: steps + 1 }, (_, i) => beltFrame(belt * r, i / steps, LAM, MU));
    const cx = (i: number) => -1.7 + (3.1 * i) / steps;
    const edge = (i: number, sgn: number): V3 => { const wv = toWorld(apply3(frames[i], [0, 0.32, 0])); return [cx(i) + sgn * wv[0], sgn * wv[1], sgn * wv[2]]; };
    const quads = Array.from({ length: steps }, (_, i) => {
      const pts = [edge(i, 1), edge(i + 1, 1), edge(i + 1, -1), edge(i, -1)];
      const nrm = toWorld(apply3(frames[i], [1, 0, 0]));
      const vd = viewDir(cam);
      const facing = nrm[0] * vd[0] + nrm[1] * vd[1] + nrm[2] * vd[2];
      return { d: facePath(cam, pts), z: pts.reduce((s, p) => s + proj(cam, p)[2], 0) / 4, up: facing >= 0 };
    }).sort((a, b) => a.z - b.z);
    const endR = frames[steps];
    const boxR = mul3([[0, 0, 1], [0, 1, 0], [1, 0, 0]] as M3, mul3(endR, [[0, 0, 1], [0, 1, 0], [1, 0, 0]] as M3));
    desc = `Box turned ${Math.round(belt)}°. Quaternion q = ${fmt(q[0], 3)} ${belt % 720 === 360 ? "(−1: the ribbon is twisted)" : ""}. ${beltOn ? `Untangle: ${fmt(LAM)} then ${fmt(MU)}.` : ""}`;
    scene = (
      <>
        <path d={facePath(cam, [[-1.75, -0.9, -0.9], [-1.75, 0.9, -0.9], [-1.75, 0.9, 0.9], [-1.75, -0.9, 0.9]])} fill="var(--muted)" fillOpacity={0.25} stroke="var(--muted)" />
        <Label3 c={cam} at={[-1.75, 0, 1.05]} color="var(--muted)" size={14}>wall</Label3>
        {quads.map((qd, i) => (
          <path key={i} d={qd.d} fill={qd.up ? "var(--link-4)" : "var(--link-1)"} fillOpacity={0.8} stroke="var(--surface)" strokeWidth={0.5} />
        ))}
        <Box c={cam} R={boxR} at={[1.6, 0, 0]} scale={0.42} />
      </>
    );
    controls = (
      <>
        <PlayButton playing={playing} onToggle={() => { if (belt >= 720) { setBelt(0); setLam(0); setMu(0); } setPlaying((p) => !p); }} />
        <Slider label="turn box" value={Math.round(belt)} min={0} max={720} step={5} onChange={(v) => { setPlaying(false); setBelt(v); if (v < 720) { setLam(0); setMu(0); } if (v === 360) announce("One full turn: the ribbon has a twist that will not come out"); }} format={(v) => `${v}°`} />
        {beltOn ? (
          <Slider label="untangle 1" value={lam} min={0} max={1} step={0.01} onChange={setLam} format={(v) => fmt(v)} />
        ) : (
          <span className="text-sm text-muted">untangle 1: turn the box to 720° first</span>
        )}
        {beltOn && lam >= 0.999 ? (
          <Slider label="untangle 2" value={mu} min={0} max={1} step={0.01} onChange={(v) => { setMu(v); if (v === 1) announce("Untangled! Two full turns are the same as none"); }} format={(v) => fmt(v)} />
        ) : (
          <span className="text-sm text-muted">untangle 2: finish untangle 1 first</span>
        )}
      </>
    );
    readout = (
      <span className="font-mono text-sm">
        <span style={{ color: "var(--link-4)" }} {...(qL.props as React.HTMLAttributes<HTMLSpanElement>)}>q = cos(θ/2) + sin(θ/2)·i = {fmt(q[0], 3)} + {fmt(q[1], 3)}i</span>
        <span className="text-muted"> · box looks {Math.round(belt) % 360 === 0 ? "unchanged" : "turned"}{Math.round(belt) === 360 ? ", but q = −1" : ""}{beltOn ? (lam < 0.999 ? " · now slide untangle 1" : mu < 1 ? " · now slide untangle 2" : " · untangled!") : " · the untangle sliders work at 720°"}</span>
      </span>
    );
  } else {
    const p0: V3 = [1, 0, 0.3];
    const pt = apply3(E, p0);
    const vel = apply3(X, pt);
    const orbitPts = Array.from({ length: 121 }, (_, i) => apply3(expm3(X.map((row) => row.map((x) => (x * i * 12) / 120)) as M3), p0));
    const wn = Math.hypot(...w);
    desc = `X = [ω]ₓ with ω = (${w.map((x) => fmt(x)).join(", ")}); at t = ${fmt(t)} the box has turned ${fmt((wn * t * 180) / Math.PI, 0)}° about ω.`;
    scene = (
      <>
        <Axes c={cam} />
        <g {...(RL.props as React.SVGProps<SVGGElement>)} data-link-el="R">
          <Box c={cam} R={E} scale={0.75} />
        </g>
        {wn > 1e-6 && <Curve3 c={cam} pts={[[0, 0, 0], [(w[0] / wn) * 1.6, (w[1] / wn) * 1.6, (w[2] / wn) * 1.6]]} color="var(--link-3)" width={2} dash="5 4" />}
        <Curve3 c={cam} pts={orbitPts} color="var(--link-1)" width={2} link="orbit" />
        <Arrow3 c={cam} from={pt} to={[pt[0] + vel[0] * 0.6, pt[1] + vel[1] * 0.6, pt[2] + vel[2] * 0.6]} color="var(--link-3)" label="Xp" link="X" />
        <circle cx={proj(cam, pt)[0]} cy={proj(cam, pt)[1]} r={5} fill="var(--accent)" />
      </>
    );
    controls = (
      <>
        <PlayButton playing={playing} onToggle={() => setPlaying((p) => !p)} />
        <Slider label="t" value={Number(t.toFixed(2))} min={0} max={12} step={0.01} onChange={(v) => { setPlaying(false); setT(v); }} />
        {(["ωx", "ωy", "ωz"] as const).map((lab, i) => (
          <Slider key={lab} label={lab} value={w[i]} min={-1.5} max={1.5} step={0.05} onChange={(v) => setW((o) => o.map((x, j) => (j === i ? v : x)) as [number, number, number])} color="var(--link-3)" />
        ))}
      </>
    );
    readout = (
      <>
        <span {...(xL.props as React.HTMLAttributes<HTMLSpanElement>)}><Mat M={X} name="X" /></span>
        <Mat M={E} name="exp(tX)" />
      </>
    );
  }

  return (
    <Frame
      title={title ?? (mode === "belt" ? "The belt trick: 720° = 0°" : mode === "commute" ? "Rotations do not commute" : mode === "exp" ? "A Lie algebra element generates rotations" : "Rotate by an angle about an axis")}
      desc={desc}
      controls={
        <>
          {list.length > 1 && (
            <div className="flex flex-wrap gap-2" role="group" aria-label="Mode">
              {list.map((m) => (
                <Button key={m} pressed={m === mode} onClick={() => { setMode(m); setPlaying(false); }}>{LABEL[m]}</Button>
              ))}
            </div>
          )}
          {controls}
          <div className="flex w-full flex-wrap items-center gap-3" aria-live="polite">{readout}</div>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox="0 0 400 300" className="mx-auto block w-full max-w-xl cursor-grab select-none outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]" {...orbit.bind}>
        {scene}
      </svg>
    </Frame>
  );
}

export const demo: RotationGroupProps = { mode: "axis" };
