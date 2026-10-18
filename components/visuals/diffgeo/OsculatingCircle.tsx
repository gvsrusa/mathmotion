"use client";
// @visual view
// @height 640
import { useId, useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { Arrow3, Curve3, Label3, proj, useOrbit, type Cam } from "./proj";
import { frenet, helix, planeCurve, planeFrame, type PlaneCurveName, type V2, type V3 } from "@/lib/math/diffgeo";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

const ALL: PlaneCurveName[] = ["parabola", "ellipse", "cycloid", "sine", "circle"];
const NAMES: Record<PlaneCurveName, string> = { parabola: "Parabola", ellipse: "Ellipse", cycloid: "Cycloid", sine: "Sine wave", circle: "Circle" };

export type OsculatingCircleProps = {
  title?: string;
  /** "plane" (default): a plane curve with its kissing circle; "space": a helix with its Frenet frame T, N, B. */
  mode?: "plane" | "space";
  /** Starting plane curve. */
  preset?: PlaneCurveName;
  /** Curve buttons: true = all, false = none, or a list. */
  presets?: boolean | PlaneCurveName[];
  /** Size parameter a (circle radius, parabola y = x²/(2a), ellipse semi-axes 2a and a, cycloid wheel radius). */
  size?: number;
  /** Show the size slider (default false). */
  sizeSlider?: boolean;
  /** Initial parameter t. */
  t?: number;
  /** Ride along the curve when first shown (default false). */
  autoplay?: boolean;
  /** Show the κ(t) graph under the curve (plane mode, default true). */
  plot?: boolean;
  /** Helix radius a and pitch b (space mode). */
  helixA?: number;
  helixB?: number;
  /** on: "kappa" (|κ| at the point) | "radius" (1/|κ|) | "t" | "tau" (space mode torsion) | "size". */
  task?: TaskSpec & { on?: "kappa" | "radius" | "t" | "tau" | "size" };
};

/**
 * The osculating ("kissing") circle. Plane mode: pick a curve, slide or play the point along it; the
 * circle that best hugs the curve there has radius R = 1/|κ| and centre p + N/κ. A κ(t) graph below
 * tracks the curvature. Space mode: a helix (a cos t, a sin t, b t) with its Frenet frame and the
 * osculating circle in the T–N plane; κ and τ readouts; drag or arrow keys to turn the 3D view.
 * Links: "T" (slot 1 blue, tangent), "N" (slot 2 green, normal), "B" (slot 4 pink, binormal),
 * "circle" (slot 5 accent, osculating circle), "radius" (slot 4 pink, the radius segment),
 * "kappa" (slot 3 yellow, κ graph & readout), "tau" (slot 4, torsion readout).
 */
export function OsculatingCircle(props: OsculatingCircleProps) {
  return props.mode === "space" ? <SpaceCurve {...props} /> : <PlaneCurveView {...props} />;
}

function PlaneCurveView({
  title = "The kissing circle",
  preset = "parabola",
  presets = true,
  size = 1,
  sizeSlider = false,
  t: t0,
  autoplay = false,
  plot = true,
  task,
}: OsculatingCircleProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const clipId = useId().replace(/:/g, "");
  const [name, setName] = useState<PlaneCurveName>(preset);
  const [a, setA] = useState(size);
  const curve = useMemo(() => planeCurve(name, a), [name, a]);
  const [tt, setT] = useState(t0 ?? (curve.t[0] + curve.t[1]) / 2 + 0.6);
  const [playing, setPlaying] = useState(autoplay && !reduced);
  const [dir, setDir] = useState(1);
  const closed = name === "circle" || name === "ellipse";
  const [lo, hi] = curve.t;
  const t = Math.min(hi, Math.max(lo, tt));
  useRaf(playing, (dt) => {
    let nt = t + dir * dt * 0.6;
    if (closed) nt = nt > hi ? lo + (nt - hi) : nt;
    else if (nt > hi || nt < lo) {
      setDir(-dir);
      nt = Math.min(hi, Math.max(lo, nt));
    }
    setT(nt);
  });

  const F = planeFrame(curve, t);
  const kAbs = Math.abs(F.k);
  const tL = useLink("T"), nL = useLink("N"), cL = useLink("circle"), rL = useLink("radius"), kL = useLink("kappa");

  // world window from the curve's bounding box
  const samples = useMemo(() => Array.from({ length: 301 }, (_, i) => curve.r(lo + ((hi - lo) * i) / 300)), [curve, lo, hi]);
  const box = useMemo(() => {
    const xs = samples.map((p) => p[0]), ys = samples.map((p) => p[1]);
    let x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const pad = 1.2;
    x0 -= pad; x1 += pad; y0 -= pad; y1 += pad;
    // keep aspect 4:3
    const W = x1 - x0, H = y1 - y0;
    if (W / H > 4 / 3) { const e = (W * 0.75 - H) / 2; y0 -= e; y1 += e; } else { const e = (H * (4 / 3) - W) / 2; x0 -= e; x1 += e; }
    return { x0, x1, y0, y1 };
  }, [samples]);
  const SW = 400, SH = 300;
  const sx = SW / (box.x1 - box.x0);
  const X = (p: V2) => [(p[0] - box.x0) * sx, SH - (p[1] - box.y0) * sx] as const;
  const d = samples.map((p, i) => { const q = X(p); return `${i ? "L" : "M"}${q[0].toFixed(1)},${q[1].toFixed(1)}`; }).join("");
  const P = X(F.p);
  const arrowLen = (box.x1 - box.x0) * 0.13;
  const tip = (v: V2) => X([F.p[0] + v[0] * arrowLen, F.p[1] + v[1] * arrowLen]);
  const value = task?.on === "radius" ? F.radius : task?.on === "t" ? t : task?.on === "size" ? a : kAbs;
  const done = useTask(task, value);

  // κ(t) plot
  const ks = useMemo(() => samples.map((_, i) => { const s = lo + ((hi - lo) * i) / 300; return [s, planeFrame(curve, s).k] as V2; }), [samples, curve, lo, hi]);
  const kvals = ks.map((k) => k[1]).filter(Number.isFinite).map((v) => Math.max(-4, Math.min(4, v)));
  const khi = Math.max(0, ...kvals), klo = Math.min(0, ...kvals);
  const kspan = Math.max(0.5, khi - klo);
  const PH = 90;
  const kx = (s: number) => ((s - lo) / (hi - lo)) * SW;
  const ky = (k: number) => PH - 8 - ((Math.max(klo, Math.min(khi, k)) - klo) / kspan) * (PH - 16);

  // drag: jump to the nearest sample of the curve
  const pick = (e: React.PointerEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const mx = ((e.clientX - r.left) / r.width) * SW, my = ((e.clientY - r.top) / r.height) * SH;
    let best = 0, bd = Infinity;
    samples.forEach((q, i) => { const [x, y] = X(q); const dd = (x - mx) ** 2 + (y - my) ** 2; if (dd < bd) { bd = dd; best = i; } });
    if (bd > 40 * 40) return;
    setPlaying(false);
    setT(lo + ((hi - lo) * best) / 300);
  };
  const list = presets === true ? ALL : presets === false ? [] : presets;
  const desc = `${NAMES[name]} at t = ${fmt(t)}: curvature ${fmt(F.k, 3)}, osculating radius ${Number.isFinite(F.radius) ? fmt(F.radius, 2) : "infinite (a straight moment)"}.`;
  const arrowHead = (from: readonly number[], to: readonly number[], color: string, w: number, link: ReturnType<typeof useLink>, id: string) => {
    const dx = to[0] - from[0], dy = to[1] - from[1], L = Math.hypot(dx, dy) || 1, ux = dx / L, uy = dy / L, h = 11;
    const bx = to[0] - ux * h, by = to[1] - uy * h;
    return (
      <g {...(link.props as React.SVGProps<SVGGElement>)} data-link-el={id}>
        <line x1={from[0]} y1={from[1]} x2={bx} y2={by} stroke={color} strokeWidth={link.on ? w + 3 : w} strokeLinecap="round" />
        <polygon points={`${to[0]},${to[1]} ${bx - uy * 5},${by + ux * 5} ${bx + uy * 5},${by - ux * 5}`} fill={color} />
      </g>
    );
  };

  return (
    <Frame
      title={title}
      desc={desc}
      controls={
        <>
          {list.length > 1 && (
            <div className="flex flex-wrap gap-2" role="group" aria-label="Curve">
              {list.map((n) => (
                <Button key={n} pressed={n === name} onClick={() => { setName(n); const c = planeCurve(n, a); setT((c.t[0] + c.t[1]) / 2 + 0.6); announce(`${NAMES[n]} selected`); }}>
                  {NAMES[n]}
                </Button>
              ))}
            </div>
          )}
          <PlayButton playing={playing} onToggle={() => setPlaying((p) => !p)} />
          <Slider label="t" value={Number(t.toFixed(2))} min={Number(lo.toFixed(2))} max={Number(hi.toFixed(2))} step={0.01} onChange={(v) => { setPlaying(false); setT(v); }} />
          {sizeSlider && <Slider label="size a" value={a} min={0.4} max={2.5} step={0.1} onChange={setA} />}
          <p className="w-full font-mono text-sm" aria-live="polite">
            <span style={{ color: "var(--link-3)" }}>κ = {fmt(F.k, 3)}</span>
            <span className="text-muted"> · </span>
            <span style={{ color: "var(--link-4)" }}>R = 1/|κ| = {Number.isFinite(F.radius) && F.radius < 1e4 ? fmt(F.radius, 3) : "∞"}</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg
        viewBox={`0 0 ${SW} ${SH}`}
        className="mx-auto block w-full max-w-xl cursor-pointer select-none"
        style={{ touchAction: "pan-y" }}
        role="img"
        aria-label={desc}
        onPointerDown={pick}
        onPointerMove={(e) => e.buttons && pick(e)}
      >
        <defs>
          <clipPath id={`${clipId}-c`}>
            <rect width={SW} height={SH} />
          </clipPath>
        </defs>
        <g clipPath={`url(#${clipId}-c)`}>
          {/* axes */}
          <line x1={0} x2={SW} y1={X([0, 0])[1]} y2={X([0, 0])[1]} stroke="var(--line)" />
          <line y1={0} y2={SH} x1={X([0, 0])[0]} x2={X([0, 0])[0]} stroke="var(--line)" />
          <path d={d} fill="none" stroke="var(--ink)" strokeWidth={2.5} />
          {F.center && (
            <g {...(cL.props as React.SVGProps<SVGGElement>)} data-link-el="circle">
              <circle cx={X(F.center)[0]} cy={X(F.center)[1]} r={F.radius * sx} fill="var(--accent)" fillOpacity={F.radius * sx < 400 ? 0.07 : 0} stroke="var(--accent)" strokeWidth={cL.on ? 5 : 2.5} />
              <circle cx={X(F.center)[0]} cy={X(F.center)[1]} r={3.5} fill="var(--accent)" />
            </g>
          )}
          {F.center && (
            <line x1={P[0]} y1={P[1]} x2={X(F.center)[0]} y2={X(F.center)[1]} stroke="var(--link-4)" strokeWidth={rL.on ? 5 : 2} strokeDasharray="5 4" {...(rL.props as React.SVGProps<SVGLineElement>)} data-link-el="radius" />
          )}
          {arrowHead(P, tip(F.T), "var(--link-1)", 3, tL, "T")}
          {arrowHead(P, tip(F.N), "var(--link-2)", 3, nL, "N")}
          <circle cx={P[0]} cy={P[1]} r={6} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} />
          <text x={tip(F.T)[0]} y={tip(F.T)[1] - 8} fontSize={14} fill="var(--link-1)" className="font-mono" textAnchor="middle" stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">T</text>
          <text x={tip(F.N)[0]} y={tip(F.N)[1] - 8} fontSize={14} fill="var(--link-2)" className="font-mono" textAnchor="middle" stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">N</text>
        </g>
      </svg>
      {plot && (
        <svg viewBox={`0 -14 ${SW} ${PH + 14}`} className="mx-auto mt-2 block w-full max-w-xl" role="img" aria-label={`Curvature graph; κ = ${fmt(F.k, 3)} at t = ${fmt(t)}`}>
          <text x={4} y={-2} fontSize={12} fill="var(--muted)" className="font-mono">κ(t)</text>
          <line x1={0} x2={SW} y1={ky(0)} y2={ky(0)} stroke="var(--line)" />
          <path
            d={ks.map((k, i) => `${i ? "L" : "M"}${kx(k[0]).toFixed(1)},${ky(k[1]).toFixed(1)}`).join("")}
            fill="none"
            stroke="var(--link-3)"
            strokeWidth={kL.on ? 4.5 : 2}
            {...(kL.props as React.SVGProps<SVGPathElement>)}
            data-link-el="kappa"
          />
          <line x1={kx(t)} x2={kx(t)} y1={0} y2={PH} stroke="var(--accent)" strokeDasharray="3 3" />
          <circle cx={kx(t)} cy={ky(F.k)} r={5} fill="var(--accent)" />
        </svg>
      )}
    </Frame>
  );
}

function SpaceCurve({ title = "A helix and its moving frame", helixA = 1, helixB = 0.35, t: t0 = 2, autoplay = false, task }: OsculatingCircleProps) {
  const reduced = useReducedMotion();
  const [a, setA] = useState(helixA);
  const [b, setB] = useState(helixB);
  const [t, setT] = useState(t0);
  const [playing, setPlaying] = useState(autoplay && !reduced);
  const orbit = useOrbit(-0.5, 0.35, "Helix with Frenet frame");
  const T_MAX = 4 * Math.PI;
  useRaf(playing, (dt) => setT((x) => (x + dt * 0.8) % T_MAX));
  const h = useMemo(() => helix(a, b), [a, b]);
  const zc = (b * T_MAX) / 2;
  const shift = (p: V3): V3 => [p[0], p[1], p[2] - zc];
  const pts = useMemo(() => Array.from({ length: 241 }, (_, i) => shift(h.r((T_MAX * i) / 240))), [h, zc]); // eslint-disable-line react-hooks/exhaustive-deps
  const f = frenet(h.d1(t), h.d2(t), h.d3(t));
  const p = shift(h.r(t));
  const R = 1 / f.kappa;
  const ctr: V3 = [p[0] + f.N[0] * R, p[1] + f.N[1] * R, p[2] + f.N[2] * R];
  const circ: V3[] = Array.from({ length: 97 }, (_, i) => {
    const th = (2 * Math.PI * i) / 96;
    return [0, 1, 2].map((j) => ctr[j] - R * Math.cos(th) * f.N[j] + R * Math.sin(th) * f.T[j]) as V3;
  });
  const ext = Math.max(a, zc, R) + 1;
  const cam: Cam = { yaw: orbit.yaw, pitch: orbit.pitch, s: 175 / ext, cx: 200, cy: 170 };
  const tip = (v: V3, L = 0.9): V3 => [p[0] + v[0] * L, p[1] + v[1] * L, p[2] + v[2] * L];
  const kL = useLink("kappa"), tauL = useLink("tau");
  const value = task?.on === "tau" ? f.tau : task?.on === "radius" ? R : f.kappa;
  const done = useTask(task, value);
  const desc = `Helix with radius ${fmt(a)} and pitch ${fmt(b)}: curvature ${fmt(f.kappa, 3)}, torsion ${fmt(f.tau, 3)}.`;
  const axisZ = proj(cam, [0, 0, -zc - 0.3]), axisZ2 = proj(cam, [0, 0, zc + 0.3]);
  return (
    <Frame
      title={title}
      desc={desc}
      controls={
        <>
          <PlayButton playing={playing} onToggle={() => setPlaying((x) => !x)} />
          <Slider label="t" value={Number(t.toFixed(2))} min={0} max={Number(T_MAX.toFixed(2))} step={0.01} onChange={(v) => { setPlaying(false); setT(v); }} />
          <Slider label="radius a" value={a} min={0.3} max={2} step={0.05} onChange={setA} />
          <Slider label="pitch b" value={b} min={0} max={1} step={0.05} onChange={setB} />
          <p className="w-full font-mono text-sm" aria-live="polite">
            <span style={{ color: "var(--link-3)" }} {...(kL.props as React.HTMLAttributes<HTMLSpanElement>)}>κ = a/(a²+b²) = {fmt(f.kappa, 3)}</span>
            <span className="text-muted"> · </span>
            <span style={{ color: "var(--link-4)" }} {...(tauL.props as React.HTMLAttributes<HTMLSpanElement>)}>τ = b/(a²+b²) = {fmt(f.tau, 3)}</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox="0 0 400 340" className="mx-auto block w-full max-w-xl cursor-grab select-none outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]" {...orbit.bind}>
        <line x1={axisZ[0]} y1={axisZ[1]} x2={axisZ2[0]} y2={axisZ2[1]} stroke="var(--line)" strokeDasharray="4 4" />
        <Curve3 c={cam} pts={pts} color="var(--ink)" width={2.2} opacity={0.85} />
        <Curve3 c={cam} pts={circ} color="var(--accent)" width={2.2} link="circle" />
        <Arrow3 c={cam} from={p} to={tip(f.T)} color="var(--link-1)" label="T" link="T" />
        <Arrow3 c={cam} from={p} to={tip(f.N)} color="var(--link-2)" label="N" link="N" />
        <Arrow3 c={cam} from={p} to={tip(f.B)} color="var(--link-4)" label="B" link="B" />
        <circle cx={proj(cam, p)[0]} cy={proj(cam, p)[1]} r={5.5} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} />
        <Label3 c={cam} at={ctr} color="var(--accent)" dy={-8}>·</Label3>
      </svg>
    </Frame>
  );
}

export const demo: OsculatingCircleProps = { preset: "ellipse" };
