"use client";
// @visual view
// @height 780
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { Axes, ComplexStage, HaloText, ZHandle, boxScale, fmtC, type Box } from "./kit";
import { c, type Complex } from "@/lib/math/complex";
import { cabs, cdiv, closedSpline, cmul, contourIntegral, csub, distToCurve, residue, windingNumber, zerosPoles } from "@/lib/math/complexfn";
import { useComplexFn } from "@/lib/math/useComplexExpr";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

type Preset = "inverse" | "two" | "three" | "expz" | "double" | "entire";
const PRESETS: Record<Preset, { expr: string; label: string }> = {
  inverse: { expr: "1/z", label: "1/z" },
  two: { expr: "1/(z^2 + 1)", label: "1/(z²+1)" },
  three: { expr: "1/(z^3 - z)", label: "1/(z³−z)" },
  expz: { expr: "exp(z)/z", label: "eᶻ/z" },
  double: { expr: "1/z^2", label: "1/z²" },
  entire: { expr: "exp(z)", label: "eᶻ" },
};
const W = 400;
const DEFAULT_LOOP: [number, number][] = [
  [1.3, 0],
  [0.65, 1.1],
  [-0.65, 1.1],
  [-1.3, 0],
  [-0.65, -1.1],
  [0.65, -1.1],
];

export type ContourIntegralProps = {
  /** "inverse" 1/z, "two" 1/(z²+1), "three" 1/(z³−z), "expz" eᶻ/z, "double" 1/z², "entire" eᶻ. */
  preset?: Preset;
  /** Any f(z) in mathjs syntax (overrides preset). */
  expr?: string;
  /** "integral": ∮ f dz vs 2πi Σ n(γ,p) Res(f,p). "cauchy": a draggable point a and (1/2πi)∮ f(z)/(z−a) dz vs f(a). */
  mode?: "integral" | "cauchy";
  /** Control points of the closed loop (a smooth curve is drawn through them). */
  loop?: [number, number][];
  /** Starting point a for "cauchy" mode. */
  a?: [number, number];
  /** Loop scale about its centre (or about a in cauchy mode), 0.05 … 1.5. */
  shrink?: number;
  /** Half-width of the view (default 2). */
  R?: number;
  /** Show the preset buttons (default true). */
  editable?: boolean;
  title?: string;
  /** `on`: "re" / "im" / "abs" of the displayed integral (cauchy mode: of (1/2πi)∮ f/(z−a)), "winding" (n(γ, ·) about the first pole, or about a), "enclosed" (poles with n ≠ 0), "shrink". */
  task?: TaskSpec & { on?: "re" | "im" | "abs" | "winding" | "enclosed" | "shrink" };
};

/**
 * Contour integrals over a loop you draw. The background is the domain colouring of f (poles are
 * the bright whirlpools where every colour meets). Drag the six white handles to reshape the loop;
 * arrows show its direction. The panel computes ∮_γ f dz numerically and, independently, the
 * residue sum 2πi Σ n(γ, p)·Res(f, p) over the poles p (with their winding numbers n). In
 * "cauchy" mode a point a (blue) is added and the loop integral of f(z)/(z − a), divided by 2πi,
 * reproduces n(γ, a)·f(a) — shrink the loop around a and the answer does not change.
 * Links: "loop" (5) the curve, "pole" (4) the poles, "res" (2) the residue sum, "a" (1) the point a,
 * "integral" (3) the numeric integral.
 */
export function ContourIntegral({ preset = "two", expr, mode = "integral", loop = DEFAULT_LOOP, a: a0 = [0.4, 0.3], shrink: s0 = 1, R = 2, editable = true, title, task }: ContourIntegralProps) {
  const [pre, setPre] = useState<Preset | "custom">(expr ? "custom" : preset);
  const src = pre === "custom" ? (expr ?? "1/z") : PRESETS[pre].expr;
  const label = pre === "custom" ? src : PRESETS[pre].label;
  const f = useComplexFn(src);
  const [ctrl, setCtrl] = useState<Complex[]>(() => loop.map(([x, y]) => c(x, y)));
  const [a, setA] = useState<Complex>(c(a0[0], a0[1]));
  const [s, setS] = useState(s0);
  const [playing, setPlaying] = useState(false);
  const dir = useRef(-1);
  const drag = useRef<number | null>(null); // -1 = a, k = control point
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const lk = { loop: useLink("loop"), pole: useLink("pole"), res: useLink("res"), a: useLink("a"), I: useLink("integral") };
  const box: Box = useMemo(() => ({ x: [-R, R], y: [-R, R] }), [R]);
  const S = boxScale(box, W, W);
  const cauchy = mode === "cauchy";

  useRaf(playing, (dt) => {
    setS((v) => {
      let n = v + dir.current * dt * 0.5;
      if (n < 0.08) {
        n = 0.08;
        dir.current = 1;
      } else if (n > 1.2) {
        n = 1.2;
        dir.current = -1;
      }
      return n;
    });
  });

  const centre = useMemo(() => (cauchy ? a : c(ctrl.reduce((t, p) => t + p.re, 0) / ctrl.length, ctrl.reduce((t, p) => t + p.im, 0) / ctrl.length)), [cauchy, a, ctrl]);
  const eff = useMemo(() => ctrl.map((p) => c(centre.re + s * (p.re - centre.re), centre.im + s * (p.im - centre.im))), [ctrl, centre, s]);
  const curve = useMemo(() => closedSpline(eff, 720), [eff]);
  const poles = useMemo(() => (f ? zerosPoles(f, { x: [-R * 1.6, R * 1.6], y: [-R * 1.6, R * 1.6] }, 40).filter((p) => p.order < 0) : []), [f, R]);
  const res = useMemo(() => (f ? poles.map((p) => residue(f, p.z, 0.02)) : []), [f, poles]);
  const wind = useMemo(() => poles.map((p) => windingNumber(curve.z, p.z)), [poles, curve]);
  const minDist = poles.length ? Math.min(...poles.map((p) => distToCurve(curve.z, p.z))) : Infinity;
  const onPole = minDist < 0.03 || (cauchy && distToCurve(curve.z, a) < 0.03);
  const twoPiI = c(0, 2 * Math.PI);
  const I = useMemo(() => (f ? contourIntegral(cauchy ? (z) => cdiv(f(z), csub(z, a)) : f, curve) : c(NaN, NaN)), [f, curve, cauchy, a]);
  const shown = cauchy ? cdiv(I, twoPiI) : I;
  const resSum = res.reduce((t, r, k) => c(t.re + wind[k] * r.re, t.im + wind[k] * r.im), c(0, 0));
  const predicted = cmul(twoPiI, resSum);
  const windA = cauchy ? windingNumber(curve.z, a) : 0;
  const fa = f && cauchy ? f(a) : c(NaN, NaN);
  const enclosed = wind.filter((w) => w !== 0).length;
  const value =
    task?.on === "re" ? shown.re : task?.on === "im" ? shown.im : task?.on === "winding" ? (cauchy ? windA : (wind[0] ?? 0)) : task?.on === "enclosed" ? enclosed : task?.on === "shrink" ? s : cabs(shown);
  const done = useTask(task, onPole ? NaN : value);

  const clampZ = (z: Complex) => c(Math.max(-R, Math.min(R, z.re)), Math.max(-R, Math.min(R, z.im)));
  const moveCtrl = (k: number, z: Complex) => {
    const zz = clampZ(z);
    setCtrl((cs) => cs.map((p, j) => (j === k ? c(centre.re + (zz.re - centre.re) / s, centre.im + (zz.im - centre.im) / s) : p)));
  };
  const onMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (drag.current === null || !e.buttons) return;
    const r = e.currentTarget.getBoundingClientRect();
    const z = S.toZ(((e.clientX - r.left) / r.width) * W, ((e.clientY - r.top) / r.height) * W);
    if (drag.current === -1) setA(clampZ(z));
    else moveCtrl(drag.current, z);
  };
  const startDrag = (k: number, e: React.PointerEvent) => {
    drag.current = k;
    ((e.currentTarget as Element).closest("svg") as SVGSVGElement | null)?.setPointerCapture?.(e.pointerId);
  };
  const say = () =>
    announce(onPole ? "The loop runs through a pole: the integral is undefined." : cauchy ? `(1/2πi)∮ f(z)/(z−a) dz = ${fmtC(shown)}; f(a) = ${fmtC(fa)}; winding number ${windA}.` : `∮ f dz = ${fmtC(I)}; loop winds around ${enclosed} pole${enclosed === 1 ? "" : "s"}.`);

  const d = curve.z.map((p, k) => `${k ? "L" : "M"}${S.X(p.re).toFixed(1)},${S.Y(p.im).toFixed(1)}`).join("") + "Z";
  const arrows = [0.1, 0.43, 0.76].map((t) => {
    const k = Math.floor(t * curve.z.length);
    const p = curve.z[k];
    const v = curve.dz[k];
    const ang = Math.atan2(-v.im, v.re); // screen y is flipped
    return { x: S.X(p.re), y: S.Y(p.im), ang };
  });

  return (
    <Frame
      title={title ?? (cauchy ? "Cauchy's integral formula" : "Integrate around a loop")}
      desc={`f(z) = ${label}. Poles: ${poles.map((p, k) => `${fmtC(p.z, 2)} (residue ${fmtC(res[k], 3)}, winding ${wind[k]})`).join("; ") || "none"}. ${onPole ? "The loop passes through a pole." : cauchy ? `(1/2πi)∮ f(z)/(z−a) dz = ${fmtC(shown)}, f(a) = ${fmtC(fa)}, winding number about a = ${windA}.` : `∮ f dz = ${fmtC(I)}, 2πi Σ n·Res = ${fmtC(predicted)}.`}`}
      controls={
        <>
          {editable && (
            <div className="flex w-full flex-wrap gap-2" role="group" aria-label="Choose f(z)">
              {(Object.keys(PRESETS) as Preset[]).map((p) => (
                <Button key={p} onClick={() => setPre(p)} pressed={pre === p}>
                  {PRESETS[p].label}
                </Button>
              ))}
            </div>
          )}
          <Slider label="loop size" value={Number(s.toFixed(2))} min={0.05} max={1.5} step={0.01} onChange={(v) => { setS(v); setPlaying(false); }} format={(v) => `×${fmt(v, 2)}`} color="var(--accent)" />
          <PlayButton playing={playing} onToggle={() => setPlaying(!playing)} />
          <Button onClick={() => { setCtrl(loop.map(([x, y]) => c(x, y))); setS(1); }}>Reset loop</Button>
          <div className="w-full space-y-1 font-mono text-sm tabular-nums">
            {onPole ? (
              <p className="text-bad">The loop runs through a pole — the integral is undefined there. Move it off.</p>
            ) : cauchy ? (
              <>
                <p style={{ color: "var(--link-3)" }} {...lk.I.props}>(1/2πi) ∮ f(z)/(z−a) dz = {fmtC(shown, 4)}</p>
                <p style={{ color: "var(--link-1)" }} {...lk.a.props}>n(γ, a) · f(a) = {windA} · {fmtC(fa, 4)}</p>
              </>
            ) : (
              <>
                <p style={{ color: "var(--link-3)" }} {...lk.I.props}>∮ f dz = {fmtC(I, 4)}</p>
                <p style={{ color: "var(--link-2)" }} {...lk.res.props}>2πi · Σ n(γ,p)·Res = 2πi · ({fmtC(resSum, 4)}) = {fmtC(predicted, 4)}</p>
              </>
            )}
            {poles.length > 0 && (
              <p className="text-xs text-muted">
                {poles.map((p, k) => (
                  <span key={k} className="mr-3 inline-block">
                    <span style={{ color: "var(--link-4)" }}>× {fmtC(p.z, 2)}</span>: Res = {fmtC(res[k], 3)}, n = {wind[k]}
                  </span>
                ))}
              </p>
            )}
          </div>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <ComplexStage
        f={f}
        box={box}
        W={W}
        res={240}
        dim={0.35}
        label={`Loop over the domain colouring of ${label}. Six handles reshape the loop${cauchy ? "; the blue handle is the point a" : ""}. Use arrow keys on a focused handle.`}
        onPointerMove={onMove}
        onPointerUp={() => {
          if (drag.current !== null) say();
          drag.current = null;
        }}
      >
        <g>
          <Axes box={box} W={W} H={W} />
          <g {...lk.loop.props}>
            <path d={d} fill="var(--accent)" fillOpacity={lk.loop.on ? 0.18 : 0.08} stroke="var(--surface)" strokeWidth={lk.loop.on ? 8 : 6} />
            <path d={d} fill="none" stroke={onPole ? "var(--bad)" : "var(--accent)"} strokeWidth={lk.loop.on ? 4.5 : 3} />
            {arrows.map((p, k) => (
              <path key={k} d="M-8,-6L4,0L-8,6" transform={`translate(${p.x},${p.y}) rotate(${(p.ang * 180) / Math.PI})`} fill="none" stroke="var(--accent)" strokeWidth={3} strokeLinecap="round" strokeLinejoin="round" />
            ))}
          </g>
          {poles.map((p, k) => {
            const x = S.X(p.z.re);
            const y = S.Y(p.z.im);
            if (x < -10 || x > W + 10 || y < -10 || y > W + 10) return null;
            const dd = lk.pole.on ? 9 : 6;
            return (
              <g key={k} {...lk.pole.props} strokeLinecap="round">
                <path d={`M${x - dd},${y - dd}L${x + dd},${y + dd}M${x - dd},${y + dd}L${x + dd},${y - dd}`} stroke="var(--surface)" strokeWidth={6} />
                <path d={`M${x - dd},${y - dd}L${x + dd},${y + dd}M${x - dd},${y + dd}L${x + dd},${y - dd}`} stroke="var(--link-4)" strokeWidth={3} />
                <HaloText x={x + 9} y={y - 9} fontSize={14.5}>{`n=${wind[k]}`}</HaloText>
              </g>
            );
          })}
          {eff.map((p, k) => (
            <ZHandle key={k} at={p} X={S.X} Y={S.Y} r={6} color="var(--ink)" label={`Loop handle ${k + 1}`} onMove={(z) => moveCtrl(k, z)} onDragStart={(e) => startDrag(k, e)} onKeyMove={say} />
          ))}
          {cauchy && (
            <g {...lk.a.props}>
              <ZHandle at={a} X={S.X} Y={S.Y} r={lk.a.on ? 10 : 8} color="var(--link-1)" label="Point a" onMove={(z) => setA(clampZ(z))} onDragStart={(e) => startDrag(-1, e)} onKeyMove={say} />
              <HaloText x={S.X(a.re) + 11} y={S.Y(a.im) + 18}>a</HaloText>
            </g>
          )}
        </g>
      </ComplexStage>
      {reduced && playing && <p className="mt-2 text-sm text-muted">Animation is off (reduced motion): use the loop-size slider.</p>}
    </Frame>
  );
}

export const demo: ContourIntegralProps = { preset: "two" };
