"use client";
// @visual ssr
// @height 480
import { useRef, useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { Arrow } from "./Arrow";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { add, len, scale, type V2 } from "@/lib/math/vectors";

const U = 40, VW = 560, VH = 400, XM = 7, YM = 5;
const px = (p: V2): [number, number] => [VW / 2 + p[0] * U, VH / 2 - p[1] * U];
const C = (n: number) => `var(--link-${n})`;
const clampV = (p: V2): V2 => [Math.max(-XM + 1, Math.min(XM - 1, p[0])), Math.max(-YM + 1, Math.min(YM - 1, p[1]))];

export type VectorAddProps = {
  u?: V2;
  v?: V2;
  /** scalar for k·u (shown when `scalar` is on) */
  k?: number;
  /** start with the tip-to-tail / parallelogram picture on */
  tipToTail?: boolean;
  /** start with x/y components shown */
  components?: boolean;
  /** show the k slider and the arrow k·u (v and the sum are hidden) */
  scalar?: boolean;
  title?: string;
  /** on: "sumX" | "sumY" | "sumLen" (|u+v|) | "uLen" (|u|) | "k" | "kuLen" (|k·u|) */
  task?: TaskSpec & { on?: "sumX" | "sumY" | "sumLen" | "uLen" | "k" | "kuLen" };
};

function Tip({ p, name, onMove, color }: { p: V2; name: string; onMove: (p: V2) => void; color: string }) {
  const ref = useRef<SVGCircleElement>(null);
  const [x, y] = px(p);
  return (
    <circle
      ref={ref}
      cx={x}
      cy={y}
      r={14}
      fill={color}
      fillOpacity={0.35}
      stroke={color}
      strokeWidth={2}
      role="slider"
      tabIndex={0}
      aria-label={`Tip of vector ${name} (arrow keys move it)`}
      aria-valuenow={p[0]}
      aria-valuetext={`${name} = (${p[0]}, ${p[1]})`}
      className="cursor-grab touch-none"
      onPointerDown={(e) => (e.target as Element).setPointerCapture?.(e.pointerId)}
      onPointerMove={(e) => {
        const svg = ref.current?.ownerSVGElement;
        if (!svg || !e.buttons) return;
        const r = svg.getBoundingClientRect();
        const sx = ((e.clientX - r.left) / r.width) * VW, sy = ((e.clientY - r.top) / r.height) * VH;
        const n = clampV([Math.round((sx - VW / 2) / U), Math.round((VH / 2 - sy) / U)]);
        if (n[0] !== p[0] || n[1] !== p[1]) onMove(n);
      }}
      onKeyDown={(e) => {
        const m: Record<string, V2> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] };
        const d = m[e.key];
        if (!d) return;
        e.preventDefault();
        onMove(clampV(add(p, d)));
      }}
    />
  );
}

/**
 * Vectors as arrows on a grid. Drag the tips of u (blue) and v (green) — they snap to whole
 * numbers; keys work too. "Tip-to-tail" slides v onto the end of u (and u onto the end of v):
 * both routes end at u + v (orange), the diagonal of a parallelogram. "Components" shows the
 * x- and y-steps (in add mode: the sum's steps split into u's part, blue, and v's part, green). Scalar mode: a k slider stretches u into k·u (negative k flips it).
 * Links: u(1) v(2) ku(3) comp(4) sum(5).
 */
export function VectorAdd({ u: u0 = [4, 1], v: v0 = [1, 3], k: k0 = 2, tipToTail = true, components = false, scalar = false, title, task }: VectorAddProps) {
  const [u, setU] = useState<V2>(u0);
  const [v, setV] = useState<V2>(v0);
  const [k, setK] = useState(k0);
  const [ttt, setTtt] = useState(tipToTail);
  const [comp, setComp] = useState(components);
  const announce = useAnnounce();
  const L = { u: useLink("u"), v: useLink("v"), sum: useLink("sum"), ku: useLink("ku"), comp: useLink("comp") };
  const s = add(u, v);
  const ku = scale(k, u);
  const value = (() => {
    switch (task?.on) {
      case "sumX": return s[0];
      case "sumY": return s[1];
      case "uLen": return len(u);
      case "k": return k;
      case "kuLen": return len(ku);
      default: return len(s);
    }
  })();
  const done = useTask(task, value);
  const O = px([0, 0]);
  const w = (on: boolean, b = 3.5) => (on ? b + 2.5 : b);
  const vec = (p: V2) => `(${fmt(p[0])}, ${fmt(p[1])})`;

  const setu = (p: V2) => { setU(p); announce(scalar ? `u = ${vec(p)}, k·u = ${vec(scale(k, p))}` : `u = ${vec(p)}, u + v = ${vec(add(p, v))}`); };
  const setv = (p: V2) => { setV(p); announce(`v = ${vec(p)}, u + v = ${vec(add(u, p))}`); };

  const compArrows = (p: V2, from: V2 = [0, 0]) => (
    <g {...L.comp.props}>
      <Arrow from={px(from)} to={px([from[0] + p[0], from[1]])} color={C(4)} width={w(L.comp.on, 2)} dash="5 4" />
      <Arrow from={px([from[0] + p[0], from[1]])} to={px([from[0] + p[0], from[1] + p[1]])} color={C(4)} width={w(L.comp.on, 2)} dash="5 4" />
    </g>
  );

  return (
    <Frame
      title={title ?? (scalar ? "Stretch a vector" : "Add arrows tip to tail")}
      desc={scalar ? `u = ${vec(u)}, k = ${fmt(k)}, k·u = ${vec(ku)}, length ${fmt(len(ku))}.` : `u = ${vec(u)}, v = ${vec(v)}, u + v = ${vec(s)} with length ${fmt(len(s))}.`}
      controls={
        <>
          {!scalar && <Button onClick={() => setTtt((x) => !x)} pressed={ttt}>Tip-to-tail</Button>}
          <Button onClick={() => setComp((x) => !x)} pressed={comp}>Components</Button>
          {scalar && <Slider label="k" value={k} min={-3} max={3} step={0.5} onChange={(x) => { setK(x); announce(`k = ${fmt(x)}, k·u = ${vec(scale(x, u))}`); }} format={(x) => fmt(x)} color={C(3)} />}
          <p className="font-mono text-sm tabular-nums">
            <span style={{ color: C(1) }}>u {vec(u)}</span>
            {scalar ? (
              <> · <span style={{ color: C(3) }}>k·u {vec(ku)}</span> <span className="text-muted">|k·u| = {fmt(len(ku))}</span></>
            ) : (
              <> + <span style={{ color: C(2) }}>v {vec(v)}</span> = <span style={{ color: C(5) }}>{vec(s)}</span> <span className="text-muted">|u+v| = {fmt(len(s))}</span></>
            )}
            {comp && !scalar && (
              <>
                <br />
                <span className="text-muted">across </span><span style={{ color: C(1) }}>{fmt(u[0])}</span> + <span style={{ color: C(2) }}>{fmt(v[0])}</span> = <span style={{ color: C(5) }}>{fmt(s[0])}</span>
                <span className="text-muted">, up </span><span style={{ color: C(1) }}>{fmt(u[1])}</span> + <span style={{ color: C(2) }}>{fmt(v[1])}</span> = <span style={{ color: C(5) }}>{fmt(s[1])}</span>
              </>
            )}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox={`0 0 ${VW} ${VH}`} className="mx-auto w-full max-w-xl select-none">
        {Array.from({ length: 2 * XM + 1 }, (_, i) => <line key={`x${i}`} x1={i * U} x2={i * U} y1={0} y2={VH} stroke="var(--line)" strokeOpacity={i === XM ? 1 : 0.35} />)}
        {Array.from({ length: 2 * YM + 1 }, (_, i) => <line key={`y${i}`} x1={0} x2={VW} y1={i * U} y2={i * U} stroke="var(--line)" strokeOpacity={i === YM ? 1 : 0.35} />)}
        {scalar ? (
          <>
            <line x1={px(scale(-10, u))[0]} y1={px(scale(-10, u))[1]} x2={px(scale(10, u))[0]} y2={px(scale(10, u))[1]} stroke={C(3)} strokeOpacity={0.25} strokeDasharray="4 6" />
            <g {...L.ku.props}><Arrow from={O} to={px(ku)} color={C(3)} width={w(L.ku.on, 5)} opacity={0.85} /></g>
            <g {...L.u.props}><Arrow from={O} to={px(u)} color={C(1)} width={w(L.u.on, 3)} /></g>
            {comp && compArrows(ku)}
            <text x={px(ku)[0] + 10} y={px(ku)[1] - 10} fontSize={22} fill={C(3)} className="font-mono">{fmt(k)}u</text>
          </>
        ) : (
          <>
            {ttt && (
              <>
                <path d={`M${O[0]},${O[1]} L${px(u)} L${px(s)} L${px(v)} Z`} fill="var(--accent)" fillOpacity={0.06} />
                <g {...L.v.props}><Arrow from={px(u)} to={px(s)} color={C(2)} width={w(L.v.on, 2.5)} dash="7 5" /></g>
                <g {...L.u.props}><Arrow from={px(v)} to={px(s)} color={C(1)} width={w(L.u.on, 2.5)} dash="7 5" /></g>
              </>
            )}
            {comp && (
              // the sum's steps, split into u's part (blue) and v's part (green):
              // across u₁ then v₁, then up u₂ then v₂ — so (u+v)'s steps are u's steps plus v's
              <g {...L.comp.props}>
                <Arrow from={O} to={px([u[0], 0])} color={C(1)} width={w(L.comp.on, 2)} dash="5 4" />
                <Arrow from={px([u[0], 0])} to={px([s[0], 0])} color={C(2)} width={w(L.comp.on, 2)} dash="5 4" />
                <Arrow from={px([s[0], 0])} to={px([s[0], u[1]])} color={C(1)} width={w(L.comp.on, 2)} dash="5 4" />
                <Arrow from={px([s[0], u[1]])} to={px(s)} color={C(2)} width={w(L.comp.on, 2)} dash="5 4" />
              </g>
            )}
            <g {...L.sum.props}><Arrow from={O} to={px(s)} color={C(5)} width={w(L.sum.on, 4)} /></g>
            <g {...L.u.props}><Arrow from={O} to={px(u)} color={C(1)} width={w(L.u.on)} /></g>
            <g {...L.v.props}><Arrow from={O} to={px(v)} color={C(2)} width={w(L.v.on)} /></g>
            <text x={px(s)[0] + 12} y={px(s)[1] - 8} fontSize={22} fill={C(5)} className="font-mono">u+v</text>
            <text x={px(v)[0] - 14} y={px(v)[1] - 12} fontSize={22} fill={C(2)} className="font-mono">v</text>
          </>
        )}
        <text x={px(u)[0] + 14} y={px(u)[1] + 18} fontSize={22} fill={C(1)} className="font-mono">u</text>
        <circle cx={O[0]} cy={O[1]} r={4} fill="var(--ink)" />
        <Tip p={u} name="u" onMove={setu} color={C(1)} />
        {!scalar && <Tip p={v} name="v" onMove={setv} color={C(2)} />}
      </svg>
    </Frame>
  );
}

export const demo: VectorAddProps = { components: true };
