"use client";
// @visual ssr
// @height 460
import { useState } from "react";
import { Frame, PlayButton, Slider, useRaf } from "../shared";
import { Readout } from "./kit";
import { commonMultiples, divisors, divmod, lcm } from "@/lib/math/foundations";
import { gcd } from "@/lib/math/numbers";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type SkipCountProps = {
  /** hops = two frogs skip-count on one line (LCM); tiles = fill a rectangle with square tiles (GCD). */
  mode?: "hops" | "tiles";
  a?: number;
  b?: number;
  /** Tiles mode: starting tile size. */
  tile?: number;
  /** Largest value on the a/b sliders. */
  max?: number;
  title?: string;
  /** on: "lcm" (hops default), "gcd", "a", "b", "tile" (tile size, only when it fits exactly; tiles default). */
  task?: TaskSpec & { on?: "lcm" | "gcd" | "a" | "b" | "tile" };
};

/**
 * Hops mode: frog A jumps by a (above the line), frog B by b (below). Where both land is a common multiple;
 * the first one is the least common multiple (LCM). Press play to watch them hop.
 * Tiles mode: an a × b rectangle and a square tile size; the tile fits with nothing left over only if it
 * divides both sides; the biggest such tile is the greatest common divisor (GCD).
 * Links: "a" (slot 1), "b" (slot 2), "lcm" (slot 5), "common" (slot 3); tiles "a" (1), "b" (2), "gcd" (slot 5).
 */
export function SkipCount(props: SkipCountProps) {
  return props.mode === "tiles" ? <Tiles {...props} /> : <Hops {...props} />;
}

function Hops({ a: a0 = 4, b: b0 = 6, max = 12, title = "Two frogs skip-counting", task }: SkipCountProps) {
  const [a, setA] = useState(a0);
  const [b, setB] = useState(b0);
  const L0 = lcm(a, b);
  const end = Math.max(24, Math.min(150, L0 + Math.max(a, b)));
  const [t, setT] = useState(end);
  const [playing, setPlaying] = useState(false);
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const L = { a: useLink("a"), b: useLink("b"), lcm: useLink("lcm"), common: useLink("common") };
  const on = task?.on ?? "lcm";
  const done = useTask(task, on === "gcd" ? gcd(a, b) : on === "a" ? a : on === "b" ? b : L0);
  const shown = playing && !reduced ? t : end;

  useRaf(playing, (dt) => {
    const nt = t + dt * Math.max(6, end / 6);
    if (nt >= end) {
      setT(end);
      setPlaying(false);
      announce(`Both frogs land on ${L0} first. The LCM of ${a} and ${b} is ${L0}.`);
    } else setT(nt);
  });

  const X = (v: number) => 16 + (v / end) * 388;
  const Y = 110;
  const every = end <= 30 ? 2 : end <= 60 ? 5 : 10;
  const common = commonMultiples(a, b, end);
  const hops = (s: number, up: boolean, link: ReturnType<typeof useLink>, color: string) =>
    Array.from({ length: Math.floor(end / s) }, (_, i) => {
      const x1 = X(i * s);
      const x2 = X((i + 1) * s);
      if ((i + 1) * s > shown + 1e-9) return null;
      const h = Math.min(70, (x2 - x1) * 0.7 + 10);
      return (
        <path
          key={i}
          d={`M${x1},${Y} Q${(x1 + x2) / 2},${up ? Y - h : Y + h} ${x2},${Y}`}
          fill="none"
          stroke={color}
          strokeWidth={link.on ? 3.5 : 2}
          {...link.props}
        />
      );
    });
  // a little frog sits on each frog's latest landing spot
  const frog = (s: number, up: boolean, color: string) => {
    const v = Math.floor(Math.min(shown, end) / s + 1e-9) * s;
    const cx = X(v);
    const cy = up ? Y - 14 : Y + 46;
    return (
      <g key={up ? "fa" : "fb"} pointerEvents="none" aria-hidden>
        <ellipse cx={cx} cy={cy} rx={11} ry={8} fill={color} stroke="var(--surface)" strokeWidth={2} />
        <circle cx={cx - 5} cy={cy - 7} r={3.6} fill="var(--ink)" stroke={color} strokeWidth={1.5} />
        <circle cx={cx + 5} cy={cy - 7} r={3.6} fill="var(--ink)" stroke={color} strokeWidth={1.5} />
      </g>
    );
  };
  const reset = (na: number, nb: number) => {
    setA(na);
    setB(nb);
    setPlaying(false);
    setT(Math.max(24, Math.min(150, lcm(na, nb) + Math.max(na, nb))));
  };

  return (
    <Frame
      title={title}
      desc={`Frog A hops by ${a}, frog B by ${b}. They both land on ${common.join(", ") || "nothing yet"}. LCM ${L0}.`}
      controls={
        <>
          <Slider label="A hops" value={a} min={1} max={max} onChange={(v) => reset(v, b)} color="var(--link-1)" />
          <Slider label="B hops" value={b} min={1} max={max} onChange={(v) => reset(a, v)} color="var(--link-2)" />
          <PlayButton
            playing={playing}
            onToggle={() => {
              if (!playing) setT(0);
              setPlaying((p) => !p);
            }}
          />
          <Readout>
            LCM(<span style={{ color: "var(--link-1)" }}>{a}</span>, <span style={{ color: "var(--link-2)" }}>{b}</span>) ={" "}
            <span className="text-accent" {...L.lcm.props}>
              {L0}
            </span>
            <span className="block text-sm text-muted">
              both land on: <span style={{ color: "var(--link-3)" }}>{common.length ? common.join(", ") : "—"}</span>
            </span>
          </Readout>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox="0 0 420 210" className="w-full select-none">
        <text x={8} y={46} fontSize={17} fill="var(--link-1)">
          A: +{a}
        </text>
        <text x={8} y={200} fontSize={17} fill="var(--link-2)">
          B: +{b}
        </text>
        <line x1={X(0)} x2={X(end)} y1={Y} y2={Y} stroke="var(--muted)" strokeWidth={2} />
        {Array.from({ length: end + 1 }, (_, v) => (
          <g key={v}>
            <line x1={X(v)} x2={X(v)} y1={Y - (v % every === 0 ? 6 : 3)} y2={Y + (v % every === 0 ? 6 : 3)} stroke="var(--muted)" strokeWidth={v % every === 0 ? 1.4 : 0.6} />
          </g>
        ))}
        {hops(a, true, L.a, "var(--link-1)")}
        {hops(b, false, L.b, "var(--link-2)")}
        {common
          .filter((v) => v <= shown + 1e-9)
          .map((v) => {
            const first = v === L0;
            const link = first ? L.lcm : L.common;
            return (
              <g key={v} {...link.props}>
                <circle cx={X(v)} cy={Y} r={link.on ? 11 : 9} fill={first ? "var(--accent)" : "var(--link-3)"} fillOpacity={first ? 0.9 : 0.6} />
              </g>
            );
          })}
        {Array.from({ length: Math.floor(end / every) + 1 }, (_, i) => i * every).map((v) => (
          <text key={v} x={X(v)} y={Y + 26} textAnchor="middle" fontSize={end <= 30 ? 15 : 13} fill={common.includes(v) ? "var(--accent)" : "var(--ink)"} stroke="var(--surface)" strokeWidth={5} paintOrder="stroke" className="font-mono">
            {v}
          </text>
        ))}
        {frog(a, true, "var(--link-1)")}
        {frog(b, false, "var(--link-2)")}
        {L0 <= shown && (
          <g pointerEvents="none">
            <line x1={X(L0)} x2={X(L0)} y1={30} y2={Y - 10} stroke="var(--accent)" strokeWidth={1.5} strokeDasharray="3 3" />
            <text x={Math.min(380, Math.max(40, X(L0)))} y={24} textAnchor="middle" fontSize={18} fill="var(--accent)" className="font-mono font-bold">
              LCM {L0}
            </text>
          </g>
        )}
      </svg>
    </Frame>
  );
}

function Tiles({ a: a0 = 12, b: b0 = 18, tile = 4, max = 24, title = "Find the biggest square tile", task }: SkipCountProps) {
  const [a, setA] = useState(a0);
  const [b, setB] = useState(b0);
  const [s, setS] = useState(tile);
  const announce = useAnnounce();
  const L = { a: useLink("a"), b: useLink("b"), gcd: useLink("gcd") };
  const g = gcd(a, b);
  const fits = a % s === 0 && b % s === 0;
  const on = task?.on ?? "tile";
  const done = useTask(task, on === "gcd" ? g : on === "a" ? a : on === "b" ? b : on === "lcm" ? lcm(a, b) : fits ? s : NaN);
  const u = Math.min(350 / b, 230 / a);
  const W = b * u;
  const H = a * u;
  const ox = 34 + (360 - W) / 2;
  const oy = 10;
  const nx = Math.floor(b / s);
  const ny = Math.floor(a / s);
  const da = divisors(a);
  const db = divisors(b);
  const setTile = (v: number) => {
    setS(v);
    const ok = a % v === 0 && b % v === 0;
    announce(ok ? `${v} by ${v} tiles fit exactly: ${(a / v) * (b / v)} tiles.` : `${v} does not fit: pieces left over.`);
  };
  return (
    <Frame
      title={title}
      desc={`A ${a} by ${b} rectangle with ${s} by ${s} tiles: ${fits ? "fits exactly" : "does not fit"}. GCD ${g}.`}
      controls={
        <>
          <Slider label="tall" value={a} min={1} max={max} onChange={(v) => {
              setA(v);
              setS((x) => Math.min(x, v, b));
            }} color="var(--link-1)" />
          <Slider label="wide" value={b} min={1} max={max} onChange={(v) => {
              setB(v);
              setS((x) => Math.min(x, v, a));
            }} color="var(--link-2)" />
          <Slider label="tile" value={s} min={1} max={Math.min(a, b)} onChange={setTile} color="var(--accent)" />
          <Readout>
            {fits ? (
              <span className="text-accent">
                {s}×{s} tiles fit exactly! ({(a / s) * (b / s)} tiles)
              </span>
            ) : (
              <span>
                {s} does not fit:{" "}
                <span className="text-base text-muted">
                  {a % s ? `${a} ÷ ${s} = ${divmod(a, s).q} R ${divmod(a, s).r}` : `${b} ÷ ${s} = ${divmod(b, s).q} R ${divmod(b, s).r}`}
                </span>
              </span>
            )}
            <span className="block text-sm text-muted">
              factors of <span style={{ color: "var(--link-1)" }}>{a}</span>: {da.map((d) => (db.includes(d) ? `[${d}]` : d)).join(" ")} · factors of{" "}
              <span style={{ color: "var(--link-2)" }}>{b}</span>: {db.map((d) => (da.includes(d) ? `[${d}]` : d)).join(" ")}
            </span>
          </Readout>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox={`0 0 400 ${H + 40}`} className="w-full select-none" style={{ maxHeight: 340 }}>
        <rect x={ox} y={oy} width={W} height={H} fill="var(--bad)" fillOpacity={0.25} stroke="none" />
        {Array.from({ length: nx * ny }, (_, i) => {
          const c = i % nx;
          const r = Math.floor(i / nx);
          return (
            <rect
              key={`${s}-${i}`}
              x={ox + c * s * u + 1}
              y={oy + r * s * u + 1}
              width={s * u - 2}
              height={s * u - 2}
              rx={2}
              fill="var(--accent)"
              fillOpacity={fits && L.gcd.on ? 0.95 : 0.6}
              {...(fits && s === g ? L.gcd.props : {})}
            />
          );
        })}
        <g {...L.a.props}>
          <line x1={ox - 6} x2={ox - 6} y1={oy} y2={oy + H} stroke="var(--link-1)" strokeWidth={L.a.on ? 5 : 3} />
        </g>
        <g {...L.b.props}>
          <line x1={ox} x2={ox + W} y1={oy + H + 8} y2={oy + H + 8} stroke="var(--link-2)" strokeWidth={L.b.on ? 5 : 3} />
          <text x={ox + W / 2} y={oy + H + 28} textAnchor="middle" fontSize={14} fill="var(--link-2)" className="font-mono">
            {b}
          </text>
        </g>
        <text x={ox - 12} y={oy + H / 2 + 5} textAnchor="end" fontSize={14} fill="var(--link-1)" className="font-mono">
          {a}
        </text>
        <rect x={ox} y={oy} width={W} height={H} fill="none" stroke="var(--ink)" strokeWidth={2} />
      </svg>
    </Frame>
  );
}

export const demo: SkipCountProps = { a: 4, b: 6 };
