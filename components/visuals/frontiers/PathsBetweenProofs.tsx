"use client";
// @visual view
// @height 600
import { useState } from "react";
import { Frame, Slider, Button, PlayButton, useRaf, fmt } from "../shared";
import { Choice } from "../numbertheory2/svgkit";
import { concatLoops, invLoop, reduceLoop, transportHelix, winding } from "@/lib/math/frontiers";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

type Mode = "paths" | "loops" | "transport";
export type PathsBetweenProofsProps = {
  /** "paths" points, paths and a homotopy between two paths · "loops" the loop space of the circle · "transport" moving along a path in the helix family. */
  mode?: Mode;
  /** Offer the mode picker (default true). */
  pickMode?: boolean;
  /** Start with a hole between the two paths (paths mode). */
  hole?: boolean;
  /** Initial loop word: +1 = loop, −1 = loop⁻¹. */
  word?: number[];
  title?: string;
  /** on: "homotopy" deformation progress 0…1 (paths) | "winding" winding number of the loop | "length" number of loop pieces | "level" where transport lands (default winding). */
  task?: TaskSpec & { on?: "homotopy" | "winding" | "length" | "level" };
};

const W = 640;
const H = 300;
const A: [number, number] = [110, 170];
const B: [number, number] = [530, 170];
const HOLE: [number, number, number] = [320, 168, 26];
const quad = (cy: number) => `M${A[0]},${A[1]} Q320,${cy} ${B[0]},${B[1]}`;
const CY_P = 10;
const CY_Q = 330;

/**
 * Homotopy type theory in pictures. A type is a space; its terms (proofs) are points; a proof that
 * a = b is a path from a to b; a proof that two such proofs are equal is a homotopy, a deformation of
 * one path into the other — and so on upward. "paths": drag the homotopy slider to morph path p into
 * path q; switch on the hole and the deformation snags (p and q are then different proofs of a = b).
 * "loops": build loops at the base point of the circle S¹ from `loop` and `loop⁻¹`; cancelling pairs
 * is a homotopy, and what survives is the winding number — Ω(S¹) ≃ ℤ. "transport": a type family over
 * S¹ whose fibre is ℤ (the helix); transporting along `loop` climbs one level, which is exactly how the
 * univalent proof of π₁(S¹) = ℤ works.
 * Links: "point" (slot 3, the points a, b / base), "path" (slot 1, path p / loop), "path2" (slot 2, path q),
 * "homotopy" (slot 5, the deformation / winding / transport result), "fibre" (slot 4, the helix fibres).
 */
export function PathsBetweenProofs({ mode: m0 = "paths", pickMode = true, hole: h0 = false, word: w0 = [], title, task }: PathsBetweenProofsProps) {
  const [mode, setMode] = useState<Mode>(m0);
  const [hole, setHole] = useState(h0);
  const [t, setT] = useState(0);
  const [word, setWord] = useState<number[]>(w0);
  const [start, setStart] = useState(0);
  const [s, setS] = useState(w0.length); // transport progress along the word
  const [playing, setPlaying] = useState(false);
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const Lpt = useLink("point");
  const Lp = useLink("path");
  const Lq = useLink("path2");
  const Lh = useLink("homotopy");
  const Lf = useLink("fibre");

  // ── paths mode: the deformation stops at the hole
  const tBlock = (() => {
    // midpoint of the quadratic: y = (A + 2cy + B)/4 ; blocked when it would enter the hole from above
    const yStop = HOLE[1] - HOLE[2] - 4;
    const cyStop = 2 * yStop - (A[1] + B[1]) / 2;
    return (cyStop - CY_P) / (CY_Q - CY_P);
  })();
  const tEff = hole ? Math.min(t, tBlock) : t;
  const cy = CY_P + tEff * (CY_Q - CY_P);
  const stuck = hole && t > tBlock;

  const n = winding(word);
  const level = transportHelix(word, start);
  useRaf(playing, (dt) => {
    const ns = s + dt * 0.8;
    if (ns >= word.length) {
      setS(word.length);
      setPlaying(false);
      announce(`Transport along the loop lands on level ${level}.`);
    } else setS(ns);
  });

  const push = (d: number) => {
    const nw = concatLoops(word, [d]);
    setWord(nw);
    setS(mode === "transport" && !reduced ? word.length : nw.length);
    if (mode === "transport" && !reduced) setPlaying(true);
    announce(`Loop word has ${nw.length} pieces, winding number ${winding(nw)}.`);
  };
  const changeMode = (md: Mode) => {
    setMode(md);
    setS(word.length);
    setPlaying(false);
  };

  const value =
    task?.on === "homotopy" ? (stuck ? tBlock : tEff) : task?.on === "length" ? word.length : task?.on === "level" ? level : n;
  const done = useTask(task, value);

  // dot position along word at progress s
  const at = (sv: number) => {
    const i = Math.min(Math.floor(sv), Math.max(0, word.length - 1));
    const f = word.length ? sv - i : 0;
    const before = word.slice(0, i).reduce((a, b) => a + b, 0);
    const dir = word[i] ?? 0;
    return { turns: before + dir * f, idx: i };
  };

  const desc =
    mode === "paths"
      ? `Two paths p and q from a to b. Deformation ${fmt(tEff * 100, 0)} percent${hole ? ", with a hole between them" : ""}. ${stuck ? "Blocked: the paths are not homotopic." : tEff >= 0.999 ? "p has been deformed into q: a homotopy." : ""}`
      : mode === "loops"
        ? `Loop word ${word.map((d) => (d > 0 ? "loop" : "loop inverse")).join(", ") || "refl"}; winding number ${n}.`
        : `Transport along the loop word starting at level ${start} of the helix lands at level ${level}.`;

  return (
    <Frame
      title={title ?? "Paths between proofs"}
      desc={desc}
      controls={
        <>
          {pickMode && (
            <Choice
              label="view"
              value={mode}
              options={[
                { id: "paths", label: "paths & homotopy" },
                { id: "loops", label: "loops in S¹" },
                { id: "transport", label: "transport" },
              ]}
              onChange={changeMode}
            />
          )}
          {mode === "paths" ? (
            <>
              <Slider label="deform" value={t} min={0} max={1} step={0.01} onChange={setT} format={(x) => `${Math.round(x * 100)}%`} color="var(--accent)" />
              <Button pressed={hole} onClick={() => setHole((h) => !h)}>
                hole {hole ? "on" : "off"}
              </Button>
            </>
          ) : (
            <>
              <Button onClick={() => push(1)}>+ loop</Button>
              <Button onClick={() => push(-1)}>+ loop⁻¹</Button>
              <Button
                onClick={() => {
                  const r = reduceLoop(word);
                  setWord(r);
                  setS(r.length);
                  announce(`Cancelled pairs: ${r.length} pieces left, winding number still ${winding(r)}.`);
                }}
              >
                cancel pairs (homotopy)
              </Button>
              <Button onClick={() => setWord(invLoop(word))}>invert</Button>
              <Button onClick={() => (setWord([]), setS(0))}>refl</Button>
              {mode === "transport" && (
                <>
                  <Slider label="start level" value={start} min={-2} max={2} onChange={setStart} color="var(--link-4)" />
                  <PlayButton
                    playing={playing}
                    onToggle={() => {
                      if (reduced) return setS(word.length);
                      if (!playing && s >= word.length) setS(0);
                      setPlaying((p) => !p);
                    }}
                  />
                </>
              )}
            </>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {mode === "paths" && (
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={desc}>
          <ellipse cx={320} cy={165} rx={300} ry={135} fill="var(--surface-2)" stroke="var(--line)" />
          <text x={36} y={60} fontSize={24} fill="var(--muted)">
            type A
          </text>
          {hole && (
            <g>
              <circle cx={HOLE[0]} cy={HOLE[1]} r={HOLE[2]} fill="var(--surface)" stroke="var(--muted)" strokeDasharray="4 3" />
              <text x={HOLE[0]} y={HOLE[1] + 4} textAnchor="middle" fontSize={23} fill="var(--muted)">
                hole
              </text>
            </g>
          )}
          <g {...Lp.props}>
            <path d={quad(CY_P)} fill="none" stroke="var(--link-1)" strokeWidth={Lp.on ? 5 : 3} />
            <text x={320} y={84} textAnchor="middle" fontSize={22} fill="var(--link-1)" fontWeight={700}>
              p : a = b
            </text>
          </g>
          <g {...Lq.props}>
            <path d={quad(CY_Q)} fill="none" stroke="var(--link-2)" strokeWidth={Lq.on ? 5 : 3} />
            <text x={320} y={268} textAnchor="middle" fontSize={22} fill="var(--link-2)" fontWeight={700}>
              q : a = b
            </text>
          </g>
          <g {...Lh.props}>
            {[0.25, 0.5, 0.75].map((f) =>
              f < tEff ? <path key={f} d={quad(CY_P + f * (CY_Q - CY_P))} fill="none" stroke="var(--accent)" strokeOpacity={0.3} strokeWidth={1.5} /> : null,
            )}
            <path d={quad(cy)} opacity={tEff > 0.005 ? 1 : 0} fill="none" stroke={stuck ? "var(--bad)" : "var(--accent)"} strokeWidth={Lh.on ? 5 : 3.5} strokeDasharray={tEff > 0 && tEff < 0.999 ? "8 4" : undefined} />
          </g>
          <g {...Lpt.props}>
            {[A, B].map(([x, yy], i) => (
              <g key={i}>
                <circle cx={x} cy={yy} r={Lpt.on ? 10 : 8} fill="var(--link-3)" />
                <text x={x + (i ? 14 : -14)} y={yy + 5} textAnchor={i ? "start" : "end"} fontSize={24} fill="var(--link-3)" fontWeight={700}>
                  {i ? "b" : "a"}
                </text>
              </g>
            ))}
          </g>
          <text x={320} y={292} textAnchor="middle" fontSize={23} fill={stuck ? "var(--bad)" : tEff >= 0.999 ? "var(--ok)" : "var(--muted)"}>
            {stuck ? "stuck on the hole: p and q are different proofs" : tEff >= 0.999 ? "H : p = q — a path between paths" : "a homotopy deforms p into q"}
          </text>
        </svg>
      )}
      {mode !== "paths" && (
        <LoopPicture word={word} n={n} mode={mode} start={start} s={mode === "transport" ? s : word.length} at={at} links={{ Lpt, Lp, Lh, Lf }} />
      )}
      <p className="mt-2 font-mono text-sm" aria-live="polite">
        {mode === "paths" ? (
          <>
            <span style={{ color: "var(--link-3)" }}>a, b : A</span> (points) ·{" "}
            <span style={{ color: "var(--link-1)" }}>p</span>, <span style={{ color: "var(--link-2)" }}>q : a = b</span> (paths) ·{" "}
            <span className="text-accent">H : p = q</span> (path between paths)
          </>
        ) : (
          <>
            <span style={{ color: "var(--link-1)" }}>{word.map((d) => (d > 0 ? "loop" : "loop⁻¹")).join(" · ") || "refl"}</span>{" "}
            <span className="text-muted">≃</span>{" "}
            <span className="text-accent" style={{ fontWeight: 700 }}>
              {mode === "loops" ? `${n} in ℤ` : `transport: ${start} ↦ ${level}`}
            </span>
          </>
        )}
      </p>
    </Frame>
  );
}

type L = ReturnType<typeof useLink>;
function LoopPicture({
  word,
  n,
  mode,
  start,
  s,
  at,
  links: { Lpt, Lp, Lh, Lf },
}: {
  word: number[];
  n: number;
  mode: Mode;
  start: number;
  s: number;
  at: (s: number) => { turns: number; idx: number };
  links: { Lpt: L; Lp: L; Lh: L; Lf: L };
}) {
  if (mode === "loops") {
    const cx = 320;
    const cyy = 150;
    // spiral drawing: piece i runs from radius 50+14i to 50+14(i+1)
    const pts: string[] = [];
    let turns = 0;
    const step = Math.min(13, 96 / Math.max(1, word.length));
    word.forEach((d, i) => {
      for (let j = 0; j <= 40; j++) {
        const f = j / 40;
        const ang = 2 * Math.PI * (turns + d * f);
        const r = 46 + step * (i + f);
        pts.push(`${(cx + r * Math.cos(ang)).toFixed(1)},${(cyy - r * Math.sin(ang)).toFixed(1)}`);
      }
      turns += d;
    });
    return (
      <svg viewBox={`120 0 400 ${H}`} className="w-full" role="img" aria-label={`Loop with winding number ${n}`}>
        <circle cx={cx} cy={cyy} r={40} fill="none" stroke="var(--line)" strokeWidth={3} />
        <text x={cx} y={cyy + 5} textAnchor="middle" fontSize={14} fill="var(--muted)">
          S¹
        </text>
        <g {...Lp.props}>
          {pts.length > 1 && <polyline points={pts.join(" ")} fill="none" stroke="var(--link-1)" strokeWidth={Lp.on ? 4.5 : 3} strokeLinejoin="round" />}
          {word.map((d, i) => {
            const r = 46 + step * (i + 0.5);
            const tb = word.slice(0, i).reduce((a, b) => a + b, 0);
            const ang = 2 * Math.PI * (tb + d * 0.5);
            return (
              <text key={i} x={cx + r * Math.cos(ang)} y={cyy - r * Math.sin(ang) + 4} textAnchor="middle" fontSize={14} fill={d > 0 ? "var(--link-1)" : "var(--link-4)"} fontWeight={700}>
                {d > 0 ? "↺" : "↻"}
              </text>
            );
          })}
        </g>
        <g {...Lpt.props}>
          <circle cx={cx + 40} cy={cyy} r={Lpt.on ? 9 : 7} fill="var(--link-3)" />
          <text x={cx + 50} y={cyy - 8} fontSize={15} fill="var(--link-3)">
            base
          </text>
        </g>
        <g {...Lh.props}>
          <text x={512} y={40} textAnchor="end" fontSize={15} fill="var(--accent)" fontWeight={Lh.on ? 800 : 700}>
            winding = {n}
          </text>
          <text x={512} y={62} textAnchor="end" fontSize={14} fill="var(--muted)">
            {word.length} pieces
          </text>
        </g>
        <text x={128} y={H - 14} fontSize={14} fill="var(--muted)">
          ↺ loop · ↻ loop⁻¹ · a ↺ next to a ↻ cancels
        </text>
      </svg>
    );
  }
  // transport: helix above a circle (oblique projection)
  const cx = 320;
  const base = 270;
  const R = 100;
  let acc = 0;
  let lo = 0;
  let hi = 0;
  for (const d of word) {
    acc += d;
    lo = Math.min(lo, acc);
    hi = Math.max(hi, acc);
  }
  lo -= 1;
  hi += 1;
  const rise = Math.min(46, 180 / (hi - lo));
  const proj = (turns: number, zRel: number): [number, number] => {
    const a = 2 * Math.PI * turns;
    return [cx + R * Math.cos(a), 20 + rise * (hi - zRel) - 0.28 * R * Math.sin(a) + 0.28 * R];
  };
  const helix: string[] = [];
  for (let j = Math.round(lo * 60); j <= Math.round(hi * 60); j++) {
    const [x, y] = proj(j / 60, j / 60);
    helix.push(`${x.toFixed(1)},${y.toFixed(1)}`);
  }
  const { turns } = at(s);
  const [dx, dy] = proj(turns, turns);
  const ang = 2 * Math.PI * turns;
  const level = start + Math.round(turns * 1000) / 1000;
  return (
    <svg viewBox={`120 0 400 ${H}`} className="w-full" role="img" aria-label={`Helix over the circle; transported point at level ${fmt(level, 2)}`}>
      <g {...Lf.props}>
        <polyline points={helix.join(" ")} fill="none" stroke="var(--link-4)" strokeWidth={Lf.on ? 3.5 : 2} opacity={0.85} />
        {Array.from({ length: hi - lo + 1 }, (_, i) => lo + i).map((k) => {
          const [x, y] = proj(k, k);
          return (
            <g key={k}>
              <circle cx={x} cy={y} r={4} fill="var(--link-4)" />
              <text x={x + 10} y={y + 4} fontSize={14} fill="var(--link-4)">
                {start + k}
              </text>
            </g>
          );
        })}
        <text x={128} y={30} fontSize={14} fill="var(--link-4)">
          fibre over base = ℤ
        </text>
      </g>
      <ellipse cx={cx} cy={base} rx={R} ry={0.28 * R} fill="none" stroke="var(--line)" strokeWidth={3} />
      <text x={cx - R - 12} y={base + 4} textAnchor="end" fontSize={14} fill="var(--muted)">
        S¹
      </text>
      <g {...Lp.props}>
        <circle cx={cx + R * Math.cos(ang)} cy={base - 0.28 * R * Math.sin(ang)} r={Lp.on ? 8 : 6} fill="var(--link-1)" />
        <line x1={cx + R * Math.cos(ang)} y1={base - 0.28 * R * Math.sin(ang)} x2={dx} y2={dy} stroke="var(--link-1)" strokeDasharray="3 4" />
      </g>
      <g {...Lpt.props}>
        <circle cx={cx + R} cy={base} r={4} fill="var(--link-3)" />
      </g>
      <g {...Lh.props}>
        <circle cx={dx} cy={dy} r={Lh.on ? 10 : 8} fill="var(--accent)" />
        <text x={512} y={30} textAnchor="end" fontSize={15} fill="var(--accent)" fontWeight={700}>
          level {fmt(level, 1)}
        </text>
        <text x={512} y={50} textAnchor="end" fontSize={14} fill="var(--muted)">
          winding {n}
        </text>
      </g>
    </svg>
  );
}

export const demo: PathsBetweenProofsProps = { mode: "paths" };
