"use client";
// @visual ssr
// @height 480
import { useState } from "react";
import { motion } from "motion/react";
import { Frame, Slider } from "../shared";
import { BigButton, Readout } from "./kit";
import { POLYGON_NAMES, angleSum } from "@/lib/math/foundations";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLesson, useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type ShapeSorterProps = {
  /** sort = drop shapes into bins by number of sides; build = a regular polygon with a sides slider. */
  mode?: "sort" | "build";
  /** Build mode: starting number of sides (3–12). */
  sides?: number;
  /** Build mode: show mirror lines / allow spinning. */
  symmetry?: boolean;
  title?: string;
  /** on: "sorted" (shapes correctly sorted, sort mode), "sides" (build mode). */
  task?: TaskSpec & { on?: "sorted" | "sides" };
};

type Shape = { id: string; name: string; sides: number; pts?: [number, number][] };
const reg = (n: number, rot = -Math.PI / 2): [number, number][] =>
  Array.from({ length: n }, (_, i) => [Math.cos(rot + (2 * Math.PI * i) / n), Math.sin(rot + (2 * Math.PI * i) / n)]);
const SHAPES: Shape[] = [
  { id: "tri", name: "triangle", sides: 3, pts: reg(3) },
  { id: "sq", name: "square", sides: 4, pts: reg(4, Math.PI / 4) },
  { id: "circ", name: "circle", sides: 0 },
  { id: "pent", name: "pentagon", sides: 5, pts: reg(5) },
  { id: "rect", name: "rectangle", sides: 4, pts: [[-1, -0.55], [1, -0.55], [1, 0.55], [-1, 0.55]] },
  { id: "hex", name: "hexagon", sides: 6, pts: reg(6, 0) },
  { id: "rtri", name: "right triangle", sides: 3, pts: [[-0.85, -0.9], [-0.85, 0.8], [0.95, 0.8]] },
  { id: "rhom", name: "rhombus", sides: 4, pts: [[0, -1], [0.65, 0], [0, 1], [-0.65, 0]] },
  { id: "oval", name: "oval", sides: 0 },
  { id: "oct", name: "octagon", sides: 8, pts: reg(8, Math.PI / 8) },
];
const BINS = [
  { id: 0, label: "round", test: (s: number) => s === 0 },
  { id: 3, label: "3 sides", test: (s: number) => s === 3 },
  { id: 4, label: "4 sides", test: (s: number) => s === 4 },
  { id: 5, label: "5 or more", test: (s: number) => s >= 5 },
];
const binOf = (s: number) => BINS.find((b) => b.test(s))!.id;
const ptsStr = (p: [number, number][], r: number) => p.map(([x, y]) => `${(x * r).toFixed(2)},${(y * r).toFixed(2)}`).join(" ");

/**
 * Sort mode: tap a shape (its corners light up and get counted), then tap the bin with the right number of
 * sides. Build mode: a regular polygon whose number of sides you choose; optional mirror lines and a
 * "turn" button that spins it by 1/n of a turn (it looks the same: rotational symmetry).
 * Links: "sides" (slot 1, edges), "corners" (slot 2, vertices), "mirror" (slot 3, mirror lines), "turn" (slot 5).
 */
export function ShapeSorter({ mode = "sort", sides: sides0 = 6, symmetry = false, title, task }: ShapeSorterProps) {
  const [where, setWhere] = useState<Record<string, number | undefined>>({});
  const [sel, setSel] = useState<string | null>(null);
  const [shake, setShake] = useState(0);
  const [n, setN] = useState(Math.max(3, Math.min(12, sides0)));
  const [mirrors, setMirrors] = useState(symmetry);
  const [turns, setTurns] = useState(0);
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const { react } = useLesson();
  const L = { sides: useLink("sides"), corners: useLink("corners"), mirror: useLink("mirror"), turn: useLink("turn") };
  const sorted = Object.keys(where).length;
  const done = useTask(task, task?.on === "sides" ? n : sorted);
  const spring = reduced ? { duration: 0 } : { type: "spring" as const, stiffness: 200, damping: 20 };

  if (mode === "build") {
    const R = 110;
    const rot = -Math.PI / 2 + (n % 2 ? 0 : Math.PI / n);
    const pts = reg(n, rot);
    const name = POLYGON_NAMES[n] ?? `${n}-gon`;
    return (
      <Frame
        title={title ?? "Build a shape"}
        desc={`A regular ${name}: ${n} equal sides, ${n} corners${mirrors ? `, ${n} mirror lines` : ""}.`}
        controls={
          <>
            <Slider
              label="sides"
              value={n}
              min={3}
              max={12}
              onChange={(v) => {
                setN(v);
                setTurns(0);
                announce(`${v} sides: a ${POLYGON_NAMES[v] ?? `${v}-gon`}.`);
              }}
              color="var(--link-1)"
            />
            <div className="flex flex-wrap gap-2">
              <BigButton pressed={mirrors} onClick={() => setMirrors((m) => !m)}>
                Mirror lines
              </BigButton>
              <BigButton
                onClick={() => {
                  setTurns((t) => t + 1);
                  announce(`Turned 1/${n} of a full turn. It looks the same!`);
                }}
              >
                ↻ Turn 1/{n}
              </BigButton>
            </div>
            <Readout>
              <span style={{ color: "var(--link-1)" }}>{n} sides</span>, <span style={{ color: "var(--link-2)" }}>{n} corners</span>
              <span className="text-accent"> · {name}</span>
              <span className="block text-sm text-muted">
                {mirrors && <span style={{ color: "var(--link-3)" }}>{n} mirror lines · </span>}
                angles add to {angleSum(n)}°
              </span>
            </Readout>
          </>
        }
      >
        <TaskBanner task={task} done={done} />
        <svg viewBox="-140 -140 280 280" className="mx-auto w-full max-w-sm select-none">
          {mirrors &&
            Array.from({ length: n }, (_, i) => {
              const a = rot + (Math.PI * i) / n;
              return (
                <line
                  key={i}
                  x1={-130 * Math.cos(a)}
                  y1={-130 * Math.sin(a)}
                  x2={130 * Math.cos(a)}
                  y2={130 * Math.sin(a)}
                  stroke="var(--link-3)"
                  strokeWidth={L.mirror.on ? 3 : 1.5}
                  strokeDasharray="6 5"
                  {...L.mirror.props}
                />
              );
            })}
          <motion.g initial={false} animate={{ rotate: (turns * 360) / n }} transition={reduced ? { duration: 0 } : { duration: 0.8, ease: "easeInOut" }} {...L.turn.props}>
            <polygon
              points={ptsStr(pts, R)}
              fill="var(--accent)"
              fillOpacity={L.turn.on ? 0.35 : 0.15}
              stroke="var(--link-1)"
              strokeWidth={L.sides.on ? 6 : 3.5}
              strokeLinejoin="round"
              {...L.sides.props}
            />
            {/* a marker so the turn is visible */}
            <circle cx={pts[0][0] * R * 0.6} cy={pts[0][1] * R * 0.6} r={7} fill="var(--accent)" />
            {pts.map(([x, y], i) => (
              <g key={i} {...L.corners.props}>
                <circle cx={x * R} cy={y * R} r={L.corners.on ? 9 : 7} fill="var(--link-2)" />
              </g>
            ))}
          </motion.g>
          {pts.map(([x, y], i) => (
            <text key={i} x={x * (R + 20)} y={y * (R + 20) + 5} textAnchor="middle" fontSize={14} fill="var(--link-2)" className="font-mono">
              {i + 1}
            </text>
          ))}
        </svg>
      </Frame>
    );
  }

  // ---------- sort mode ----------
  const home = (i: number) => ({ x: 40 + (i % 5) * 80, y: 46 + Math.floor(i / 5) * 84 });
  const binX = (b: number) => 4 + BINS.findIndex((x) => x.id === b) * 100;
  const inBin = (id: string, b: number) => {
    const list = SHAPES.filter((s) => where[s.id] === b);
    const k = list.findIndex((s) => s.id === id);
    return { x: binX(b) + 22 + (k % 3) * 28, y: 262 + Math.floor(k / 3) * 28 };
  };
  const drop = (b: number) => {
    if (!sel) return announce("First tap a shape.");
    const s = SHAPES.find((x) => x.id === sel)!;
    if (binOf(s.sides) === b) {
      setWhere((w) => ({ ...w, [s.id]: b }));
      setSel(null);
      announce(`Yes! A ${s.name} has ${s.sides === 0 ? "no straight sides" : `${s.sides} sides`}.`);
      if (sorted + 1 === SHAPES.length) react("cheer", "All sorted!");
    } else {
      setShake((k) => k + 1);
      react("think", "Count the sides again!");
      announce(`Not that one. Count the sides of the ${s.name} again.`);
    }
  };
  const selShape = SHAPES.find((s) => s.id === sel);

  return (
    <Frame
      title={title ?? "Sort the shapes by sides"}
      desc={`${sorted} of ${SHAPES.length} shapes sorted.${selShape ? ` Selected: ${selShape.name}.` : ""}`}
      controls={
        <>
          <BigButton
            onClick={() => {
              setWhere({});
              setSel(null);
            }}
          >
            Start again
          </BigButton>
          <Readout>
            {selShape ? (
              <>
                {selShape.name}: <span style={{ color: "var(--link-1)" }}>{selShape.sides === 0 ? "no straight sides" : `${selShape.sides} sides`}</span>
                {selShape.sides > 0 && <span style={{ color: "var(--link-2)" }}> · {selShape.sides} corners</span>}
              </>
            ) : (
              <span className="text-muted">
                {sorted}/{SHAPES.length} sorted — tap a shape
              </span>
            )}
          </Readout>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox="0 0 404 360" className="w-full select-none" style={{ maxHeight: 440 }}>
        {BINS.map((b) => (
          <g
            key={b.id}
            role="button"
            tabIndex={0}
            aria-label={`Bin: ${b.label}`}
            onClick={() => drop(b.id)}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                drop(b.id);
              }
            }}
            className="cursor-pointer outline-none [&:focus-visible>rect]:stroke-[var(--ink)]"
          >
            <rect x={binX(b.id)} y={232} width={96} height={124} rx={12} fill="var(--surface-2)" stroke={sel ? "var(--accent)" : "var(--line)"} strokeWidth={2} />
            <text x={binX(b.id) + 48} y={252} textAnchor="middle" fontSize={16} fill="var(--ink)">
              {b.label}
            </text>
          </g>
        ))}
        {SHAPES.map((s, i) => {
          const b = where[s.id];
          const p = b === undefined ? home(i) : inBin(s.id, b);
          const r = b === undefined ? 30 : 12;
          const isSel = sel === s.id;
          return (
            <motion.g
              key={s.id}
              initial={false}
              animate={{ x: p.x, y: p.y, rotate: isSel && shake ? (shake % 2 ? [0, -10, 10, -6, 0] : [0, 10, -10, 6, 0]) : 0 }}
              transition={spring}
              role="button"
              tabIndex={b === undefined ? 0 : -1}
              aria-label={s.name}
              aria-pressed={isSel}
              onClick={() => {
                if (b !== undefined) return;
                setSel(s.id);
                setShake(0);
                announce(`${s.name} selected. Count its sides, then tap a bin.`);
              }}
              onKeyDown={(e) => {
                if ((e.key === "Enter" || e.key === " ") && b === undefined) {
                  e.preventDefault();
                  setSel(s.id);
                }
              }}
              className={b === undefined ? "cursor-pointer outline-none [&:focus-visible>*:first-child]:stroke-[var(--ink)]" : ""}
            >
              {s.pts ? (
                <polygon
                  points={ptsStr(s.pts, r)}
                  fill="var(--accent)"
                  fillOpacity={isSel ? 0.45 : 0.2}
                  stroke={isSel ? "var(--link-1)" : "var(--accent)"}
                  strokeWidth={isSel ? 4 : 2.5}
                  strokeLinejoin="round"
                />
              ) : (
                <ellipse rx={s.id === "oval" ? r * 1.05 : r} ry={s.id === "oval" ? r * 0.65 : r} fill="var(--accent)" fillOpacity={isSel ? 0.45 : 0.2} stroke={isSel ? "var(--link-1)" : "var(--accent)"} strokeWidth={isSel ? 4 : 2.5} />
              )}
              {isSel &&
                s.pts?.map(([x, y], k) => (
                  <g key={k}>
                    <circle cx={x * r} cy={y * r} r={6} fill="var(--link-2)" />
                    <text x={x * r * 1.5} y={y * r * 1.5 + 5} textAnchor="middle" fontSize={15} fontWeight={700} fill="var(--link-2)" className="font-mono">
                      {k + 1}
                    </text>
                  </g>
                ))}
            </motion.g>
          );
        })}
      </svg>
    </Frame>
  );
}

export const demo: ShapeSorterProps = { mode: "sort" };
