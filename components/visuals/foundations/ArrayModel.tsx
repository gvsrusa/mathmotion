"use client";
// @visual ssr
// @height 480
import { useState } from "react";
import { motion } from "motion/react";
import { Frame, Slider } from "../shared";
import { BigButton, ModeSwitch, Readout } from "./kit";
import { divmod } from "@/lib/math/foundations";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

type Mode = "array" | "area" | "share" | "group";
export type ArrayModelProps = {
  /** array/area = multiplication; share/group = division. The switch offers the other mode of the same pair. */
  mode?: Mode;
  rows?: number;
  cols?: number;
  maxRows?: number;
  maxCols?: number;
  /** Area mode: show a slider that splits the columns in two (distributive law). */
  split?: boolean;
  dividend?: number;
  divisor?: number;
  maxDividend?: number;
  maxDivisor?: number;
  /** Division: start already dealt out. */
  dealt?: boolean;
  title?: string;
  /**
   * on: "product" (rows×cols, default for array/area), "rows", "cols",
   * "quotient" / "remainder" (only count once everything is dealt; default "quotient"), "dividend", "divisor".
   */
  task?: TaskSpec & { on?: "product" | "rows" | "cols" | "quotient" | "remainder" | "dividend" | "divisor" };
};

const W = 400;

/**
 * Multiplication as an array of dots (rows × cols) that turns 90° (order does not matter) and morphs into
 * unit squares (area). Division as sharing (deal items onto plates round by round) or grouping (bag items
 * in groups of a given size); leftovers become the remainder.
 * Links: "rows" (slot 1), "cols" (slot 2), "product" (slot 5), "partA" (slot 3), "partB" (slot 4);
 * "dividend" (slot 1), "divisor" (slot 2), "quotient" (slot 5), "remainder" (slot 4).
 */
export function ArrayModel({
  mode: mode0 = "array",
  rows: rows0 = 3,
  cols: cols0 = 4,
  maxRows = 10,
  maxCols = 10,
  split = false,
  dividend = 12,
  divisor = 3,
  maxDividend = 30,
  maxDivisor = 8,
  dealt = false,
  title,
  task,
}: ArrayModelProps) {
  const [mode, setMode] = useState<Mode>(mode0);
  const [rows, setRows] = useState(rows0);
  const [cols, setCols] = useState(cols0);
  const [turned, setTurned] = useState(false);
  const [cut, setCut] = useState(Math.max(1, Math.floor(cols0 / 2)));
  const [n, setN] = useState(dividend);
  const [d, setD] = useState(divisor);
  const { q, r } = divmod(n, d);
  const [rounds, setRounds] = useState(dealt ? q : 0);
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const L = {
    rows: useLink("rows"),
    cols: useLink("cols"),
    product: useLink("product"),
    partA: useLink("partA"),
    partB: useLink("partB"),
    dividend: useLink("dividend"),
    divisor: useLink("divisor"),
    quotient: useLink("quotient"),
    remainder: useLink("remainder"),
  };

  const isMul = mode === "array" || mode === "area";
  const finished = rounds >= q;
  const on = task?.on ?? (isMul ? "product" : "quotient");
  const val =
    on === "product" ? rows * cols
    : on === "rows" ? rows
    : on === "cols" ? cols
    : on === "dividend" ? n
    : on === "divisor" ? d
    : on === "remainder" ? (finished ? r : NaN)
    : finished ? q : NaN;
  const done = useTask(task, val);
  const spring = reduced ? { duration: 0 } : { type: "spring" as const, stiffness: 180, damping: 22 };

  // ---------- multiplication ----------
  const R = turned ? cols : rows;
  const C = turned ? rows : cols;
  const s = Math.min(34, (W - 70) / C, 250 / R);
  const ox = 50 + (W - 70 - C * s) / 2;
  const oy = 34;
  const cutOn = split && mode === "area" && !turned;
  const k = Math.min(cut, cols - 1);

  const mulSvg = (
    <svg viewBox={`0 0 ${W} ${oy + R * s + 20}`} className="w-full select-none" style={{ maxHeight: 360 }}>
      {/* labels */}
      <g {...L.rows.props}>
        <line x1={ox - 14} x2={ox - 14} y1={oy} y2={oy + R * s} stroke="var(--link-1)" strokeWidth={L.rows.on ? 5 : 2.5} />
        <text x={ox - 22} y={oy + (R * s) / 2 + 6} textAnchor="end" fontSize={20} fill="var(--link-1)" className="font-mono">
          {R}
        </text>
      </g>
      <g {...L.cols.props}>
        <line x1={ox} x2={ox + C * s} y1={oy - 12} y2={oy - 12} stroke="var(--link-2)" strokeWidth={L.cols.on ? 5 : 2.5} />
        <text x={ox + (C * s) / 2} y={oy - 18} textAnchor="middle" fontSize={20} fill="var(--link-2)" className="font-mono">
          {C}
        </text>
      </g>
      <g {...L.product.props}>
        {Array.from({ length: rows * cols }, (_, i) => {
          const rr = Math.floor(i / cols);
          const cc = i % cols;
          const [dr, dc] = turned ? [cc, rows - 1 - rr] : [rr, cc];
          const sq = mode === "area";
          const size = sq ? s : s * 0.62;
          const part = cutOn ? (cc < k ? "a" : "b") : null;
          const fill = part === "a" ? "var(--link-3)" : part === "b" ? "var(--link-4)" : "var(--accent)";
          const hot = L.product.on || (part === "a" && L.partA.on) || (part === "b" && L.partB.on);
          return (
            <motion.rect
              key={i}
              initial={false}
              animate={{ x: ox + dc * s + (s - size) / 2, y: oy + dr * s + (s - size) / 2, width: size, height: size, rx: sq ? 1 : size / 2 }}
              transition={{ ...spring, delay: reduced ? 0 : (dr + dc) * 0.015 }}
              fill={fill}
              fillOpacity={sq ? (hot ? 0.85 : 0.55) : hot ? 1 : 0.9}
              stroke={sq ? "var(--surface)" : "none"}
              strokeWidth={1.5}
              {...(part === "a" ? L.partA.props : part === "b" ? L.partB.props : {})}
            />
          );
        })}
      </g>
      {cutOn && <line x1={ox + k * s} x2={ox + k * s} y1={oy - 4} y2={oy + R * s + 4} stroke="var(--ink)" strokeWidth={3} strokeDasharray="6 4" />}
    </svg>
  );

  const adds = Array.from({ length: Math.min(R, 6) }, () => C).join(" + ") + (R > 6 ? " + …" : "");
  const mulReadout = (
    <Readout>
      <span style={{ color: "var(--link-1)" }}>{R}</span> × <span style={{ color: "var(--link-2)" }}>{C}</span> ={" "}
      <span className="text-accent">{rows * cols}</span>
      {cutOn ? (
        <span className="text-base text-muted">
          {" "}
          = {rows}×<span style={{ color: "var(--link-3)" }}>{k}</span> + {rows}×<span style={{ color: "var(--link-4)" }}>{cols - k}</span> = {rows * k} + {rows * (cols - k)}
        </span>
      ) : mode === "array" ? (
        <span className="text-base text-muted"> ({adds})</span>
      ) : (
        <span className="text-base text-muted"> {rows * cols === 1 ? "square" : "squares"}</span>
      )}
    </Readout>
  );

  // ---------- division ----------
  const IS = 20;
  const pile = (i: number) => ({ x: 22 + (i % 15) * 24, y: 32 + Math.floor(i / 15) * 22 });
  let place: (i: number) => { x: number; y: number };
  let boxes: { x: number; y: number; w: number; h: number }[] = [];
  const top = 84;
  if (mode === "share") {
    const pw = (W - 10) / d;
    const per = Math.max(1, Math.floor((pw - 14) / IS));
    boxes = Array.from({ length: d }, (_, j) => ({ x: 5 + j * pw + 3, y: top, w: pw - 6, h: 130 }));
    place = (i) => {
      const j = i % d;
      const sl = Math.floor(i / d);
      return { x: boxes[j].x + 16 + (sl % per) * IS, y: top + 18 + Math.floor(sl / per) * IS };
    };
  } else {
    const gc = Math.min(d, 5);
    const gr = Math.ceil(d / 5);
    const bw = gc * IS + 12;
    const bh = gr * IS + 12;
    const perRow = Math.max(1, Math.floor((W - 10) / (bw + 6)));
    boxes = Array.from({ length: q }, (_, j) => ({ x: 6 + (j % perRow) * (bw + 6), y: top + Math.floor(j / perRow) * (bh + 6), w: bw, h: bh }));
    place = (i) => {
      const j = Math.floor(i / d);
      const sl = i % d;
      return { x: boxes[j].x + 16 + (sl % 5) * IS, y: boxes[j].y + 16 + Math.floor(sl / 5) * IS };
    };
  }
  const shownBoxes = mode === "group" ? boxes.slice(0, rounds) : boxes;
  const divH = Math.max(top + 140, ...shownBoxes.map((b) => b.y + b.h + 10));
  const divSvg = (
    <svg viewBox={`0 0 ${W} ${divH}`} className="w-full select-none" style={{ maxHeight: 380 }}>
      <text x={8} y={14} fontSize={15} fill="var(--muted)">
        {n - Math.min(n, rounds * d) > 0 ? (finished && r > 0 ? "left over" : "to share") : ""}
      </text>
      {shownBoxes.map((b, j) => (
        <g key={j} {...L.divisor.props}>
          <rect
            x={b.x}
            y={b.y}
            width={b.w}
            height={b.h}
            rx={mode === "share" ? 22 : 8}
            fill="var(--link-2)"
            fillOpacity={0.1}
            stroke="var(--link-2)"
            strokeWidth={L.divisor.on ? 3.5 : 1.5}
          />
          {mode === "share" && (
            <text x={b.x + b.w / 2} y={b.y + b.h - 10} textAnchor="middle" fontSize={18} fontWeight={700} fill="var(--link-2)" className="font-mono">
              {Math.min(rounds, q)}
            </text>
          )}
        </g>
      ))}
      {Array.from({ length: n }, (_, i) => {
        const isDealt = i < rounds * d;
        const left = !isDealt && finished;
        const p = isDealt ? place(i) : pile(i - Math.min(n, rounds * d));
        const link = left ? L.remainder : isDealt ? L.quotient : L.dividend;
        const color = left ? "var(--link-4)" : isDealt ? "var(--accent)" : "var(--link-1)";
        return (
          <motion.circle
            key={i}
            r={link.on ? 9.5 : 8}
            initial={false}
            animate={{ cx: p.x, cy: p.y }}
            transition={{ ...spring, delay: reduced || !isDealt ? 0 : (i % d) * 0.05 }}
            fill={color}
            {...link.props}
          />
        );
      })}
    </svg>
  );

  const dealRound = () => {
    if (rounds >= q) return;
    const t = rounds + 1;
    setRounds(t);
    if (t === q) announce(`${n} shared into ${mode === "share" ? `${d} plates: ${q} each` : `groups of ${d}: ${q} groups`}${r ? `, ${r} left over` : ""}.`);
    else announce(mode === "share" ? `Round ${t}: each plate has ${t}.` : `${t} group${t > 1 ? "s" : ""} of ${d}.`);
  };
  const divReadout = (
    <Readout>
      <span style={{ color: "var(--link-1)" }}>{n}</span> ÷ <span style={{ color: "var(--link-2)" }}>{d}</span> ={" "}
      {finished ? (
        <>
          <span className="text-accent">{q}</span>
          {r > 0 && (
            <>
              {" "}
              R <span style={{ color: "var(--link-4)" }}>{r}</span>
            </>
          )}
          <span className="text-base text-muted"> {mode === "share" ? `(${q} on each plate)` : `(${q} groups of ${d})`}</span>
        </>
      ) : (
        <span className="text-muted">?</span>
      )}
    </Readout>
  );

  const desc = isMul
    ? `${R} rows of ${C} ${mode === "area" ? "unit squares" : "dots"}: ${R} times ${C} equals ${rows * cols}.`
    : `${n} items, ${mode === "share" ? `${d} plates` : `groups of ${d}`}. ${finished ? `Result ${q}, remainder ${r}.` : `${Math.min(n, rounds * d)} dealt so far.`}`;

  return (
    <Frame
      title={title ?? (isMul ? "Rows × columns" : mode === "share" ? "Share it fairly" : "Make equal groups")}
      desc={desc}
      controls={
        isMul ? (
          <>
            <Slider label="rows" value={rows} min={1} max={maxRows} onChange={setRows} color="var(--link-1)" />
            <Slider label="in each row" value={cols} min={1} max={maxCols} onChange={setCols} color="var(--link-2)" />
            {cutOn && cols > 1 && <Slider label="split" value={k} min={1} max={cols - 1} onChange={setCut} color="var(--link-3)" />}
            <div className="flex flex-wrap gap-2">
              <BigButton
                pressed={turned}
                onClick={() => {
                  setTurned((t) => !t);
                  announce(`Turned: ${cols} rows of ${rows}. Still ${rows * cols}.`);
                }}
              >
                ↻ Turn
              </BigButton>
              <ModeSwitch
                label="Show as"
                value={mode}
                onChange={setMode}
                options={[
                  { id: "array", label: "Dots" },
                  { id: "area", label: "Squares" },
                ]}
              />
            </div>
            {mulReadout}
          </>
        ) : (
          <>
            <Slider
              label="items"
              value={n}
              min={1}
              max={maxDividend}
              onChange={(v) => {
                setN(v);
                setRounds(0);
              }}
              color="var(--link-1)"
            />
            <Slider
              label={mode === "share" ? "plates" : "group size"}
              value={d}
              min={1}
              max={maxDivisor}
              onChange={(v) => {
                setD(v);
                setRounds(0);
              }}
              color="var(--link-2)"
            />
            <div className="flex flex-wrap gap-2">
              <BigButton tone="accent" onClick={dealRound} disabled={finished}>
                {mode === "share" ? "Deal one round" : "Make a group"}
              </BigButton>
              <BigButton
                onClick={() => {
                  setRounds(q);
                  announce(`${n} ÷ ${d} = ${q}${r ? ` remainder ${r}` : ""}.`);
                }}
                disabled={finished}
              >
                All
              </BigButton>
              <BigButton onClick={() => setRounds(0)}>Reset</BigButton>
              <ModeSwitch
                label="Divide by"
                value={mode}
                onChange={(m) => {
                  setMode(m);
                  setRounds(0);
                }}
                options={[
                  { id: "share", label: "Sharing" },
                  { id: "group", label: "Grouping" },
                ]}
              />
            </div>
            {divReadout}
          </>
        )
      }
    >
      <TaskBanner task={task} done={done} />
      {isMul ? mulSvg : divSvg}
    </Frame>
  );
}

export const demo: ArrayModelProps = { rows: 3, cols: 5 };
