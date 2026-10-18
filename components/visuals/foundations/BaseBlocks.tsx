"use client";
// @visual ssr
// @height 460
import { useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { Frame, Slider } from "../shared";
import { BigButton, ModeSwitch, Readout } from "./kit";
import { breakDown, fromCounts, regroupUp, toDigits } from "@/lib/math/foundations";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type BaseBlocksProps = {
  /** Starting number (shown with tidy digits). */
  value?: number;
  /** Number base, 2–10. */
  base?: number;
  /** Number of place columns (grows if `value` needs more). */
  places?: number;
  mode?: "blocks" | "abacus";
  /** Show the blocks/abacus switch. */
  switchable?: boolean;
  /** Show a slider that re-writes the same amount in another base. */
  baseControl?: boolean;
  title?: string;
  /** on: "value" (default, the amount), "tidy" (the amount, but only when every place is below the base), "pieces" (how many pieces), "base" (the current base). */
  task?: TaskSpec & { on?: "value" | "tidy" | "pieces" | "base" };
};

const MAX_PLACES = 7;
const TEN_NAMES = ["ones", "tens", "hundreds", "thousands", "ten-thousands", "hundred-thousands"];
const slot = (k: number) => (k < 4 ? k + 1 : 5);
const placeName = (k: number, b: number, places = 3) => (b === 10 && (places < 5 || k < 3) ? TEN_NAMES[k] : `${b ** k}s`);
const sub = (b: number) => String(b).replace(/\d/g, (d) => "₀₁₂₃₄₅₆₇₈₉"[Number(d)]);

/**
 * Place-value blocks: units, rods (one base of units), flats (base × base) and big cubes, one column per place.
 * Press + / − under a column. When a column holds a full base of pieces, press "Trade" to bundle them into
 * one piece of the next place (carrying); − on an empty column breaks a bigger piece (borrowing).
 * Abacus mode shows the same counts as beads and trades automatically. Works in any base 2–10 (binary!).
 * Links: "p0" ones (slot 1), "p1" (slot 2), "p2" (slot 3), "p3" (slot 4), higher places slot 5.
 */
export function BaseBlocks({
  value = 0,
  base: base0 = 10,
  places: places0 = 3,
  mode: mode0 = "blocks",
  switchable = true,
  baseControl = false,
  title = "Place-value blocks",
  task,
}: BaseBlocksProps) {
  const init = toDigits(value, base0, places0);
  const [base, setBase] = useState(base0);
  const [counts, setCounts] = useState<number[]>(init);
  const [mode, setMode] = useState(mode0);
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const links = [useLink("p0"), useLink("p1"), useLink("p2"), useLink("p3"), useLink("p4"), useLink("p5")];

  const places = counts.length;
  const total = fromCounts(counts, base);
  const tidy = counts.every((c) => c < base);
  const pieces = counts.reduce((s, c) => s + c, 0);
  const on = task?.on ?? "value";
  const done = useTask(task, on === "base" ? base : on === "pieces" ? pieces : on === "tidy" ? (tidy ? total : NaN) : total);
  const maxPer = 2 * base - 1;
  const u = Math.min(30, 100 / base);
  const COL = base === 10 ? 140 : Math.max(96, Math.round(base * u + 36));
  const W = places * COL;
  const H = base === 10 ? 250 : Math.max(130, Math.round(base * u + 90));
  // column labels: as large as the column allows (≈15 px on a phone), never wider than the column
  const labelLen = Math.max(...counts.map((_, k) => placeName(k, base, places).length));
  const fs = Math.min(Math.max(20, W / 21), (COL - 8) / (0.62 * labelLen));
  const PB = fs + 16;

  const say = (c: number[], msg: string) => announce(`${msg} Total ${fromCounts(c, base)}.`);

  const plus = (k: number) => {
    let c = [...counts];
    if (mode === "abacus" || c[k] >= maxPer) {
      // carry automatically (abacus), cascading up
      c[k] += 1;
      let i = k;
      while (c[i] >= base && i + 1 < places) {
        c = regroupUp(c, i, base);
        i++;
      }
      if (c[places - 1] >= (mode === "abacus" ? base : maxPer + 1)) return announce("That is the biggest number these columns can hold.");
    } else c[k] += 1;
    setCounts(c);
    say(c, `Added one ${placeName(k, base).replace(/s$/, "")}.`);
  };

  const minus = (k: number) => {
    let c = [...counts];
    if (c[k] === 0) {
      const j = c.findIndex((v, i) => i > k && v > 0);
      if (j < 0) return announce("Nothing left to take away.");
      for (let i = j; i > k; i--) c = breakDown(c, i, base);
      announce(`Broke one ${placeName(j, base).replace(/s$/, "")} into ${base} smaller pieces.`);
    }
    c[k] -= 1;
    setCounts(c);
    say(c, `Took away one ${placeName(k, base).replace(/s$/, "")}.`);
  };

  const trade = (k: number) => {
    const c = regroupUp(counts, k, base);
    if (c === counts) return;
    setCounts(c);
    say(c, `Traded ${base} ${placeName(k, base)} for one ${placeName(k + 1, base).replace(/s$/, "")}.`);
  };

  const [note, setNote] = useState<string | null>(null);
  const changeBase = (b: number) => {
    const d = toDigits(total, b, places0);
    if (d.length > MAX_PLACES) {
      // too many columns to draw or tap on a phone
      const msg = `${total} needs ${d.length} columns in base ${b} — too many to show. Take some blocks away first.`;
      setNote(msg);
      return announce(msg);
    }
    setNote(null);
    setBase(b);
    setCounts(d);
    announce(`Base ${b}: ${total} is written ${[...d].reverse().join("")}.`);
  };

  const numeral = [...counts]
    .map((c, k) => ({ c, k }))
    .reverse()
    .map(({ c, k }) => (
      <span key={k} style={{ color: `var(--link-${slot(k)})` }} className={links[k]?.on ? "underline" : ""}>
        {c < base ? c : `[${c}]`}
      </span>
    ));
  const expanded = [...counts]
    .map((c, k) => `${c}×${base ** k}`)
    .reverse()
    .join(" + ");

  const anim = reduced ? { duration: 0 } : { type: "spring" as const, stiffness: 260, damping: 22 };

  const column = (k: number) => {
    const c = Math.min(counts[k], maxPer);
    const x0 = (places - 1 - k) * COL;
    const color = `var(--link-${slot(k)})`;
    const l = links[k] ?? links[5];
    const sw = l.on ? 3 : 1.5;
    const items: React.ReactNode[] = [];
    if (mode === "abacus") {
      const bh = Math.min(20, (H - 30) / maxPer);
      items.push(<line key="wire" x1={x0 + COL / 2} x2={x0 + COL / 2} y1={20} y2={H - 6} stroke="var(--muted)" strokeWidth={3} />);
      for (let i = 0; i < c; i++)
        items.push(
          <motion.ellipse
            key={i}
            cx={x0 + COL / 2}
            rx={26}
            ry={bh / 2 - 1}
            initial={reduced ? false : { cy: 10, opacity: 0 }}
            animate={{ cy: H - 6 - bh / 2 - i * bh, opacity: 1 }}
            exit={reduced ? undefined : { cy: 10, opacity: 0 }}
            transition={anim}
            fill={color}
            fillOpacity={0.85}
            stroke="var(--surface)"
            strokeWidth={1}
          />,
        );
    } else {
      for (let i = 0; i < c; i++) {
        const over = i >= base;
        let el: React.ReactNode;
        let tx = 0;
        let ty = 0;
        if (k === 0) {
          const per = base <= 5 ? base : 5;
          tx = x0 + 14 + (i % per) * (u + 4);
          ty = H - 6 - u - Math.floor(i / per) * (u + 4);
          el = <rect width={u} height={u} rx={2} />;
        } else if (k === 1) {
          const gap = Math.min(u + 4, (COL - 24 - u) / Math.max(1, c - 1));
          tx = x0 + 12 + i * gap;
          ty = H - 6 - base * u;
          el = (
            <>
              <rect width={u} height={base * u} rx={2} />
              {Array.from({ length: base - 1 }, (_, j) => (
                <line key={j} x1={0} x2={u} y1={(j + 1) * u} y2={(j + 1) * u} strokeOpacity={0.5} />
              ))}
            </>
          );
        } else {
          const s = k === 2 ? base * u : base * u * 0.8;
          const off = Math.min(16, (H - 30 - s) / Math.max(1, c - 1));
          tx = x0 + 10 + i * Math.min(8, (COL - 24 - s) / Math.max(1, c - 1));
          ty = H - 6 - s - i * off;
          el =
            k === 2 ? (
              <>
                <rect width={s} height={s} rx={2} />
                {Array.from({ length: base - 1 }, (_, j) => (
                  <g key={j} strokeOpacity={0.4}>
                    <line x1={0} x2={s} y1={(j + 1) * u} y2={(j + 1) * u} />
                    <line y1={0} y2={s} x1={(j + 1) * u} x2={(j + 1) * u} />
                  </g>
                ))}
              </>
            ) : (
              <>
                <path d={`M0,${s * 0.25} L${s * 0.25},0 L${s},0 L${s},${s * 0.75} L${s * 0.75},${s} L0,${s} Z`} />
                <path d={`M0,${s * 0.25} L${s * 0.75},${s * 0.25} L${s},0 M${s * 0.75},${s * 0.25} L${s * 0.75},${s}`} fill="none" />
                {i === c - 1 && (
                  <text x={s * 0.37} y={s * 0.68} textAnchor="middle" fontSize={14} fill="var(--ink)" stroke="none" className="font-mono">
                    {base ** k}
                  </text>
                )}
              </>
            );
        }
        items.push(
          <motion.g
            key={i}
            initial={reduced ? false : { opacity: 0, x: tx + 30, y: ty - 30 }}
            animate={{ opacity: 1, x: tx, y: ty }}
            exit={reduced ? undefined : { opacity: 0, x: tx - 60, y: ty - 20 }}
            transition={anim}
            fill={color}
            fillOpacity={over ? 0.75 : 0.35}
            stroke={color}
            strokeWidth={sw}
          >
            {el}
          </motion.g>,
        );
      }
    }
    return (
      <g key={k} {...l.props}>
        <rect x={x0 + 3} y={2} width={COL - 6} height={H} rx={10} fill={l.on ? color : "transparent"} fillOpacity={0.08} stroke="var(--line)" />
        <text x={x0 + COL / 2} y={H + fs + 6} textAnchor="middle" fontSize={fs} fill={color} className="font-mono">
          {placeName(k, base, places)}
        </text>
        {counts[k] >= base && (
          <text x={x0 + COL / 2} y={22} textAnchor="middle" fontSize={Math.max(13, fs - 4)} fill="var(--accent)" className="font-mono">
            trade {base}!
          </text>
        )}
        <AnimatePresence initial={false}>{items}</AnimatePresence>
      </g>
    );
  };

  const desc = `${places} columns in base ${base}: ${[...counts]
    .map((c, k) => `${c} ${placeName(k, base)}`)
    .reverse()
    .join(", ")}. Total ${total}.`;

  return (
    <Frame
      title={title}
      desc={desc}
      controls={
        <>
          {switchable && (
            <ModeSwitch
              label="Show as"
              value={mode}
              onChange={(m) => {
                setMode(m);
                if (m === "abacus") setCounts((c) => toDigits(fromCounts(c, base), base, places));
              }}
              options={[
                { id: "blocks", label: "Blocks" },
                { id: "abacus", label: "Abacus" },
              ]}
            />
          )}
          {baseControl && <Slider label="base" min={2} max={10} value={base} onChange={changeBase} />}
          <Readout>
            {numeral}
            {base !== 10 && <span className="text-muted">{sub(base)}</span>}
            <span className="text-muted"> = </span>
            <span className="text-base text-muted">{expanded} = </span>
            <span className="text-accent">{total}</span>
            {note && <span className="block text-sm text-muted">{note}</span>}
          </Readout>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mx-auto" style={{ maxWidth: Math.round((340 * W) / (H + PB)) }}>
      <svg viewBox={`0 0 ${W} ${H + PB}`} className="w-full select-none">
        {counts.map((_, k) => column(k))}
      </svg>
      <div className="mt-2 grid gap-1" style={{ gridTemplateColumns: `repeat(${places}, minmax(0, 1fr))` }}>
        {Array.from({ length: places }, (_, i) => places - 1 - i).map((k) => (
          <div key={k} className="flex flex-col items-center gap-1">
            <div className="flex flex-wrap justify-center gap-1">
              <BigButton label={`Add one to ${placeName(k, base)}`} onClick={() => plus(k)}>
                +
              </BigButton>
              <BigButton label={`Take one from ${placeName(k, base)}`} onClick={() => minus(k)}>
                −
              </BigButton>
            </div>
            {mode === "blocks" && counts[k] >= base && k + 1 < places && (
              <BigButton tone="accent" label={`Trade ${base} ${placeName(k, base)} for one ${placeName(k + 1, base)}`} onClick={() => trade(k)}>
                Trade {base}→1
              </BigButton>
            )}
          </div>
        ))}
      </div>
      </div>
    </Frame>
  );
}

export const demo: BaseBlocksProps = { value: 234, places: 3 };
