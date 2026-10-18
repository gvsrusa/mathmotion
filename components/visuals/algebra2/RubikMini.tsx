"use client";
// @visual ssr
// @height 560
import { useMemo, useState } from "react";
import { Button, Frame } from "../shared";
import { applyToStickers, commutator, isSolved, movesPerm, netCell, permOrder, solvedStickers, STICKERS, type Face } from "@/lib/math/groups";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type RubikMiniProps = {
  /** Macro buttons to offer, as move strings (e.g. "R U R' U'"). Default: the sexy move and R U. */
  macros?: string[];
  /** Show single face-turn buttons (default true). */
  faces?: boolean;
  /** Start scrambled with this move string. */
  scramble?: string;
  title?: string;
  /**
   * on: "solved" (1 when solved after at least one move), "moves" (face turns made),
   * "repeats" (times the selected macro was applied in a row), "moved" (stickers out of place).
   */
  task?: TaskSpec & { on?: "solved" | "moves" | "repeats" | "moved" };
};

const COLOR: Record<Face, string> = { U: "var(--ink)", D: "var(--link-3)", F: "var(--link-2)", B: "var(--link-1)", R: "var(--link-4)", L: "var(--accent)" };
const NAME: Record<Face, string> = { U: "white", D: "yellow", F: "green", B: "blue", R: "pink", L: "orange" };
const FACE_LIST: Face[] = ["U", "D", "L", "R", "F", "B"];

/**
 * RubikMini — a 3×3 face-turn puzzle drawn as a flat net (U on top; L F R B; D below).
 * Every face turn is a permutation of the 54 stickers, so move sequences compose like group
 * elements. Macro buttons (default R U R′ U′ — the "sexy move" — and R U) apply a whole word and show
 * its **order** (how many repeats return to solved: R = 4, R U R′ U′ = 6, R U = 105). Stickers out of
 * place are outlined, so commutators [A, B] = A B A⁻¹ B⁻¹ visibly touch only a few pieces.
 * Links: "move" (slot 5, the stickers the last move changed), "order" (slot 1, the order readout).
 */
export function RubikMini({ macros = ["R U R' U'", "R U"], faces = true, scramble, title = "A face-turn puzzle", task }: RubikMiniProps) {
  const start = useMemo(() => (scramble ? applyToStickers(solvedStickers(), movesPerm(scramble)) : solvedStickers()), [scramble]);
  const [st, setSt] = useState<Face[]>(start);
  const [moves, setMoves] = useState(0);
  const [hist, setHist] = useState<string[]>([]);
  const [macro, setMacro] = useState<{ seq: string; times: number } | null>(null);
  const [changed, setChanged] = useState<Set<number>>(new Set());
  const announce = useAnnounce();
  const Lm = useLink("move");
  const Lo = useLink("order");

  const apply = (seq: string, asMacro: boolean) => {
    const p = movesPerm(seq);
    const next = applyToStickers(st, p);
    setSt(next);
    const toks = seq.split(/\s+/).filter(Boolean);
    setMoves((m) => m + toks.length);
    setHist((h) => [...h, ...toks].slice(-24));
    setChanged(new Set(p.map((j, i) => (j !== i ? j : -1)).filter((j) => j >= 0)));
    const times = asMacro ? (macro?.seq === seq ? macro.times + 1 : 1) : 0;
    setMacro(asMacro ? { seq, times } : null);
    const solved = isSolved(next);
    announce(`${seq}${asMacro ? ` × ${times}` : ""}.${solved ? " Solved!" : ` ${next.filter((f, i) => f !== solvedStickers()[i]).length} stickers out of place.`}`);
  };

  const home = solvedStickers();
  const moved = st.filter((f, i) => f !== home[i]).length;
  const solved = moved === 0;
  const value = task?.on === "moves" ? moves : task?.on === "repeats" ? (macro?.times ?? 0) : task?.on === "moved" ? moved : solved && moves > 0 ? 1 : 0;
  const done = useTask(task, value);
  const C = 26;

  return (
    <Frame
      title={title}
      desc={`Net of a 3 by 3 puzzle. ${solved ? "Solved." : `${moved} stickers out of place.`} ${moves} face turns made.${macro ? ` ${macro.seq} applied ${macro.times} times; its order is ${permOrder(movesPerm(macro.seq))}.` : ""}`}
      controls={
        <>
          {faces && (
            <div role="group" aria-label="Face turns" className="flex flex-wrap gap-1.5">
              {FACE_LIST.flatMap((f) =>
                [f, `${f}'`].map((m) => (
                  <button
                    key={m}
                    type="button"
                    onClick={() => apply(m, false)}
                    aria-label={`Turn ${m.endsWith("'") ? "anticlockwise" : "clockwise"} the ${NAME[f]} face ${f}`}
                    className="min-h-10 min-w-11 rounded-lg border border-line px-2 font-mono text-base hover:border-accent"
                  >
                    {m.replace("'", "′")}
                  </button>
                )),
              )}
            </div>
          )}
          <div role="group" aria-label="Macros" className="flex flex-wrap gap-2">
            {[...macros, commutator("F", "R")]
              .filter((m, i, a) => a.indexOf(m) === i)
              .slice(0, Math.max(macros.length, 3))
              .map((m) => (
                <Button key={m} pressed={macro?.seq === m} onClick={() => apply(m, true)}>
                  {m.replace(/'/g, "′")}
                </Button>
              ))}
            <Button
              onClick={() => {
                setSt(start);
                setMoves(0);
                setHist([]);
                setMacro(null);
                setChanged(new Set());
                announce("Reset.");
              }}
            >
              Reset
            </Button>
          </div>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg
        viewBox={`-4 -4 ${12 * C + 8} ${9 * C + 8}`}
        className="mx-auto w-full max-w-lg"
        role="img"
        aria-label={`Puzzle net, ${solved ? "solved" : `${moved} stickers out of place`}`}
      >
        {STICKERS.map((s, i) => {
          const [c, r] = netCell(s);
          const out = st[i] !== home[i];
          const ch = changed.has(i);
          return (
            <rect
              key={i}
              x={c * C + 1.5}
              y={r * C + 1.5}
              width={C - 3}
              height={C - 3}
              rx={4}
              fill={COLOR[st[i]]}
              stroke={ch && Lm.on ? "var(--accent)" : out ? "var(--bg)" : "none"}
              strokeWidth={ch && Lm.on ? 3 : out ? 2.5 : 0}
              strokeDasharray={out && !(ch && Lm.on) ? "3 2" : undefined}
              {...Lm.props}
            />
          );
        })}
        {(["U", "L", "F", "R", "B", "D"] as Face[]).map((f) => {
          const s = STICKERS.find((x) => x.p.filter((v) => v === 0).length === 2 && FACE_LIST.includes(f) && x.n.join() === faceNormal(f));
          if (!s) return null;
          const [c, r] = netCell(s);
          return (
            <text key={f} x={(c + 0.5) * C} y={(r + 0.5) * C} dy="0.35em" textAnchor="middle" fontSize={13} fontWeight={700} fill="var(--bg)" aria-hidden>
              {f}
            </text>
          );
        })}
      </svg>
      <p className="mt-2 flex flex-wrap justify-center gap-x-4 gap-y-1 font-mono text-sm tabular-nums" aria-live="polite">
        <span>{moves} turns</span>
        <span className={solved ? "text-ok" : "text-muted"}>{solved ? "✓ solved" : `${moved} stickers out of place`}</span>
        {macro && (
          <span style={{ color: "var(--link-1)" }} className={Lo.on ? "underline" : ""} {...Lo.props}>
            {macro.seq.replace(/'/g, "′")} × {macro.times} · order {permOrder(movesPerm(macro.seq))}
          </span>
        )}
      </p>
      {hist.length > 0 && <p className="mt-1 truncate text-center font-mono text-xs text-muted">{hist.join(" ").replace(/'/g, "′")}</p>}
    </Frame>
  );
}

const faceNormal = (f: Face) => ({ U: "0,1,0", D: "0,-1,0", R: "1,0,0", L: "-1,0,0", F: "0,0,1", B: "0,0,-1" })[f];

export const demo: RubikMiniProps = {};
