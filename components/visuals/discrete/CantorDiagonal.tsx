"use client";
// @visual ssr
// @height 520
import { useState } from "react";
import { Button, Frame, useRaf } from "../shared";
import { diagonalFlip } from "@/lib/math/discrete";
import { makeRng } from "@/lib/math/probability";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type CantorDiagonalProps = {
  /** rows in the starting list (4–8) */
  rows?: number;
  seed?: number;
  /** start with the new sequence already built */
  solved?: boolean;
  title?: string;
  /** on: "differs" = rows your sequence provably differs from (target = rows), "added" = times you added it to the list */
  task?: TaskSpec & { on?: "differs" | "added" };
};

const EXTRA = 3; // digits shown beyond the diagonal, to suggest the sequences go on forever
const MAXR = 10;

/**
 * Cantor's diagonal argument with infinite 0/1 sequences. The list claims to contain every
 * sequence; the diagonal digits (orange) are read off and each one is flipped to build a new
 * sequence (green) that differs from row i in digit i — so it is not anywhere in the list. Tap the
 * green digits yourself (or press Build) and watch each row get ruled out; "Add it to the list"
 * appends it, the diagonal grows, and a fresh missing sequence appears: no list can ever be complete.
 * Props: rows, seed, solved, task { on: "differs" | "added" }. Links: "diag" (5), "new" (2).
 */
export function CantorDiagonal({ rows = 6, seed = 7, solved = false, title = "Cantor's diagonal", task }: CantorDiagonalProps) {
  const R0 = Math.max(4, Math.min(8, rows));
  const [list, setList] = useState<number[][]>(() => {
    const rng = makeRng(seed);
    return Array.from({ length: R0 }, () => Array.from({ length: MAXR + EXTRA }, () => rng.int(2)));
  });
  const n = list.length;
  const diag = diagonalFlip(list).map((d) => 1 - d);
  const [mine, setMine] = useState<(number | null)[]>(() => (solved ? diagonalFlip(list) : new Array(n).fill(null)));
  const [added, setAdded] = useState(0);
  const [auto, setAuto] = useState(false);
  const [acc, setAcc] = useState(0);
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const lDiag = useLink("diag");
  const lNew = useLink("new");

  const differs = mine.filter((d, i) => d !== null && d !== diag[i]).length;
  const value = task?.on === "added" ? added : differs;
  const done = useTask(task, value);

  useRaf(auto, (dt) => {
    const a = acc + dt;
    if (a < 0.45) return setAcc(a);
    setAcc(0);
    const i = mine.findIndex((d, j) => d === null || d === diag[j]);
    if (i < 0) return setAuto(false);
    const m = [...mine];
    m[i] = 1 - diag[i];
    setMine(m);
  });

  const flipMine = (i: number) => {
    const m = [...mine];
    m[i] = m[i] === null ? 0 : 1 - (m[i] as number);
    setMine(m);
    const ok = m[i] !== diag[i];
    announce(`Digit ${i + 1} of the new sequence is ${m[i]}. Row ${i + 1} has ${diag[i]} there, so they ${ok ? "differ: row " + (i + 1) + " is ruled out" : "agree"}.`);
  };
  const build = () => {
    if (reduced) {
      setMine(diagonalFlip(list));
      announce("Built: every digit is the opposite of the diagonal digit, so it differs from every row.");
    } else setAuto(true);
  };
  const add = () => {
    if (differs < n || n >= MAXR) return;
    const seq = [...(mine as number[])];
    const rng = makeRng(seed + 31 * (added + 1));
    while (seq.length < MAXR + EXTRA) seq.push(rng.int(2));
    const next = [...list, seq];
    setList(next);
    setMine([...mine, null].map((d, i) => (i < n ? d : null)));
    setAdded((a) => a + 1);
    announce(`Added it as row ${n + 1}. The diagonal now has ${n + 1} digits — and a new missing sequence can be built.`);
  };

  const cols = n + EXTRA;
  const c = 30;
  const W = 60 + cols * c + 52;
  const H = (n + 2) * c + 30;
  const y = (r: number) => 20 + r * c;

  return (
    <Frame
      title={title}
      desc={`${n} sequences listed. Diagonal digits ${diag.join("")}. Your sequence ${mine.map((d) => d ?? "?").join("")}: differs from ${differs} of ${n} rows${differs === n ? " — it is missing from the list" : ""}.`}
      controls={
        <>
          {task?.on !== "differs" && <Button onClick={build}>▶ Build it</Button>}
          <Button onClick={() => { setMine(new Array(n).fill(null)); setAuto(false); }}>clear</Button>
          {differs === n && n < MAXR && <Button onClick={add}>＋ Add it to the list</Button>}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="overflow-x-auto" tabIndex={0} role="region" aria-label={`${title}: list of sequences`}>
        <svg viewBox={`0 0 ${W} ${H}`} className="mx-auto w-full" style={{ maxWidth: W * 1.25 }} role="group" aria-label="Sequences and the diagonal">
          {list.map((row, r) => (
            <g key={r}>
              <text x={8} y={y(r) + 19} fontSize={13} fill="var(--muted)" className="font-mono">s{r + 1}</text>
              {row.slice(0, cols).map((d, j) => {
                const onDiag = j === r;
                return (
                  <g key={j} {...(onDiag ? lDiag.props : {})}>
                    {onDiag && <rect x={50 + j * c + 2} y={y(r) + 2} width={c - 4} height={c - 4} rx={5} fill="var(--accent)" fillOpacity={lDiag.on ? 0.55 : 0.28} stroke="var(--accent)" />}
                    <text x={50 + j * c + c / 2} y={y(r) + 20} textAnchor="middle" fontSize={15} className="font-mono" fill={onDiag ? "var(--accent)" : "var(--ink)"} fontWeight={onDiag ? 700 : 400}>{d}</text>
                  </g>
                );
              })}
              <text x={50 + cols * c + 4} y={y(r) + 19} fontSize={13} fill="var(--muted)">…</text>
              {mine[r] !== null && mine[r] !== diag[r] && <text x={W - 6} y={y(r) + 19} textAnchor="end" fontSize={13} fill="var(--ok)">≠ new</text>}
            </g>
          ))}
          <text x={50} y={y(n) + 18} fontSize={13} fill="var(--muted)">⋮</text>
          {/* the new sequence */}
          <text x={8} y={y(n + 1) + 19} fontSize={13} fill="var(--link-2)" className="font-mono">new</text>
          {mine.map((d, j) => (
            <g
              key={j}
              role="button"
              tabIndex={0}
              aria-label={`New digit ${j + 1}: ${d ?? "unset"}. Diagonal digit ${diag[j]}. Press to flip.`}
              onClick={() => flipMine(j)}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  flipMine(j);
                }
              }}
              className="cursor-pointer outline-none [&:focus-visible>rect]:stroke-[var(--ink)]"
              {...lNew.props}
            >
              <rect x={50 + j * c + 2} y={y(n + 1) + 2} width={c - 4} height={c - 4} rx={5} fill="var(--link-2)" fillOpacity={d === null ? 0.08 : lNew.on ? 0.45 : 0.22} stroke="var(--link-2)" strokeWidth={1.5} />
              <text x={50 + j * c + c / 2} y={y(n + 1) + 20} textAnchor="middle" fontSize={15} className="font-mono" fill="var(--ink)">{d ?? "?"}</text>
              {d !== null && d !== diag[j] && <line x1={50 + j * c + c / 2} x2={50 + j * c + c / 2} y1={y(j) + c - 3} y2={y(n + 1) + 3} stroke="var(--link-2)" strokeOpacity={0.35} strokeDasharray="2 3" />}
            </g>
          ))}
        </svg>
      </div>
      <p className={`mt-1 text-center text-sm ${differs === n ? "text-ok" : "text-muted"}`} aria-live="off">
        {differs === n
          ? `✓ Different from all ${n} rows (row i differs in digit i). It is not in the list!`
          : `Ruled out ${differs} of ${n} rows. Make digit i the opposite of the orange digit in row i.`}
      </p>
    </Frame>
  );
}

export const demo: CantorDiagonalProps = { rows: 6 };
