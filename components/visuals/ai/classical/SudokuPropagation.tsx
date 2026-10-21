"use client";
// @visual view
// @height 720
import { Fragment, useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider } from "../../shared";
import { Mascot } from "../../Mascot";
import { Stat, useStepper } from "./kit";
import {
  SUDOKUS,
  ac3,
  bitCount,
  initialDomains,
  maskValues,
  parseGrid,
  peers,
  single,
  solveSudoku,
  sudokuShape,
  type SearchFrame,
  type SearchMode,
  type SudokuId,
} from "@/lib/ml/classical";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type SudokuPropagationProps = {
  /** starting puzzle: mini (4×4), easy, medium, hard (9×9) */
  puzzle?: SudokuId;
  /** puzzles offered in the picker (default all four) */
  puzzles?: SudokuId[];
  /** search used by "Solve": plain backtracking, forward checking or MAC (AC-3 after each guess) */
  mode?: SearchMode;
  /** show the plain / forward / MAC picker */
  showModes?: boolean;
  title?: string;
  /**
   * on: "decided" (cells whose domain is down to one value) · "solved" (1 when every cell is
   * decided with no clash) · "crossed" (values crossed out so far) · "wiped" (1 when some cell has
   * no values left — the contradiction AC-3 detects) · "guesses" (guesses used by the last solve).
   */
  task?: TaskSpec & {
    on?: "decided" | "solved" | "crossed" | "wiped" | "guesses";
  };
};

const MODE_LABEL: Record<SearchMode, string> = {
  plain: "Plain backtracking",
  forward: "Forward checking",
  mac: "MAC (AC-3 after each guess)",
};

type Run = {
  frames: SearchFrame[];
  nodes: number;
  backtracks: number;
  gaveUp: boolean;
  kind: "ac3" | "search";
};

/**
 * Sudoku as a constraint-satisfaction problem. Each empty cell shows its *domain* as little pips
 * (a pip per value still possible). Press "AC-3" and the arc-consistency algorithm crosses values
 * out one by one — a line flashes from the decided cell that rules each value out — until nothing
 * changes. If cells are still undecided, "Solve" runs backtracking search (plain, forward checking
 * or MAC) and you watch guesses (blue), crossings-out and back-tracks. Tap a cell and a digit to
 * write your own values; write a clashing one and AC-3 empties a domain (red).
 * Props: puzzle, puzzles, mode, showModes, title, task (see TaskOn).
 * Links: "domain" (1 — the pips), "arc" (5 — the propagation line), "guess" (2 — guessed cells).
 */
export function SudokuPropagation({
  puzzle = "mini",
  puzzles = ["mini", "easy", "medium", "hard"],
  mode: mode0 = "mac",
  showModes = false,
  title = "Sudoku: watch the possibilities shrink",
  task,
}: SudokuPropagationProps) {
  const [pid, setPid] = useState<SudokuId>(puzzle);
  const givens = useMemo(() => parseGrid(SUDOKUS[pid]), [pid]);
  const n = Math.round(Math.sqrt(givens.length));
  const { br, bc } = sudokuShape(n);
  const [grid, setGrid] = useState<number[]>(givens);
  const [sel, setSel] = useState<number>(-1);
  const [mode, setMode] = useState<SearchMode>(mode0);
  const [run, setRun] = useState<Run | null>(null);
  const [fps, setFps] = useState(n === 4 ? 4 : 30);
  const [lastGuesses, setLastGuesses] = useState(Number.NaN);
  const announce = useAnnounce();
  const lDom = useLink("domain");
  const lArc = useLink("arc");
  const lGuess = useLink("guess");

  const choose = (p: SudokuId) => {
    const g = parseGrid(SUDOKUS[p]);
    setPid(p);
    setGrid(g);
    setRun(null);
    setSel(-1);
    setFps(g.length === 16 ? 4 : 30);
  };

  const frames = useMemo(() => run?.frames ?? [], [run]);
  const st = useStepper(frames.length, fps);
  const frame = frames[st.i];
  const base = useMemo(() => initialDomains(grid, n), [grid, n]);
  const D = frame ? frame.domains : base;

  const crossed = useMemo(
    () => D.reduce((s, d, i) => s + (bitCount(base[i]) - bitCount(d)), 0),
    [D, base],
  );
  const decided = D.filter((d) => single(d)).length;
  const wiped = D.some((d) => d === 0);
  const P = peers(n);
  const clash = D.some((d, i) => single(d) && P[i].some((k) => D[k] === d));
  const solved = decided === n * n && !clash && !wiped;
  // which cells were guessed on the current branch (assign frames on the path so far)
  const guessed = useMemo(() => {
    const g = new Map<number, number>();
    if (!run || run.kind !== "search") return g;
    for (let k = 0; k <= st.i && k < frames.length; k++) {
      const f = frames[k];
      if (f.kind === "assign") g.set(f.cell, f.depth);
      if (f.kind === "undo")
        for (const [c, d] of g) if (d > f.depth) g.delete(c);
    }
    return g;
  }, [run, frames, st.i]);

  const value =
    task?.on === "solved"
      ? solved
        ? 1
        : 0
      : task?.on === "crossed"
        ? crossed
        : task?.on === "wiped"
          ? wiped
            ? 1
            : 0
          : task?.on === "guesses"
            ? lastGuesses
            : decided;
  const done = useTask(task, value);

  const startAc3 = () => {
    const r = ac3(base, n);
    const fr: SearchFrame[] = [
      { kind: "start", cell: -1, value: 0, depth: 0, domains: base },
    ];
    let cur = base;
    for (const p of r.prunes) {
      cur = cur.slice();
      cur[p.cell] &= ~(1 << (p.value - 1));
      fr.push({
        kind: "prune",
        cell: p.cell,
        value: p.value,
        depth: p.by,
        domains: cur,
      });
    }
    if (!r.consistent)
      fr.push({
        kind: "fail",
        cell: r.wiped ?? -1,
        value: 0,
        depth: 0,
        domains: r.domains,
      });
    setRun({ frames: fr, nodes: 0, backtracks: 0, gaveUp: false, kind: "ac3" });
    st.setI(0);
    st.setPlaying(!st.reduced);
    if (st.reduced) st.setI(fr.length - 1);
    const left = r.domains.filter((d) => !single(d)).length;
    announce(
      r.consistent
        ? `AC-3 crossed out ${r.prunes.length} values after ${r.revisions} arc checks. ${left ? `${left} cells still undecided.` : "Every cell is decided."}`
        : `AC-3 found a contradiction: a cell has no values left.`,
    );
  };
  const startSearch = () => {
    const r = solveSudoku(grid, n, mode, {
      maxNodes: mode === "plain" ? 200000 : 50000,
      maxFrames: 4000,
    });
    // record AC-3 prune frames' "by" cell as -1 (search frames carry no arc)
    setRun({
      frames: r.frames.map((f) =>
        f.kind === "prune" ? { ...f, depth: -1 } : f,
      ),
      nodes: r.nodes,
      backtracks: r.backtracks,
      gaveUp: r.gaveUp,
      kind: "search",
    });
    setLastGuesses(r.nodes);
    st.setI(0);
    st.setPlaying(!st.reduced);
    if (st.reduced) st.setI(Math.max(0, r.frames.length - 1));
    announce(
      r.gaveUp
        ? `${MODE_LABEL[mode]} gave up after ${r.nodes.toLocaleString()} guesses.`
        : r.solved
          ? `${MODE_LABEL[mode]} solved it with ${r.nodes} guesses and ${r.backtracks} back-tracks.`
          : `No solution: the board contradicts itself.`,
    );
  };
  const write = (cell: number, v: number) => {
    if (cell < 0 || givens[cell]) return;
    const g = grid.slice();
    g[cell] = v;
    setGrid(g);
    setRun(null);
    announce(
      v
        ? `Wrote ${v} in row ${Math.floor(cell / n) + 1}, column ${(cell % n) + 1}.`
        : "Cell cleared.",
    );
  };
  const reset = () => {
    setGrid(givens);
    setRun(null);
    setSel(-1);
  };

  // geometry
  const CS = n === 4 ? 72 : 40;
  const S = CS * n;
  const pad = 4;
  const pr = n === 4 ? 2 : 3; // pip grid side
  const cx = (i: number) => pad + (i % n) * CS + CS / 2;
  const cy = (i: number) => pad + Math.floor(i / n) * CS + CS / 2;
  const pip = (i: number, v: number) => {
    const k = v - 1;
    const step = CS / (pr + 1);
    return [
      pad + (i % n) * CS + step * ((k % pr) + 1),
      pad + Math.floor(i / n) * CS + step * (Math.floor(k / pr) + 1),
    ];
  };
  const arcFrom =
    frame?.kind === "prune" && run?.kind === "ac3" ? frame.depth : -1;
  const hot =
    frame &&
    (frame.kind === "prune" || frame.kind === "assign" || frame.kind === "fail")
      ? frame.cell
      : -1;

  const dot = wiped
    ? {
        pose: "oops" as const,
        say: "Uh-oh! One square has no numbers left. Something written is wrong.",
      }
    : solved
      ? {
          pose: "cheer" as const,
          say:
            run?.kind === "search"
              ? `Solved! It took ${run.nodes} guesses.`
              : "Solved — and I never had to guess!",
        }
      : run?.kind === "ac3" && st.i === frames.length - 1
        ? {
            pose: "think" as const,
            say: "Stuck: nothing more to cross out. Time to make a guess — press Solve.",
          }
        : run
          ? {
              pose: "point" as const,
              say:
                frame?.kind === "assign"
                  ? `Let's guess ${frame.value}…`
                  : frame?.kind === "undo"
                    ? "That guess failed. Back up!"
                    : "A decided square crosses its number out of every neighbour.",
            }
          : {
              pose: "wave" as const,
              say: "Dots are the numbers each square could still be. Press AC-3!",
            };

  const onKey = (e: React.KeyboardEvent, i: number) => {
    const r = Math.floor(i / n);
    const c = i % n;
    let j = -1;
    if (e.key === "ArrowRight") j = r * n + Math.min(n - 1, c + 1);
    if (e.key === "ArrowLeft") j = r * n + Math.max(0, c - 1);
    if (e.key === "ArrowDown") j = Math.min(n - 1, r + 1) * n + c;
    if (e.key === "ArrowUp") j = Math.max(0, r - 1) * n + c;
    if (j >= 0) {
      e.preventDefault();
      setSel(j);
      (
        e.currentTarget.parentElement?.querySelector(
          `[data-cell="${j}"]`,
        ) as SVGElement | null
      )?.focus();
      return;
    }
    const d = Number(e.key);
    if (d >= 1 && d <= n) {
      e.preventDefault();
      write(i, d);
    }
    if (e.key === "Backspace" || e.key === "Delete" || e.key === "0") {
      e.preventDefault();
      write(i, 0);
    }
  };

  return (
    <Frame
      title={title}
      desc={`${n}×${n} Sudoku. ${decided} of ${n * n} cells decided, ${crossed} values crossed out.${wiped ? " A cell has no values left: contradiction." : ""}${solved ? " Solved." : ""}${run?.kind === "search" ? ` Last search: ${run.nodes} guesses, ${run.backtracks} back-tracks${run.gaveUp ? ", gave up" : ""}.` : ""}`}
      controls={
        <>
          <div className="flex flex-wrap gap-2">
            <Button onClick={startAc3}>AC-3 ⟶ propagate</Button>
            <Button onClick={startSearch}>Solve (search)</Button>
            {run && (
              <PlayButton
                playing={st.playing}
                onToggle={() => st.setPlaying(!st.playing)}
              />
            )}
            {run && <Button onClick={() => st.step(1)}>Step</Button>}
            {run && <Button onClick={st.toEnd}>Skip to end</Button>}
            <Button onClick={reset}>Reset</Button>
          </div>
          <div className="flex w-full">
            <Slider
              label="Speed"
              value={fps}
              min={1}
              max={120}
              onChange={setFps}
              format={(v) => `${v}/s`}
            />
          </div>
          {puzzles.length > 1 && (
            <div
              className="flex flex-wrap gap-2"
              role="group"
              aria-label="Puzzle"
            >
              {puzzles.map((p) => (
                <Button key={p} pressed={pid === p} onClick={() => choose(p)}>
                  {p === "mini" ? "Mini 4×4" : p[0].toUpperCase() + p.slice(1)}
                </Button>
              ))}
            </div>
          )}
          {showModes && (
            <div
              className="flex flex-wrap gap-2"
              role="group"
              aria-label="Search method"
            >
              {(["plain", "forward", "mac"] as SearchMode[]).map((m) => (
                <Button key={m} pressed={mode === m} onClick={() => setMode(m)}>
                  {MODE_LABEL[m]}
                </Button>
              ))}
            </div>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="flex flex-col items-center gap-3 sm:flex-row sm:items-start sm:justify-center">
        <svg
          viewBox={`0 0 ${S + pad * 2} ${S + pad * 2}`}
          className="w-full max-w-[420px] touch-manipulation"
          role="group"
          aria-label={`Sudoku grid, ${n} by ${n}. Arrow keys move, digits write, Backspace clears.`}
        >
          {D.map((d, i) => {
            const v = single(d);
            const g = givens[i];
            const isSel = sel === i;
            const isHot = hot === i;
            const isArc = arcFrom === i;
            const gd = guessed.has(i);
            const fill =
              d === 0
                ? "color-mix(in srgb, var(--bad) 30%, transparent)"
                : isHot
                  ? "color-mix(in srgb, var(--accent) 22%, transparent)"
                  : isArc
                    ? "color-mix(in srgb, var(--accent) 12%, transparent)"
                    : gd
                      ? "color-mix(in srgb, var(--link-2) 16%, transparent)"
                      : "transparent";
            return (
              <Fragment key={i}>
                <g
                  key="b"
                  data-cell={i}
                  tabIndex={i === Math.max(0, sel) ? 0 : -1}
                  role="button"
                  aria-label={`Row ${Math.floor(i / n) + 1}, column ${(i % n) + 1}: ${g ? `given ${g}` : v ? `${v}` : d === 0 ? "no values left" : `could be ${maskValues(d).join(", ")}`}`}
                  onClick={() => setSel(i)}
                  onFocus={() => setSel(i)}
                  onKeyDown={(e) => onKey(e, i)}
                  className="cursor-pointer outline-none"
                >
                  <rect
                    x={pad + (i % n) * CS}
                    y={pad + Math.floor(i / n) * CS}
                    width={CS}
                    height={CS}
                    fill={fill}
                    stroke="var(--line)"
                    strokeWidth={0.6}
                  />
                  {isSel && (
                    <rect
                      x={pad + (i % n) * CS + 2}
                      y={pad + Math.floor(i / n) * CS + 2}
                      width={CS - 4}
                      height={CS - 4}
                      fill="none"
                      stroke="var(--accent)"
                      strokeWidth={2}
                      rx={3}
                    />
                  )}
                </g>
                <g aria-hidden pointerEvents="none">
                  {v ? (
                    <text
                      aria-hidden
                      x={cx(i)}
                      y={cy(i) + CS * 0.18}
                      fontSize={CS * 0.52}
                      textAnchor="middle"
                      className="font-mono"
                      fontWeight={g ? 700 : 500}
                      fill={
                        g
                          ? "var(--ink)"
                          : grid[i]
                            ? "var(--link-3)"
                            : gd
                              ? "var(--link-2)"
                              : "var(--accent)"
                      }
                      {...(gd ? lGuess.props : {})}
                    >
                      {v}
                    </text>
                  ) : (
                    <g {...lDom.props} aria-hidden>
                      {Array.from({ length: n }, (_, k) => {
                        const val = k + 1;
                        const on = (d >> k) & 1;
                        const [px, py] = pip(i, val);
                        const justGone =
                          isHot &&
                          frame?.kind === "prune" &&
                          frame.value === val;
                        if (!on && !justGone) return null;
                        return n === 4 ? (
                          <text
                            key={k}
                            x={px}
                            y={py + 5}
                            fontSize={14}
                            textAnchor="middle"
                            className="font-mono"
                            fill={justGone ? "var(--bad)" : "var(--link-1)"}
                            opacity={justGone ? 0.9 : 0.85}
                            textDecoration={
                              justGone ? "line-through" : undefined
                            }
                          >
                            {val}
                          </text>
                        ) : (
                          <circle
                            key={k}
                            cx={px}
                            cy={py}
                            r={justGone ? 4 : lDom.on ? 3.6 : 3}
                            fill={justGone ? "var(--bad)" : "var(--link-1)"}
                            opacity={justGone ? 1 : 0.8}
                          />
                        );
                      })}
                    </g>
                  )}
                </g>
              </Fragment>
            );
          })}
          {/* box borders */}
          {Array.from({ length: n / bc + 1 }, (_, k) => (
            <line
              key={`v${k}`}
              x1={pad + k * bc * CS}
              x2={pad + k * bc * CS}
              y1={pad}
              y2={pad + S}
              stroke="var(--ink)"
              strokeWidth={2}
              pointerEvents="none"
            />
          ))}
          {Array.from({ length: n / br + 1 }, (_, k) => (
            <line
              key={`h${k}`}
              y1={pad + k * br * CS}
              y2={pad + k * br * CS}
              x1={pad}
              x2={pad + S}
              stroke="var(--ink)"
              strokeWidth={2}
              pointerEvents="none"
            />
          ))}
          {/* the arc that just fired */}
          {arcFrom >= 0 && hot >= 0 && (
            <g pointerEvents="none" {...lArc.props}>
              <line
                x1={cx(arcFrom)}
                y1={cy(arcFrom)}
                x2={cx(hot)}
                y2={cy(hot)}
                stroke="var(--accent)"
                strokeWidth={lArc.on ? 5 : 3}
                strokeLinecap="round"
                opacity={0.85}
              />
              <circle cx={cx(hot)} cy={cy(hot)} r={5} fill="var(--accent)" />
            </g>
          )}
        </svg>
        <div className="flex w-full max-w-[420px] flex-col items-center gap-2 sm:w-56">
          <Mascot pose={dot.pose} say={dot.say} size={56} />
          <div className="flex flex-wrap justify-center gap-1.5">
            <Stat
              label="decided"
              value={`${decided}/${n * n}`}
              color="var(--accent)"
            />
            <Stat label="crossed out" value={crossed} color="var(--link-1)" />
            {run?.kind === "search" && (
              <Stat
                label="guesses"
                value={
                  run.gaveUp
                    ? `>${run.nodes.toLocaleString()}`
                    : run.nodes.toLocaleString()
                }
                color="var(--link-2)"
              />
            )}
            {run?.kind === "search" && (
              <Stat
                label="back-tracks"
                value={run.backtracks.toLocaleString()}
              />
            )}
            {run && (
              <Stat label="frame" value={`${st.i + 1}/${frames.length}`} />
            )}
          </div>
          {sel >= 0 && !givens[sel] && (
            <div
              className="flex flex-wrap justify-center gap-1.5"
              role="group"
              aria-label="Write a digit in the selected cell"
            >
              {Array.from({ length: n }, (_, k) => (
                <button
                  key={k}
                  type="button"
                  onClick={() => write(sel, k + 1)}
                  className="min-h-11 min-w-11 rounded-lg border border-line font-mono hover:border-accent"
                >
                  {k + 1}
                </button>
              ))}
              <button
                type="button"
                onClick={() => write(sel, 0)}
                className="min-h-11 rounded-lg border border-line px-2 text-sm hover:border-accent"
              >
                erase
              </button>
            </div>
          )}
          {run?.gaveUp && (
            <p className="text-center text-xs text-bad">
              Gave up after {run.nodes.toLocaleString()} guesses — the frames
              show only the first few thousand.
            </p>
          )}
        </div>
      </div>
    </Frame>
  );
}

export const demo: SudokuPropagationProps = { puzzle: "mini", showModes: true };
