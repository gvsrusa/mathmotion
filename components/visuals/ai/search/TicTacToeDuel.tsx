"use client";
// @visual view
// @height 640
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, Slider, fmt } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { LINES, moveValues, play, searchMove, toMove, winner } from "@/lib/ml/search";
import { DotFigure, type DotPose } from "../classical/kit";

export type TicTacToeDuelProps = {
  /** how many moves ahead Dot looks (1–9, default 9 = to the end of the game) */
  depth?: number;
  /** show the look-ahead slider (default true) */
  depthSlider?: boolean;
  /** show the "crystal ball" (perfect-play value of every square) at first (default false) */
  crystal?: boolean;
  /** show the work counter (positions examined with minimax, alpha-beta, alpha-beta + good move order) (default true) */
  stats?: boolean;
  /** starting position (9 chars x/o/.; default empty). You are X, Dot is O. */
  board?: string;
  title?: string;
  /**
   * Visual exercise. `on`: "wins" (games you won), "draws", "losses", "games" (finished games), "nodes" (positions Dot
   * examined for its last move, with the current pruning), "depth".
   */
  task?: TaskSpec & { on?: "wins" | "draws" | "losses" | "games" | "nodes" | "depth" };
};

type Work = { mm: number; ab: number; abo: number } | null;

/**
 * TicTacToeDuel — play noughts and crosses against Dot. You are X (orange); Dot is O (blue) and chooses with
 * depth-limited minimax: it looks `depth` moves ahead, assumes you reply as well as you can, and scores positions it
 * can't finish with a simple guess (open lines for X − open lines for O). At depth 9 Dot never loses; slide it to 1
 * and Dot forgets to block (the horizon effect: break it!). The 🔮 crystal ball shows the exact value of every
 * square under perfect play (win / draw / lose for you). The work panel counts the positions Dot examined for its
 * last move three ways: plain minimax, alpha-beta pruning, and alpha-beta with good moves tried first — same move,
 * far less work. Links: "max" (5 accent, X / you / maximiser), "min" (1 blue, O / Dot / minimiser), "value"
 * (2 green, crystal-ball values), "nodes" (4 pink, positions examined), "depth" (3 yellow, look-ahead).
 */
export function TicTacToeDuel({ depth: d0 = 9, depthSlider = true, crystal: c0 = false, stats = true, board: b0 = ".........", title, task }: TicTacToeDuelProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const [b, setB] = useState(b0);
  const [hist, setHist] = useState<string[]>([]);
  const [depth, setDepth] = useState(d0);
  const [crystal, setCrystal] = useState(c0);
  const [work, setWork] = useState<Work>(null);
  const [score, setScore] = useState({ wins: 0, draws: 0, losses: 0 });
  const [shown, setShown] = useState(0);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const xL = useLink("max");
  const oL = useLink("min");
  const vL = useLink("value");
  const nL = useLink("nodes");
  const dL = useLink("depth");
  const w = winner(b);
  const thinking = !w && toMove(b) === "o";
  const tally = (nw: ReturnType<typeof winner>) => {
    if (nw) setScore((s) => (nw === "x" ? { ...s, wins: s.wins + 1 } : nw === "o" ? { ...s, losses: s.losses + 1 } : { ...s, draws: s.draws + 1 }));
  };
  const vals = useMemo(() => (crystal || vL.on ? moveValues(b) : null), [b, crystal, vL.on]);

  // Dot's reply
  useEffect(() => {
    if (w || toMove(b) !== "o") return;
    const go = () => {
      const r = searchMove(b, { depth, alphaBeta: true, ordering: true });
      const wk = { mm: searchMove(b, { depth, alphaBeta: false }).nodes, ab: searchMove(b, { depth, alphaBeta: true }).nodes, abo: r.nodes };
      setWork(wk);
      setShown(reduced ? wk.mm : 0);
      const nb = play(b, r.move);
      setB(nb);
      const nw = winner(nb);
      tally(nw);
      announce(`Dot plays row ${Math.floor(r.move / 3) + 1}, column ${(r.move % 3) + 1} after examining ${wk.abo} positions.${nw === "o" ? " Dot wins." : nw === "draw" ? " Draw." : ""}`);
    };
    timer.current = setTimeout(go, reduced ? 0 : 420);
    return () => {
      if (timer.current) clearTimeout(timer.current);
    };
  }, [b, w, depth, reduced, announce]);

  // count-up animation of the work numbers (a little treat)
  useEffect(() => {
    if (!work || reduced || shown >= work.mm) return;
    const id = requestAnimationFrame(() => setShown((s) => Math.min(work.mm, s + Math.max(1, Math.ceil(work.mm / 24)))));
    return () => cancelAnimationFrame(id);
  }, [work, shown, reduced]);

  const click = (i: number) => {
    if (w || thinking || b[i] !== "." || toMove(b) !== "x") return;
    setHist((h) => [...h, b]);
    const nb = play(b, i);
    setB(nb);
    const nw = winner(nb);
    tally(nw);
    announce(`You play row ${Math.floor(i / 3) + 1}, column ${(i % 3) + 1}.${nw === "x" ? " You win!" : nw === "draw" ? " Draw." : ""}`);
  };
  const newGame = () => {
    setB(b0);
    setHist([]);
    setWork(null);
  };
  const undo = () => {
    if (!hist.length || thinking) return;
    setB(hist[hist.length - 1]);
    setHist((h) => h.slice(0, -1));
  };

  const line = w && w !== "draw" ? LINES.find(([p, q, r]) => b[p] === w && b[q] === w && b[r] === w) : null;
  const pose: DotPose = w === "o" ? "cheer" : w === "x" ? "oops" : thinking ? "think" : w === "draw" ? "idle" : "point";
  const say = w === "o" ? "Got you! Again?" : w === "x" ? "You beat me! I didn't look far enough…" : w === "draw" ? "A draw. Perfect play always ends like this." : thinking ? "Hmm… let me look ahead…" : b === "........." ? "You're X. Your move!" : "Your turn.";
  const on = task?.on ?? "wins";
  const tv: Record<string, number> = { ...score, games: score.wins + score.draws + score.losses, nodes: work ? work.abo : NaN, depth };
  const done = useTask(task, tv[on] ?? NaN);
  const S = 100;
  const vLabel = (v: number) => (v > 0 ? "win" : v < 0 ? "lose" : "draw");
  const max = work ? Math.max(1, work.mm) : 1;

  return (
    <Frame
      title={title ?? "Play Dot: it looks ahead with minimax"}
      desc={`Tic-tac-toe, you are X, Dot is O, look-ahead ${depth}. ${w ? (w === "draw" ? "Game drawn." : w === "x" ? "You won." : "Dot won.") : `${toMove(b) === "x" ? "Your" : "Dot's"} move.`} Score: you ${score.wins}, draws ${score.draws}, Dot ${score.losses}.`}
      controls={
        <>
          {depthSlider && (
            <span {...dL.props} className="contents">
              <Slider label="Dot looks ahead" value={depth} min={1} max={9} onChange={setDepth} format={(v) => `${v} move${v > 1 ? "s" : ""}`} color="var(--link-3)" />
            </span>
          )}
          <Button pressed={crystal} onClick={() => setCrystal((c) => !c)}>🔮 crystal ball</Button>
          <Button onClick={undo}>↶ undo</Button>
          <Button onClick={newGame}>new game</Button>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="grid items-start gap-4 sm:grid-cols-[minmax(0,18rem)_minmax(0,1fr)]">
        <div className="relative mx-auto w-full max-w-[18rem]">
          <div className="grid grid-cols-3 gap-1.5" role="group" aria-label="Board">
            {[...b].map((c, i) => {
              const v = vals?.[i];
              return (
                <button
                  key={i}
                  type="button"
                  onClick={() => click(i)}
                  aria-label={`Row ${Math.floor(i / 3) + 1}, column ${(i % 3) + 1}: ${c === "x" ? "X" : c === "o" ? "O" : v !== null && v !== undefined ? `empty, ${vLabel(v)} for you` : "empty"}`}
                  className="relative aspect-square rounded-xl border border-line bg-surface-2 hover:border-accent disabled:hover:border-line"
                  disabled={!!w || thinking || c !== "." || toMove(b) !== "x"}
                >
                  <svg viewBox={`0 0 ${S} ${S}`} className="absolute inset-0 h-full w-full" aria-hidden>
                    {c === "x" && <path {...xL.props} d="M28,28L72,72M72,28L28,72" stroke="var(--accent)" strokeWidth={xL.on ? 14 : 10} strokeLinecap="round" />}
                    {c === "o" && <circle {...oL.props} cx={50} cy={50} r={23} fill="none" stroke="var(--link-1)" strokeWidth={oL.on ? 14 : 10} />}
                    {c === "." && v !== null && v !== undefined && !w && (
                      <g {...vL.props}>
                        <circle cx={50} cy={50} r={20} fill={v > 0 ? "var(--ok)" : v < 0 ? "var(--bad)" : "var(--link-2)"} fillOpacity={vL.on ? 0.45 : 0.25} />
                        <text x={50} y={56} fontSize={18} textAnchor="middle" fill="var(--ink)">{vLabel(v)}</text>
                      </g>
                    )}
                  </svg>
                </button>
              );
            })}
          </div>
          {line && (
            <svg viewBox="0 0 300 300" className="pointer-events-none absolute inset-0 h-full w-full" aria-hidden>
              <path d={`M${(line[0] % 3) * 100 + 50},${Math.floor(line[0] / 3) * 100 + 50}L${(line[2] % 3) * 100 + 50},${Math.floor(line[2] / 3) * 100 + 50}`} stroke={w === "x" ? "var(--accent)" : "var(--link-1)"} strokeWidth={8} strokeLinecap="round" strokeOpacity={0.8} />
            </svg>
          )}
        </div>
        <div className="space-y-3">
          <div className="flex items-center gap-2">
            <svg viewBox="-20 -40 40 56" className="h-14 w-10 shrink-0" aria-hidden><DotFigure x={0} y={0} s={1} pose={pose} /></svg>
            <p className="text-sm" aria-live="off">{say}</p>
          </div>
          <p className="font-mono text-sm">
            <span style={{ color: "var(--accent)" }}>you {score.wins}</span> · <span className="text-muted">draws {score.draws}</span> · <span style={{ color: "var(--link-1)" }}>Dot {score.losses}</span>
          </p>
          {stats && (
            <div {...nL.props} className="space-y-1.5">
              <p className="text-xs text-muted">Positions Dot examined for its last move{work ? "" : " (play a move)"}:</p>
              {([["minimax: every branch", work?.mm], ["alpha-beta: skip hopeless branches", work?.ab], ["alpha-beta + good moves first", work?.abo]] as [string, number | undefined][]).map(([lab, n]) => (
                <div key={lab}>
                  <div className="flex justify-between gap-2 text-xs"><span>{lab}</span><span className="font-mono" style={{ color: "var(--link-4)" }}>{n === undefined ? "–" : Math.min(n, shown).toLocaleString("en-US")}</span></div>
                  <div className="h-2 rounded bg-surface-2"><div className="h-2 rounded" style={{ width: `${n === undefined ? 0 : (Math.min(n, shown) / max) * 100}%`, background: "var(--link-4)", opacity: nL.on ? 1 : 0.75 }} /></div>
                </div>
              ))}
              {work && work.abo > 0 && <p className="text-xs text-muted">Same answer, {fmt(work.mm / work.abo, 1)}× less work.</p>}
            </div>
          )}
        </div>
      </div>
    </Frame>
  );
}

export const demo: TicTacToeDuelProps = {};
