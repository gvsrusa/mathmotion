"use client";
// @visual view
// @height 760
import { useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { mctsBest, mctsCreate, mctsRootStats, mctsRun, play, toMove, winner, type MctsMode, type MctsTree } from "@/lib/ml/search";
import { Pills } from "../aiKit";
import { DotFigure } from "../classical/kit";

export type MCTSGrowthProps = {
  /** position to think about: 9 chars x/o/. or a preset — "block" (O must block), "win" (X can win), "empty" */
  board?: string;
  /** "uct" (random rollouts, default) or "puct" (AlphaZero-style priors + value guess); `modes` shows a switch */
  mode?: MctsMode;
  modes?: MctsMode[];
  /** exploration constant c (default 1.4 for UCT, 1.5 for PUCT) */
  c?: number;
  /** stop growing after this many playouts (default 2000) */
  budget?: number;
  /** playouts per second while growing (default 40) */
  speed?: number;
  /** play mode: you are X, Dot (O) thinks with MCTS for `budget` playouts, then moves (default false) */
  play?: boolean;
  seed?: number;
  title?: string;
  /**
   * Visual exercise. `on`: "iterations", "best" (square Dot would play now, 0–8), "share" (fraction of root visits
   * on `square`, or on the best move), "c", "nodes" (tree size), and in play mode "wins" / "draws" / "losses".
   */
  task?: TaskSpec & { on?: "iterations" | "best" | "share" | "c" | "nodes" | "wins" | "draws" | "losses"; square?: number };
};

const PRESETS: Record<string, string> = { block: "x..x...o.", win: "xo..x.o..", empty: "........." };
const RINGS = 5;

/**
 * MCTSGrowth — Monte Carlo tree search, live, on tic-tac-toe. Each playout walks down the tree picking the child
 * with the best score Q + exploration bonus (UCB1: c·√(ln N_parent / N); or AlphaZero's PUCT: c·P·√N_parent/(1+N)),
 * adds one new position, imagines the rest of the game with random moves (or, in PUCT mode, asks a hand-made
 * value guess), and backs the result up the path. The tree is drawn as a growing sunburst: rings are moves ahead,
 * slice width = visits N, colour = how good it looks for the player thinking (orange good, blue bad); the latest
 * playout is outlined. The board shows visit share and win rate per move; the small board replays the game Dot just
 * imagined. "+1 playout" spells out the four phases. Play mode: you play X and Dot thinks for `budget` playouts.
 * Break it: c = 0 on "block" — Dot exploits its first lucky guess and forgets to block. Links: "N" (1 blue,
 * visits), "Q" (5 accent, value), "c" (3 yellow, exploration), "P" (2 green, prior), "rollout" (4 pink, imagined game).
 */
export function MCTSGrowth({ board: b0 = "block", mode: m0 = "uct", modes, c: c0, budget: bud0 = 2000, speed: sp0 = 40, play: playMode = false, seed = 1, title, task }: MCTSGrowthProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const start = playMode ? "........." : PRESETS[b0] ?? b0;
  const [pos, setPos] = useState(start);
  const [mode, setMode] = useState<MctsMode>(m0);
  const [c, setC] = useState(c0 ?? (m0 === "puct" ? 1.5 : 1.4));
  const [budget, setBudget] = useState(bud0);
  const [speed, setSpeed] = useState(sp0);
  const [playing, setPlaying] = useState(false);
  const [, setVer] = useState(0);
  const [phase, setPhase] = useState(false);
  const [score, setScore] = useState({ wins: 0, draws: 0, losses: 0 });
  const [tree, setTree] = useState<MctsTree>(() => mctsCreate(start, { c: c0 ?? (m0 === "puct" ? 1.5 : 1.4), mode: m0, seed }));
  const acc = useRef(0);
  const NL = useLink("N");
  const QL = useLink("Q");
  const cL = useLink("c");
  const PL = useLink("P");
  const rL = useLink("rollout");
  const t = tree;
  const w = winner(pos);
  const dotTurn = playMode && !w && toMove(pos) === "o";

  const rebuild = (b = pos, cc = c, mm = mode) => {
    setTree(mctsCreate(b, { c: cc, mode: mm, seed }));
    acc.current = 0;
    setPhase(false);
    setVer((v) => v + 1);
  };
  const grow = (k: number) => {
    const n = Math.max(0, Math.min(k, budget - tree.iterations));
    if (n && !winner(tree.board[0])) mctsRun(tree, n);
    setVer((v) => v + 1);
    return tree.iterations >= budget;
  };

  const dotMoves = (tr: MctsTree = tree, from = pos) => {
    const m = mctsBest(tr);
    if (m < 0) return;
    const nb = play(from, m);
    const nw = winner(nb);
    announce(`Dot thought through ${tr.iterations} imagined games and plays row ${Math.floor(m / 3) + 1}, column ${(m % 3) + 1}.${nw === "o" ? " Dot wins." : nw === "draw" ? " Draw." : ""}`);
    if (nw) setScore((s) => (nw === "o" ? { ...s, losses: s.losses + 1 } : nw === "x" ? { ...s, wins: s.wins + 1 } : { ...s, draws: s.draws + 1 }));
    setPos(nb);
    rebuild(nb);
  };
  useRaf(playing || dotTurn, (dt) => {
    acc.current += dt * speed;
    const n = Math.floor(acc.current);
    if (!n) return;
    acc.current -= n;
    const full = grow(n);
    if (full) {
      setPlaying(false);
      if (dotTurn) dotMoves();
      else announce(`${tree.iterations} playouts. Dot would play square ${mctsBest(tree) + 1}.`);
    }
  });
  const human = (i: number) => {
    if (!playMode || w || pos[i] !== "." || toMove(pos) !== "x") return;
    const nb = play(pos, i);
    const nw = winner(nb);
    if (nw) setScore((s) => (nw === "x" ? { ...s, wins: s.wins + 1 } : { ...s, draws: s.draws + 1 }));
    setPos(nb);
    if (reduced && !nw) {
      // reduced motion: Dot thinks instantly
      const tr = mctsRun(mctsCreate(nb, { c, mode, seed }), budget);
      announce(`You play row ${Math.floor(i / 3) + 1}, column ${(i % 3) + 1}.`);
      return dotMoves(tr, nb);
    }
    rebuild(nb);
    announce(`You play row ${Math.floor(i / 3) + 1}, column ${(i % 3) + 1}.${nw === "x" ? " You win!" : nw === "draw" ? " Draw." : " Dot is imagining games…"}`);
  };

  const stats = mctsRootStats(t);
  const rootN = Math.max(1, t.N[0]);
  const best = mctsBest(t);
  const rootPlayer = toMove(t.board[0]);

  // ---- sunburst
  const R = 150;
  const r0 = 26;
  const rw = (R - r0) / RINGS;
  const arcs = (() => {
    const out: { id: number; d: number; a0: number; a1: number; v: number }[] = [];
    const rec = (n: number, a0: number, a1: number) => {
      let a = a0;
      const tot = Math.max(1, t.N[n]);
      const kids = t.kids[n].filter((k) => t.N[k] > 0).sort((x, y) => t.move[x] - t.move[y]);
      for (const k of kids) {
        const span = ((a1 - a0) * t.N[k]) / tot;
        if (span >= 0.012 && t.depth[k] <= RINGS) {
          const q = t.W[k] / t.N[k];
          out.push({ id: k, d: t.depth[k], a0: a, a1: a + span, v: t.depth[k] % 2 === 1 ? q : 1 - q });
          rec(k, a, a + span);
        }
        a += span;
      }
    };
    rec(0, -Math.PI / 2, (3 * Math.PI) / 2);
    return out;
  })();
  const onPath = new Set(t.last?.path ?? []);
  const sector = (d: number, a0: number, a1: number) => {
    const ri = r0 + (d - 1) * rw + 0.6;
    const ro = r0 + d * rw - 0.6;
    const big = a1 - a0 > Math.PI ? 1 : 0;
    const p = (r: number, a: number) => `${(r * Math.cos(a)).toFixed(2)},${(r * Math.sin(a)).toFixed(2)}`;
    if (a1 - a0 >= 2 * Math.PI - 1e-6) return `M${p(ro, a0)}A${ro},${ro} 0 1 1 ${p(ro, a0 + Math.PI)}A${ro},${ro} 0 1 1 ${p(ro, a0)}M${p(ri, a0)}A${ri},${ri} 0 1 0 ${p(ri, a0 + Math.PI)}A${ri},${ri} 0 1 0 ${p(ri, a0)}Z`;
    return `M${p(ri, a0)}L${p(ro, a0)}A${ro},${ro} 0 ${big} 1 ${p(ro, a1)}L${p(ri, a1)}A${ri},${ri} 0 ${big} 0 ${p(ri, a0)}Z`;
  };

  // ---- imagined game: moves down the selected path, then the rollout
  const imagined: { sq: number; who: "x" | "o" }[] = [];
  if (t.last) {
    let bb = t.board[0];
    const seq = [...t.last.path.slice(1).map((id) => t.move[id]), ...t.last.rollout];
    for (const m of seq) {
      imagined.push({ sq: m, who: toMove(bb) });
      bb = play(bb, m);
    }
  }
  const lastPhase = (() => {
    if (!t.last) return null;
    const depthSel = t.last.path.length - 1;
    const res = t.last.result;
    return mode === "uct"
      ? [
          `① Select: ${Math.max(0, depthSel - 1)} move${depthSel - 1 === 1 ? "" : "s"} down the tree, each time taking the best Q + bonus.`,
          `② Expand: add one new position${depthSel ? ` (square ${t.move[t.last.path[depthSel]] + 1})` : ""}.`,
          `③ Simulate: ${t.last.rollout.length} random move${t.last.rollout.length === 1 ? "" : "s"} to the end → ${res === 1 ? `${rootPlayer.toUpperCase()} wins` : res === 0 ? `${rootPlayer === "x" ? "O" : "X"} wins` : "draw"}.`,
          `④ Back up: every node on the path gets N + 1 and its share of the result.`,
        ]
      : [
          `① Select: ${depthSel} move${depthSel === 1 ? "" : "s"} down, by Q + c·P·√N/(1+N).`,
          `② Expand: add all children, each with a prior P from the hunch.`,
          `③ Evaluate: no rollout — the value guess says ${fmt(res * 100, 0)}% for ${rootPlayer.toUpperCase()}.`,
          `④ Back up the guess along the path.`,
        ];
  })();

  const shareOf = (sq: number) => (stats.find((s) => s.move === sq)?.N ?? 0) / rootN;
  const on = task?.on ?? "iterations";
  const tv: Record<string, number> = {
    iterations: t.iterations, best, share: shareOf(task?.square ?? best), c, nodes: t.board.length, ...score,
  };
  const done = useTask(task, tv[on] ?? NaN);
  const S = 100;
  const desc = `MCTS (${mode === "uct" ? "UCT, random rollouts" : "PUCT, priors and value guess"}) on a tic-tac-toe position, ${rootPlayer.toUpperCase()} to move, c ${fmt(c, 1)}: ${t.iterations} playouts, ${t.board.length} positions in the tree. ` + stats.slice().sort((a, b) => b.N - a.N).slice(0, 3).map((s) => `square ${s.move + 1}: ${s.N} visits, ${Number.isFinite(s.Q) ? Math.round(s.Q * 100) : 0}% wins`).join("; ") + ".";

  return (
    <Frame
      title={title ?? (playMode ? "Play Dot: it imagines games before it moves" : "Watch Dot imagine games: Monte Carlo tree search")}
      desc={desc}
      controls={
        <>
          {(modes?.length ?? 0) > 1 && <Pills label="Search" value={mode} options={modes!.map((m) => ({ v: m, label: m === "uct" ? "UCT: random games" : "AlphaZero-style: hunches" }))} onChange={(m) => { setMode(m); const nc = m === "puct" ? 1.5 : 1.4; setC(nc); rebuild(pos, nc, m); }} />}
          <span {...cL.props} className="contents">
            <Slider label="explore c" value={c} min={0} max={3} step={0.1} onChange={(v) => { setC(v); rebuild(pos, v); }} format={(v) => fmt(v, 1)} color="var(--link-3)" />
          </span>
          <Slider label={playMode ? "thinking time" : "budget"} value={budget} min={10} max={5000} step={10} onChange={setBudget} format={(v) => `${v}`} />
          <Slider label="speed" value={speed} min={2} max={2000} step={2} onChange={setSpeed} format={(v) => `${v}/s`} />
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mb-3 flex flex-wrap items-center gap-2">
        {!playMode && <PlayButton playing={playing} onToggle={() => { if (reduced) { grow(budget); return; } setPlaying((p) => !p); }} />}
        {!playMode && <Button onClick={() => { setPlaying(false); grow(1); setPhase(true); }}>+1 playout</Button>}
        {!playMode && <Button onClick={() => { setPlaying(false); grow(100); setPhase(false); }}>+100</Button>}
        {!playMode && <Button onClick={() => { setPlaying(false); rebuild(); }}>↺</Button>}
        {playMode && <Button onClick={() => { setPos(start); rebuild(start); }}>new game</Button>}
        <span className="font-mono text-xs text-muted">{t.iterations} playouts · {t.board.length} positions</span>
        {playMode && <span className="font-mono text-xs"><span style={{ color: "var(--accent)" }}>you {score.wins}</span> · draws {score.draws} · <span style={{ color: "var(--link-1)" }}>Dot {score.losses}</span></span>}
      </div>
      <div className="grid items-start gap-4 md:grid-cols-[minmax(0,15rem)_minmax(0,1fr)]">
        <div className="mx-auto w-full max-w-[15rem] space-y-2">
          <div className="relative grid grid-cols-3 gap-1" role="group" aria-label={playMode ? "Board: you are X" : "Board with Dot's visit counts"}>
            {[...t.board[0]].map((ch, i) => {
              const st = stats.find((s) => s.move === i);
              const share = st ? st.N / rootN : 0;
              const isBest = i === best && t.iterations > 0;
              return (
                <button
                  key={i}
                  type="button"
                  onClick={() => human(i)}
                  disabled={!playMode || !!w || ch !== "." || toMove(pos) !== "x"}
                  aria-label={`Row ${Math.floor(i / 3) + 1}, column ${(i % 3) + 1}: ${ch === "x" ? "X" : ch === "o" ? "O" : st ? `${st.N} visits, ${Math.round((st.Q || 0) * 100)}% wins` : "empty"}`}
                  className="relative aspect-square rounded-lg border bg-surface-2 enabled:hover:border-accent"
                  style={{ borderColor: isBest ? "var(--link-3)" : "var(--line)" }}
                >
                  <svg viewBox={`0 0 ${S} ${S}`} className="absolute inset-0 h-full w-full" aria-hidden>
                    {ch === "x" && <path d="M30,30L70,70M70,30L30,70" stroke="var(--accent)" strokeWidth={10} strokeLinecap="round" />}
                    {ch === "o" && <circle cx={50} cy={50} r={21} fill="none" stroke="var(--link-1)" strokeWidth={10} />}
                    {ch === "." && st && st.N > 0 && (
                      <g>
                        <circle {...NL.props} cx={50} cy={44} r={6 + 30 * Math.sqrt(share)} fill="var(--link-1)" fillOpacity={NL.on ? 0.6 : 0.35} />
                        <text x={50} y={49} fontSize={15} textAnchor="middle" fill="var(--ink)" className="font-mono">{st.N}</text>
                        <text {...QL.props} x={50} y={88} fontSize={14} textAnchor="middle" fill="var(--accent)" fontWeight={QL.on ? 700 : 400}>{Math.round(st.Q * 100)}%</text>
                        {mode === "puct" && <text {...PL.props} x={8} y={18} fontSize={12} fill="var(--link-2)">P{Math.round(st.P * 100)}</text>}
                      </g>
                    )}
                  </svg>
                </button>
              );
            })}
          </div>
          <p className="text-center text-xs text-muted">{w ? (w === "draw" ? "Draw." : w === "x" ? "X wins." : "O wins.") : <>blue disc = visits N · <span style={{ color: "var(--accent)" }}>% = wins for {rootPlayer.toUpperCase()}</span> · yellow = Dot&apos;s pick</>}</p>
          {imagined.length > 0 && (
            <div {...rL.props} className="flex items-center gap-2">
              <svg viewBox="0 0 90 90" className="w-20 shrink-0 rounded border border-line" aria-hidden>
                <path d="M30,4V86M60,4V86M4,30H86M4,60H86" stroke="var(--line)" />
                {[...t.board[0]].map((ch, i) => ch !== "." && <text key={i} x={(i % 3) * 30 + 15} y={Math.floor(i / 3) * 30 + 21} fontSize={18} textAnchor="middle" fill={ch === "x" ? "var(--accent)" : "var(--link-1)"}>{ch.toUpperCase()}</text>)}
                {imagined.map((m, j) => (
                  <g key={j} opacity={rL.on ? 1 : 0.75}>
                    <text x={(m.sq % 3) * 30 + 15} y={Math.floor(m.sq / 3) * 30 + 21} fontSize={16} textAnchor="middle" fill="var(--link-4)">{m.who.toUpperCase()}</text>
                    <text x={(m.sq % 3) * 30 + 26} y={Math.floor(m.sq / 3) * 30 + 10} fontSize={8} textAnchor="middle" fill="var(--muted)">{j + 1}</text>
                  </g>
                ))}
              </svg>
              <p className="text-xs" style={{ color: "var(--link-4)" }}>Dot&apos;s latest imagined game ({imagined.length} moves) → {t.last!.result === 1 ? `${rootPlayer.toUpperCase()} wins` : t.last!.result === 0 ? `${rootPlayer === "x" ? "O" : "X"} wins` : t.last!.result === 0.5 ? "draw" : `${fmt(t.last!.result * 100, 0)}% guess`}</p>
            </div>
          )}
        </div>
        <div className="min-w-0">
          <svg viewBox={`${-R - 4} ${-R - 4} ${2 * R + 8} ${2 * R + 8}`} className="mx-auto block w-full max-w-md" role="img" aria-label={`Search tree as a sunburst: ${arcs.length} visible positions up to ${RINGS} moves ahead; slice width is visits.`}>
            {Array.from({ length: RINGS }, (_, d) => <circle key={d} r={r0 + (d + 1) * rw} fill="none" stroke="var(--line)" strokeWidth={0.5} />)}
            {arcs.map((a) => (
              <path
                key={a.id}
                d={sector(a.d, a.a0, a.a1)}
                fill={a.v >= 0.5 ? "var(--accent)" : "var(--link-1)"}
                fillOpacity={0.18 + 0.75 * Math.abs(a.v - 0.5) * 2 * (QL.on ? 1 : 0.85)}
                stroke={onPath.has(a.id) ? "var(--ink)" : "var(--surface)"}
                strokeWidth={onPath.has(a.id) ? 1.8 : 0.6}
              />
            ))}
            <circle r={r0 - 1} fill="var(--surface-2)" stroke="var(--line)" />
            <g transform="translate(0 14)"><DotFigure x={0} y={0} s={0.62} pose={t.iterations ? "think" : "idle"} /></g>
          </svg>
          <p className="text-center text-xs text-muted">centre = now · each ring = one more move ahead · width = visits · <span style={{ color: "var(--accent)" }}>orange</span> good / <span style={{ color: "var(--link-1)" }}>blue</span> bad for {rootPlayer.toUpperCase()}</p>
          {phase && lastPhase && (
            <ol className="mt-2 space-y-0.5 text-xs">
              {lastPhase.map((l) => <li key={l}>{l}</li>)}
            </ol>
          )}
        </div>
      </div>
      {playMode && (
        <div className="mt-2 flex items-center gap-2 text-sm">
          <svg viewBox="-20 -40 40 56" className="h-12 w-9 shrink-0" aria-hidden><DotFigure x={0} y={0} s={1} pose={w === "o" ? "cheer" : w === "x" ? "oops" : dotTurn ? "think" : "point"} /></svg>
          <span>{w === "o" ? "I win! I imagined that ending." : w === "x" ? "You won! Give me more thinking time…" : w === "draw" ? "A draw!" : dotTurn ? `Imagining games… ${t.iterations}/${budget}` : pos === "........." ? "You're X. Make a move, then watch me think." : "Your move."}</span>
        </div>
      )}
    </Frame>
  );
}

export const demo: MCTSGrowthProps = { board: "block", modes: ["uct", "puct"] };
