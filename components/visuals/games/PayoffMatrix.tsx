"use client";
// @visual view
// @height 640
import { useId, useMemo, useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { Arrow } from "../multivar/common";
import { GAMES, bestColResponses, bestRowResponses, expectedPayoff, mixedNash, playIterated, pureNash, type Game, type Strategy } from "@/lib/math/games";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

type GameName = keyof typeof GAMES;
type Part = "matrix" | "mixed" | "iterated";
const STRATS: Strategy[] = ["always0", "always1", "titForTat", "grim", "random"];
const stratLabel = (g: Game, s: Strategy) =>
  ({ always0: `Always ${g.rows[0]}`, always1: `Always ${g.rows[1]}`, titForTat: "Tit for tat (copy their last move)", grim: `Grim (${g.rows[0]} until crossed)`, random: "Coin flip" })[s];

export type PayoffMatrixProps = {
  /** Starting game. */
  game?: GameName;
  /** Show the game picker buttons (default true). */
  picker?: boolean;
  /** Which parts to show: the matrix with best-response arrows, the mixed-strategy solver, iterated play. Default matrix + mixed. */
  parts?: Part[];
  /** Allow editing the eight payoffs. */
  editable?: boolean;
  /** Initial mixed strategies: p = P(Row plays the first row), q = P(Column plays the first column). */
  p?: number;
  q?: number;
  /** Iterated play: strategies and number of rounds. */
  rowStrategy?: Strategy;
  colStrategy?: Strategy;
  rounds?: number;
  /** Show the "Snap to mixed equilibrium" button (default true; hide it when a task asks for the crossing). */
  snap?: boolean;
  title?: string;
  /**
   * Visual exercise. `on`: "cell" (selected cell: 0 top-left, 1 top-right, 2 bottom-left, 3 bottom-right), "nash"
   * (number of pure equilibria of the current payoffs), "p" | "q", "gain" (Row's best gain from switching at (p, q): 0 at
   * the mixed equilibrium), "rowScore" | "colScore" (iterated totals).
   */
  task?: TaskSpec & { on?: "cell" | "nash" | "p" | "q" | "gain" | "rowScore" | "colScore" };
};

/**
 * PayoffMatrix — 2×2 games (prisoner's dilemma, chicken, matching pennies, stag hunt). Each cell shows (Row's payoff,
 * Column's payoff). Blue arrows show where Row would switch, green arrows where Column would switch; a cell with no
 * arrow leaving it is a pure Nash equilibrium (accent ring). Click a cell for an explanation. Mixed part: sliders
 * p, q and two charts of each player's payoff for each move against the other's mix — lines cross at the
 * equilibrium (button snaps to it). Iterated part: pick two strategies and watch the scores pile up.
 * Links: "row" (1 blue, Row's payoffs/arrows/p), "col" (2 green, Column's/q), "nash" (5 accent, equilibria).
 */
export function PayoffMatrix({
  game: g0 = "prisoners",
  picker = true,
  parts = ["matrix", "mixed"],
  editable = false,
  p: p0 = 0.5,
  q: q0 = 0.5,
  rowStrategy = "titForTat",
  colStrategy = "always1",
  rounds: n0 = 10,
  snap = true,
  title = "Payoff matrix",
  task,
}: PayoffMatrixProps) {
  const announce = useAnnounce();
  const [name, setName] = useState<GameName>(g0);
  const [game, setGame] = useState<Game>(GAMES[g0]);
  const [cell, setCell] = useState<number | null>(null);
  const [p, setP] = useState(p0);
  const [q, setQ] = useState(q0);
  const [sR, setSR] = useState<Strategy>(rowStrategy);
  const [sC, setSC] = useState<Strategy>(colStrategy);
  const [rounds, setRounds] = useState(n0);
  const [seed, setSeed] = useState(1);

  const nash = useMemo(() => pureNash(game), [game]);
  const mixed = useMemo(() => mixedNash(game), [game]);
  const iter = useMemo(() => playIterated(game, sR, sC, rounds, seed), [game, sR, sC, rounds, seed]);
  const [eRow, eCol] = expectedPayoff(game, p, q);
  // Row's gain from the best pure switch against q (0 when Row is indifferent / already best)
  const rowPure = [expectedPayoff(game, 1, q)[0], expectedPayoff(game, 0, q)[0]];
  const gain = Math.max(...rowPure) - eRow;

  const on = task?.on ?? "cell";
  const last = iter.scores[iter.scores.length - 1] ?? [0, 0];
  const tv: Record<string, number> = { cell: cell ?? NaN, nash: nash.length, p, q, gain, rowScore: last[0], colScore: last[1] };
  const done = useTask(task, tv[on] ?? NaN);

  const pick = (n: GameName) => {
    setName(n);
    setGame(GAMES[n]);
    setCell(null);
    const ne = pureNash(GAMES[n]);
    announce(`${GAMES[n].name}: ${ne.length ? `${ne.length} pure equilibri${ne.length > 1 ? "a" : "um"}` : "no pure equilibrium"}.`);
  };
  const setPay = (i: number, j: number, who: 0 | 1, v: number) => {
    const pay = game.payoff.map((r) => r.map((c) => [...c])) as Game["payoff"];
    pay[i][j][who] = v;
    setGame({ ...game, name: "Custom game", payoff: pay });
  };

  const desc =
    `${game.name}. Rows: ${game.rows.join(" / ")}; columns: ${game.cols.join(" / ")}. Payoffs (Row, Column): ` +
    [0, 1].flatMap((i) => [0, 1].map((j) => `${game.rows[i]}–${game.cols[j]} (${game.payoff[i][j].join(", ")})`)).join("; ") +
    `. Pure Nash equilibria: ${nash.length ? nash.map(([i, j]) => `${game.rows[i]}–${game.cols[j]}`).join(", ") : "none"}.` +
    (mixed && snap ? ` Mixed equilibrium p = ${fmt(mixed.p, 3)}, q = ${fmt(mixed.q, 3)}.` : "");

  return (
    <Frame title={title} desc={desc}>
      <TaskBanner task={task} done={done} />
      {picker && (
        <div className="mb-3 flex flex-wrap gap-2" role="group" aria-label="Game">
          {(Object.keys(GAMES) as GameName[]).map((n) => (
            <Button key={n} pressed={name === n && game.name !== "Custom game"} onClick={() => pick(n)}>
              {GAMES[n].name}
            </Button>
          ))}
        </div>
      )}
      {parts.includes("matrix") && <Matrix game={game} nash={nash} cell={cell} onCell={(c) => { setCell(c); announce(explain(game, c)); }} />}
      {parts.includes("matrix") && cell !== null && <p className="mt-1 text-sm" aria-live="polite">{explain(game, cell)}</p>}
      {editable && <Editor game={game} onChange={setPay} />}
      {parts.includes("mixed") && (
        <div className="mt-4">
          <div className="grid gap-3 sm:grid-cols-2">
            <MixChart game={game} who="row" other={q} mine={p} />
            <MixChart game={game} who="col" other={p} mine={q} />
          </div>
          <div className="mt-2 grid items-center gap-x-5 gap-y-3 sm:grid-cols-2">
            <Slider label={`p = P(Row: ${game.rows[0]})`} value={p} min={0} max={1} step={0.01} onChange={setP} format={(v) => fmt(v)} color="var(--link-1)" />
            <Slider label={`q = P(Col: ${game.cols[0]})`} value={q} min={0} max={1} step={0.01} onChange={setQ} format={(v) => fmt(v)} color="var(--link-2)" />
            {snap && (
            <div>
            <Button
              onClick={() => {
                if (!mixed) return announce("This game has no fully mixed equilibrium.");
                setP(+mixed.p.toFixed(4));
                setQ(+mixed.q.toFixed(4));
                announce(`Mixed equilibrium: p = ${fmt(mixed.p, 3)}, q = ${fmt(mixed.q, 3)}.`);
              }}
            >
              Snap to mixed equilibrium
            </Button>
            </div>
            )}
          </div>
          <p className="mt-2 text-sm">
            Expected payoffs: <span style={{ color: "var(--link-1)" }}>Row {fmt(eRow, 3)}</span>, <span style={{ color: "var(--link-2)" }}>Column {fmt(eCol, 3)}</span>.{" "}
            {!snap ? null : mixed ? (
              <span className="text-muted">Mixed equilibrium at p = {fmt(mixed.p, 3)}, q = {fmt(mixed.q, 3)}.</span>
            ) : (
              <span className="text-muted">No fully mixed equilibrium in this game.</span>
            )}
          </p>
        </div>
      )}
      {parts.includes("iterated") && (
        <Iterated game={game} iter={iter} sR={sR} sC={sC} setSR={setSR} setSC={setSC} rounds={rounds} setRounds={setRounds} reseed={() => setSeed((s) => s + 1)} />
      )}
    </Frame>
  );
}

function explain(g: Game, c: number) {
  const i = Math.floor(c / 2);
  const j = c % 2;
  const rowOK = bestRowResponses(g, j).includes(i);
  const colOK = bestColResponses(g, i).includes(j);
  const here = `${g.rows[i]} / ${g.cols[j]} pays (${g.payoff[i][j].join(", ")}).`;
  if (rowOK && colOK) return `${here} Neither player gains by switching alone: a Nash equilibrium.`;
  const parts: string[] = [];
  if (!rowOK) parts.push(`Row would switch to ${g.rows[1 - i]} and get ${g.payoff[1 - i][j][0]} instead of ${g.payoff[i][j][0]}`);
  if (!colOK) parts.push(`Column would switch to ${g.cols[1 - j]} and get ${g.payoff[i][1 - j][1]} instead of ${g.payoff[i][j][1]}`);
  return `${here} ${parts.join("; ")}. Not an equilibrium.`;
}

const MW = 360;
const MH = 250;
const X0 = 100;
const Y0 = 46;
const CW = 125;
const CH = 92;

function Matrix({ game: g, nash, cell, onCell }: { game: Game; nash: [number, number][]; cell: number | null; onCell: (c: number) => void }) {
  const rL = useLink("row");
  const cL = useLink("col");
  const nL = useLink("nash");
  const isNash = (i: number, j: number) => nash.some(([a, b]) => a === i && b === j);
  const cx = (j: number) => X0 + j * CW;
  const cy = (i: number) => Y0 + i * CH;
  const arrows: React.ReactNode[] = [];
  for (const j of [0, 1]) {
    const br = bestRowResponses(g, j);
    if (br.length === 1) {
      const to = br[0];
      const x = cx(j) + 13;
      arrows.push(<Arrow key={`r${j}`} x1={x} y1={cy(1 - to) + CH / 2} x2={x} y2={cy(to) + CH / 2} color="var(--link-1)" width={rL.on ? 4 : 2.5} />);
    }
  }
  for (const i of [0, 1]) {
    const bc = bestColResponses(g, i);
    if (bc.length === 1) {
      const to = bc[0];
      const y = cy(i) + CH - 14;
      arrows.push(<Arrow key={`c${i}`} x1={cx(1 - to) + CW / 2} y1={y} x2={cx(to) + CW / 2} y2={y} color="var(--link-2)" width={cL.on ? 4 : 2.5} />);
    }
  }
  return (
    <svg viewBox={`0 0 ${MW} ${MH}`} className="mx-auto w-full max-w-lg" role="group" aria-label={`${g.name} payoff matrix. Select a cell to test it.`}>
      <text x={X0 + CW} y={14} textAnchor="middle" fontSize={14} fill="var(--link-2)" {...cL.props}>
        Column player
      </text>
      <text x={14} y={Y0 + CH} textAnchor="middle" fontSize={14} fill="var(--link-1)" transform={`rotate(-90 14 ${Y0 + CH})`} {...rL.props}>
        Row player
      </text>
      {[0, 1].map((j) => (
        <text key={j} x={cx(j) + CW / 2} y={Y0 - 10} textAnchor="middle" fontSize={15} fill="var(--link-2)">
          {g.cols[j]}
        </text>
      ))}
      {[0, 1].map((i) => (
        <text key={i} x={X0 - 8} y={cy(i) + CH / 2 + 4} textAnchor="end" fontSize={15} fill="var(--link-1)">
          {g.rows[i]}
        </text>
      ))}
      {[0, 1].flatMap((i) =>
        [0, 1].map((j) => {
          const c = 2 * i + j;
          const ne = isNash(i, j);
          return (
            <g
              key={c}
              role="button"
              tabIndex={0}
              aria-pressed={cell === c}
              aria-label={`${fmt(g.payoff[i][j][0])}, ${fmt(g.payoff[i][j][1])}${ne ? " ★ Nash" : ""}: Row plays ${g.rows[i]} and gets ${fmt(g.payoff[i][j][0])}, Column plays ${g.cols[j]} and gets ${fmt(g.payoff[i][j][1])}`}
              onClick={() => onCell(c)}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  onCell(c);
                }
              }}
              className="cursor-pointer outline-none [&:focus-visible>rect]:stroke-[var(--accent)]"
              {...(ne ? nL.props : {})}
            >
              <rect x={cx(j) + 2} y={cy(i) + 2} width={CW - 4} height={CH - 4} rx={10} fill={cell === c ? "var(--surface-2)" : "var(--surface)"} stroke={ne ? "var(--link-5)" : "var(--line)"} strokeWidth={ne ? (nL.on ? 5 : 3) : 1.5} />
              <text x={cx(j) + CW / 2 + 8} y={cy(i) + CH / 2 + 2} textAnchor="middle" fontSize={21} fontFamily="var(--font-mono, monospace)">
                <tspan fill="var(--link-1)">{fmt(g.payoff[i][j][0])}</tspan>
                <tspan fill="var(--muted)">, </tspan>
                <tspan fill="var(--link-2)">{fmt(g.payoff[i][j][1])}</tspan>
              </text>
              {ne && (
                <text x={cx(j) + CW - 12} y={cy(i) + 22} textAnchor="end" fontSize={13} fill="var(--link-5)">
                  ★ Nash
                </text>
              )}
            </g>
          );
        }),
      )}
      <g pointerEvents="none">{arrows}</g>
    </svg>
  );
}

function Editor({ game: g, onChange }: { game: Game; onChange: (i: number, j: number, who: 0 | 1, v: number) => void }) {
  const id = useId();
  return (
    <fieldset className="mt-3 rounded-xl border border-line p-2">
      <legend className="px-1 text-sm text-muted">Edit payoffs (Row, Column)</legend>
      <div className="grid grid-cols-2 gap-2">
        {[0, 1].flatMap((i) =>
          [0, 1].map((j) => (
            <div key={`${i}${j}`} className="flex flex-wrap items-center gap-1 text-sm">
              <span className="w-full truncate text-xs text-muted">
                {g.rows[i]} / {g.cols[j]}
              </span>
              {([0, 1] as const).map((who) => (
                <label key={who} htmlFor={`${id}-${i}${j}${who}`} className="flex items-center gap-1">
                  <span className="sr-only">{`${who === 0 ? "Row" : "Column"} payoff at ${g.rows[i]} / ${g.cols[j]}`}</span>
                  <input
                    id={`${id}-${i}${j}${who}`}
                    type="number"
                    step={1}
                    value={g.payoff[i][j][who]}
                    onChange={(e) => Number.isFinite(e.target.valueAsNumber) && onChange(i, j, who, e.target.valueAsNumber)}
                    className="w-14 rounded border border-line bg-surface px-1 py-0.5 font-mono"
                    style={{ color: who === 0 ? "var(--link-1)" : "var(--link-2)" }}
                  />
                </label>
              ))}
            </div>
          )),
        )}
      </div>
    </fieldset>
  );
}

/** Payoff of each pure move for one player, as a function of the other player's mix. */
function MixChart({ game: g, who, other, mine }: { game: Game; who: "row" | "col"; other: number; mine: number }) {
  const l = useLink(who);
  const W = 260;
  const H = 150;
  const P = 26;
  // payoff of move m when the other player plays their first move with probability t
  const pay = (m: number, t: number) => (who === "row" ? expectedPayoff(g, m === 0 ? 1 : 0, t)[0] : expectedPayoff(g, t, m === 0 ? 1 : 0)[1]);
  const vals = [0, 1].flatMap((m) => [pay(m, 0), pay(m, 1)]);
  let lo = Math.min(...vals);
  let hi = Math.max(...vals);
  if (hi - lo < 1e-9) {
    lo -= 1;
    hi += 1;
  }
  const X = (t: number) => P + t * (W - P - 10);
  const Y = (v: number) => 10 + ((hi - v) / (hi - lo)) * (H - P - 14);
  const names = who === "row" ? g.rows : g.cols;
  const color = who === "row" ? "var(--link-1)" : "var(--link-2)";
  const otherSym = who === "row" ? "q" : "p";
  const mixVal = pay(0, other) * mine + pay(1, other) * (1 - mine);
  return (
    <div className="min-w-0">
    <p className="text-sm" style={{ color }}>
      {who === "row" ? "Row" : "Column"}&apos;s payoff for each move
    </p>
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={`${who === "row" ? "Row" : "Column"}'s payoff for each move against ${otherSym}: ${names[0]} ${fmt(pay(0, other), 2)}, ${names[1]} ${fmt(pay(1, other), 2)}`} {...l.props}>
      <text x={W / 2} y={H - 2} textAnchor="middle" fontSize={11} fill="var(--muted)">
        {otherSym} = P({who === "row" ? `Column plays ${g.cols[0]}` : `Row plays ${g.rows[0]}`}) →
      </text>
      <line x1={P} x2={W - 10} y1={Y(Math.max(lo, Math.min(hi, 0)))} y2={Y(Math.max(lo, Math.min(hi, 0)))} stroke="var(--line)" />
      {[0, 1].map((m) => (
        <g key={m}>
          <line x1={X(0)} y1={Y(pay(m, 0))} x2={X(1)} y2={Y(pay(m, 1))} stroke={color} strokeWidth={l.on ? 4 : 2.5} strokeDasharray={m === 1 ? "6 4" : undefined} />
          <text x={X(m === 0 ? 1 : 0) + (m === 0 ? -2 : 2)} y={Y(pay(m, m === 0 ? 1 : 0)) < 24 ? Y(pay(m, m === 0 ? 1 : 0)) + 16 : Y(pay(m, m === 0 ? 1 : 0)) - 6} textAnchor={m === 0 ? "end" : "start"} fontSize={11} fill={color}>
            {names[m]}
          </text>
        </g>
      ))}
      <line x1={X(other)} x2={X(other)} y1={6} y2={H - P + 2} stroke="var(--muted)" strokeDasharray="2 3" />
      <circle cx={X(other)} cy={Y(mixVal)} r={4.5} fill="var(--link-5)" />
    </svg>
    </div>
  );
}

function Iterated({
  game: g,
  iter,
  sR,
  sC,
  setSR,
  setSC,
  rounds,
  setRounds,
  reseed,
}: {
  game: Game;
  iter: ReturnType<typeof playIterated>;
  sR: Strategy;
  sC: Strategy;
  setSR: (s: Strategy) => void;
  setSC: (s: Strategy) => void;
  rounds: number;
  setRounds: (n: number) => void;
  reseed: () => void;
}) {
  const id = useId();
  const last = iter.scores[iter.scores.length - 1] ?? [0, 0];
  const cw = Math.min(14, 300 / Math.max(1, rounds));
  const W = rounds * cw + 60;
  return (
    <div className="mt-4 rounded-xl border border-line p-3">
      <p className="mb-2 text-sm font-semibold">Play it again and again</p>
      <div className="flex flex-wrap items-center gap-x-5 gap-y-3">
        <label htmlFor={`${id}-r`} className="flex items-center gap-2 text-sm">
          <span style={{ color: "var(--link-1)" }}>Row</span>
          <select id={`${id}-r`} value={sR} onChange={(e) => setSR(e.target.value as Strategy)} className="rounded border border-line bg-surface px-2 py-1">
            {STRATS.map((s) => (
              <option key={s} value={s}>
                {stratLabel(g, s)}
              </option>
            ))}
          </select>
        </label>
        <label htmlFor={`${id}-c`} className="flex items-center gap-2 text-sm">
          <span style={{ color: "var(--link-2)" }}>Column</span>
          <select id={`${id}-c`} value={sC} onChange={(e) => setSC(e.target.value as Strategy)} className="rounded border border-line bg-surface px-2 py-1">
            {STRATS.map((s) => (
              <option key={s} value={s}>
                {stratLabel(g, s)}
              </option>
            ))}
          </select>
        </label>
        <Slider label="rounds" value={rounds} min={1} max={50} onChange={setRounds} />
        {(sR === "random" || sC === "random") && <Button onClick={reseed}>New coin flips</Button>}
      </div>
      <div className="mt-2 overflow-x-auto" tabIndex={0} role="group" aria-label="Moves in each round">
        <svg viewBox={`0 0 ${W} 44`} style={{ width: `${W}px`, maxWidth: "100%" }} role="img" aria-label={`Row moves: ${iter.row.map((m) => g.rows[m]).join(", ")}. Column moves: ${iter.col.map((m) => g.cols[m]).join(", ")}.`}>
          <text x={0} y={16} fontSize={11} fill="var(--link-1)">Row</text>
          <text x={0} y={37} fontSize={11} fill="var(--link-2)">Col</text>
          {iter.row.map((m, k) => (
            <rect key={`r${k}`} x={56 + k * cw} y={5} width={cw - 2} height={14} rx={2} fill={m === 0 ? "var(--link-1)" : "var(--surface-2)"} stroke="var(--link-1)" />
          ))}
          {iter.col.map((m, k) => (
            <rect key={`c${k}`} x={56 + k * cw} y={26} width={cw - 2} height={14} rx={2} fill={m === 0 ? "var(--link-2)" : "var(--surface-2)"} stroke="var(--link-2)" />
          ))}
        </svg>
      </div>
      <p className="mt-1 text-sm">
        Filled = {g.rows[0]}, hollow = {g.rows[1]}. Totals after {rounds} round{rounds > 1 ? "s" : ""}: <span style={{ color: "var(--link-1)" }}>Row {last[0]}</span>,{" "}
        <span style={{ color: "var(--link-2)" }}>Column {last[1]}</span>.
      </p>
    </div>
  );
}

export const demo: PayoffMatrixProps = { game: "prisoners", parts: ["matrix", "mixed", "iterated"] };
