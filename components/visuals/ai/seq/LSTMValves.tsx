"use client";
// @visual view
// @height 700
// An LSTM cell (Hochreiter & Schmidhuber 1997, forget gate: Gers et al. 2000) drawn as a water
// tank with three valves, hand-wired to count bees; compare a GRU (Cho et al. 2014) and a plain RNN.
import { useEffect, useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { Pills } from "../aiKit";
import { DotSprite } from "../prob/parts";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { BEE_TOKENS, runBeeCell, trueBeeCounts, type BeeToken, type CellKind } from "@/lib/ml/seq";

const ICON: Record<BeeToken, string> = { bee: "🐝", flower: "🌸", tree: "🌳", night: "🌙", ask: "❓" };
const SAY: Record<BeeToken, string> = { bee: "a bee", flower: "a flower", tree: "a tree", night: "night time", ask: "how many bees?" };
const PRESETS: { label: string; toks: BeeToken[] }[] = [
  { label: "busy garden", toks: ["bee", "flower", "bee", "bee", "tree", "bee", "flower", "bee", "ask", "night", "bee", "ask"] },
  { label: "bee swarm", toks: ["bee", "bee", "bee", "bee", "bee", "bee", "bee", "bee", "ask"] },
  { label: "long wait", toks: ["bee", "bee", "bee", "flower", "tree", "flower", "tree", "flower", "tree", "flower", "tree", "ask"] },
];
const MAX = 16;
const CAP = 10;

export type LSTMValvesProps = {
  /** The story: tokens from bee, flower, tree, night, ask (default "busy garden"). */
  tokens?: BeeToken[];
  /** "lstm" (default), "gru" or "rnn". */
  cell?: CellKind;
  /** Which cell buttons to offer (default all three). */
  cells?: CellKind[];
  /** Added to every forget-gate logit (LSTM): negative = a leaky tank (default 0). */
  leak?: number;
  /** Start at the end of the story (default false: step from the start). */
  revealed?: boolean;
  title?: string;
  /**
   * on: "answer" = Dot's last answer; "correct" = 1 when every ❓ is answered right; "wrong" = number of wrong
   * answers; "leak"; "bees" = bees in the story; "steps" = tokens read so far.
   */
  task?: TaskSpec & { on?: "answer" | "correct" | "wrong" | "leak" | "bees" | "steps" };
};

/**
 * LSTMValves — Dot counts bees with one memory cell, drawn as a water tank. Each word of the story
 * sets three valves: the input valve (i, green) lets a cup of water in when a bee flies past; the
 * keep valve (forget gate f, blue) holds the water — at night it opens the drain and the tank
 * empties; the output valve (o, orange) only opens when someone asks "how many bees?". Because f
 * stays at 1, the water level is copied unchanged from step to step (the "constant error
 * carousel"), so the count is exact however long the wait. Switch to GRU or plain RNN: their memory
 * is squashed into −1…1 each write, so after a few bees they can no longer tell 4 from 6. The leak
 * slider lowers f and the tank drips. Links: "f" (1 blue), "i" (2 green), "o" (5 accent),
 * "c" (3 yellow, the tank), "g" (4 pink, the new water).
 */
export function LSTMValves({ tokens: t0 = PRESETS[0].toks, cell: c0 = "lstm", cells = ["lstm", "gru", "rnn"], leak: l0 = 0, revealed = false, title = "Dot's memory tank: count the bees", task }: LSTMValvesProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const [toks, setToks] = useState<BeeToken[]>(t0.slice(0, MAX));
  const [cell, setCell] = useState<CellKind>(c0);
  const [leak, setLeak] = useState(l0);
  const [step, setStep] = useState(revealed ? t0.length : 0); // tokens read
  const [playing, setPlaying] = useState(false);
  const [acc, setAcc] = useState(0);
  const lF = useLink("f"), lI = useLink("i"), lO = useLink("o"), lC = useLink("c"), lG = useLink("g");

  const run = useMemo(() => runBeeCell(cell, toks, leak), [cell, toks, leak]);
  const truth = useMemo(() => trueBeeCounts(toks), [toks]);
  const T = toks.length;
  const k = reduced ? T : Math.min(step, T);
  useEffect(() => {
    if (step > T) setStep(T); // eslint-disable-line react-hooks/set-state-in-effect
  }, [T, step]);

  useRaf(playing, (dt) => {
    const a = acc + dt;
    if (a < 0.9) return setAcc(a);
    setAcc(0);
    if (k >= T) return setPlaying(false);
    setStep(k + 1);
  });

  const cur = k > 0 ? run[k - 1] : null;
  const asks = run.map((s, t) => ({ s, t })).filter((x) => x.s.token === "ask" && x.t < k);
  const wrong = asks.filter((x) => x.s.answer !== truth[x.t]).length;
  const lastAsk = asks[asks.length - 1];
  const bees = toks.filter((t) => t === "bee").length;
  const value =
    task?.on === "answer" ? (lastAsk ? lastAsk.s.answer : NaN) : task?.on === "wrong" ? (k >= T ? wrong : NaN) : task?.on === "leak" ? leak : task?.on === "bees" ? bees : task?.on === "steps" ? k : k >= T && asks.length ? (wrong === 0 ? 1 : 0) : NaN;
  const done = useTask(task, value);

  useEffect(() => {
    if (!cur || playing) return;
    announce(`Read ${SAY[cur.token]}. ${cell === "lstm" ? `Tank holds ${fmt(cur.c, 1)} cups.` : `Memory ${fmt(cur.h, 2)}.`}${cur.token === "ask" ? ` Dot says ${cur.answer}, true answer ${truth[k - 1]}.` : ""}`);
  }, [k]); // eslint-disable-line react-hooks/exhaustive-deps

  const edit = (next: BeeToken[]) => { setToks(next.slice(0, MAX)); setStep(next.length); };

  // ---- drawing
  const W = 400, TY = 8, TW = (W - 8) / Math.max(T, 10);
  const tank = { x: 150, y: 96, w: 100, h: 150 };
  const level = cur ? (cell === "lstm" ? Math.max(0, cur.c) / CAP : Math.max(0, cur.h)) : 0;
  const waterH = Math.min(1, level) * tank.h;
  // valve openness: input = i (gru: update z), keep = f (drain open = 1 − f), output = o (gru: reset r)
  const vIn = cur ? cur.i : 0, vKeep = cur ? cur.f : 1, vOut = cell === "lstm" ? (cur ? cur.o : 0) : cur?.token === "ask" ? 1 : 0;
  const names = cell === "lstm" ? { i: "input gate i", f: "keep (forget gate) f", o: "output gate o" } : cell === "gru" ? { i: "update gate z", f: "keep 1 − z", o: "read out" } : { i: "input", f: "keep weight w", o: "read out" };
  // a pipe valve: the handle lies along the pipe when open and across it when shut
  const valve = (x: number, y: number, open: number, color: string, on: boolean, pipeVertical: boolean) => (
    <g transform={`translate(${x} ${y})`}>
      <circle r={13} fill="var(--surface)" stroke={color} strokeWidth={on ? 4 : 2.5} />
      <g style={{ transform: `rotate(${pipeVertical ? open * 90 : (1 - open) * 90}deg)`, transition: reduced ? undefined : "transform 450ms" }}>
        <rect x={-11} y={-2.5} width={22} height={5} rx={2} fill={color} />
      </g>
    </g>
  );
  const flowing = (open: number) => open > 0.5;

  return (
    <Frame
      title={title}
      desc={`${cell.toUpperCase()} cell. Story: ${toks.map((t) => SAY[t]).join(", ")}. Read ${k} of ${T}. ${asks.length ? `Answers: ${asks.map((a) => `${a.s.answer} (true ${truth[a.t]})`).join(", ")}.` : ""}`}
      controls={
        <>
          <PlayButton playing={playing} onToggle={() => { if (!playing && k >= T) setStep(0); setPlaying(!playing); }} />
          <Button onClick={() => { setPlaying(false); setStep(Math.min(T, k + 1)); }}>step ▸</Button>
          <Button onClick={() => { setPlaying(false); setStep(0); }}>⟲ start</Button>
          <Pills label="memory cell" value={cell} options={cells.map((c) => ({ v: c, label: c === "rnn" ? "plain RNN" : c.toUpperCase() }))} onChange={(c) => { setCell(c); announce(`${c.toUpperCase()} cell.`); }} />
          <div className="flex flex-wrap gap-1.5" role="group" aria-label="Add to the story">
            {BEE_TOKENS.map((t) => (
              <Button key={t} onClick={() => T < MAX && edit([...toks, t])}>+ {ICON[t]}<span className="sr-only"> {SAY[t]}</span></Button>
            ))}
            <Button onClick={() => T > 1 && edit(toks.slice(0, -1))}>⌫</Button>
          </div>
          <div className="flex flex-wrap gap-1.5" role="group" aria-label="Example stories">
            {PRESETS.map((p) => <Button key={p.label} onClick={() => { edit(p.toks); setStep(0); }}>{p.label}</Button>)}
          </div>
          {cell === "lstm" && (
            <span {...lF.props} className="contents">
              <Slider label="leak (forget bias)" value={leak} min={-12} max={0} step={0.5} color="var(--link-1)" format={(v) => fmt(v, 1)} onChange={setLeak} />
            </span>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox={`0 0 ${W} 300`} className="mx-auto w-full max-w-2xl" role="img" aria-label={`Tape of story words, and a tank with three valves. ${cur ? `Now reading ${SAY[cur.token]}.` : "Not started."}`}>
        {/* tape */}
        {toks.map((t, j) => (
          <g key={j} opacity={j < k ? 1 : 0.45}>
            <rect x={4 + j * TW + 1} y={TY} width={TW - 2} height={34} rx={6} fill={j === k - 1 ? "color-mix(in srgb, var(--accent) 30%, var(--surface))" : "var(--surface)"} stroke={j === k - 1 ? "var(--accent)" : "var(--line)"} strokeWidth={j === k - 1 ? 2 : 1} />
            <text x={4 + j * TW + TW / 2} y={TY + 23} fontSize={Math.min(18, TW * 0.7)} textAnchor="middle">{ICON[t]}</text>
            <text x={4 + j * TW + TW / 2} y={TY + 48} fontSize={9.5} textAnchor="middle" fill="var(--muted)">{truth[j]}</text>
          </g>
        ))}
        <text x={4} y={TY + 62} fontSize={10} fill="var(--muted)">true count ↑</text>

        {/* input pipe from the top-left */}
        <g {...lI.props}>
          <path d={`M40,96 H120 V${tank.y + 18} H${tank.x}`} fill="none" stroke="var(--link-2)" strokeOpacity={0.35} strokeWidth={12} strokeLinejoin="round" />
          {flowing(vIn) && cur?.token === "bee" && !reduced && (
            <circle cx={tank.x - 8} cy={tank.y + 18} r={5} fill="var(--link-4)" {...lG.props}>
              <animate attributeName="cx" from="40" to={tank.x} dur="0.6s" fill="freeze" />
            </circle>
          )}
          {valve(85, 96, vIn, "var(--link-2)", lI.on, false)}
          <text x={14} y={128} fontSize={13.5} fill="var(--link-2)">{names.i} = {fmt(vIn)}</text>
          {cur?.token === "bee" && <text x={14} y={144} fontSize={11} fill="var(--link-4)">+{fmt(cur.g, 2)} {cell === "lstm" ? "cup" : "(new value)"}</text>}
        </g>

        {/* tank */}
        <g {...lC.props}>
          <rect x={tank.x} y={tank.y} width={tank.w} height={tank.h} rx={6} fill="var(--surface)" stroke="var(--link-3)" strokeWidth={lC.on ? 4 : 2.5} />
          <rect x={tank.x + 3} y={tank.y + tank.h - waterH} width={tank.w - 6} height={Math.max(0, waterH - 3)} rx={4} fill="color-mix(in srgb, var(--link-1) 55%, var(--surface))" style={{ transition: reduced ? undefined : "y 500ms, height 500ms" }} />
          {cell === "lstm"
            ? Array.from({ length: CAP + 1 }, (_, n) => (
                <g key={n}>
                  <line x1={tank.x + tank.w} x2={tank.x + tank.w + 6} y1={tank.y + tank.h - (n / CAP) * tank.h} y2={tank.y + tank.h - (n / CAP) * tank.h} stroke="var(--muted)" />
                  {n % 2 === 0 && <text x={tank.x + tank.w + 9} y={tank.y + tank.h - (n / CAP) * tank.h + 4} fontSize={10} fill="var(--muted)">{n}</text>}
                </g>
              ))
            : (
              <>
                <line x1={tank.x - 4} x2={tank.x + tank.w + 4} y1={tank.y} y2={tank.y} stroke="var(--bad)" strokeWidth={3} />
                <text x={tank.x + tank.w + 8} y={tank.y + 8} fontSize={10} fill="var(--bad)">lid = 1</text>
                <text x={tank.x + tank.w + 8} y={tank.y + 20} fontSize={10} fill="var(--bad)">(squashed)</text>
              </>
            )}
          <text x={tank.x + tank.w / 2} y={tank.y + tank.h / 2 + 6} fontSize={20} fontWeight={700} textAnchor="middle" fill="var(--ink)" paintOrder="stroke" stroke="var(--surface)" strokeWidth={4}>
            {cur ? fmt(cell === "lstm" ? cur.c : cur.h, cell === "lstm" ? 1 : 2) : "0"}
          </text>
          <text x={tank.x + tank.w / 2} y={tank.y - 6} fontSize={11} textAnchor="middle" fill="var(--link-3)">{cell === "lstm" ? "memory cell c" : "memory h"}</text>
        </g>

        {/* drain (forget) */}
        <g {...lF.props}>
          <path d={`M${tank.x + tank.w / 2},${tank.y + tank.h} V${tank.y + tank.h + 40} H${tank.x - 30}`} fill="none" stroke="var(--link-1)" strokeOpacity={0.35} strokeWidth={12} strokeLinejoin="round" />
          {valve(tank.x + tank.w / 2, tank.y + tank.h + 22, 1 - vKeep, "var(--link-1)", lF.on, true)}
          <text x={8} y={tank.y + tank.h + 30} fontSize={13.5} fill="var(--link-1)">{names.f} = {fmt(vKeep)}</text>
          {cur && vKeep < 0.5 && <text x={8} y={tank.y + tank.h + 46} fontSize={11} fill="var(--link-1)">drain open: forget!</text>}
        </g>

        {/* output */}
        <g {...lO.props}>
          <path d={`M${tank.x + tank.w},${tank.y + tank.h - 20} H${tank.x + tank.w + 60} V${tank.y + 40} H${W - 70}`} fill="none" stroke="var(--accent)" strokeOpacity={0.35} strokeWidth={12} strokeLinejoin="round" />
          {valve(tank.x + tank.w + 60, tank.y + 90, vOut, "var(--accent)", lO.on, true)}
          <text x={W - 2} textAnchor="end" y={tank.y + 130} fontSize={13.5} fill="var(--accent)">{names.o}</text>
          <text x={W - 2} textAnchor="end" y={tank.y + 147} fontSize={13.5} fill="var(--accent)">= {fmt(vOut)}</text>
        </g>
        <DotSprite x={W - 40} y={tank.y + 30} r={11} mood={cur?.token === "ask" && cur.answer !== truth[k - 1] ? "oops" : "happy"} />
        {cur?.token === "ask" && (
          <g>
            <rect x={W - 118} y={tank.y - 30} width={110} height={34} rx={10} fill="var(--surface)" stroke={cur.answer === truth[k - 1] ? "var(--ok)" : "var(--bad)"} strokeWidth={2} />
            <text x={W - 63} y={tank.y - 8} fontSize={13} textAnchor="middle" fill="var(--ink)">
              {cur.answer} bee{cur.answer === 1 ? "" : "s"}! {cur.answer === truth[k - 1] ? "✓" : `✗ (${truth[k - 1]})`}
            </text>
          </g>
        )}
      </svg>
      {/* history rows */}
      <div className="overflow-x-auto" tabIndex={0} aria-label="Valve history">
        <table className="mt-2 w-full border-separate border-spacing-[2px] font-mono text-[11px] tabular-nums">
          <tbody>
            {([["i", cell === "lstm" ? "i" : cell === "gru" ? "z" : "x", "var(--link-2)"], ["f", cell === "lstm" ? "f" : cell === "gru" ? "1−z" : "w", "var(--link-1)"], ["o", cell === "lstm" ? "o" : cell === "gru" ? "r" : "—", "var(--accent)"], ["c", cell === "lstm" ? "c" : "h", "var(--link-3)"]] as const).map(([key, label, color]) => (
              <tr key={key}>
                <th scope="row" className="w-8 text-left font-normal" style={{ color }}>{label}</th>
                {run.map((s, j) => {
                  const v = key === "i" ? s.i : key === "f" ? s.f : key === "o" ? s.o : s.c;
                  const shade = key === "c" ? Math.min(1, Math.abs(v) / (cell === "lstm" ? 8 : 1)) : Math.min(1, Math.abs(v));
                  return (
                    <td key={j} className="h-6 min-w-[1.6rem] rounded text-center" style={{ background: j < k ? `color-mix(in srgb, ${color} ${Math.round(shade * 40)}%, var(--surface))` : "transparent", color: "var(--ink)", opacity: j < k ? 1 : 0.2 }}>
                      {j < k ? (key === "c" ? fmt(v, 1) : fmt(v, 1)) : ""}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Frame>
  );
}

export const demo: LSTMValvesProps = { revealed: true };
