"use client";
// @visual view
// @height 640
// An Elman RNN (Elman 1990) unrolled over a sentence: the hidden state as a colour strip, how much
// of the first letter survives, and how far a gradient can reach back (Bengio et al. 1994).
import { useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { divFill } from "../gptKit";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { S2S_ALPHABET, firstInputMemory, jacobianNorms, randomRNN, rnnRun, s2sIds } from "@/lib/ml/seq";

const MAX_T = 36;
const ALTS = ["z", "q", "m", "e"];

export type UnrolledRNNProps = {
  /** Sentence read letter by letter (a–z and spaces; default "dot found a red kite by the pond"). */
  text?: string;
  /** Spectral radius ρ of the recurrent weights W (default 0.9). */
  rho?: number;
  /** Hidden units (default 12). */
  hidden?: number;
  /** Weight seed (default 2). */
  seed?: number;
  /** Show the gradient-reach bars (default true). */
  gradients?: boolean;
  /** Start fully revealed (default true; false = press play to watch it read). */
  revealed?: boolean;
  title?: string;
  /**
   * on: "rho"; "reach" = how many letters later the first letter is still felt (memory > 0.05);
   * "memory" = memory left at the last letter (2 dp); "length" = letters read.
   */
  task?: TaskSpec & { on?: "rho" | "reach" | "memory" | "length" };
};

/**
 * UnrolledRNN — a recurrent network reads a sentence one letter at a time; the same little machine
 * is copied once per letter (that is "unrolling"). Each column of the strip is the hidden state h_t
 * (orange = positive, blue = negative). Swap the first letter and the pink strip shows how much
 * every later state changed: the echo of that first letter fading like a whispered message. The
 * bars below are that memory ‖h_t − h′_t‖ and (blue, log scale) the gradient reach
 * ‖∂h_T/∂h_t‖: how strongly a lesson learned at the end can still change step t. Slide ρ, the
 * size of the recurrent weights: small ρ forgets within a few letters (vanishing), large ρ makes the
 * state jumpy and gradients blow up (exploding). Links: "h" (5 accent, the strip), "x" (3 yellow,
 * the input letters), "W" (1 blue, ρ and the gradient bars), "memory" (4 pink).
 */
export function UnrolledRNN({ text: t0 = "dot found a red kite by the pond", rho: r0 = 0.9, hidden = 12, seed = 2, gradients = true, revealed = true, title = "A network with memory reads one letter at a time", task }: UnrolledRNNProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const [text, setText] = useState(t0);
  const [rho, setRho] = useState(r0);
  const [alt, setAlt] = useState(0);
  const [shown, setShown] = useState(revealed ? Infinity : 1);
  const [playing, setPlaying] = useState(false);
  const [acc, setAcc] = useState(0);
  const lH = useLink("h"), lX = useLink("x"), lW = useLink("W"), lM = useLink("memory");

  const ids = useMemo(() => s2sIds(text).slice(0, MAX_T), [text]);
  const T = ids.length;
  const rnn = useMemo(() => randomRNN(hidden, S2S_ALPHABET.length, rho, seed, 1.2), [hidden, rho, seed]);
  const altId = useMemo(() => { let a = S2S_ALPHABET.indexOf(ALTS[alt % ALTS.length]); if (a === ids[0]) a = S2S_ALPHABET.indexOf("x"); return a; }, [alt, ids]);
  const hs = useMemo(() => rnnRun(rnn, ids), [rnn, ids]);
  const hsAlt = useMemo(() => (T ? rnnRun(rnn, [altId, ...ids.slice(1)]) : []), [rnn, ids, altId, T]);
  const mem = useMemo(() => firstInputMemory(rnn, ids, altId), [rnn, ids, altId]);
  const jac = useMemo(() => (T ? jacobianNorms(rnn, hs) : []), [rnn, hs, T]);
  const vis = reduced ? T : Math.min(shown, T);

  useRaf(playing, (dt) => {
    const a = acc + dt;
    if (a < 0.18) return setAcc(a);
    setAcc(0);
    if (vis >= T) return setPlaying(false);
    setShown(vis + 1);
  });

  let reach = 0;
  for (let t = 1; t < T; t++) if (mem[t] > 0.05) reach = t;
  const value = task?.on === "rho" ? rho : task?.on === "memory" ? Math.round((mem[T - 1] ?? 0) * 100) / 100 : task?.on === "length" ? T : reach;
  const done = useTask(task, value);

  const LX = 58, W = 400;
  const cw = (W - LX - 4) / Math.max(T, 12);
  const cx = (t: number) => LX + t * cw;
  const CH = Math.max(5, Math.min(9, 110 / hidden));
  const Y_IN = 6, Y_H = 34, Y_D = Y_H + hidden * CH + 14, Y_M = Y_D + hidden * CH + 16, MH = 46;
  const Y_G = Y_M + MH + 18, GH = 46;
  const H = gradients ? Y_G + GH + 22 : Y_M + MH + 22;
  const memMax = Math.max(0.5, ...mem);
  const lg = (v: number) => Math.max(0, Math.min(1, (Math.log10(Math.max(v, 1e-12)) + 8) / 9)); // 1e-8 … 10

  const altCh = S2S_ALPHABET[altId];
  return (
    <Frame
      title={title}
      desc={`Read ${T} letters with ρ = ${fmt(rho)}. Swapping the first letter to "${altCh}" is still felt ${reach} letters later; memory left at the end ${fmt(mem[T - 1] ?? 0, 3)}; gradient reach to the first letter ${(jac[0] ?? 0).toExponential(1)}.`}
      controls={
        <>
          <PlayButton playing={playing} onToggle={() => { if (!playing && vis >= T) setShown(1); setPlaying(!playing); }} />
          <Button onClick={() => { setAlt(alt + 1); announce(`First letter swapped to ${S2S_ALPHABET[S2S_ALPHABET.indexOf(ALTS[(alt + 1) % ALTS.length])]}.`); }}>swap first letter → “{altCh}”</Button>
          <span {...lW.props} className="contents">
            <Slider label="ρ (weight size)" value={rho} min={0.1} max={2} step={0.05} color="var(--link-1)" format={(v) => fmt(v)} onChange={(v) => { setRho(v); }} />
          </span>
          <label className="flex w-full flex-col gap-1 text-sm">
            <span className="text-muted">sentence (letters and spaces)</span>
            <input value={text} maxLength={MAX_T} onChange={(e) => setText(e.target.value)} className="min-h-11 rounded-lg border border-line bg-surface px-3 py-2 font-mono text-ink" />
          </label>
          <p className="w-full font-mono text-sm tabular-nums text-muted" aria-live="polite">
            first letter still felt <b style={{ color: "var(--link-4)" }}>{reach}</b> letters later · gradient reaching letter 1: <b style={{ color: "var(--link-1)" }}>{(jac[0] ?? 0).toExponential(1)}</b>
            {rho < 0.6 ? " · forgets fast (vanishing)" : rho > 1.3 ? " · jumpy: gradients explode" : ""}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="overflow-x-auto" tabIndex={0} aria-label="Unrolled network strip">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full min-w-[320px]" role="img" aria-label="Columns are time steps. Top: letters read. Then the hidden state, the change caused by swapping the first letter, memory bars and gradient-reach bars.">
          <g {...lX.props}>
            <text x={2} y={Y_IN + 16} fontSize={11} fill="var(--link-3)">letters</text>
            {ids.map((id, t) => (
              <g key={t} opacity={t < vis ? 1 : 0.25}>
                <rect x={cx(t) + 0.5} y={Y_IN} width={cw - 1} height={22} rx={3} fill={t === 0 ? "color-mix(in srgb, var(--link-4) 35%, var(--surface))" : "var(--surface)"} stroke={lX.on ? "var(--link-3)" : "var(--line)"} />
                <text x={cx(t) + cw / 2} y={Y_IN + 15} fontSize={Math.min(13, cw * 1.2)} textAnchor="middle" fill="var(--ink)" fontFamily="monospace">{id === 0 ? "␣" : S2S_ALPHABET[id]}</text>
              </g>
            ))}
          </g>
          <g {...lH.props}>
            <text x={2} y={Y_H + 12} fontSize={11} fill="var(--accent)">memory h</text>
            {hs.map((h, t) => t < vis && h.map((v, i) => (
              <rect key={`${t}-${i}`} x={cx(t) + 0.5} y={Y_H + i * CH} width={cw - 1} height={CH - 0.5} fill={divFill(v, 1)} stroke={lH.on ? "var(--accent)" : "none"} strokeWidth={0.4} />
            )))}
            {vis < T && <rect x={cx(vis - 1)} y={Y_H - 2} width={cw} height={hidden * CH + 4} fill="none" stroke="var(--accent)" strokeWidth={2} rx={2} />}
          </g>
          <g {...lM.props}>
            <text x={2} y={Y_D + 10} fontSize={10.5} fill="var(--link-4)">change if</text>
            <text x={2} y={Y_D + 23} fontSize={10.5} fill="var(--link-4)">1st = “{altCh}”</text>
            {hs.map((h, t) => t < vis && h.map((v, i) => {
              const d = Math.min(1, Math.abs(v - hsAlt[t][i]) / 0.8);
              return <rect key={`${t}-${i}`} x={cx(t) + 0.5} y={Y_D + i * CH} width={cw - 1} height={CH - 0.5} fill={`color-mix(in srgb, var(--link-4) ${Math.round(100 * Math.sqrt(d))}%, var(--surface))`} />;
            }))}
            <text x={2} y={Y_M + 14} fontSize={10.5} fill="var(--link-4)">echo of</text>
            <text x={2} y={Y_M + 27} fontSize={10.5} fill="var(--link-4)">letter 1</text>
            <line x1={LX} x2={W - 4} y1={Y_M + MH} y2={Y_M + MH} stroke="var(--line)" />
            <line x1={LX} x2={W - 4} y1={Y_M + MH - (0.05 / memMax) * MH} y2={Y_M + MH - (0.05 / memMax) * MH} stroke="var(--muted)" strokeDasharray="2 3" />
            {mem.map((v, t) => t < vis && (
              <rect key={t} x={cx(t) + 1} y={Y_M + MH - (Math.min(v, memMax) / memMax) * MH} width={cw - 2} height={(Math.min(v, memMax) / memMax) * MH} fill="var(--link-4)" opacity={lM.on ? 1 : 0.85} />
            ))}
          </g>
          {gradients && (
            <g {...lW.props}>
              <text x={2} y={Y_G + 12} fontSize={10.5} fill="var(--link-1)">gradient</text>
              <text x={2} y={Y_G + 25} fontSize={10.5} fill="var(--link-1)">reach (log)</text>
              <line x1={LX} x2={W - 4} y1={Y_G + GH} y2={Y_G + GH} stroke="var(--line)" />
              <line x1={LX} x2={W - 4} y1={Y_G + GH - lg(1) * GH} y2={Y_G + GH - lg(1) * GH} stroke="var(--muted)" strokeDasharray="2 3" />
              <text x={W - 4} y={Y_G + GH - lg(1) * GH - 3} fontSize={9} textAnchor="end" fill="var(--muted)">1</text>
              {jac.map((v, t) => t < vis && (
                <rect key={t} x={cx(t) + 1} y={Y_G + GH - lg(v) * GH} width={cw - 2} height={lg(v) * GH} fill="var(--link-1)" opacity={lW.on ? 1 : 0.8} />
              ))}
              <text x={LX} y={Y_G + GH + 15} fontSize={10} fill="var(--muted)">← back in time from the last letter</text>
            </g>
          )}
        </svg>
      </div>
    </Frame>
  );
}

export const demo: UnrolledRNNProps = {};
