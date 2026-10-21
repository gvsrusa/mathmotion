"use client";
// @visual view
// @height 640
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { DotSprite, NodeIcon, pc } from "./parts";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { CAT_HMM, posteriors, viterbi, withStickiness } from "@/lib/ml/prob";

const STATE_ICON = ["sleep", "bowl", "yarn"];
const OBS_ICON = ["zz", "bubble", "bolt"];
const STATE_COLOR = ["var(--link-1)", "var(--link-3)", "var(--link-4)"];
const PRESETS: { label: string; obs: number[] }[] = [
  { label: "snack, then play", obs: [0, 1, 2, 2, 0] },
  { label: "zoomies in a nap", obs: [0, 0, 2, 0, 0] },
  { label: "a busy day", obs: [1, 1, 2, 2, 2, 0, 0, 1] },
];
const MAX_T = 8;

export type ViterbiTrellisProps = {
  /** Observations as symbol indices: 0 nap, 1 meow, 2 zoom (default: nap, meow, zoom, zoom, nap). */
  obs?: number[];
  /** "Stickiness" s ∈ [0, 0.95]: moods are blended toward staying put, A' = s·I + (1 − s)·A (default 0). */
  sticky?: number;
  /** Show the per-hour best guesses from forward–backward (green rings) from the start. */
  smoothing?: boolean;
  /** Start with every column revealed (default false: press play or step to sweep). */
  revealed?: boolean;
  title?: string;
  /** on: "length" = hours observed; "sleepy" / "hungry" / "playful" = hours of that mood on the Viterbi path;
   *  "disagree" = hours where the Viterbi path differs from the per-hour best guess; "sticky" = slider value. */
  task?: TaskSpec & { on?: "length" | "sleepy" | "hungry" | "playful" | "disagree" | "sticky" };
};

/**
 * ViterbiTrellis — guess a cat's hidden moods (sleepy / hungry / playful) from what it does each hour (nap / meow /
 * zoomies). Columns are hours, rows are moods. Press play and the Viterbi sweep fills the trellis column by column:
 * each circle's size is the best score of any story ending there, the thin line into it is its best predecessor
 * (back-pointer). When the sweep ends, the best story lights up in orange and Dot hops along it. Edit the hours with
 * the buttons or by tapping an action icon; toggle forward–backward "per-hour best guesses" (green rings) to see
 * that the best story is not always the list of best guesses; push "stickiness" to make moods hard to change.
 * Links: "delta" (1 blue, the circles = δ scores), "back" (4 pink, back-pointers), "path" (5 accent, the Viterbi
 * path), "obs" (3 yellow, the observed actions), "gamma" (2 green, smoothed posteriors).
 */
export function ViterbiTrellis({ obs: o0 = PRESETS[0].obs, sticky: s0 = 0, smoothing: g0 = false, revealed: r0 = false, title = "What mood was the cat in? Find the best story", task }: ViterbiTrellisProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [obs, setObs] = useState<number[]>(o0.slice(0, MAX_T));
  const [sticky, setSticky] = useState(s0);
  const [smooth, setSmooth] = useState(g0);
  const [shown, setShown] = useState(r0 ? o0.length : 1);
  const [playing, setPlaying] = useState(false);
  const [hop, setHop] = useState(0);
  const sweep = useRef(0);
  const lDelta = useLink("delta");
  const lBack = useLink("back");
  const lPath = useLink("path");
  const lObs = useLink("obs");
  const lGamma = useLink("gamma");

  const hmm = useMemo(() => withStickiness(CAT_HMM, sticky), [sticky]);
  const v = useMemo(() => viterbi(hmm, obs), [hmm, obs]);
  const gamma = useMemo(() => posteriors(hmm, obs), [hmm, obs]);
  const guess = gamma.map((r) => r.indexOf(Math.max(...r)));
  const T = obs.length;
  const vis = reduced ? T : Math.min(shown, T);
  const complete = vis >= T;
  const disagree = v.path.filter((s, t) => s !== guess[t]).length;

  useEffect(() => {
    // editing the story re-reveals everything already swept (the maths is instant; the sweep is for watching)
    if (shown > T) setShown(T); // eslint-disable-line react-hooks/set-state-in-effect
  }, [T, shown]);

  useRaf(playing, (dt) => {
    if (!complete) {
      sweep.current += dt / 0.55;
      if (sweep.current >= 1) {
        sweep.current = 0;
        setShown((s) => Math.min(T, s + 1));
      }
    } else setHop((h) => (h + dt / 0.5) % (T + 1.5));
  });

  const count = (k: number) => v.path.filter((s) => s === k).length;
  const value =
    task?.on === "length" ? T : task?.on === "sleepy" ? count(0) : task?.on === "hungry" ? count(1) : task?.on === "playful" ? count(2) : task?.on === "disagree" ? disagree : task?.on === "sticky" ? sticky : NaN;
  const done = useTask(task, complete ? value : NaN);

  const sayPath = (p: number[]) => `Best story: ${p.map((s) => CAT_HMM.states[s].toLowerCase()).join(", ")}.`;
  const edit = (next: number[], msg: string) => {
    setObs(next);
    setShown(next.length);
    announce(`${msg} ${sayPath(viterbi(hmm, next).path)}`);
  };

  // geometry
  const LX = 74;
  const colW = (400 - LX - 8) / Math.max(T, 5);
  const cx = (t: number) => LX + colW * (t + 0.5);
  const ROW = [128, 202, 276];
  const OBS_Y = 52;
  const rad = (t: number, j: number) => {
    const col = v.logDelta[t];
    const m = Math.max(...col);
    return 4 + 13 * Math.sqrt(Math.exp(col[j] - m));
  };
  // Dot hops along the finished path
  const dotPos = () => {
    if (!complete || !T) return null;
    const h = reduced ? T - 1 : Math.min(T - 1, hop);
    const t0 = Math.floor(h);
    const f = h - t0;
    const t1 = Math.min(T - 1, t0 + 1);
    const x = cx(t0) + (cx(t1) - cx(t0)) * f;
    const y = ROW[v.path[t0]] + (ROW[v.path[t1]] - ROW[v.path[t0]]) * f - 22 - 10 * Math.sin(Math.PI * f);
    return [x, y] as const;
  };
  const dp = dotPos();

  return (
    <Frame
      title={title}
      desc={`Hours: ${obs.map((o) => CAT_HMM.symbols[o]).join(", ")}. ${complete ? sayPath(v.path) : `Sweep at hour ${vis} of ${T}.`} ${smooth ? `Per-hour best guesses: ${guess.map((s) => CAT_HMM.states[s].toLowerCase()).join(", ")}.` : ""}`}
      controls={
        <>
          <PlayButton playing={playing} onToggle={() => { if (complete && !playing) setShown(1); setPlaying(!playing); }} />
          <Button onClick={() => setShown(Math.min(T, vis + 1))}>step ▸</Button>
          {CAT_HMM.symbols.map((sym, k) => (
            <Button key={sym} onClick={() => T < MAX_T && edit([...obs, k], `Added ${sym}.`)}>+ {sym}</Button>
          ))}
          <Button onClick={() => T > 1 && edit(obs.slice(0, -1), "Removed the last hour.")}>⌫ last hour</Button>
          <div className="flex flex-wrap gap-2" role="group" aria-label="Example days">
            {PRESETS.map((p) => (
              <Button key={p.label} onClick={() => edit(p.obs, `${p.label}.`)}>{p.label}</Button>
            ))}
          </div>
          <Button pressed={smooth} onClick={() => setSmooth(!smooth)}>{smooth ? "✓ per-hour best guesses" : "show per-hour best guesses"}</Button>
          <Slider label="stickiness" value={sticky} min={0} max={0.95} step={0.05} format={(x) => fmt(x)} onChange={(x) => { setSticky(x); announce(sayPath(viterbi(withStickiness(CAT_HMM, x), obs).path)); }} />
          <p className="w-full font-mono text-sm tabular-nums text-muted" aria-live="off">
            {3 ** T} possible stories · Viterbi checks {T > 1 ? 9 * (T - 1) + 3 : 3} links
            {complete && <span style={{ color: "var(--accent)" }}> · best story chance {Math.exp(v.logp).toExponential(2)}</span>}
            {smooth && complete && <span style={{ color: disagree ? "var(--link-2)" : undefined }}> · disagrees with best guesses at {disagree} hour{disagree === 1 ? "" : "s"}</span>}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox="0 0 400 318" className="w-full max-w-2xl" role="group" aria-label="Trellis: hours across, moods down. The top row icons are buttons that change that hour's action.">
        {/* row labels */}
        {CAT_HMM.states.map((s, j) => (
          <g key={s}>
            <g transform={`translate(30 ${ROW[j]})`} color={STATE_COLOR[j]}>
              <NodeIcon name={STATE_ICON[j]} />
            </g>
            <text x={4} y={ROW[j] + 30} fontSize={14} fill={STATE_COLOR[j]}>{s}</text>
          </g>
        ))}
        <text x={4} y={OBS_Y + 5} fontSize={14} fill="var(--link-3)">saw:</text>
        {/* observed actions (tap to cycle) */}
        <g {...lObs.props}>
          {obs.map((o, t) => (
            <g
              key={t}
              role="button"
              tabIndex={0}
              aria-label={`Hour ${t + 1}: ${CAT_HMM.symbols[o]}. Press to change.`}
              className="cursor-pointer outline-none [&:focus-visible>rect]:stroke-[var(--accent)]"
              onClick={() => edit(obs.map((x, k) => (k === t ? (x + 1) % 3 : x)), `Hour ${t + 1} is now ${CAT_HMM.symbols[(o + 1) % 3]}.`)}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  edit(obs.map((x, k) => (k === t ? (x + 1) % 3 : x)), `Hour ${t + 1} is now ${CAT_HMM.symbols[(o + 1) % 3]}.`);
                }
              }}
            >
              <rect x={cx(t) - 19} y={OBS_Y - 24} width={38} height={46} rx={7} fill="var(--surface)" stroke="var(--link-3)" strokeWidth={lObs.on ? 3 : 1.5} />
              <g transform={`translate(${cx(t)} ${OBS_Y - 6})`} color="var(--link-3)">
                <NodeIcon name={OBS_ICON[o]} />
              </g>
              <text x={cx(t)} y={OBS_Y + 17} fontSize={12.5} textAnchor="middle" fill="var(--link-3)">{CAT_HMM.symbols[o]}</text>
            </g>
          ))}
        </g>
        {/* back-pointers */}
        <g {...lBack.props}>
          {obs.map((_, t) =>
            t >= 1 && t < vis
              ? [0, 1, 2].map((j) => {
                  const i = v.back[t][j];
                  return <line key={`${t}-${j}`} x1={cx(t - 1)} y1={ROW[i]} x2={cx(t)} y2={ROW[j]} stroke="var(--link-4)" strokeWidth={lBack.on ? 3 : 1.6} strokeOpacity={0.75} />;
                })
              : null,
          )}
        </g>
        {/* best path */}
        {complete && T > 0 && (
          <g {...lPath.props}>
            <polyline points={v.path.map((s, t) => `${cx(t)},${ROW[s]}`).join(" ")} fill="none" stroke="var(--accent)" strokeWidth={lPath.on ? 9 : 6} strokeOpacity={0.85} strokeLinejoin="round" strokeLinecap="round" />
          </g>
        )}
        {/* δ circles */}
        <g {...lDelta.props}>
          {obs.map((_, t) =>
            [0, 1, 2].map((j) => {
              const on = t < vis;
              return (
                <circle key={`${t}-${j}`} cx={cx(t)} cy={ROW[j]} r={on ? rad(t, j) : 3} fill={on ? STATE_COLOR[j] : "var(--line)"} fillOpacity={on ? (lDelta.on ? 1 : 0.85) : 1} stroke={complete && v.path[t] === j ? "var(--accent)" : "none"} strokeWidth={3} />
              );
            }),
          )}
        </g>
        {/* smoothed best guesses */}
        {smooth && (
          <g {...lGamma.props}>
            {gamma.map((r, t) => (
              <circle key={t} cx={cx(t)} cy={ROW[guess[t]]} r={22} fill="none" stroke="var(--link-2)" strokeWidth={lGamma.on ? 4 : 2.5} strokeDasharray="4 3">
                <title>{`hour ${t + 1}: ${CAT_HMM.states.map((s, j) => `${s} ${pc(r[j])}`).join(", ")}`}</title>
              </circle>
            ))}
          </g>
        )}
        {/* sweep cursor */}
        {!complete && <line x1={cx(vis - 1) + colW / 2} x2={cx(vis - 1) + colW / 2} y1={92} y2={300} stroke="var(--muted)" strokeDasharray="3 4" />}
        {dp && <DotSprite x={dp[0]} y={dp[1]} r={7} />}
        <text x={LX} y={312} fontSize={13} fill="var(--muted)">hour →</text>
      </svg>
    </Frame>
  );
}

export const demo: ViterbiTrellisProps = { revealed: true, smoothing: true, obs: [0, 0, 2, 0, 0] };
