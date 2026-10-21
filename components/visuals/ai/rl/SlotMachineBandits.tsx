"use client";
// @visual view
// @height 900
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { makeRng, type Rng } from "@/lib/ml/nn";
import { BanditLearner, betaPdf, meanRegret, pullArm, ucbScore, type BanditStrategy } from "@/lib/ml/bandits";
import { Pills } from "../aiKit";
import { LineChart } from "./parts";

type Mode = "you" | "race";
type Strat = Exclude<BanditStrategy, "random">;
const STRAT: Record<Strat, { label: string; color: string; link: string }> = {
  "epsilon-greedy": { label: "ε-greedy", color: "var(--link-1)", link: "epsilon" },
  ucb: { label: "UCB", color: "var(--link-2)", link: "ucb" },
  thompson: { label: "Thompson", color: "var(--accent)", link: "thompson" },
  greedy: { label: "greedy (ε = 0)", color: "var(--link-4)", link: "greedy" },
};
const ARM = "ABCDEFGH";

export type SlotMachineBanditsProps = {
  /** win probability of each machine (2–6 machines; default [0.3, 0.55, 0.7, 0.45]) */
  probs?: number[];
  /** "you" (pull the levers yourself) or "race" (three robots race); default "you" */
  mode?: Mode;
  /** offer the mode switch (default true) */
  modes?: boolean;
  /** strategies in the race (default ε-greedy, UCB, Thompson) */
  strategies?: Strat[];
  /** rounds per race (default 400) */
  horizon?: number;
  /** ε for ε-greedy (default 0.1), c for UCB (default √2) */
  epsilon?: number;
  c?: number;
  /** show the hidden win rates from the start (default false) */
  reveal?: boolean;
  seed?: number;
  /** robot shown in "Peek inside" at start (default "thompson") */
  peek?: Strat;
  title?: string;
  /**
   * Visual exercise. `on`: "coins" (your wins), "pulls" (your pulls), "bestShare" (fraction of your pulls on the best
   * machine, needs ≥ 20 pulls), "round" (race round), "regretGap" (ε-greedy's regret minus Thompson's at the current
   * race round), "averaged" (1 after pressing "average 200 races"), "ucbBeatsEps" (ε-greedy's averaged final regret
   * minus UCB's; positive once UCB wins — lower c to get there).
   */
  task?: TaskSpec & { on?: "coins" | "pulls" | "bestShare" | "round" | "regretGap" | "averaged" | "ucbBeatsEps" };
};

type Lane = { L: BanditLearner; armRng: Rng[]; regret: number[]; last: number };

/**
 * SlotMachineBandits — the explore-or-exploit puzzle as a row of slot machines with hidden win rates.
 * **You** mode: pull levers, collect coins, then reveal the true rates and see your regret.
 * **Race** mode: ε-greedy, UCB1 and Thompson sampling play the same machines (each arm's coin flips are shared, so
 * the race is fair) and their cumulative regret curves are drawn live; "average 200 races" replaces the noisy
 * single race by the expected curves. "Peek inside" shows what a robot believes: ε-greedy's averages, UCB's
 * optimism bonus bars, Thompson's Beta posteriors. Break it: add pure greedy, which can lock onto a bad machine
 * forever (linear regret). Logic: lib/ml/bandits.ts. Reduced motion: Play finishes the race at once.
 * Links: "regret" (4 pink, the regret axis), "epsilon" (1 blue), "ucb" (2 green), "thompson" (5 accent),
 * "greedy" (4 pink), "estimate" (3 yellow, the estimate bars), "bonus" (2 green, UCB bonus).
 */
export function SlotMachineBandits(props: SlotMachineBanditsProps) {
  const {
    probs = [0.3, 0.55, 0.7, 0.45], mode: m0 = "you", modes = true, strategies = ["epsilon-greedy", "ucb", "thompson"], horizon = 400,
    epsilon = 0.1, c = Math.SQRT2, reveal: rv0 = false, seed = 4, peek: pk0 = "thompson", title, task,
  } = props;
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const K = probs.length;
  const best = Math.max(...probs);
  const bestArm = probs.indexOf(best);
  const [mode, setMode] = useState<Mode>(m0);
  const [reveal, setReveal] = useState(rv0);
  const [eps, setEps] = useState(epsilon);
  const [cc, setC] = useState(c);
  const [withGreedy, setWithGreedy] = useState(false);
  const [peek, setPeek] = useState<Strat>(pk0);
  const [playing, setPlaying] = useState(false);
  const [avg, setAvg] = useState<Record<string, number[]> | null>(null);
  const rL = useLink("regret");
  const estL = useLink("estimate");
  const bonL = useLink("bonus");
  const sLinks = { "epsilon-greedy": useLink("epsilon"), ucb: useLink("ucb"), thompson: useLink("thompson"), greedy: useLink("greedy") };

  // ---------- you mode
  const youRng = useRef(makeRng(seed));
  const [you, setYou] = useState(() => ({ n: new Array(K).fill(0) as number[], w: new Array(K).fill(0) as number[], regret: 0, last: -1, win: false, nonce: 0 }));
  const pull = (k: number) => {
    const r = pullArm(probs[k], youRng.current);
    setYou((y) => {
      const n = y.n.slice();
      const w = y.w.slice();
      n[k]++;
      w[k] += r;
      return { n, w, regret: y.regret + best - probs[k], last: k, win: !!r, nonce: y.nonce + 1 };
    });
    announce(`Machine ${ARM[k]}: ${r ? "win, one coin" : "no coin"}.`);
  };
  const youReset = () => {
    youRng.current = makeRng(seed + 99);
    setYou({ n: new Array(K).fill(0), w: new Array(K).fill(0), regret: 0, last: -1, win: false, nonce: 0 });
  };

  // ---------- race mode
  const strats = useMemo(() => [...strategies, ...(withGreedy && !strategies.includes("greedy") ? (["greedy"] as Strat[]) : [])], [strategies, withGreedy]);
  const makeLanes = (): Record<string, Lane> =>
    Object.fromEntries(
      strats.map((s, i) => [s, { L: new BanditLearner(K, s, { epsilon: eps, c: cc }, makeRng(seed * 7919 + 13 + i * 101)), armRng: probs.map((_, k) => makeRng(seed * 104729 + k * 31 + 1)), regret: [], last: -1 }]),
    );
  const lanes = useRef<Record<string, Lane> | null>(null);
  const acc = useRef(0);
  const getLanes = () => (lanes.current ??= makeLanes());
  const [raceView, setRaceView] = useState(0);
  const raceKey = `${strats.join()}|${eps}|${cc}|${probs.join()}|${seed}`;
  const prevRaceKey = useRef(raceKey);
  useEffect(() => {
    if (prevRaceKey.current === raceKey) return;
    prevRaceKey.current = raceKey;
    lanes.current = null;
    setPlaying(false);
    setAvg(null);
    setRaceView((v) => v + 1);
  }, [raceKey]);
  const roundOf = () => Object.values(getLanes())[0]?.regret.length ?? 0;
  const raceStep = (n: number) => {
    const ls = getLanes();
    for (let i = 0; i < n && roundOf() < horizon; i++)
      for (const s of strats) {
        const ln = ls[s];
        const k = ln.L.choose();
        const r = pullArm(probs[k], ln.armRng[k]);
        ln.L.update(k, r);
        ln.regret.push((ln.regret.at(-1) ?? 0) + best - probs[k]);
        ln.last = k;
      }
    setRaceView((v) => v + 1);
  };
  useRaf(playing && mode === "race", (dt) => {
    acc.current += dt * 60;
    const n = Math.floor(acc.current);
    acc.current -= n;
    if (n) raceStep(n);
    if (roundOf() >= horizon) {
      setPlaying(false);
      const ls = getLanes();
      announce(`Race over after ${horizon} rounds. Regret: ${strats.map((s) => `${STRAT[s].label} ${fmt(ls[s].regret.at(-1) ?? 0, 1)}`).join(", ")}.`);
    }
  });
  const raceReset = () => {
    lanes.current = null;
    setPlaying(false);
    setRaceView((v) => v + 1);
  };
  const average = () => {
    const out: Record<string, number[]> = {};
    for (const s of strats) out[s] = Array.from(meanRegret(probs, s, horizon, 200, seed * 31 + 7, { epsilon: eps, c: cc }));
    setAvg(out);
    announce(`Average of 200 races: final regret ${strats.map((s) => `${STRAT[s].label} ${fmt(out[s].at(-1)!, 1)}`).join(", ")}.`);
  };

  void raceView; // re-render trigger for the mutable lanes
  const ls = mode === "race" ? getLanes() : null;
  const round = ls ? roundOf() : 0;
  const pulls = you.n.reduce((a, b) => a + b, 0);
  const coins = you.w.reduce((a, b) => a + b, 0);
  const regretAt = (s: Strat) => (ls?.[s]?.regret.at(-1) ?? 0);
  const tv: Record<string, number> = {
    coins, pulls, bestShare: pulls >= 20 ? you.n[bestArm] / pulls : NaN, round,
    regretGap: ls && ls["epsilon-greedy"] && ls.thompson ? regretAt("epsilon-greedy") - regretAt("thompson") : NaN, averaged: avg ? 1 : 0,
    ucbBeatsEps: avg?.["epsilon-greedy"] && avg.ucb ? avg["epsilon-greedy"].at(-1)! - avg.ucb.at(-1)! : NaN,
  };
  const done = useTask(task, tv[task?.on ?? "coins"]);

  const desc =
    mode === "you"
      ? `${K} machines. You pulled ${pulls} times and won ${coins} coins.${reveal ? ` True rates ${probs.map((p, k) => `${ARM[k]} ${Math.round(p * 100)}%`).join(", ")}; your regret ${fmt(you.regret, 1)}.` : ""}`
      : `Race round ${round} of ${horizon}. Regret so far: ${strats.map((s) => `${STRAT[s].label} ${fmt(regretAt(s), 1)}`).join(", ")}.`;

  return (
    <Frame
      title={title ?? (mode === "you" ? "Which machine pays best? Pull and find out" : "Robot race: who wastes the fewest pulls?")}
      desc={desc}
      controls={
        <>
          {modes && <Pills label="Mode" value={mode} options={[{ v: "you", label: "🎰 you play" }, { v: "race", label: "🤖 robot race" }]} onChange={(v) => { setMode(v); setPlaying(false); }} />}
          {mode === "race" && (
            <span {...sLinks["epsilon-greedy"].props} className="contents">
              <Slider label="ε" value={eps} min={0} max={0.5} step={0.01} onChange={setEps} format={(v) => fmt(v, 2)} color="var(--link-1)" />
            </span>
          )}
          {mode === "race" && strats.includes("ucb") && (
            <span {...sLinks.ucb.props} className="contents">
              <Slider label="UCB c" value={cc} min={0} max={2} step={0.05} onChange={setC} format={(v) => fmt(v, 2)} color="var(--link-2)" />
            </span>
          )}
          <Button pressed={reveal} onClick={() => setReveal((r) => !r)}>{reveal ? "🙈 hide rates" : "👀 reveal true rates"}</Button>
          {mode === "race" && !strategies.includes("greedy") && <Button pressed={withGreedy} onClick={() => setWithGreedy((g) => !g)}>＋ greedy robot (break it)</Button>}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {mode === "you" ? (
        <>
          <div className={`mx-auto grid max-w-2xl gap-2 ${K <= 4 ? "grid-cols-2 sm:grid-cols-4" : "grid-cols-3 sm:grid-cols-6"}`}>
            {probs.map((p, k) => (
              <Machine key={k} k={k} p={p} n={you.n[k]} w={you.w[k]} reveal={reveal} isBest={k === bestArm} active={you.last === k} win={you.last === k && you.win} nonce={you.last === k ? you.nonce : 0} reduced={reduced} onPull={() => pull(k)} estProps={estL.props} estOn={estL.on} />
            ))}
          </div>
          <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-2 font-mono text-sm">
            <span style={{ color: "var(--link-3)" }}>🪙 coins {coins}</span>
            <span>pulls {pulls}</span>
            {reveal && pulls > 0 && (
              <span {...rL.props} style={{ color: "var(--link-4)" }}>
                regret {fmt(you.regret, 1)} <span className="text-muted">(coins a know-it-all expects: {fmt(pulls * best, 1)})</span>
              </span>
            )}
            <Button onClick={youReset}>↺ Reset</Button>
          </div>
        </>
      ) : (
        ls && (
          <>
            <div className="mb-3 flex flex-wrap items-center gap-2">
              <PlayButton playing={playing} onToggle={() => (reduced ? raceStep(horizon) : round >= horizon ? (raceReset(), setPlaying(true)) : setPlaying((p) => !p))} />
              <Button onClick={() => raceStep(1)}>+1 round</Button>
              <Button onClick={average}>📊 average 200 races</Button>
              <Button onClick={raceReset}>↺ Reset</Button>
              <span className="font-mono text-xs text-muted">round {round} / {horizon}</span>
            </div>
            <div className="space-y-1.5">
              {strats.map((s) => (
                <LaneRow key={s} s={s} lane={ls[s]} K={K} round={round} reveal={reveal} bestArm={bestArm} link={sLinks[s]} />
              ))}
            </div>
            <div className="mt-3 grid gap-4 md:grid-cols-2">
              <div {...rL.props}>
                <p className="mb-1 text-xs" style={{ color: rL.on ? "var(--link-4)" : "var(--muted)" }}>cumulative regret: coins lost vs always playing the best machine {avg ? "(solid: this race · dashed: average of 200)" : ""}</p>
                <LineChart
                  label={`Cumulative regret by round. ${strats.map((s) => `${STRAT[s].label} ${fmt(regretAt(s), 1)}`).join(", ")}.`}
                  xMax={horizon}
                  xLabel="round"
                  yLabel="regret"
                  height={170}
                  yMin={0}
                  yMax={Math.max(5, ...strats.map((s) => regretAt(s)), ...(avg ? strats.map((s) => avg[s].at(-1) ?? 0) : []))}
                  series={[
                    ...strats.map((s) => ({ label: STRAT[s].label, pts: ls[s].regret, color: STRAT[s].color, width: sLinks[s].on ? 3.5 : 2 })),
                    ...(avg ? strats.map((s) => ({ label: `${STRAT[s].label} avg`, pts: avg[s], color: STRAT[s].color, dash: "5 3", width: 1.5 })) : []),
                  ]}
                  legend={false}
                />
              </div>
              <div>
                <Pills label="Peek inside" value={peek} options={strats.map((s) => ({ v: s, label: STRAT[s].label }))} onChange={setPeek} />
                <Belief s={peek} L={ls[peek].L} K={K} round={round} probs={probs} reveal={reveal} estProps={estL.props} estOn={estL.on} bonProps={bonL.props} bonOn={bonL.on} c={cc} />
              </div>
            </div>
          </>
        )
      )}
    </Frame>
  );
}

function Machine({ k, p, n, w, reveal, isBest, active, win, nonce, reduced, onPull, estProps, estOn }: { k: number; p: number; n: number; w: number; reveal: boolean; isBest: boolean; active: boolean; win: boolean; nonce: number; reduced: boolean; onPull: () => void; estProps: object; estOn: boolean }) {
  const est = n ? w / n : 0;
  return (
    <button
      type="button"
      onClick={onPull}
      className="group rounded-xl border border-line bg-surface-2 p-1.5 text-left hover:border-accent focus-visible:border-accent"
    >
      <span className="sr-only">{`Pull machine ${ARM[k]}. ${n} pulls, ${w} wins${reveal ? `, true rate ${Math.round(p * 100)}%` : ""}.`}</span>
      <svg viewBox="0 0 100 120" className="w-full" aria-hidden>
        <style>{`@keyframes rlReel{0%{transform:translateY(-14px);opacity:.2}60%{transform:translateY(3px)}100%{transform:translateY(0);opacity:1}}@keyframes rlCoin{0%{transform:translateY(0);opacity:1}100%{transform:translateY(-34px);opacity:0}}`}</style>
        <rect x={12} y={18} width={70} height={92} rx={10} fill="var(--surface)" stroke={active ? "var(--accent)" : "var(--line)"} strokeWidth={2} />
        <text x={47} y={14} textAnchor="middle" fontSize={13} fill="var(--ink)" fontWeight={700}>{ARM[k]}</text>
        <rect x={22} y={30} width={50} height={32} rx={5} fill="var(--surface-2)" />
        <g key={nonce} style={{ animation: reduced || !nonce ? undefined : "rlReel 380ms ease-out", transformBox: "fill-box" }}>
          <text x={47} y={54} textAnchor="middle" fontSize={20}>{!active ? "❔" : win ? "⭐" : "✖️"}</text>
        </g>
        <path d="M82,36H90V70" stroke="var(--muted)" strokeWidth={3} fill="none" strokeLinecap="round" />
        <circle cx={90} cy={active && !reduced ? 74 : 32} r={6} fill="var(--link-4)" style={{ transition: "cy 200ms" }} />
        {/* estimated win rate */}
        <g {...estProps}>
          <rect x={22} y={72} width={50} height={8} rx={3} fill="var(--line)" />
          <rect x={22} y={72} width={50 * est} height={8} rx={3} fill="var(--link-3)" fillOpacity={estOn ? 1 : 0.8} />
          {reveal && <line x1={22 + 50 * p} x2={22 + 50 * p} y1={68} y2={84} stroke="var(--ink)" strokeWidth={2} />}
        </g>
        <text x={47} y={96} textAnchor="middle" fontSize={11} fill="var(--muted)" className="font-mono">{w}/{n}</text>
        {reveal && <text x={47} y={107} textAnchor="middle" fontSize={11} fill={isBest ? "var(--link-2)" : "var(--ink)"} className="font-mono">{Math.round(p * 100)}%{isBest ? " ★" : ""}</text>}
        {active && win && !reduced && (
          <g key={`c${nonce}`} style={{ animation: "rlCoin 700ms ease-out forwards", transformBox: "fill-box" }}>
            <circle cx={47} cy={26} r={7} fill="var(--link-3)" />
            <text x={47} y={30} textAnchor="middle" fontSize={9} fill="var(--surface)" fontWeight={700}>1</text>
          </g>
        )}
      </svg>
    </button>
  );
}

function LaneRow({ s, lane, K, round, reveal, bestArm, link }: { s: Strat; lane: Lane; K: number; round: number; reveal: boolean; bestArm: number; link: { on: boolean; props: object } }) {
  const st = STRAT[s];
  return (
    <div {...link.props} className="flex items-center gap-2 text-xs">
      <span className="w-20 shrink-0 font-mono sm:w-28" style={{ color: st.color, fontWeight: link.on ? 700 : undefined }}>🤖 {st.label}</span>
      <div className="grid flex-1 gap-1" style={{ gridTemplateColumns: `repeat(${K}, minmax(0, 1fr))` }}>
        {Array.from({ length: K }, (_, k) => {
          const share = round ? lane.L.n[k] / round : 0;
          return (
            <div key={k} className="relative h-6 overflow-hidden rounded border" style={{ borderColor: lane.last === k ? st.color : "var(--line)" }}>
              <div className="absolute inset-y-0 left-0" style={{ width: `${share * 100}%`, background: st.color, opacity: 0.35 }} />
              <span className="relative px-1 font-mono">{ARM[k]}{reveal && k === bestArm ? "★" : ""} {lane.L.n[k]}</span>
            </div>
          );
        })}
      </div>
      <span className="w-12 shrink-0 text-right font-mono tabular-nums" style={{ color: "var(--link-4)" }}>{fmt(lane.regret.at(-1) ?? 0, 1)}</span>
    </div>
  );
}

/** What the chosen robot believes about each machine. */
function Belief({ s, L, K, round, probs, reveal, estProps, estOn, bonProps, bonOn, c }: { s: Strat; L: BanditLearner; K: number; round: number; probs: number[]; reveal: boolean; estProps: object; estOn: boolean; bonProps: object; bonOn: boolean; c: number }) {
  const W = 360;
  const H = 150;
  const X = (p: number) => 30 + p * (W - 100);
  if (s === "thompson") {
    const xs = Array.from({ length: 61 }, (_, i) => 0.005 + (i / 60) * 0.99);
    const curves = Array.from({ length: K }, (_, k) => {
      const [a, b] = L.posterior(k);
      return xs.map((x) => betaPdf(x, a, b));
    });
    const top = Math.max(2, ...curves.flat().filter(Number.isFinite));
    const Y = (v: number) => H - 20 - (Math.min(v, top) / top) * (H - 34);
    return (
      <div>
        <p className="mt-2 text-xs text-muted">Thompson&apos;s beliefs: a hump per machine (Beta posterior). Each round it draws one guess from every hump and plays the highest. Narrow hump = sure.</p>
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={`Thompson posterior humps after ${round} rounds`}>
          <line x1={30} x2={W - 10} y1={H - 20} y2={H - 20} stroke="var(--line)" />
          {[0, 0.5, 1].map((t) => <text key={t} x={X(t)} y={H - 6} fontSize={10} textAnchor="middle" fill="var(--muted)" className="font-mono">{t}</text>)}
          {curves.map((cv, k) => {
            const peak = xs[cv.indexOf(Math.max(...cv))];
            return (
              <g key={k}>
                <path d={cv.map((v, i) => `${i ? "L" : "M"}${X(xs[i]).toFixed(1)},${Y(v).toFixed(1)}`).join("")} fill="none" stroke={`var(--link-${(k % 4) + 1})`} strokeWidth={2} />
                <text x={X(peak)} y={Math.max(12, Y(Math.max(...cv)) - 4)} fontSize={11} textAnchor="middle" fill={`var(--link-${(k % 4) + 1})`} fontWeight={700}>{ARM[k]}</text>
                {reveal && <line x1={X(probs[k])} x2={X(probs[k])} y1={H - 26} y2={H - 14} stroke={`var(--link-${(k % 4) + 1})`} strokeWidth={2} />}
              </g>
            );
          })}
        </svg>
      </div>
    );
  }
  const rows = Array.from({ length: K }, (_, k) => {
    const mean = L.mean(k);
    const bonus = s === "ucb" ? ucbScore(mean, L.n[k], L.t + 1, c) - mean : 0;
    return { k, mean, bonus, n: L.n[k] };
  });
  return (
    <div>
      <p className="mt-2 text-xs text-muted">
        {s === "ucb" ? "UCB adds an optimism bonus (green) that is big for machines it has rarely tried, and plays the tallest total." : s === "greedy" ? "Greedy always plays the best average so far and never checks the others again." : "ε-greedy plays the best average (yellow), except a fraction ε of the time it picks a random machine."}
      </p>
      <svg viewBox={`0 0 ${W} ${24 * K + 24}`} className="w-full" role="img" aria-label={`${STRAT[s].label} estimates after ${round} rounds`}>
        {[0, 0.5, 1].map((t) => <text key={t} x={X(t)} y={24 * K + 18} fontSize={10} textAnchor="middle" fill="var(--muted)" className="font-mono">{t}</text>)}
        {rows.map((r) => {
          const y = r.k * 24 + 4;
          // the optimism bar may poke past 1 (up to 1.1) — that is the point of UCB
          const bw = Math.max(0, Math.min(1.1 - r.mean, Number.isFinite(r.bonus) ? r.bonus : Infinity));
          return (
            <g key={r.k}>
              <text x={4} y={y + 13} fontSize={12} fill="var(--ink)" fontWeight={700}>{ARM[r.k]}</text>
              <rect x={X(0)} y={y} width={X(1) - X(0)} height={16} rx={3} fill="var(--surface-2)" />
              <rect {...estProps} x={X(0)} y={y} width={X(r.mean) - X(0)} height={16} rx={3} fill="var(--link-3)" fillOpacity={estOn ? 1 : 0.8} />
              {s === "ucb" && <rect {...bonProps} x={X(r.mean)} y={y + 3} width={X(r.mean + bw) - X(r.mean)} height={10} rx={2} fill="var(--link-2)" fillOpacity={bonOn ? 0.95 : 0.55} />}
              {reveal && <line x1={X(probs[r.k])} x2={X(probs[r.k])} y1={y - 2} y2={y + 18} stroke="var(--ink)" strokeWidth={2} />}
              <text x={W - 4} y={y + 13} fontSize={10} textAnchor="end" fill="var(--muted)" className="font-mono">n={r.n}</text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export const demo: SlotMachineBanditsProps = { mode: "race" };
