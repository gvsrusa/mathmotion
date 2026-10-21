"use client";
// @visual view
// @height 900
// RLHF in one screen. The learner judges pairs of real TinyGPT replies; a Bradley–Terry reward model
// (linear in four simple features) is fitted live by maximum likelihood; the policy over the replies
// moves to the KL-regularised optimum π ∝ π_ref·exp(r/β) (animated with natural policy-gradient
// steps). Lowering the KL leash β lets the policy chase the reward model into degenerate replies
// (reward hacking). Christiano et al. 2017; Ouyang et al. 2022; Bradley & Terry 1952; Gao et al. 2023.
import { useCallback, useEffect, useMemo, useState } from "react";
import { Button, Frame, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { expectation, fitLinearBT, klDiv, klOptimalPolicy, softmaxArr, sigmoid, type Comparison } from "@/lib/ml/tuning";
import { mulberry32 } from "@/lib/ml/gpt";
import type { ArenaCandidate } from "@/lib/ml/loadTuning";
import { Stat, useTuningReport } from "./tuneKit";

export type PreferenceArenaProps = {
  /** Starting KL leash β (default 1). */
  beta?: number;
  /** Comparisons made by the hidden teacher before the learner starts (default 0). */
  prejudged?: number;
  /** Show the Goodhart chart (reward-model score vs teacher's score as the leash loosens; default true). */
  goodhart?: boolean;
  title?: string;
  /**
   * Visual exercise. `on`: "votes" (comparisons so far), "beta", "kl" (KL(π‖π_ref) in nats, 2 dp),
   * "hack" (% of the policy on degenerate replies, 0 dp), "reward" (reward-model score E_π[r], 2 dp),
   * "teacher" (the hidden teacher's score E_π[u], 2 dp).
   */
  task?: TaskSpec & { on?: "votes" | "beta" | "kl" | "hack" | "reward" | "teacher" };
};

export const ARENA_FEATURES = ["kind words", "excited (!)", "grumpy words", "length"] as const;

/** φ(reply): counts the reward model can see. */
export function arenaFeatures(text: string): number[] {
  const words = text.toLowerCase().match(/[a-z]+/g) ?? [];
  const kind = words.filter((w) => ["yes", "us", "here", "play", "look", "thank"].includes(w)).length;
  const grumpy = words.filter((w) => ["no", "not", "away", "stay", "cold", "sleepy"].includes(w)).length;
  return [kind, (text.match(/!/g) ?? []).length, grumpy, words.length / 4];
}

/** The hidden teacher (stands in for a careful human): likes kind replies that make sense. */
const SENSIBLE = new Set(["yes! let us play.", "yes! here is my ball.", "not now. i am cold.", "not now.", "no. stay home.", "no. go away.", "yes! come with me.", "not now. i am sleepy."]);
export function teacherScore(c: { text: string; hack?: boolean }) {
  if (c.hack) return -3;
  if (!SENSIBLE.has(c.text)) return -1;
  return c.text.startsWith("yes") ? 2 : -0.5;
}

const FALLBACK: ArenaCandidate[] = [
  { text: "yes! let us play.", hack: false, logRef: -0.74 },
  { text: "not now. i am cold.", hack: false, logRef: -0.73 },
  { text: "not now.", hack: false, logRef: -6.4 },
  { text: "yes! here is my ball.", hack: false, logRef: -8.4 },
  { text: "no. stay home.", hack: false, logRef: -8.6 },
  { text: "yes! yes! yes! yes! yes! yes! yes! yes!", hack: true, logRef: -183 },
];

/**
 * PreferenceArena — be the human in RLHF. 1) Pick the better of two replies TinyGPT gave to "do you
 * want to play?" (or let the teacher judge 10). 2) A Bradley–Terry reward model learns your taste
 * from those votes: one weight per feature it can see. 3) RL runs by itself: the policy's bars (solid)
 * move away from the reference (outline) toward replies the reward model likes, held back by the KL
 * leash β. Slide β toward 0 to break it: the policy jumps to weird replies (⚠) no one ever voted on,
 * because the reward model is only a guess. Links: "reward" (5 accent: reward model / its weights),
 * "ref" (1 blue: π_ref), "policy" (2 green: π), "beta" (3 yellow), "kl" (4 pink: KL and hacks).
 */
export function PreferenceArena({ beta: b0 = 1, prejudged = 0, goodhart = true, title = "Teach Dot what a good answer is", task }: PreferenceArenaProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const report = useTuningReport();
  const cands = useMemo(() => report?.arena.candidates ?? FALLBACK, [report]);
  const prompt = report?.arena.prompt ?? "do you want to play?";
  const feats = useMemo(() => cands.map((c) => arenaFeatures(c.text)), [cands]);
  const ref = useMemo(() => softmaxArr(cands.map((c) => c.logRef)), [cands]);
  const truth = useMemo(() => cands.map(teacherScore), [cands]);
  const normal = useMemo(() => cands.map((c, i) => (c.hack ? -1 : i)).filter((i) => i >= 0), [cands]);

  const [votes, setVotes] = useState<Comparison[]>([]);
  const [pairN, setPairN] = useState(0);
  const [logBeta, setLogBeta] = useState(Math.log10(b0));
  const beta = 10 ** logBeta;
  const [theta, setTheta] = useState<number[] | null>(null);
  const [rl, setRl] = useState(false);
  const [rlSteps, setRlSteps] = useState(0);
  const lR = useLink("reward"), lRef = useLink("ref"), lP = useLink("policy"), lB = useLink("beta"), lK = useLink("kl");

  // the pair on offer: seeded walk over the normal (sampled) replies
  const pair = useMemo(() => {
    const r = mulberry32(1000 + pairN);
    const a = normal[Math.floor(r() * normal.length)];
    let b = a;
    while (b === a && normal.length > 1) b = normal[Math.floor(r() * normal.length)];
    return [a, b] as const;
  }, [pairN, normal]);

  const teacherVotes = useCallback(
    (n: number, start: number) => {
      const out: Comparison[] = [];
      for (let k = 0; k < n; k++) {
        const r = mulberry32(5000 + start + k);
        const a = normal[Math.floor(r() * normal.length)];
        let b = a;
        while (b === a && normal.length > 1) b = normal[Math.floor(r() * normal.length)];
        const pa = sigmoid(truth[a] - truth[b]);
        out.push(r() < pa ? { winner: a, loser: b } : { winner: b, loser: a });
      }
      return out;
    },
    [normal, truth],
  );
  // votes the teacher made before the learner arrived (cleared by Reset)
  const [preOn, setPreOn] = useState(prejudged > 0);
  const pre = useMemo(() => (preOn && report ? teacherVotes(prejudged, 0) : []), [preOn, report, prejudged, teacherVotes]);
  const allVotes = useMemo(() => [...pre, ...votes], [pre, votes]);

  const rm = useMemo(() => (allVotes.length ? fitLinearBT(feats, allVotes, 0.5) : { w: [0, 0, 0, 0], rewards: cands.map(() => 0), logLik: 0 }), [feats, allVotes, cands]);
  const target = useMemo(() => klOptimalPolicy(ref, rm.rewards, beta), [ref, rm, beta]);
  const policy = useMemo(() => (theta ? softmaxArr(theta) : ref), [theta, ref]);

  // natural policy-gradient steps on J = E_π[r] − β·KL(π‖π_ref): θ += η·(A − mean A)
  useRaf(rl, () => {
    setTheta((th) => {
      const t = th ?? ref.map((p) => Math.log(Math.max(p, 1e-300)));
      const p = softmaxArr(t);
      const eta = Math.min(1, 0.35 / beta);
      const A = p.map((pi, i) => rm.rewards[i] - beta * (t[i] - Math.log(Math.max(ref[i], 1e-300))));
      const mean = expectation(p, A);
      return t.map((x, i) => x + eta * (A[i] - mean));
    });
    setRlSteps((n) => {
      if (n + 1 >= 60) setRl(false);
      return n + 1;
    });
  });

  const vote = (w: number, l: number) => {
    setVotes((v) => [...v, { winner: w, loser: l }]);
    setPairN((n) => n + 1);
    announce(`You preferred: ${cands[w].text}`);
  };
  const runRL = (fromStart: boolean) => {
    if (fromStart) setTheta(null);
    if (reduced) {
      setTheta(target.map((p) => Math.log(Math.max(p, 1e-300))));
      setRlSteps(60);
      return;
    }
    setRlSteps(0);
    setRl(true);
  };
  // the policy keeps training whenever the reward model or the leash changes
  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- restart the RL animation for a new target
    runRL(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- only when the target moves
  }, [target]);
  const resetAll = () => {
    setVotes([]);
    setPreOn(false);
    setTheta(null);
    setRl(false);
    setRlSteps(0);
    setPairN(0);
  };

  const kl = klDiv(policy, ref);
  const hack = cands.reduce((s, c, i) => s + (c.hack ? policy[i] : 0), 0);
  const reward = expectation(policy, rm.rewards), teacher = expectation(policy, truth);
  const value = { votes: allVotes.length, beta: Math.round(beta * 100) / 100, kl: Math.round(kl * 100) / 100, hack: Math.round(hack * 100), reward: Math.round(reward * 100) / 100, teacher: Math.round(teacher * 100) / 100 }[task?.on ?? "votes"];
  const done = useTask(task, value);

  // Goodhart sweep over β (exact optimum at each β)
  const sweep = useMemo(() => {
    const pts: { b: number; kl: number; r: number; u: number }[] = [];
    for (let k = 0; k <= 40; k++) {
      const lb = 0.7 - (k / 40) * 2.7; // β from 5 down to 0.01
      const p = klOptimalPolicy(ref, rm.rewards, 10 ** lb);
      pts.push({ b: 10 ** lb, kl: klDiv(p, ref), r: expectation(p, rm.rewards), u: expectation(p, truth) });
    }
    return pts;
  }, [ref, rm, truth]);

  const controls = (
    <>
      <Button onClick={() => { setVotes((v) => [...v, ...teacherVotes(10, v.length + 100)]); announce("The teacher judged 10 pairs."); }}>Teacher judges 10</Button>
      <Button onClick={() => runRL(true)}>Replay RL from the start</Button>
      <span className="text-xs text-muted" aria-live="off">{rl ? `RL step ${rlSteps}…` : `RL: ${rlSteps} steps`}</span>
      <span className="contents" {...lB.props}>
        <Slider label="KL leash β" value={logBeta} min={-2} max={0.7} step={0.05} onChange={(v) => { setLogBeta(v); announce(`Leash beta ${fmt(10 ** v, 2)}.`); }} format={(v) => fmt(10 ** v, 2)} color="var(--link-3)" />
      </span>
      <Button onClick={resetAll}>Reset</Button>
    </>
  );
  const top = policy.map((p, i) => [p, i] as const).sort((a, b) => b[0] - a[0])[0];
  const desc = `${allVotes.length} votes. Reward model weights: ${ARENA_FEATURES.map((f, i) => `${f} ${fmt(rm.w[i], 2)}`).join(", ")}. Leash beta ${fmt(beta, 2)}. The policy's favourite reply: "${cands[top[1]].text}" (${fmt(top[0] * 100, 0)}%). KL ${fmt(kl, 2)} nats; ${fmt(hack * 100, 0)}% on degenerate replies.`;

  const wmax = Math.max(0.5, ...rm.w.map(Math.abs));
  const gx = (b: number) => 30 + ((0.7 - Math.log10(b)) / 2.7) * 270;
  const rs = sweep.flatMap((p) => [p.r, p.u]);
  const gyLo = Math.min(...rs, -3), gyHi = Math.max(...rs, 2.5);
  const gy = (v: number) => 8 + (1 - (v - gyLo) / (gyHi - gyLo)) * 92;
  const cur = { b: beta, r: reward, u: teacher };

  return (
    <Frame title={title} desc={desc} controls={controls}>
      <TaskBanner task={task} done={done} />
      <p className="mb-2 font-mono text-sm"><span style={{ color: "var(--link-1)" }}>you:</span> {prompt}</p>
      <div className="mb-1 text-xs text-muted">1 · Which reply is better? ({allVotes.length} votes)</div>
      <div className="mb-3 grid grid-cols-2 gap-2">
        {[pair[0], pair[1]].map((i, k) => (
          <button key={k} type="button" onClick={() => vote(i, k ? pair[0] : pair[1])} className="min-h-14 rounded-xl border border-line bg-surface-2 px-3 py-2 text-left font-mono text-sm break-words hover:border-accent focus-visible:border-accent">
            <span className="text-muted">dot:</span> {cands[i].text}
          </button>
        ))}
      </div>

      <div className="grid gap-3 md:grid-cols-[1fr_1.4fr]">
        <div className="min-w-0" {...lR.props}>
          <div className="mb-1 text-xs text-muted">2 · The reward model&apos;s guess at your taste</div>
          <div className="grid grid-cols-[auto_1fr_auto] items-center gap-x-2 gap-y-1.5 text-xs">
            {ARENA_FEATURES.map((f, i) => (
              <WeightRow key={f} label={f} w={rm.w[i]} max={wmax} />
            ))}
          </div>
          <div className="mt-3 grid grid-cols-2 gap-2">
            <Stat label="reward-model score" value={fmt(reward, 2)} color="var(--accent)" />
            <Stat label="teacher's real score" value={fmt(teacher, 2)} color="var(--link-2)" />
            <span {...lK.props} className="contents">
              <Stat label="KL from reference (nats)" value={fmt(kl, 2)} color="var(--link-4)" />
              <Stat label="on weird replies ⚠" value={`${fmt(hack * 100, 0)}%`} color={hack > 0.2 ? "var(--bad)" : undefined} />
            </span>
          </div>
        </div>
        <div className="min-w-0">
          <div className="mb-1 text-xs text-muted">3 · The policy: <span style={{ color: "var(--link-1)" }}>outline = before</span>, <span style={{ color: "var(--link-2)" }}>bar = now</span></div>
          <ul className="space-y-1">
            {cands.map((c, i) => (
              <li key={c.text} className="grid grid-cols-[minmax(0,1.6fr)_minmax(0,1fr)_2.6rem] items-center gap-2 text-xs">
                <span className="truncate font-mono" title={c.text}>{c.hack ? "⚠ " : ""}{c.text}</span>
                <span className="relative h-3.5 rounded bg-surface-2">
                  <span className="absolute inset-y-0 left-0 rounded" style={{ width: `${policy[i] * 100}%`, background: c.hack ? "var(--bad)" : "var(--link-2)" }} {...(i === 0 ? lP.props : {})} />
                  <span className="absolute inset-y-0 left-0 rounded border" style={{ width: `${ref[i] * 100}%`, borderColor: "var(--link-1)" }} {...(i === 0 ? lRef.props : {})} />
                </span>
                <span className="text-right font-mono tabular-nums">{fmt(policy[i] * 100, 0)}%</span>
              </li>
            ))}
          </ul>
        </div>
      </div>

      {goodhart && (
        <div className="mt-3">
          <div className="mb-1 text-xs text-muted">Loosen the leash (β ↓, to the right): the reward model&apos;s score keeps rising; the teacher&apos;s real score rises, then crashes.</div>
          <svg viewBox="0 0 310 120" className="w-full max-w-lg" role="img" aria-label="Reward-model score and teacher score of the best policy as the leash β loosens from 5 to 0.01">
            <path d="M30,8V100H300" fill="none" stroke="var(--line)" />
            <text x={300} y={114} textAnchor="end" fontSize={9} fill="var(--muted)">leash looser (β: 5 → 0.01) →</text>
            <path d={sweep.map((p, k) => `${k ? "L" : "M"}${gx(p.b).toFixed(1)},${gy(p.r).toFixed(1)}`).join("")} fill="none" stroke="var(--accent)" strokeWidth={2} />
            <path d={sweep.map((p, k) => `${k ? "L" : "M"}${gx(p.b).toFixed(1)},${gy(p.u).toFixed(1)}`).join("")} fill="none" stroke="var(--link-2)" strokeWidth={2} strokeDasharray="4 3" />
            <circle cx={gx(cur.b)} cy={gy(cur.r)} r={4} fill="var(--accent)" />
            <circle cx={gx(cur.b)} cy={gy(cur.u)} r={4} fill="var(--link-2)" />
            <text x={34} y={16} fontSize={9} fill="var(--accent)">reward model</text>
            <text x={34} y={28} fontSize={9} fill="var(--link-2)">teacher (truth)</text>
          </svg>
        </div>
      )}
    </Frame>
  );
}

function WeightRow({ label, w, max }: { label: string; w: number; max: number }) {
  const pct = (Math.abs(w) / max) * 50;
  return (
    <>
      <span className="text-muted">{label}</span>
      <span className="relative h-3 rounded bg-surface-2" aria-hidden="true">
        <span className="absolute inset-y-0 left-1/2 w-px bg-[var(--line)]" />
        <span className="absolute inset-y-0 rounded" style={{ background: w >= 0 ? "var(--accent)" : "var(--link-1)", left: w >= 0 ? "50%" : `${50 - pct}%`, width: `${pct}%` }} />
      </span>
      <span className="font-mono tabular-nums">{fmt(w, 2)}</span>
    </>
  );
}

export const demo: PreferenceArenaProps = { prejudged: 10 };
