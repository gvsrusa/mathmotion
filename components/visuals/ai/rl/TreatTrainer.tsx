"use client";
// @visual view
// @height 560
import { useEffect, useRef, useState } from "react";
import { Button, Frame, Slider, fmt } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { makeRng } from "@/lib/ml/nn";
import { gradientBanditUpdate, softmaxPrefs } from "@/lib/ml/bandits";
import { Confetti, DotFigure, type Pose } from "./parts";

const TRICKS: { name: string; pose: Pose; anim: string }[] = [
  { name: "sit", pose: "sit", anim: "" },
  { name: "spin", pose: "spin", anim: "rlSpin 700ms ease-in-out" },
  { name: "jump", pose: "jump", anim: "rlJump 600ms cubic-bezier(.3,.7,.4,1)" },
  { name: "wave", pose: "wave", anim: "rlWave 700ms ease-in-out" },
];

export type TreatTrainerProps = {
  /** the trick the lesson asks the learner to teach (default "spin"); used by the task */
  want?: "sit" | "spin" | "jump" | "wave";
  /** learning rate α of the gradient-bandit update (default 0.8) */
  alpha?: number;
  /** show the α slider (default false) */
  showAlpha?: boolean;
  /** show the "treat everything" auto button for the Break-it moment (default true) */
  breakIt?: boolean;
  seed?: number;
  title?: string;
  /** Visual exercise. `on`: "prob" (Dot's chance of doing `want`, 0–1, default), "treats" (treats given), "tries" (tricks performed). */
  task?: TaskSpec & { on?: "prob" | "treats" | "tries" };
};

/**
 * TreatTrainer — you are the trainer and Dot is the puppy. Dot picks a trick (sit, spin, jump, wave) at random
 * according to his current preferences; you press **Treat!** or **No treat**. The reward nudges his preferences
 * with the gradient-bandit rule H_a ← H_a + α (R − R̄)(1[a = A] − π(a)) (Sutton & Barto §2.8) and the bars show
 * the softmax probabilities π. Treat everything and the baseline R̄ catches up: nothing is learned (Break it).
 * Logic: lib/ml/bandits.ts. Reduced motion: no trick animation or confetti.
 * Links: "reward" (3 yellow, the treat button and reward), "policy" (2 green, the probability bars),
 * "baseline" (1 blue, the R̄ marker), "agent" (5 accent, Dot).
 */
export function TreatTrainer(props: TreatTrainerProps) {
  const { want = "spin", alpha: a0 = 0.8, showAlpha = false, breakIt = true, seed = 3, title, task } = props;
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const [alpha, setAlpha] = useState(a0);
  const rng = useRef(makeRng(seed));
  const H = useRef(new Float64Array(4));
  const [probs, setProbs] = useState(() => softmaxPrefs(new Float64Array(4)));
  const [trick, setTrick] = useState(0);
  const [nonce, setNonce] = useState(0);
  const [baseline, setBaseline] = useState(0);
  const [stats, setStats] = useState({ tries: 0, treats: 0, burst: 0 });
  const [auto, setAuto] = useState(false);
  const [mood, setMood] = useState<"ready" | "happy" | "sad">("ready");
  const rL = useLink("reward");
  const pL = useLink("policy");
  const bL = useLink("baseline");
  const aL = useLink("agent");
  const wantIdx = Math.max(0, TRICKS.findIndex((t) => t.name === want));

  const sample = (p: number[]) => {
    let u = rng.current();
    for (let a = 0; a < 4; a++) if ((u -= p[a]) <= 0) return a;
    return 3;
  };
  const respond = (R: number) => {
    const p = gradientBanditUpdate(H.current, trick, R, baseline, alpha);
    const n = stats.tries + 1;
    setBaseline((b) => b + (R - b) / n);
    setProbs(p);
    setStats((s) => ({ tries: n, treats: s.treats + R, burst: R ? s.burst + 1 : s.burst }));
    setMood(R ? "happy" : "sad");
    const next = sample(p);
    setTrick(next);
    setNonce((x) => x + 1);
    if (!auto) announce(`${R ? "Treat" : "No treat"} for ${TRICKS[trick].name}. Now Dot does ${TRICKS[next].name}. Chance of ${want}: ${Math.round(p[wantIdx] * 100)}%.`);
  };
  const reset = () => {
    H.current = new Float64Array(4);
    rng.current = makeRng(seed);
    setProbs(softmaxPrefs(H.current));
    setBaseline(0);
    setStats({ tries: 0, treats: 0, burst: 0 });
    setTrick(0);
    setMood("ready");
    setAuto(false);
  };
  // Break it: an over-generous trainer treats every single trick
  const respondRef = useRef(respond);
  useEffect(() => {
    respondRef.current = respond;
  });
  useEffect(() => {
    if (!auto) return;
    const id = setInterval(() => respondRef.current(1), reduced ? 60 : 260);
    const stop = setTimeout(() => {
      setAuto(false);
      announce("Every trick got a treat. Look at the bars: Dot did not learn any favourite.");
    }, reduced ? 1800 : 7800);
    return () => {
      clearInterval(id);
      clearTimeout(stop);
    };
  }, [auto, reduced, announce]);

  const tv = { prob: probs[wantIdx], treats: stats.treats, tries: stats.tries };
  const done = useTask(task, tv[task?.on ?? "prob"]);
  const t = TRICKS[trick];
  const best = probs.indexOf(Math.max(...probs));

  return (
    <Frame
      title={title ?? `Teach Dot to ${want}: treat the tricks you like`}
      desc={`Dot just did: ${t.name}. Chances: ${TRICKS.map((x, i) => `${x.name} ${Math.round(probs[i] * 100)}%`).join(", ")}. ${stats.treats} treats in ${stats.tries} tries.`}
      controls={
        <>
          {showAlpha && <Slider label="α learn" value={alpha} min={0.05} max={1.5} step={0.05} onChange={setAlpha} format={(v) => fmt(v, 2)} />}
          <div className="flex flex-wrap gap-2">
            {breakIt && <Button pressed={auto} onClick={() => setAuto((x) => !x)}>🍖 treat EVERYTHING (auto)</Button>}
            <Button onClick={reset}>↺ Reset</Button>
          </div>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <style>{`@keyframes rlSpin{to{transform:rotate(360deg)}}@keyframes rlJump{0%,100%{transform:translateY(0)}45%{transform:translateY(-26px)}}@keyframes rlWave{0%,100%{transform:rotate(0)}25%{transform:rotate(-8deg)}75%{transform:rotate(8deg)}}`}</style>
      <div className="grid items-center gap-3 sm:grid-cols-[1fr_1fr]">
        <svg viewBox="0 0 240 190" className="w-full max-w-sm justify-self-center" aria-hidden>
          <ellipse cx={120} cy={168} rx={60} ry={8} fill="var(--line)" />
          <g transform="translate(120 128)" {...aL.props}>
            <g key={nonce} style={{ animation: reduced ? undefined : t.anim, transformBox: "fill-box", transformOrigin: "50% 60%" }}>
              <DotFigure pose={mood === "sad" && t.pose === "sit" ? "oops" : t.pose} s={2.6} on={aL.on} />
            </g>
          </g>
          <text x={120} y={26} textAnchor="middle" fontSize={17} fill="var(--ink)" className="font-mono">
            Dot does: <tspan fill="var(--accent)" fontWeight={700}>{t.name}</tspan>
          </text>
          {mood === "happy" && <text x={190} y={70} fontSize={26} aria-hidden>🦴</text>}
          {mood === "happy" && <text x={44} y={70} fontSize={14} fill="var(--link-3)">yum!</text>}
          {mood === "sad" && <text x={42} y={70} fontSize={14} fill="var(--muted)">hmm…</text>}
          <Confetti burst={auto ? 0 : stats.burst} x={120} y={80} reduced={reduced} n={14} spread={80} />
        </svg>
        <div>
          <div className="mb-3 flex flex-wrap gap-2">
            <span {...rL.props} className="contents">
              <button
                type="button"
                onClick={() => respond(1)}
                disabled={auto}
                className="min-h-12 flex-1 rounded-xl border-2 px-4 py-2 text-base font-semibold disabled:opacity-50"
                style={{ borderColor: "var(--link-3)", color: "var(--link-3)", boxShadow: rL.on ? "0 0 0 3px var(--link-3)" : undefined }}
              >
                🦴 Treat!
              </button>
            </span>
            <button type="button" onClick={() => respond(0)} disabled={auto} className="min-h-12 flex-1 rounded-xl border-2 border-line px-4 py-2 text-base disabled:opacity-50">
              ✋ No treat
            </button>
          </div>
          <ul className="space-y-2" {...pL.props} aria-label="Dot's chance of doing each trick">
            {TRICKS.map((x, i) => (
              <li key={x.name} className="flex items-center gap-2 text-sm">
                <span className={`w-12 shrink-0 font-mono ${i === wantIdx ? "text-accent" : ""}`}>{x.name}</span>
                <span className="relative h-5 flex-1 overflow-hidden rounded bg-surface-2">
                  <span
                    className="absolute inset-y-0 left-0 rounded"
                    style={{ width: `${probs[i] * 100}%`, background: "var(--link-2)", opacity: pL.on ? 1 : i === best ? 0.95 : 0.6, transition: reduced ? undefined : "width 250ms ease-out" }}
                  />
                </span>
                <span className="w-11 shrink-0 text-right font-mono tabular-nums">{Math.round(probs[i] * 100)}%</span>
              </li>
            ))}
          </ul>
          <p className="mt-2 flex flex-wrap gap-x-4 gap-y-1 font-mono text-xs">
            <span style={{ color: "var(--link-3)" }}>treats {stats.treats} / {stats.tries} tries</span>
            <span {...bL.props} style={{ color: "var(--link-1)", fontWeight: bL.on ? 700 : undefined }}>usual reward R̄ {fmt(baseline, 2)}</span>
          </p>
        </div>
      </div>
    </Frame>
  );
}

export const demo: TreatTrainerProps = { want: "spin", showAlpha: true };
