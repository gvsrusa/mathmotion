"use client";
// @visual view
// @height 900
// A ReAct agent (Yao et al. 2023) in a sandboxed toy world: Gemma 4's recorded Thought / Action
// steps (public/ml/fixtures/agent.json, scripts/ml/record-fixtures.mjs) replayed around the
// think → act → observe loop. Every Observation is recomputed live by the same pure tools the
// recording used (lib/ml/llmapps.ts runTool over lib/ml/gridville.ts FACTS). Written from scratch.
import { useEffect, useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider } from "../../shared";
import { Pills } from "../aiKit";
import { LlmBadge } from "../llm/LlmBadge";
import { Stamp, useAppFixture } from "./kit";
import { Mascot } from "@/components/visuals/Mascot";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { AGENT_SCENARIOS, AGENT_TASKS, FACTS, type AgentScenario } from "@/lib/ml/gridville";
import { loopGuard, parseAnswer, runTool, splitStep, type AgentAction } from "@/lib/ml/llmapps";

export type AgentLoopProps = {
  /** "normal" (default), "broken-calculator" or "busy-lookup" */
  scenario?: AgentScenario;
  /** loop guard: most steps the agent may take (default 10) */
  maxSteps?: number;
  /** also stop when the same tool call repeats this many times in a row (0 = off, default 3) */
  repeatLimit?: number;
  /** show the "try the tools yourself" console (default true) */
  console?: boolean;
  title?: string;
  /**
   * Visual exercise. `on`: "steps" (steps replayed so far), "final" (1 once a final answer is shown),
   * "guard" (1 when the loop guard stopped the agent), "maxSteps", "calls" (tool calls you made in
   * the console).
   */
  task?: TaskSpec & { on?: "steps" | "final" | "guard" | "maxSteps" | "calls" };
};

const PHASES = ["think", "act", "observe"] as const;
const PHASE_COLOR = { think: "var(--link-1)", act: "var(--accent)", observe: "var(--link-2)" };
const TILES: { key: string; label: string }[] = [
  { key: "friends", label: "Friends" },
  { key: "cinnamon loop", label: "Bakery" },
  { key: "bus", label: "Bus stop" },
  { key: "observatory", label: "Observatory" },
  { key: "piggy bank", label: "Piggy bank" },
];
const factKey = (text: string) => Object.entries(FACTS).find(([, v]) => v === text)?.[0];
const actionText = (a: AgentAction) => (a.kind === "tool" ? `${a.tool}[${a.arg}]` : a.kind === "final" ? "Final Answer" : "(no action)");

/**
 * AgentLoop: an LLM agent solving a small errand in Gridville with two tools, lookup[thing] and
 * calculator[sum]. Step (or Play) walks the recorded run of Google Gemma 4 around the loop: Think
 * (blue: its written reasoning), Act (accent: one tool call), Observe (green: what the tool
 * returned; recomputed live in your browser by the same sandboxed tool). The town tiles light up as
 * the agent looks things up, the calculator shows its last sum, and the final answer is checked.
 * Break it: "Calculator broken" (watch it notice the error and do the arithmetic itself) and
 * "Lookup always busy" (it keeps retrying; the loop guard — max steps or the same call repeated —
 * stops it, and on its own it eventually gives up). A console lets you call the tools yourself.
 * Link ids: "think" (1 blue), "act" (5 accent), "observe" (2 green), "guard" (4 pink).
 */
export function AgentLoop({ scenario: s0 = "normal", maxSteps: max0 = 10, repeatLimit: rep0 = 3, console: showConsole = true, title = "Think → act → observe", task }: AgentLoopProps) {
  const fx = useAppFixture("agent");
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [scenario, setScenario] = useState<AgentScenario>(s0);
  const [maxSteps, setMaxSteps] = useState(max0);
  const [repeat, setRepeat] = useState(rep0);
  const [pos, setPos] = useState(reduced ? 999 : 1); // phases revealed
  const [playing, setPlaying] = useState(false);
  const [cmd, setCmd] = useState("");
  const [calls, setCalls] = useState<{ a: string; out: string; ok: boolean }[]>([]);
  const thL = useLink("think"), acL = useLink("act"), obL = useLink("observe"), guL = useLink("guard");
  const T = AGENT_TASKS[0];
  const rec = fx?.traces?.[`${T.id}|${scenario}`];

  // steps → phases, with live tool results and the loop guard applied
  const plan = useMemo(() => {
    const steps = (rec?.steps ?? []).map((s, i) => {
      const { thought, action } = splitStep(s.text);
      const obs = action.kind === "tool" ? runTool(action, FACTS, scenario) : null;
      return { i, thought, action, obs, matches: !obs || obs.text === s.obs };
    });
    const keys = steps.map((s) => (s.action.kind === "tool" ? `${s.action.tool}[${s.action.arg.toLowerCase()}]` : `step-${s.i}`));
    const g = loopGuard(keys, maxSteps, repeat > 0 ? repeat : Infinity);
    const until = g.stop ? (g.reason === "repeat" ? g.at + 1 : g.at) : steps.length;
    const phases: { step: number; phase: (typeof PHASES)[number] }[] = [];
    steps.slice(0, until).forEach((s) => {
      phases.push({ step: s.i, phase: "think" });
      if (s.action.kind === "tool") phases.push({ step: s.i, phase: "act" }, { step: s.i, phase: "observe" });
    });
    return { steps, guard: g, until, phases };
  }, [rec, scenario, maxSteps, repeat]);

  const shown = Math.min(pos, plan.phases.length);
  const cur = plan.phases[shown - 1];
  const finished = shown >= plan.phases.length && plan.phases.length > 0;
  const last = plan.steps[plan.until - 1];
  const finalAnswer = finished && last?.action.kind === "final" ? last.action.answer : null;
  const guardFired = finished && plan.guard.stop;
  const stepsShown = cur ? cur.step + 1 : 0;

  const isPlaying = playing && shown < plan.phases.length;
  useEffect(() => {
    if (!isPlaying) return;
    const id = setTimeout(() => setPos((p) => p + 1), 750);
    return () => clearTimeout(id);
  }, [isPlaying, shown]);

  useEffect(() => {
    if (finalAnswer) announce(`Final answer: ${finalAnswer}`);
    else if (guardFired) announce(`Loop guard stopped the agent after ${plan.until} steps.`);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [finalAnswer, guardFired]);

  const value = task?.on === "final" ? (finalAnswer ? 1 : 0) : task?.on === "guard" ? (guardFired ? 1 : 0) : task?.on === "maxSteps" ? maxSteps : task?.on === "calls" ? calls.length : stepsShown;
  const done = useTask(task, value);

  // town state from the observations seen so far
  const lit = new Set<string>();
  let calc: { expr: string; out: string; ok: boolean } | null = null;
  for (const ph of plan.phases.slice(0, shown)) {
    const s = plan.steps[ph.step];
    if (ph.phase !== "observe" || !s.obs || s.action.kind !== "tool") continue;
    if (s.action.tool === "lookup") {
      const k = factKey(s.obs.text);
      if (k) lit.add(k === "bus ticket" ? "bus" : k);
    } else calc = { expr: s.action.arg, out: s.obs.text, ok: s.obs.ok };
  }

  const reset = (sc = scenario) => {
    setScenario(sc);
    setPos(reduced ? 999 : 1);
    setPlaying(false);
  };

  // ring geometry
  const R = 70, C = 100;
  const node = (i: number, r = R) => {
    const a = -Math.PI / 2 + (i * 2 * Math.PI) / 3;
    return [C + r * Math.cos(a), C + r * Math.sin(a)];
  };
  const phaseIdx = cur ? PHASES.indexOf(cur.phase) : 0;
  const [dx, dy] = node(phaseIdx, R - 36); // Dot sits just inside the active node
  const right = finalAnswer ? parseAnswer(finalAnswer) === 9 : false;

  function runConsole(tool: "lookup" | "calculator") {
    const arg = cmd.trim();
    if (!arg) return;
    const out = runTool({ kind: "tool", tool, arg }, FACTS, scenario);
    setCalls((c) => [{ a: `${tool}[${arg}]`, out: out.text, ok: out.ok }, ...c].slice(0, 4));
    announce(out.text);
  }

  return (
    <Frame
      title={title}
      desc={`Task: ${T.goal} Scenario: ${AGENT_SCENARIOS.find((s) => s.id === scenario)?.label}. ${stepsShown} of ${plan.steps.length} recorded steps shown. ${cur ? `Now: ${cur.phase}.` : ""} ${finalAnswer ? `Final answer: ${finalAnswer}.` : ""} ${guardFired ? "The loop guard stopped the agent." : ""}`}
      controls={
        <>
          <Pills label="World" value={scenario} options={AGENT_SCENARIOS.map((s) => ({ v: s.id, label: s.label }))} onChange={(v) => reset(v)} />
          <Button onClick={() => setPos((p) => Math.min(p + 1, plan.phases.length))}>⏭ Step</Button>
          <PlayButton
            playing={isPlaying}
            onToggle={() => {
              if (finished) setPos(1);
              setPlaying(!isPlaying);
            }}
          />
          <Button onClick={() => reset()}>↺ Reset</Button>
          <div className="flex w-full flex-wrap items-center gap-x-5 gap-y-3" {...guL.props}>
            <Slider label="Loop guard: max steps" value={maxSteps} min={2} max={12} step={1} onChange={setMaxSteps} color="var(--link-4)" />
            <Pills label="Stop on repeats" value={repeat} options={[{ v: 0, label: "off" }, { v: 2, label: "2 in a row" }, { v: 3, label: "3 in a row" }]} onChange={setRepeat} />
          </div>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <p className="rounded-xl border border-line bg-surface-2 px-3 py-2 text-sm">
        <span className="mr-1 font-mono text-xs text-muted">task</span>
        {T.goal}
      </p>

      <div className="mt-3 grid items-start gap-4 sm:grid-cols-[12rem_minmax(0,1fr)]">
        <svg viewBox="0 0 200 200" className="mx-auto w-44 sm:w-full" role="img" aria-label={`Agent loop, now at ${cur?.phase ?? "start"}, step ${stepsShown}`}>
          <circle cx={C} cy={C} r={R} fill="none" stroke="var(--line)" strokeWidth={10} />
          {PHASES.map((p, i) => {
            const [x, y] = node(i);
            const on = cur?.phase === p;
            const L = p === "think" ? thL : p === "act" ? acL : obL;
            return (
              <g key={p} {...L.props}>
                <circle cx={x} cy={y} r={on ? 27 : 24} fill="var(--surface)" stroke={PHASE_COLOR[p]} strokeWidth={on || L.on ? 4 : 2} className="transition-all duration-300 motion-reduce:transition-none" />
                <text x={x} y={y + 4} fontSize={10.5} textAnchor="middle" fill={PHASE_COLOR[p]} fontWeight={on ? 700 : 400}>
                  {p}
                </text>
              </g>
            );
          })}
          <circle cx={dx} cy={dy} r={5} fill="var(--accent)" stroke="var(--ink)" strokeWidth={1.5} style={{ transition: reduced ? undefined : "cx 0.45s ease, cy 0.45s ease" }} />
          <text x={C} y={C - 4} fontSize={11} textAnchor="middle" fill="var(--muted)">
            step
          </text>
          <text x={C} y={C + 16} fontSize={20} textAnchor="middle" fill="var(--ink)" fontFamily="ui-monospace, monospace">
            {stepsShown}/{maxSteps}
          </text>
        </svg>

        <div className="min-w-0">
          <div className="grid grid-cols-3 gap-1.5 sm:grid-cols-6" aria-label="Gridville">
            {TILES.map((t) => (
              <div key={t.key} className={`rounded-lg border px-1.5 py-2 text-center text-xs transition-colors duration-300 motion-reduce:transition-none ${lit.has(t.key) ? "border-[var(--link-2)] bg-[var(--link-2)]/15 text-ink" : "border-line text-muted"}`}>
                {t.label}
              </div>
            ))}
            <div className={`col-span-3 rounded-lg border px-2 py-1.5 font-mono text-xs sm:col-span-1 ${calc ? (calc.ok ? "border-accent" : "border-bad") : "border-line text-muted"}`} aria-label="Calculator display">
              <span className="block text-[10px] text-muted">calculator</span>
              {calc ? (calc.ok ? `${calc.expr} = ${calc.out}` : "battery empty") : "—"}
            </div>
          </div>

          <ol className="mt-3 max-h-80 space-y-2 overflow-y-auto pr-1" tabIndex={0} aria-label="Agent trace" aria-live="polite">
            {plan.steps.slice(0, stepsShown).map((s) => {
              const showAct = plan.phases.slice(0, shown).some((p) => p.step === s.i && p.phase === "act");
              const showObs = plan.phases.slice(0, shown).some((p) => p.step === s.i && p.phase === "observe");
              return (
                <li key={s.i} className="rounded-lg border border-line p-2 text-sm">
                  <p>
                    <span className="mr-1 font-mono text-xs" style={{ color: "var(--link-1)" }}>
                      {s.i + 1}. think
                    </span>
                    {s.thought || <span className="text-muted">(no words)</span>}
                  </p>
                  {s.action.kind === "final" && (
                    <p className="mt-1 font-mono text-sm text-accent">
                      Final Answer: {s.action.answer}
                    </p>
                  )}
                  {showAct && (
                    <p className="mt-1">
                      <span className="mr-1 font-mono text-xs text-accent">act</span>
                      <code className="rounded bg-accent/15 px-1.5 py-0.5 font-mono text-xs">{actionText(s.action)}</code>
                    </p>
                  )}
                  {showObs && s.obs && (
                    <p className="mt-1">
                      <span className="mr-1 font-mono text-xs" style={{ color: "var(--link-2)" }}>
                        observe
                      </span>
                      <span className={s.obs.ok ? "" : "text-bad"}>{s.obs.text}</span>
                    </p>
                  )}
                </li>
              );
            })}
          </ol>

          <div className="mt-2 flex flex-wrap items-center gap-2">
            {rec && <LlmBadge source="recorded" model="gemma" provider="workers-ai" date={fx?.recordedAt} />}
            {finalAnswer && <Stamp ok={right} label={right ? `right: ${T.truth}` : parseAnswer(finalAnswer) === null ? "gave up: no answer" : `not quite (${T.truth})`} />}
            {guardFired && (
              <span className="rounded-full border border-[var(--link-4)] px-2 py-0.5 font-mono text-xs" style={{ color: "var(--link-4)" }}>
                loop guard stopped it: {plan.guard.stop && plan.guard.reason === "repeat" ? `same call ${repeat}× in a row` : `max ${maxSteps} steps`}
              </span>
            )}
            {finished && !finalAnswer && !guardFired && <span className="text-xs text-muted">Recording ends here.</span>}
          </div>
          {fx === undefined && <p className="text-sm text-muted">Loading the recording…</p>}
        </div>
      </div>

      {showConsole && (
        <div className="mt-4 rounded-xl border border-dashed border-line p-3">
          <div className="flex flex-wrap items-center gap-3">
            <Mascot pose="point" size={52} />
            <p className="min-w-0 flex-1 text-sm">Your turn: be the agent. Type a thing to look up (try “bus”) or a sum (try “25 - 16”).</p>
          </div>
          <form
            className="mt-2 flex flex-wrap gap-2"
            onSubmit={(e) => {
              e.preventDefault();
              runConsole(/^[\d\s+\-*/×x÷().]+$/.test(cmd) ? "calculator" : "lookup");
            }}
          >
            <input value={cmd} onChange={(e) => setCmd(e.target.value)} maxLength={60} aria-label="Tool input" placeholder="bus  or  (3 + 1) * 3" className="min-h-11 min-w-0 flex-1 basis-40 rounded-lg border border-line bg-bg px-3 py-2 font-mono text-sm" />
            <Button onClick={() => runConsole("lookup")}>lookup[…]</Button>
            <Button onClick={() => runConsole("calculator")}>calculator[…]</Button>
          </form>
          <ul className="mt-2 space-y-1 font-mono text-xs">
            {calls.map((c, i) => (
              <li key={i}>
                <span className="text-accent">{c.a}</span> → <span className={c.ok ? "" : "text-bad"}>{c.out}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </Frame>
  );
}

export const demo: AgentLoopProps = { scenario: "normal" };
