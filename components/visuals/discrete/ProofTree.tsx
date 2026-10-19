"use client";
// @visual ssr
// @height 560
import { useMemo, useState } from "react";
import { Button, Frame } from "../shared";
import { TF } from "./kit";
import { RULES, applyRule, counterexample, equivalent, parseProp, same, show, type Prop, type Rule } from "@/lib/math/discrete";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type ProofTreeProps = {
  /** premises (given facts), e.g. ["p → q", "q → r", "p"] */
  premises?: string[];
  /** the statement to prove */
  goal?: string;
  /** rule buttons offered (default: MP, MT, HS, DS, AndI, AndE plus the two fallacies AC, DA) */
  rules?: Rule[];
  title?: string;
  /** on: "solved" = 1 once the goal is derived, "lines" = number of derived lines, "caught" = fallacies tried (and refuted) */
  task?: TaskSpec & { on?: "solved" | "lines" | "caught" };
};

type Line = { p: Prop; rule: Rule | "premise"; from: number[] };

function Tree({ lines, i, goal }: { lines: Line[]; i: number; goal?: Prop }) {
  const l = lines[i];
  const isGoal = goal && same(l.p, goal);
  return (
    <div className="flex flex-col items-center">
      {l.from.length > 0 && (
        <div className="flex items-end gap-3 sm:gap-5">
          {l.from.map((j) => (
            <Tree key={j} lines={lines} i={j} goal={goal} />
          ))}
        </div>
      )}
      <div className={`flex items-center gap-1 ${l.from.length ? "mt-1 border-t-2 border-ink pt-1" : ""}`}>
        <span className={`whitespace-nowrap rounded px-1.5 font-mono text-sm ${isGoal ? "bg-accent/15 font-bold text-accent" : l.rule === "premise" ? "text-[var(--link-1)]" : "text-ink"}`}>
          {show(l.p)}
        </span>
        {l.from.length > 0 && <span className="whitespace-nowrap text-xs text-muted">{l.rule}</span>}
      </div>
    </div>
  );
}

/**
 * Proof builder. Start from premises (blue); select one or two lines and press a rule to derive a
 * new line. Every step is checked: a line that doesn't fit the rule's pattern is refused, and the
 * two famous fallacies (affirming the consequent, denying the antecedent) are refuted with a
 * concrete counterexample row from the truth table. The derivation is drawn as a proof tree
 * (premises at the leaves, the conclusion at the root). Props: premises, goal, rules,
 * task { on: "solved" | "lines" | "caught" }. Links: "premise" (1, blue leaves), "goal" (5).
 */
export function ProofTree({ premises = ["p → q", "q → r", "p"], goal = "r", rules = ["MP", "MT", "HS", "DS", "AndI", "AndE", "AC", "DA"], title = "Build a proof", task }: ProofTreeProps) {
  const start = useMemo<Line[]>(() => premises.map((s) => ({ p: parseProp(s), rule: "premise", from: [] })), [premises]);
  const g = useMemo(() => parseProp(goal), [goal]);
  const [lines, setLines] = useState<Line[]>(start);
  const [sel, setSel] = useState<number[]>([]);
  const [msg, setMsg] = useState<{ tone: "ok" | "bad" | "info"; text: string }>({ tone: "info", text: "Select one or two lines, then press a rule." });
  const [caught, setCaught] = useState(0);
  const announce = useAnnounce();
  const lP = useLink("premise");
  const lG = useLink("goal");

  const isGoal = (p: Prop) => same(p, g) || equivalent(p, g);
  const goalAt = lines.findIndex((l) => isGoal(l.p));
  const solved = goalAt >= 0;
  const derived = lines.length - start.length;
  const value = task?.on === "lines" ? derived : task?.on === "caught" ? caught : solved ? 1 : 0;
  const done = useTask(task, value);

  const say = (tone: "ok" | "bad" | "info", text: string) => {
    setMsg({ tone, text });
    announce(text);
  };
  const toggle = (i: number) => setSel((s) => (s.includes(i) ? s.filter((x) => x !== i) : [...s, i].slice(-2)));
  const apply = (rule: Rule) => {
    const ps = sel.map((i) => lines[i].p);
    const r = applyRule(rule, ps);
    if (!r.ok) return say("bad", r.msg);
    if (!RULES[rule].valid) {
      const ce = counterexample(ps, r.out[0]);
      setCaught((c) => c + 1);
      return say(
        "bad",
        ce
          ? `✗ ${RULES[rule].name} is not a valid rule. Counterexample: ${Object.entries(ce).map(([k, v]) => `${k} = ${TF(v)}`).join(", ")} makes ${ps.map((p) => show(p)).join(" and ")} true but ${show(r.out[0])} false.`
          : `✗ ${RULES[rule].name} is not a valid rule (it only happens to work here).`,
      );
    }
    const fresh = r.out.filter((p) => !lines.some((l) => same(l.p, p)));
    if (!fresh.length) return say("info", `You already have ${r.out.map((p) => show(p)).join(" and ")}.`);
    const next = [...lines, ...fresh.map((p) => ({ p, rule, from: [...sel] }))];
    setLines(next);
    setSel([]);
    const hit = fresh.some(isGoal);
    say("ok", hit ? `✓ ${show(g)} proved! Every step followed a valid rule.` : `✓ ${RULES[rule].name} gives ${fresh.map((p) => show(p)).join(" and ")}.`);
  };
  const undo = () => {
    if (lines.length > start.length) {
      setLines(lines.slice(0, -1));
      setSel([]);
      say("info", "Removed the last line.");
    }
  };
  const root = solved ? goalAt : lines.length - 1;

  return (
    <Frame
      title={title}
      desc={`Premises: ${premises.join("; ")}. Goal: ${goal}. ${lines.length} lines; ${solved ? "goal proved" : "goal not yet proved"}. ${msg.text}`}
      controls={
        <>
          <div className="flex flex-wrap gap-2" role="group" aria-label="Inference rules">
            {rules.map((r) => (
              <button
                key={r}
                type="button"
                onClick={() => apply(r)}
                title={RULES[r].form}
                className={`min-h-11 rounded-lg border px-2.5 py-1.5 text-left text-xs hover:border-accent ${RULES[r].valid ? "border-line" : "border-dashed border-bad/70"}`}
              >
                <span className="block text-sm">{RULES[r].name}</span>
                <span className="font-mono text-muted">{RULES[r].form}</span>
              </button>
            ))}
          </div>
          <Button onClick={undo}>↶ undo</Button>
          <Button onClick={() => { setLines(start); setSel([]); say("info", "Back to the premises."); }}>↺ reset</Button>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <p className="mb-2 text-sm">
        Goal: <span className="font-mono font-bold text-accent" {...lG.props} style={{ outline: lG.on ? "2px solid var(--accent)" : undefined }}>{show(g)}</span>
      </p>
      <ol className="mb-3 flex flex-col gap-1" aria-label="Proof lines">
        {lines.map((l, i) => {
          const on = sel.includes(i);
          const prem = l.rule === "premise";
          return (
            <li key={i}>
              <button
                type="button"
                aria-pressed={on}
                onClick={() => toggle(i)}
                {...(prem ? lP.props : {})}
                className={`flex min-h-11 w-full items-center gap-3 rounded-lg border px-3 py-1.5 text-left font-mono text-sm ${on ? "border-accent bg-accent/10" : "border-line"}`}
                style={prem && lP.on ? { borderColor: "var(--link-1)", borderWidth: 2 } : undefined}
              >
                <span className="w-5 text-muted">{i + 1}.</span>
                <span className={prem ? "text-[var(--link-1)]" : isGoal(l.p) ? "font-bold text-accent" : ""}>{show(l.p)}</span>
                <span className="ml-auto font-sans text-xs text-muted">{prem ? "premise" : `${RULES[l.rule as Rule].name} (${l.from.map((j) => j + 1).join(", ")})`}</span>
              </button>
            </li>
          );
        })}
      </ol>
      <p aria-live="off" className={`mb-3 min-h-10 rounded-lg border px-3 py-2 text-sm ${msg.tone === "ok" ? "border-ok text-ok" : msg.tone === "bad" ? "border-bad text-bad" : "border-line text-muted"}`}>
        {msg.text}
      </p>
      <div className="overflow-x-auto pb-1" tabIndex={0} role="region" aria-label={`${title}: proof tree`}>
        {derived > 0 ? (
          <div className="mx-auto w-max px-2">
            <Tree lines={lines} i={root} goal={g} />
          </div>
        ) : (
          <p className="text-center text-sm text-muted">The proof tree grows here as you derive lines.</p>
        )}
      </div>
    </Frame>
  );
}

export const demo: ProofTreeProps = { premises: ["p → q", "q → r", "p"], goal: "r" };
