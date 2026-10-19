"use client";
// @visual view
// @height 620
import { useState } from "react";
import { Frame, Button, PlayButton, useRaf } from "../shared";
import { Choice } from "../numbertheory2/svgkit";
import {
  K_PUZZLES,
  K_SOLUTIONS,
  K_TACTICS,
  kernelVerdict,
  kStep,
  leanName,
  showGoal,
  showT,
  startK,
  type KState,
  type KTactic,
} from "@/lib/math/frontiers";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type ProofStepperProps = {
  /** Puzzle ids to offer: "two" (2 + 2 = 4), "add_zero" (n + 0 = n), "zero_add" (0 + n = n), "succ_add" (default all). */
  puzzles?: string[];
  /** Puzzle to start on (default the first offered). */
  start?: string;
  /** Show the "watch" button that plays a correct proof step by step (default true). */
  watch?: boolean;
  title?: string;
  /** on: "solved" puzzles the kernel accepted (default) | "steps" tactics in the current proof | "refused" tactics refused so far | "goals" open goals. */
  task?: TaskSpec & { on?: "solved" | "steps" | "refused" | "goals" };
};

/**
 * A Lean-style proof, checked one tactic at a time. Left: the goal state (variables and hypotheses above
 * ⊢, the claim below). Middle: the tactic buttons — every one is always available, so you can try a
 * wrong move and read the error. Right: the Lean source being written and the kernel's verdict. Here
 * + is defined by recursion on the right (n + 0 = n, n + succ m = succ (n + m)), so n + 0 = n is rfl
 * but 0 + n = n needs induction. `sorry` closes a goal without proof — the theorem then depends on the axiom sorryAx and
 * does not count as proved. "Watch" replays a correct proof step by step.
 * Links: "goal" (slot 5, the claim after ⊢), "hyp" (slot 1, hypotheses / ih), "tactic" (slot 2, the
 * Lean script), "kernel" (slot 3, the kernel verdict).
 */
export function ProofStepper({ puzzles, start, watch = true, title, task }: ProofStepperProps) {
  const list = K_PUZZLES.filter((p) => !puzzles || puzzles.includes(p.id));
  const [pid, setPid] = useState(start && list.some((p) => p.id === start) ? start : list[0].id);
  const P = list.find((p) => p.id === pid)!;
  const [hist, setHist] = useState<{ st: KState; tac?: KTactic }[]>([{ st: startK(P) }]);
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const [solved, setSolved] = useState<Set<string>>(new Set());
  const [refused, setRefused] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [acc, setAcc] = useState(0);
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const Lg = useLink("goal");
  const Lh = useLink("hyp");
  const Lt = useLink("tactic");
  const Lk = useLink("kernel");
  const st = hist[hist.length - 1].st;
  const verdict = kernelVerdict(st);

  const reset = (id: string) => {
    const Q = list.find((p) => p.id === id)!;
    setPid(id);
    setHist([{ st: startK(Q) }]);
    setMsg(null);
    setPlaying(false);
    announce(`New theorem: ${Q.label}`);
  };
  const apply = (tac: KTactic, from = st, h = hist) => {
    const r = kStep(from, tac);
    if (!r.ok) {
      setMsg({ ok: false, text: `error: ${r.msg}` });
      setRefused((n) => n + 1);
      announce(`Refused: ${r.msg}`);
      return false;
    }
    setHist([...h, { st: r.state, tac }]);
    const v = kernelVerdict(r.state);
    const extra = v === "accepted" ? " No goals. Kernel: accepted ✓" : v === "rejected" ? " No goals, but Lean warns: declaration uses 'sorry', so the theorem is not proved." : "";
    setMsg({ ok: v !== "rejected", text: r.msg + extra });
    announce(r.msg + extra);
    if (v === "accepted") setSolved((s) => new Set(s).add(pid));
    return true;
  };

  const sol = K_SOLUTIONS[pid];
  const watchStep = () => {
    // replay from scratch if the current history is not a prefix of the solution
    const done = hist.slice(1).map((x) => x.tac);
    const prefix = done.every((t, i) => t === sol[i]);
    if (!prefix || done.length >= sol.length) {
      const fresh = [{ st: startK(P) }];
      setHist(fresh);
      apply(sol[0], fresh[0].st, fresh);
      return;
    }
    apply(sol[done.length]);
  };
  useRaf(playing, (dt) => {
    const t = acc + dt;
    if (t < 1.1) return setAcc(t);
    setAcc(0);
    const n = hist.length - 1;
    if (n >= sol.length) return setPlaying(false);
    watchStep();
    if (n + 1 >= sol.length) setPlaying(false);
  });

  const value = task?.on === "steps" ? hist.length - 1 : task?.on === "refused" ? refused : task?.on === "goals" ? st.goals.length : solved.size;
  const done = useTask(task, value);
  const goal = st.goals[0];

  return (
    <Frame
      title={title ?? "A proof, checked step by step"}
      desc={`Theorem ${P.label}. ${verdict === "accepted" ? "Kernel accepted the proof." : verdict === "rejected" ? "Not proved: the proof uses sorry." : `${st.goals.length} goal(s) open; current goal ${goal ? showGoal(goal) : ""}.`}`}
      controls={
        <>
          <Choice label="theorem" value={pid} options={list.map((p) => ({ id: p.id, label: `${solved.has(p.id) ? "✓ " : ""}${p.label}` }))} onChange={reset} />
          <div role="group" aria-label="tactics" className="flex w-full flex-wrap gap-1.5">
            {K_TACTICS.map((t) => (
              <button
                key={t}
                type="button"
                onClick={() => apply(t)}
                className={`min-h-11 rounded-lg border px-2.5 py-1 font-mono text-sm hover:border-accent ${t === "sorry" ? "border-dashed border-line text-muted" : "border-line"}`}
              >
                {leanName[t]}
              </button>
            ))}
          </div>
          <Button onClick={() => (hist.length > 1 ? (setHist((h) => h.slice(0, -1)), setMsg(null)) : undefined)}>↶ undo</Button>
          <Button onClick={() => reset(pid)}>reset</Button>
          {watch && (
            <PlayButton
              playing={playing}
              onToggle={() => {
                if (reduced) {
                  // jump straight to the finished proof
                  let s0 = startK(P);
                  const h: { st: KState; tac?: KTactic }[] = [{ st: s0 }];
                  for (const t of sol) {
                    const r = kStep(s0, t);
                    if (!r.ok) break;
                    s0 = r.state;
                    h.push({ st: s0, tac: t });
                  }
                  setHist(h);
                  setSolved((s) => new Set(s).add(pid));
                  setMsg({ ok: true, text: "Kernel: accepted ✓" });
                  return;
                }
                if (!playing && hist.length - 1 >= sol.length) setHist([{ st: startK(P) }]);
                setPlaying((p) => !p);
              }}
            />
          )}
          {watch && <span className="text-sm text-muted">Play = watch a correct proof</span>}
          <p className="w-full text-sm text-muted">Hint: {P.hint}</p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="grid items-start gap-3 md:grid-cols-2">
        <div className="rounded-xl border border-line bg-surface-2 p-3 font-mono text-sm" aria-live="polite">
          <p className="mb-1 text-xs uppercase tracking-widest text-muted">goal state {st.goals.length > 1 && `· ${st.goals.length} goals`}</p>
          {st.goals.length === 0 ? (
            <p className={`text-lg ${verdict === "accepted" ? "text-ok" : "text-bad"}`}>No goals.</p>
          ) : (
            st.goals.map((g, i) => (
              <div key={i} className={i === 0 ? "" : "mt-2 border-t border-line pt-2 opacity-60"}>
                {g.vars.length > 0 && <p className="text-muted">{g.vars.join(" ")} : ℕ</p>}
                {g.hyps.map((h) => (
                  <p key={h.name} style={{ color: "var(--link-1)", fontWeight: Lh.on ? 700 : 400 }} {...Lh.props}>
                    {h.name} : {showT(h.l)} = {showT(h.r)}
                  </p>
                ))}
                <p className="text-base" {...Lg.props}>
                  ⊢{" "}
                  <span className="text-accent" style={{ fontWeight: Lg.on ? 700 : 400 }}>
                    {showGoal(g)}
                  </span>
                </p>
              </div>
            ))
          )}
          {msg && <p className={`mt-2 break-words ${msg.ok ? "text-ok" : "text-bad"}`}>{msg.text}</p>}
        </div>
        <div className="space-y-3">
          <div className="rounded-xl border border-line p-3 font-mono text-sm" {...Lt.props}>
            <p className="mb-1 text-xs uppercase tracking-widest text-muted">Lean source</p>
            <div tabIndex={0} className="overflow-x-auto" aria-label="Lean source code">
              <pre className="whitespace-pre text-xs leading-relaxed" style={{ color: "var(--link-2)", fontWeight: Lt.on ? 700 : 400 }}>
                {`theorem ${pid} ${P.vars.map((v) => `(${v} : ℕ)`).join(" ")}${P.vars.length ? " " : ""}:\n    ${P.label} := by\n`}
                {hist
                  .slice(1)
                  .map((h) => `  ${h.tac ? leanName[h.tac] : ""}`)
                  .join("\n")}
                {verdict === "open" ? "\n  _" : ""}
              </pre>
            </div>
          </div>
          <div
            className="rounded-xl border p-3 font-mono text-sm"
            style={{ borderColor: verdict === "accepted" ? "var(--ok)" : verdict === "rejected" ? "var(--bad)" : "var(--line)" }}
            {...Lk.props}
          >
            <p className="mb-1 text-xs uppercase tracking-widest text-muted">kernel</p>
            <p style={{ color: verdict === "accepted" ? "var(--ok)" : verdict === "rejected" ? "var(--bad)" : "var(--link-3)", fontWeight: Lk.on ? 700 : 400 }}>
              {verdict === "accepted" ? "✓ accepted: every step re-checked" : verdict === "rejected" ? "✗ not proved: declaration uses 'sorry'" : `… waiting: ${st.goals.length} goal(s) open`}
            </p>
            <p className="mt-1 text-xs text-muted">{refused} move(s) refused so far — errors are the checker doing its job.</p>
          </div>
        </div>
      </div>
    </Frame>
  );
}

export const demo: ProofStepperProps = { start: "zero_add" };
