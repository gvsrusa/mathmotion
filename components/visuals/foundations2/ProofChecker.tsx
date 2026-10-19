"use client";
// @visual view
// @height 640
import { useState } from "react";
import { Frame, Button } from "../shared";
import { Choice } from "../numbertheory2/svgkit";
import {
  evalTerm,
  PUZZLES,
  showHyp,
  showProp,
  showPTerm,
  startProof,
  step,
  truthTable,
  type ProofState,
  type Tactic,
} from "@/lib/math/prooflogic";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type ProofCheckerProps = {
  /** Puzzle ids to offer: "id", "mp", "swap", "orl", "trans", "add0", "zeroadd" (default all). */
  puzzles?: string[];
  /** Puzzle to start on. */
  start?: string;
  /** Show the proof term being built (Curry–Howard). */
  showTerm?: boolean;
  /** Show the models side: truth table (propositional) or numeric checks (ℕ). */
  showModels?: boolean;
  title?: string;
  /** on: "solved" number of different puzzles finished (default) | "steps" tactics used in the current proof | "goals" open goals. */
  task?: TaskSpec & { on?: "solved" | "steps" | "goals" };
};

const tacName = (t: Tactic) => ("h" in t ? `${t.t} ${t.h}` : "n" in t ? `${t.t} ${t.n}` : t.t);

/**
 * A tiny Lean-style proof assistant. The goal state shows hypotheses above ⊢ and the claim to prove
 * below. Tactic buttons transform it: intro (assume the left of →), exact h, apply h (work backwards),
 * constructor / cases (∧, ∨), left / right, rfl (both sides compute to the same), unfold (the definition
 * of +), induction n, rw h. Wrong moves are refused with a reason — the checker is the referee.
 * Beside it: the proof term being built (proofs are programs, types are propositions) and the models
 * view (a truth table, or numeric checks for ℕ — evidence, not proof).
 * Links: "goal" (slot 5, the target after ⊢), "hyp" (slot 1, hypotheses), "term" (slot 2, proof term),
 * "model" (slot 3, truth table / checks).
 */
export function ProofChecker({ puzzles, start, showTerm = true, showModels = true, title, task }: ProofCheckerProps) {
  const list = PUZZLES.filter((p) => !puzzles || puzzles.includes(p.id));
  const [pid, setPid] = useState(start && list.some((p) => p.id === start) ? start : list[0].id);
  const P = list.find((p) => p.id === pid)!;
  const [hist, setHist] = useState<{ st: ProofState; tac?: Tactic }[]>([{ st: startProof(P.target, P.vars) }]);
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const [solved, setSolved] = useState<Set<string>>(new Set());
  const announce = useAnnounce();
  const Lg = useLink("goal");
  const Lh = useLink("hyp");
  const Lt = useLink("term");
  const Lm = useLink("model");
  const st = hist[hist.length - 1].st;
  const g = st.goals[0];
  const finished = st.goals.length === 0;

  const choose = (id: string) => {
    const Q = list.find((p) => p.id === id)!;
    setPid(id);
    setHist([{ st: startProof(Q.target, Q.vars) }]);
    setMsg(null);
    announce(`New goal: ${Q.label}`);
  };
  const run = (tac: Tactic) => {
    const r = step(st, tac);
    if (!r.ok) {
      setMsg({ ok: false, text: `✗ ${tacName(tac)}: ${r.msg}` });
      announce(`Refused: ${r.msg}`);
      return;
    }
    setHist((h) => [...h, { st: r.state, tac }]);
    const fin = r.state.goals.length === 0;
    setMsg({ ok: true, text: fin ? `${r.msg} No goals left — Q.E.D.` : r.msg });
    announce(fin ? "Proof complete." : r.msg);
    if (fin) setSolved((s) => new Set(s).add(pid));
  };

  const value = task?.on === "steps" ? hist.length - 1 : task?.on === "goals" ? st.goals.length : solved.size;
  const done = useTask(task, value);

  const tactics: Tactic[] = [];
  if (g) {
    tactics.push({ t: "intro" }, { t: "constructor" }, { t: "left" }, { t: "right" });
    if (g.target.k === "eq") tactics.push({ t: "rfl" }, { t: "unfold" });
    for (const h of g.hyps) {
      if (h.type === "ℕ") tactics.push({ t: "induction", n: h.name });
      else {
        tactics.push({ t: "exact", h: h.name });
        if (h.type.k === "imp") tactics.push({ t: "apply", h: h.name });
        if (h.type.k === "and" || h.type.k === "or") tactics.push({ t: "cases", h: h.name });
        if (h.type.k === "eq") tactics.push({ t: "rw", h: h.name });
      }
    }
  }

  const tt = !P.vars ? truthTable(P.target) : null;
  const natChecks =
    P.vars && P.target.k === "eq"
      ? Array.from({ length: 6 }, (_, n) => {
          const t = P.target as Extract<typeof P.target, { k: "eq" }>;
          return evalTerm(t.l, { n }) === evalTerm(t.r, { n });
        })
      : null;

  return (
    <Frame
      title={title ?? "A tiny proof checker"}
      desc={finished ? `Proof of ${P.label} complete.` : `Goal: ${g ? showProp(g.target) : ""}. ${st.goals.length} goal(s) open.`}
      controls={
        <>
          <Choice label="prove" value={pid} options={list.map((p) => ({ id: p.id, label: `${solved.has(p.id) ? "✓ " : ""}${p.label}` }))} onChange={choose} />
          <div role="group" aria-label="tactics" className="flex w-full flex-wrap gap-1.5">
            {tactics.map((t) => (
              <button
                key={tacName(t)}
                type="button"
                onClick={() => run(t)}
                className="min-h-11 rounded-lg border border-line px-2.5 py-1 font-mono text-sm hover:border-accent"
              >
                {tacName(t)}
              </button>
            ))}
            <Button onClick={() => (hist.length > 1 ? (setHist((h) => h.slice(0, -1)), setMsg(null)) : undefined)}>↶ undo</Button>
            <Button onClick={() => choose(pid)}>reset</Button>
          </div>
          <p className="w-full text-sm text-muted">Hint: {P.hint}</p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="grid items-start gap-3 md:grid-cols-[3fr_2fr]">
        <div className="rounded-xl border border-line bg-surface-2 p-3 font-mono text-sm" aria-live="polite">
          <p className="mb-1 text-xs uppercase tracking-widest text-muted">
            goal state {st.goals.length > 1 && `· ${st.goals.length} goals`}
          </p>
          {finished ? (
            <p className="text-lg text-ok">No goals. ∎</p>
          ) : (
            st.goals.map((gl, i) => (
              <div key={gl.id} className={i === 0 ? "" : "mt-2 border-t border-line pt-2 opacity-60"}>
                {gl.hyps.map((h) => (
                  <p key={h.name} style={{ color: "var(--link-1)", fontWeight: Lh.on ? 700 : 400 }} {...Lh.props}>
                    {showHyp(h)}
                  </p>
                ))}
                <p className="text-base" {...Lg.props}>
                  ⊢ <span className="text-accent" style={{ fontWeight: Lg.on ? 700 : 400 }}>{showProp(gl.target)}</span>
                </p>
              </div>
            ))
          )}
          {msg && <p className={`mt-2 ${msg.ok ? "text-ok" : "text-bad"}`}>{msg.text}</p>}
          {hist.length > 1 && <p className="mt-2 text-xs text-muted">by {hist.slice(1).map((h) => h.tac && tacName(h.tac)).join("; ")}</p>}
        </div>
        <div className="space-y-3">
          {showTerm && (
            <div className="rounded-xl border border-line p-3 font-mono text-sm" {...Lt.props}>
              <p className="mb-1 text-xs uppercase tracking-widest text-muted">proof term (a program)</p>
              <p className="break-words" style={{ color: "var(--link-2)", fontWeight: Lt.on ? 700 : 400 }}>
                {showPTerm(st.term, g?.id)}
              </p>
              <p className="mt-1 text-xs text-muted">? = a hole still to fill · ?◆ = the current goal</p>
            </div>
          )}
          {showModels && (
            <div className="rounded-xl border border-line p-3 font-mono text-sm" {...Lm.props}>
              <p className="mb-1 text-xs uppercase tracking-widest text-muted">models (truth)</p>
              {tt && (
                <div tabIndex={0} className="overflow-x-auto" aria-label="truth table">
                  <table className="text-xs" style={{ color: "var(--link-3)" }}>
                    <thead>
                      <tr>
                        {Object.keys(tt[0].v).map((k) => (
                          <th key={k} className="px-1.5">
                            {k}
                          </th>
                        ))}
                        <th className="px-1.5">claim</th>
                      </tr>
                    </thead>
                    <tbody>
                      {tt.map((r, i) => (
                        <tr key={i}>
                          {Object.values(r.v).map((b, j) => (
                            <td key={j} className="px-1.5 text-center">
                              {b ? "T" : "F"}
                            </td>
                          ))}
                          <td className="px-1.5 text-center">{r.value ? "T" : "F"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  <p className="mt-1 text-xs text-muted">True in all {tt.length} rows: a tautology.</p>
                </div>
              )}
              {natChecks && (
                <p style={{ color: "var(--link-3)" }}>
                  n = 0…5: {natChecks.map((ok) => (ok ? "✓" : "✗")).join(" ")}
                  <span className="block text-xs text-muted">Checks are evidence; only the proof covers every n.</span>
                </p>
              )}
            </div>
          )}
        </div>
      </div>
    </Frame>
  );
}

export const demo: ProofCheckerProps = { start: "mp" };
