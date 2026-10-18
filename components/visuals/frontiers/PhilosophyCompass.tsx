"use client";
// @visual view
// @height 640
import { useState } from "react";
import { Frame, Button } from "../shared";
import { Choice } from "../numbertheory2/svgkit";
import { closestSchool, compassPoint, SCHOOLS, STATEMENTS, type Stance } from "@/lib/math/frontiers";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type PhilosophyCompassProps = {
  /** Statement shown first: "lem", "inf", "humans", "ch", "game", "construct" (default "lem"). */
  statement?: string;
  /** Let the reader answer and place their own dot (default true). */
  quiz?: boolean;
  title?: string;
  /** on: "answered" statements you answered (default) | "accepts" how many schools accept the selected statement | "rejects" how many reject it. */
  task?: TaskSpec & { on?: "answered" | "accepts" | "rejects" };
};

const S = 400;
const PAD = 46;
const toX = (x: number) => PAD + ((x + 1) / 2) * (S - 2 * PAD);
const toY = (y: number) => S - PAD - ((y + 1) / 2) * (S - 2 * PAD);
const stanceCol = (s: Stance) => (s > 0 ? "var(--ok)" : s < 0 ? "var(--bad)" : "var(--muted)");
const stanceWord = (s: Stance) => (s > 0 ? "accepts" : s < 0 ? "rejects" : "shrugs");

/**
 * A map of four philosophies of mathematics. Left↔right: is math invented (a human creation) or
 * discovered (it was there before us)? Down↔up: only constructive reasoning, or all of classical logic
 * (excluded middle, completed infinities)? Pick a statement — like "every statement is true or false" —
 * and each school's dot turns green (accepts), red (rejects) or grey (shrugs), with its reason. Answer
 * the statements yourself and your own orange dot lands on the map near the school you agree with most.
 * Links: "realism" (slot 1, the invented↔discovered axis), "logic" (slot 2, the constructive↔classical
 * axis), "school" (slot 3, the four school dots), "you" (slot 5, your position).
 */
export function PhilosophyCompass({ statement = "lem", quiz = true, title, task }: PhilosophyCompassProps) {
  const [sid, setSid] = useState(STATEMENTS.some((s) => s.id === statement) ? statement : "lem");
  const [ans, setAns] = useState<Partial<Record<string, Stance>>>({});
  const announce = useAnnounce();
  const Lr = useLink("realism");
  const Ll = useLink("logic");
  const Ls = useLink("school");
  const Ly = useLink("you");
  const st = STATEMENTS.find((s) => s.id === sid)!;
  const answered = Object.keys(ans).length;
  const best = answered ? closestSchool(ans).school : null;
  const you = answered ? compassPoint(ans) : null;
  const bestLabel = SCHOOLS.find((s) => s.id === best)?.label;

  const answer = (a: Stance) => {
    const next = { ...ans, [sid]: a };
    setAns(next);
    const b = SCHOOLS.find((s) => s.id === closestSchool(next).school)!;
    announce(`Answer recorded. Closest school so far: ${b.label}.`);
    const i = STATEMENTS.findIndex((s) => s.id === sid);
    const nxt = STATEMENTS.slice(i + 1).find((s) => next[s.id] === undefined) ?? STATEMENTS.find((s) => next[s.id] === undefined);
    if (nxt) setSid(nxt.id);
  };

  const accepts = SCHOOLS.filter((s) => st.stance[s.id] > 0).length;
  const rejects = SCHOOLS.filter((s) => st.stance[s.id] < 0).length;
  const value = task?.on === "accepts" ? accepts : task?.on === "rejects" ? rejects : answered;
  const done = useTask(task, value);

  return (
    <Frame
      title={title ?? "Invented or discovered?"}
      desc={`Statement: ${st.text} ${SCHOOLS.map((s) => `${s.label} ${stanceWord(st.stance[s.id])}`).join(", ")}. ${answered ? `You answered ${answered}; closest school ${bestLabel}.` : ""}`}
      controls={
        <>
          <Choice label="statement" value={sid} options={STATEMENTS.map((s, i) => ({ id: s.id, label: `${ans[s.id] !== undefined ? "✓" : ""}${i + 1}` }))} onChange={setSid} />
          {quiz && (
            <div role="group" aria-label="your answer" className="flex flex-wrap items-center gap-1.5">
              <span className="mr-1 text-sm text-muted">you</span>
              <Button pressed={ans[sid] === 1} onClick={() => answer(1)}>
                agree
              </Button>
              <Button pressed={ans[sid] === 0} onClick={() => answer(0)}>
                unsure
              </Button>
              <Button pressed={ans[sid] === -1} onClick={() => answer(-1)}>
                disagree
              </Button>
              {answered > 0 && <Button onClick={() => setAns({})}>clear</Button>}
            </div>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <p className="mb-2 rounded-lg border border-line px-3 py-2 text-sm" aria-live="polite">
        <span className="font-mono text-xs text-muted">{STATEMENTS.indexOf(st) + 1}. </span>“{st.text}”
      </p>
      <div className="grid items-start gap-3 md:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <svg viewBox={`0 0 ${S} ${S}`} className="mx-auto w-full max-w-[420px]" role="img" aria-label="Map of the four schools of philosophy of mathematics">
          <rect x={PAD} y={PAD} width={S - 2 * PAD} height={S - 2 * PAD} fill="var(--surface-2)" stroke="var(--line)" />
          <g {...Lr.props}>
            <line x1={PAD} y1={S / 2} x2={S - PAD} y2={S / 2} stroke="var(--link-1)" strokeWidth={Lr.on ? 3 : 1.5} />
            <text x={PAD} y={S - PAD + 18} fontSize={15} fill="var(--link-1)">
              ← invented
            </text>
            <text x={S - PAD} y={S - PAD + 18} textAnchor="end" fontSize={15} fill="var(--link-1)">
              discovered →
            </text>
          </g>
          <g {...Ll.props}>
            <line x1={S / 2} y1={PAD} x2={S / 2} y2={S - PAD} stroke="var(--link-2)" strokeWidth={Ll.on ? 3 : 1.5} />
            <text x={S / 2} y={PAD - 22} textAnchor="middle" fontSize={15} fill="var(--link-2)">
              classical logic, all infinities ↑
            </text>
            <text x={S / 2} y={PAD - 6} textAnchor="middle" fontSize={11} fill="var(--muted)">
              (excluded middle allowed)
            </text>
            <text x={S / 2} y={S - 8} textAnchor="middle" fontSize={15} fill="var(--link-2)">
              ↓ constructive only
            </text>
          </g>
          <g {...Ls.props}>
            {SCHOOLS.map((s) => {
              const c = stanceCol(st.stance[s.id]);
              const x = toX(s.x);
              const y = toY(s.y);
              const right = s.x < 0.5;
              return (
                <g key={s.id}>
                  <circle cx={x} cy={y} r={Ls.on ? 15 : 12} fill={c} fillOpacity={0.35} stroke={c} strokeWidth={2.5} />
                  <text x={x} y={y + 4} textAnchor="middle" fontSize={11} fill="var(--ink)" fontWeight={700}>
                    {st.stance[s.id] > 0 ? "✓" : st.stance[s.id] < 0 ? "✗" : "~"}
                  </text>
                  <text x={right ? x + 18 : x - 18} y={y - 4} textAnchor={right ? "start" : "end"} fontSize={16} fill="var(--link-3)" fontWeight={best === s.id ? 800 : 600}>
                    {s.label}
                  </text>
                  <text x={right ? x + 18 : x - 18} y={y + 14} textAnchor={right ? "start" : "end"} fontSize={12} fill="var(--muted)">
                    {s.who}
                  </text>
                </g>
              );
            })}
          </g>
          {you && (
            <g {...Ly.props}>
              <circle cx={toX(you[0])} cy={toY(you[1])} r={Ly.on ? 11 : 8} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} />
              <text x={toX(you[0])} y={toY(you[1]) + 24} textAnchor="middle" fontSize={12} fill="var(--accent)" fontWeight={700}>
                you
              </text>
            </g>
          )}
        </svg>
        <ul className="space-y-1.5 text-sm">
          {SCHOOLS.map((s) => (
            <li key={s.id} className="rounded-lg border border-line px-2.5 py-1.5" {...Ls.props}>
              <span className="font-semibold" style={{ color: stanceCol(st.stance[s.id]) }}>
                {s.label} {stanceWord(st.stance[s.id])}:
              </span>{" "}
              {st.why[s.id]}
            </li>
          ))}
          {quiz && (
            <li className="px-1 pt-1 text-sm" {...Ly.props}>
              {answered ? (
                <>
                  <span className="text-accent font-semibold">You:</span> {answered} of {STATEMENTS.length} answered — closest to{" "}
                  <span className="font-semibold">{bestLabel}</span>.
                </>
              ) : (
                <span className="text-muted">Answer agree / unsure / disagree to place yourself on the map.</span>
              )}
            </li>
          )}
        </ul>
      </div>
    </Frame>
  );
}

export const demo: PhilosophyCompassProps = { statement: "lem" };
