"use client";
// @visual view
// @height 640
import { useEffect, useMemo, useState } from "react";
import { Button, Frame, PlayButton } from "../../shared";
import { Mascot } from "../../Mascot";
import { useStepper } from "./kit";
import {
  applySubst,
  parseTerm,
  showTerm,
  unfold,
  unifySteps,
  varsOfTerm,
  type Term,
  type UnifyRule,
} from "@/lib/ml/classical";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

type Preset = { id: string; label: string; a: string; b: string };
const PRESETS: Preset[] = [
  {
    id: "pets",
    label: "Pet feeder",
    a: "Feeds(Mia, x)",
    b: "Feeds(y, Pet(y))",
  },
  { id: "chain", label: "Chain", a: "Same(x, y, z)", b: "Same(y, z, Kai)" },
  {
    id: "deep",
    label: "Deep",
    a: "Knows(x, Best(Friend(x)))",
    b: "Knows(Kai, Best(y))",
  },
  { id: "clash", label: "Clash", a: "Owns(Ann, x)", b: "Owns(Bo, Kite)" },
  { id: "mirror", label: "Mirror trap", a: "Fits(x, x)", b: "Fits(y, Box(y))" },
];

export type UnifyStepperProps = {
  /** left term (Capitalised = constant or function, lowercase = variable) */
  a?: string;
  /** right term */
  b?: string;
  /** preset ids to offer: pets, chain, deep, clash, mirror (default all) */
  presets?: string[];
  /** show text boxes so the learner can type their own terms */
  editable?: boolean;
  /** start with the occurs check on (the learner can toggle it) */
  occursCheck?: boolean;
  title?: string;
  /**
   * on: "steps" (rules applied so far) · "unified" (1 when the last step is reached and it
   * succeeded) · "failed" (1 when it reached a clash or occurs-check failure) · "bindings"
   * (variables bound so far) · "cyclic" (1 when the occurs check is off and an infinite answer was accepted).
   */
  task?: TaskSpec & {
    on?: "steps" | "unified" | "failed" | "bindings" | "cyclic";
  };
};

const RULE_TEXT: Record<UnifyRule, string> = {
  delete: "Delete: both sides are already the same — cross it off.",
  decompose: "Decompose: same name, same number of slots — match slot by slot.",
  swap: "Swap: put the variable on the left.",
  eliminate: "Eliminate: the variable must be that — fill it in everywhere.",
  clash: "Clash: different names can never match. Fail!",
  occurs: "Occurs check: x would have to contain itself. Fail!",
  cyclic: "No occurs check: accepted x = …x… — an infinite answer!",
  done: "Nothing left to match: the two sides are now identical.",
};
const VAR_SLOT = (name: string, all: string[]) => (all.indexOf(name) % 4) + 1;

type Laid = { t: Term; x: number; y: number; kids: Laid[]; src?: string };
/** Tidy layout of a term tree: leaves consecutive, parents centred; `fill` marks substituted subtrees. */
function layTerm(
  t: Term,
  orig: Term | null,
): { root: Laid; leaves: number; depth: number } {
  let leaf = 0;
  let depth = 0;
  const go = (u: Term, o: Term | null, d: number, src?: string): Laid => {
    depth = Math.max(depth, d);
    // where the original had a variable and the new term has something else, remember which var
    const s =
      o && o.k === "var" && !(u.k === "var" && u.name === o.name)
        ? o.name
        : src;
    if (u.k === "var" || !u.args.length)
      return { t: u, x: leaf++, y: d, kids: [], src: s };
    const kids = u.args.map((a, i) =>
      go(a, o && o.k === "fn" ? (o.args[i] ?? null) : null, d + 1, s),
    );
    return {
      t: u,
      x: kids.reduce((m, k) => m + k.x, 0) / kids.length,
      y: d,
      kids,
      src: s,
    };
  };
  const root = go(t, orig, 0);
  return { root, leaves: Math.max(1, leaf), depth };
}

function TermTree({
  term,
  orig,
  vars,
  label,
  hl,
  link,
}: {
  term: Term;
  orig: Term;
  vars: string[];
  label: string;
  hl: string | null;
  link: ReturnType<typeof useLink>;
}) {
  const { root, leaves, depth } = layTerm(term, orig);
  const DX = 74;
  const DY = 58;
  const W = Math.max(220, leaves * DX + 20);
  const H = (depth + 1) * DY + 10;
  const X = (x: number) =>
    leaves === 1 ? W / 2 : 10 + DX / 2 + x * DX + (W - 20 - leaves * DX) / 2;
  const Y = (y: number) => 26 + y * DY;
  const nodes: React.ReactNode[] = [];
  const edges: React.ReactNode[] = [];
  const walk = (n: Laid, key: string) => {
    const x = X(n.x);
    const y = Y(n.y);
    n.kids.forEach((k, i) => {
      edges.push(
        <line
          key={`${key}-${i}`}
          x1={x}
          y1={y + 12}
          x2={X(k.x)}
          y2={Y(k.y) - 12}
          stroke="var(--line)"
          strokeWidth={1.6}
        />,
      );
      walk(k, `${key}-${i}`);
    });
    const txt = n.t.name;
    const w = Math.max(30, txt.length * 8.4 + 14);
    const isVar = n.t.k === "var";
    const col = isVar
      ? `var(--link-${VAR_SLOT(n.t.name, vars)})`
      : n.src
        ? `var(--link-${VAR_SLOT(n.src, vars)})`
        : "var(--ink)";
    const hot = hl && showTerm(n.t) === hl;
    nodes.push(
      <g key={key}>
        {n.src && !isVar && (
          <rect
            x={x - w / 2 - 3}
            y={y - 15}
            width={w + 6}
            height={30}
            rx={8}
            fill={col}
            opacity={0.16}
          />
        )}
        {isVar ? (
          <circle
            cx={x}
            cy={y}
            r={15}
            fill="none"
            stroke={col}
            strokeWidth={hot ? 3.5 : 2.2}
            strokeDasharray="4 3"
            {...link.props}
          />
        ) : (
          <rect
            x={x - w / 2}
            y={y - 12}
            width={w}
            height={24}
            rx={5}
            fill="var(--surface)"
            stroke={hot ? "var(--accent)" : col}
            strokeWidth={hot ? 3 : 1.5}
          />
        )}
        <text
          x={x}
          y={y + 5}
          fontSize={14}
          textAnchor="middle"
          fill={col}
          className="font-mono"
          fontWeight={isVar ? 700 : 500}
        >
          {txt}
        </text>
      </g>,
    );
  };
  walk(root, "r");
  return (
    <figure className="m-0 flex min-w-0 flex-1 flex-col items-center">
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="w-full"
        style={{ maxWidth: W * 1.1 }}
        role="img"
        aria-label={`${label}: ${showTerm(term)}`}
      >
        {edges}
        {nodes}
      </svg>
      <figcaption className="font-mono text-xs text-muted">{label}</figcaption>
    </figure>
  );
}

/**
 * Unification, one rule at a time (Martelli–Montanari). Two term trees sit side by side: boxes are
 * constants and functions, dashed circles are variables — blanks waiting to be filled. Each Step
 * applies one rule (decompose, swap, eliminate, delete, or fail on a clash / occurs check); when a
 * variable is bound, every copy of it fills in with the same colour in both trees, until the trees
 * are identical. Switch the occurs check off on the "Mirror trap" to accept an infinite term.
 * Props: a, b, presets, editable, occursCheck, title, task (see TaskOn).
 * Links: "var" (1 — variables, coloured 1–4 per variable), "eq" (5 — the equation being solved), "subst" (2 — the answer so far).
 */
export function UnifyStepper({
  a: a0 = PRESETS[0].a,
  b: b0 = PRESETS[0].b,
  presets = PRESETS.map((p) => p.id),
  editable = true,
  occursCheck = true,
  title = "Unification: fill in the blanks until both sides match",
  task,
}: UnifyStepperProps) {
  const [sa, setSa] = useState(a0);
  const [sb, setSb] = useState(b0);
  const [oc, setOc] = useState(occursCheck);
  const announce = useAnnounce();
  const lVar = useLink("var");
  const lEq = useLink("eq");
  const lSub = useLink("subst");
  const ta = useMemo(() => parseTerm(sa), [sa]);
  const tb = useMemo(() => parseTerm(sb), [sb]);
  const run = useMemo(
    () => (ta && tb ? unifySteps(ta, tb, { occursCheck: oc }) : null),
    [ta, tb, oc],
  );
  const steps = run?.steps ?? [];
  const st = useStepper(steps.length + 1, 1.2);
  useEffect(() => {
    st.reset();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [run]);
  const k = st.i; // 0 = nothing applied yet
  const step = k > 0 ? steps[k - 1] : null;
  const subst = step?.subst ?? [];
  const todo = step ? step.todo : ta && tb ? [[ta, tb] as [Term, Term]] : [];
  const vars = useMemo(
    () =>
      [
        ...new Set([
          ...(ta ? varsOfTerm(ta) : []),
          ...(tb ? varsOfTerm(tb) : []),
        ]),
      ].sort(),
    [ta, tb],
  );
  const finished = k === steps.length && steps.length > 0;
  const last = steps[steps.length - 1];
  const failed = finished && (last.rule === "clash" || last.rule === "occurs");
  const unified = finished && !failed;
  const cyc = subst.some(([x, t]) => varsOfTerm(t).has(x));
  // display: apply the non-cyclic bindings (a cyclic one is shown unfolded in the list)
  const safe = subst.filter(([x, t]) => !varsOfTerm(t).has(x));
  const showA = ta ? applySubst(ta, safe) : null;
  const showB = tb ? applySubst(tb, safe) : null;
  const nextEq = !finished && run ? (steps[k]?.eq ?? null) : null;

  const value =
    task?.on === "unified"
      ? unified
        ? 1
        : 0
      : task?.on === "failed"
        ? failed
          ? 1
          : 0
        : task?.on === "bindings"
          ? subst.length
          : task?.on === "cyclic"
            ? cyc
              ? 1
              : 0
            : k;
  const done = useTask(task, value);

  useEffect(() => {
    if (step)
      announce(
        `${RULE_TEXT[step.rule]}${step.eq ? ` (${showTerm(step.eq[0])} = ${showTerm(step.eq[1])})` : ""}`,
      );
  }, [step, announce]);

  const pick = (p: Preset) => {
    setSa(p.a);
    setSb(p.b);
  };
  const dot = failed
    ? {
        pose: "oops" as const,
        say:
          last.rule === "clash" && last.eq
            ? `${showTerm(last.eq[0])} is not ${showTerm(last.eq[1])}! No way to make these match.`
            : "A blank can't hold a copy of itself — that box would never end!",
      }
    : unified
      ? {
          pose: "cheer" as const,
          say: cyc
            ? "It 'worked'… but the answer is an endless box inside a box inside a box…"
            : "Match! Both sides now say exactly the same thing.",
        }
      : step
        ? { pose: "point" as const, say: RULE_TEXT[step.rule] }
        : {
            pose: "wave" as const,
            say: "Dashed circles are blanks. Press Step to fill them in!",
          };

  return (
    <Frame
      title={title}
      desc={`Unify ${sa} with ${sb}. Step ${k} of ${steps.length}. ${subst.length ? `Answer so far: ${subst.map(([x, t]) => `${x} = ${showTerm(t)}`).join(", ")}.` : "No bindings yet."}${failed ? " Unification failed." : unified ? " Unified." : ""}`}
      controls={
        <>
          <div className="flex flex-wrap gap-2">
            <Button onClick={() => st.step(1)}>Step ▸</Button>
            <Button onClick={() => st.step(-1)}>◂ Back</Button>
            <PlayButton
              playing={st.playing}
              onToggle={() => st.setPlaying(!st.playing)}
            />
            <Button onClick={st.reset}>Reset</Button>
            <Button pressed={oc} onClick={() => setOc(!oc)}>
              Occurs check: {oc ? "on" : "off"}
            </Button>
          </div>
          {presets.length > 1 && (
            <div
              className="flex flex-wrap gap-2"
              role="group"
              aria-label="Examples"
            >
              {PRESETS.filter((p) => presets.includes(p.id)).map((p) => (
                <Button
                  key={p.id}
                  pressed={sa === p.a && sb === p.b}
                  onClick={() => pick(p)}
                >
                  {p.label}
                </Button>
              ))}
            </div>
          )}
          {editable && (
            <div className="flex w-full flex-wrap gap-2">
              {[
                [sa, setSa, "Left term"],
                [sb, setSb, "Right term"],
              ].map(([v, set, lab]) => (
                <label
                  key={lab as string}
                  className="flex min-w-0 flex-1 basis-56 items-center gap-2 text-sm"
                >
                  <span className="shrink-0 text-muted">{lab as string}</span>
                  <input
                    value={v as string}
                    onChange={(e) =>
                      (set as (s: string) => void)(e.target.value)
                    }
                    className={`min-h-11 min-w-0 flex-1 rounded-lg border bg-transparent px-2 font-mono ${parseTerm(v as string) ? "border-line" : "border-bad"}`}
                    spellCheck={false}
                    autoCapitalize="off"
                  />
                </label>
              ))}
            </div>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {!ta || !tb ? (
        <p className="text-center text-sm text-bad">
          Can&apos;t read a term. Write things like Likes(x, Cake(Ann)): Capital
          = name, lowercase = variable.
        </p>
      ) : (
        <>
          <div className="flex flex-col items-stretch gap-2 sm:flex-row sm:items-start">
            <TermTree
              term={showA!}
              orig={ta}
              vars={vars}
              label="left"
              hl={nextEq ? showTerm(nextEq[0]) : null}
              link={lVar}
            />
            <div
              className={`self-center font-mono text-2xl ${unified ? "text-ok" : failed ? "text-bad" : "text-muted"}`}
              aria-hidden
            >
              {unified ? "≡" : failed ? "≠" : "≟"}
            </div>
            <TermTree
              term={showB!}
              orig={tb}
              vars={vars}
              label="right"
              hl={nextEq ? showTerm(nextEq[1]) : null}
              link={lVar}
            />
          </div>
          <div className="mt-3 grid gap-3 sm:grid-cols-[1fr_1fr_auto]">
            <div>
              <p className="mb-1 font-mono text-xs text-muted">
                still to match
              </p>
              <ul className="flex flex-wrap gap-1.5" {...lEq.props}>
                {todo.length ? (
                  todo.map(([s, t], i) => (
                    <li
                      key={i}
                      className="rounded-lg border px-2 py-0.5 font-mono text-sm"
                      style={{
                        borderColor:
                          i === 0 && !finished
                            ? "var(--accent)"
                            : "var(--line)",
                        outline:
                          lEq.on && i === 0
                            ? "2px solid var(--accent)"
                            : undefined,
                      }}
                    >
                      {showTerm(s)} ≐ {showTerm(t)}
                    </li>
                  ))
                ) : (
                  <li className="text-sm text-muted">nothing</li>
                )}
              </ul>
            </div>
            <div>
              <p className="mb-1 font-mono text-xs text-muted">
                answer so far (substitution θ)
              </p>
              <ul className="flex flex-wrap gap-1.5" {...lSub.props}>
                {subst.length ? (
                  subst.map(([x, t]) => (
                    <li
                      key={x}
                      className="rounded-lg border px-2 py-0.5 font-mono text-sm"
                      style={{
                        borderColor: `var(--link-${VAR_SLOT(x, vars)})`,
                        color: `var(--link-${VAR_SLOT(x, vars)})`,
                        outline: lSub.on
                          ? "2px solid var(--link-2)"
                          : undefined,
                      }}
                    >
                      {x} ↦{" "}
                      {varsOfTerm(t).has(x) ? unfold(x, t, 3) : showTerm(t)}
                    </li>
                  ))
                ) : (
                  <li className="text-sm text-muted">{"{ }"}</li>
                )}
              </ul>
            </div>
            <div className="flex justify-center">
              <Mascot pose={dot.pose} say={dot.say} size={52} />
            </div>
          </div>
          <ol
            className="mt-2 flex flex-wrap gap-1 text-xs text-muted"
            aria-label="Rules applied"
          >
            {steps.slice(0, k).map((s, i) => (
              <li
                key={i}
                className={`rounded border border-line px-1.5 ${s.rule === "clash" || s.rule === "occurs" ? "text-bad" : s.rule === "cyclic" ? "text-accent" : ""}`}
              >
                {i + 1}. {s.rule}
              </li>
            ))}
          </ol>
        </>
      )}
    </Frame>
  );
}

export const demo: UnifyStepperProps = {};
