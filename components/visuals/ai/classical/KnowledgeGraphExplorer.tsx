"use client";
// @visual view
// @height 820
import { useEffect, useMemo, useState } from "react";
import {
  forceCollide,
  forceLink,
  forceManyBody,
  forceSimulation,
  forceX,
  forceY,
  type SimulationNodeDatum,
} from "d3-force";
import { Button, Frame } from "../../shared";
import { Stat, useStepper, useWidth } from "./kit";
import {
  forwardChain,
  parseQuery,
  queryTriples,
  tripleKey,
  type KFact,
  type Triple,
} from "@/lib/ml/classical";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

/** Moonberry Zoo — a made-up little world. */
const ZOO: Triple[] = [
  ["Pip", "isA", "Penguin"],
  ["Penguin", "isA", "Bird"],
  ["Bird", "isA", "Animal"],
  ["Bird", "can", "fly"],
  ["Penguin", "cannot", "fly"],
  ["Penguin", "can", "swim"],
  ["Animal", "has", "heart"],
  ["Ziggy", "isA", "Parrot"],
  ["Parrot", "isA", "Bird"],
  ["Parrot", "eats", "seeds"],
  ["Pip", "eats", "fish"],
  ["Pip", "livesIn", "IceHouse"],
  ["IceHouse", "partOf", "Moonberry"],
  ["Ziggy", "friendOf", "Pip"],
];
const PREDS = [
  "isA",
  "can",
  "cannot",
  "has",
  "eats",
  "livesIn",
  "partOf",
  "friendOf",
];
const PRED_COLOR: Record<string, string> = {
  isA: "var(--link-1)",
  can: "var(--link-2)",
  cannot: "var(--link-4)",
  has: "var(--link-3)",
  eats: "var(--link-3)",
  livesIn: "var(--muted)",
  partOf: "var(--muted)",
  friendOf: "var(--accent)",
};
const QUERIES: { label: string; q: string }[] = [
  { label: "Who can fly?", q: "?x can fly" },
  { label: "What is Pip?", q: "Pip isA ?what" },
  { label: "Birds and what they eat", q: "?b isA Bird; ?b eats ?food" },
  { label: "Who has a heart?", q: "?x has heart" },
];

export type KnowledgeGraphExplorerProps = {
  /** extra triples to start with, e.g. [["Bo", "isA", "Parrot"]] */
  facts?: Triple[];
  /** start with only the first k zoo facts switched on (default all 14) */
  initialFacts?: number;
  /** exceptions win (default reasoning) at start; false = plain monotonic rules */
  defaults?: boolean;
  /** a starting query, e.g. "?x can fly" */
  query?: string;
  /** show the fact cards (switch the zoo's facts on and off) */
  cards?: boolean;
  title?: string;
  /**
   * on: "facts" (facts known after thinking) · "inferred" (new facts the reasoner derived) ·
   * "answers" (answers to the current query) · "conflicts" (things that both can and cannot) ·
   * "rounds" (forward-chaining rounds shown).
   */
  task?: TaskSpec & {
    on?: "facts" | "inferred" | "answers" | "conflicts" | "rounds";
  };
};

type N = SimulationNodeDatum & {
  id: string;
  kind: "thing" | "class" | "value";
};

/**
 * A knowledge graph you can teach and question. Facts are triples (subject, relation, object),
 * drawn as arrows between bubbles: things (orange), kinds (blue boxes), properties (pills). Switch
 * fact cards on/off or add your own, then press Think: forward chaining applies four rules —
 * isA and partOf chain, friendship is two-way, kinds pass their properties down — round by round,
 * and new (dashed) arrows sprout. Tap any fact to ask "why?". Ask questions with patterns like
 * "?x isA Bird; ?x eats ?food". Switch off "exceptions win" and the penguin both can and cannot fly.
 * Props: facts, initialFacts, defaults, query, cards, title, task (see TaskOn).
 * Links: "isA" (1), "can" (2), "has" (3 — has / eats), "cannot" (4), "inferred" (5 — derived facts).
 */
export function KnowledgeGraphExplorer({
  facts: extra = [],
  initialFacts = ZOO.length,
  defaults: def0 = true,
  query: q0 = "?x can fly",
  cards = false,
  title = "Moonberry Zoo knowledge graph",
  task,
}: KnowledgeGraphExplorerProps) {
  const announce = useAnnounce();
  const lInf = useLink("inferred");
  const lIsA = useLink("isA");
  const lCan = useLink("can");
  const lHas = useLink("has");
  const lCannot = useLink("cannot");
  const linkFor: Record<string, ReturnType<typeof useLink>> = {
    isA: lIsA,
    can: lCan,
    cannot: lCannot,
    has: lHas,
    eats: lHas,
  };
  const base = useMemo(() => [...ZOO, ...extra], [extra]);
  const [on, setOn] = useState<boolean[]>(() =>
    base.map((_, i) => i < initialFacts || i >= ZOO.length),
  );
  const [mine, setMine] = useState<Triple[]>([]);
  const [defaults, setDefaults] = useState(def0);
  const [q, setQ] = useState(q0);
  const [why, setWhy] = useState<string | null>(null);
  const [form, setForm] = useState<Triple>(["Bo", "isA", "Parrot"]);
  const asserted = useMemo(
    () => [...base.filter((_, i) => on[i]), ...mine],
    [base, on, mine],
  );
  const kb = useMemo(
    () => forwardChain(asserted, { defaults }),
    [asserted, defaults],
  );
  const st = useStepper(kb.rounds + 1, 0.9);
  const [thought, setThought] = useState(false);
  useEffect(() => {
    // changing the facts keeps the reasoner's last view if it had thought already
    if (thought) st.toEnd();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [kb]);
  const round = thought ? st.i : 0;
  const visible: KFact[] = useMemo(
    () => kb.facts.filter((f) => f.round <= round),
    [kb, round],
  );
  const inferredN = visible.filter((f) => f.inferred).length;
  const conflicts = kb.conflicts.filter(
    ([e, o]) =>
      visible.some((f) => tripleKey(f.t) === tripleKey([e, "can", o])) &&
      visible.some((f) => tripleKey(f.t) === tripleKey([e, "cannot", o])),
  );
  const pats = useMemo(() => parseQuery(q), [q]);
  const answers = useMemo(
    () =>
      pats
        ? queryTriples(
            visible.map((f) => f.t),
            pats,
          )
        : [],
    [pats, visible],
  );
  const answerNodes = new Set(answers.flatMap((b) => Object.values(b)));

  const value =
    task?.on === "inferred"
      ? inferredN
      : task?.on === "answers"
        ? answers.length
        : task?.on === "conflicts"
          ? conflicts.length
          : task?.on === "rounds"
            ? round
            : visible.length;
  const done = useTask(task, value);

  /* ─── layout with d3-force: settled synchronously, seeded from the last positions ─── */
  const [boxRef, cw] = useWidth<HTMLDivElement>(640);
  const W = Math.max(300, Math.min(720, cw));
  const H = W < 520 ? 520 : 440;
  const nodes = useMemo(() => {
    const ids = new Set<string>();
    kb.facts.forEach((f) => (ids.add(f.t[0]), ids.add(f.t[2])));
    const subjects = new Set(kb.facts.map((f) => f.t[0]));
    const classes = new Set(
      kb.facts.filter((f) => f.t[1] === "isA").map((f) => f.t[2]),
    );
    const things = new Set(
      kb.facts
        .filter((f) => f.t[1] === "isA" && !classes.has(f.t[0]))
        .map((f) => f.t[0]),
    );
    const ns: N[] = [...ids].sort().map((id) => {
      // start every bubble at a spot fixed by its name, so the picture stays put as facts change
      let h = 2166136261;
      for (const ch of id) h = Math.imul(h ^ ch.charCodeAt(0), 16777619);
      const a = (((h >>> 0) % 3600) / 3600) * Math.PI * 2;
      return {
        id,
        kind: classes.has(id)
          ? "class"
          : things.has(id) || (subjects.has(id) && /^[A-Z]/.test(id))
            ? "thing"
            : "value",
        x: W / 2 + Math.cos(a) * 160,
        y: H / 2 + Math.sin(a) * 130,
      };
    });
    const links = kb.facts.map((f) => ({ source: f.t[0], target: f.t[2] }));
    const sim = forceSimulation(ns)
      .force(
        "link",
        forceLink<N, { source: string; target: string }>(links)
          .id((d) => d.id)
          .distance(78)
          .strength(0.5),
      )
      .force("charge", forceManyBody().strength(-420))
      .force("collide", forceCollide(44))
      // kinds float up, values sink: isA arrows read bottom-to-top
      .force(
        "y",
        forceY<N>((d) =>
          d.kind === "class"
            ? H * 0.32
            : d.kind === "thing"
              ? H * 0.62
              : H * 0.55,
        ).strength(0.08),
      )
      .force("x", forceX(W / 2).strength(0.04))
      .stop();
    for (let i = 0; i < 400; i++) sim.tick();
    // stretch the settled picture to fill the box
    const xs = ns.map((d) => d.x ?? 0);
    const ys = ns.map((d) => d.y ?? 0);
    const [x0, x1, y0, y1] = [
      Math.min(...xs),
      Math.max(...xs),
      Math.min(...ys),
      Math.max(...ys),
    ];
    for (const nd of ns) {
      nd.x = 50 + (((nd.x ?? 0) - x0) / Math.max(1, x1 - x0)) * (W - 100);
      nd.y = 26 + (((nd.y ?? 0) - y0) / Math.max(1, y1 - y0)) * (H - 52);
    }
    return new Map(ns.map((nd) => [nd.id, nd]));
  }, [kb, W, H]);

  const think = () => {
    setThought(true);
    st.reset();
    if (st.reduced) st.toEnd();
    else st.setPlaying(true);
    announce(
      `Thinking: ${kb.rounds} rounds of rules derived ${kb.facts.filter((f) => f.inferred).length} new facts.${kb.conflicts.length ? ` Contradiction: ${kb.conflicts.map(([e, o]) => `${e} can and cannot ${o}`).join("; ")}.` : ""}`,
    );
  };
  const addMine = () => {
    const t = form.map((x) => x.trim().replace(/\s+/g, "")) as Triple;
    if (!t[0] || !t[2]) return;
    setMine([...mine, t]);
    announce(`Told the computer: ${t.join(" ")}.`);
  };
  const explain = (f: KFact): string => {
    if (!f.inferred) return `${f.t.join(" ")} — you told me that.`;
    return `${f.t.join(" ")} — because ${f.from!.map((t) => t.join(" ")).join(" and ")} (${f.why}).`;
  };
  const whyFact = why ? kb.facts.find((f) => tripleKey(f.t) === why) : null;

  // group parallel edges so they curve apart
  const edges = visible.map((f) => {
    const a = nodes.get(f.t[0])!;
    const b = nodes.get(f.t[2])!;
    return { f, a, b };
  });

  return (
    <Frame
      title={title}
      desc={`${visible.length} facts shown (${inferredN} derived), round ${round} of ${kb.rounds}. ${defaults ? "Exceptions win." : "Plain rules."}${conflicts.length ? ` Contradiction: ${conflicts.map(([e, o]) => `${e} can and cannot ${o}`).join("; ")}.` : ""} Query ${q}: ${answers.length} answers.`}
      controls={
        <>
          <div className="flex flex-wrap gap-2">
            <Button onClick={think}>Think! (forward chaining)</Button>
            {thought && <Button onClick={() => st.step(1)}>Next round</Button>}
            <Button
              onClick={() => {
                setThought(false);
                st.reset();
              }}
            >
              Forget derived facts
            </Button>
            <Button pressed={defaults} onClick={() => setDefaults(!defaults)}>
              Exceptions win: {defaults ? "on" : "off"}
            </Button>
          </div>
          <div className="flex w-full flex-wrap items-center gap-2">
            <label className="flex min-w-0 flex-1 basis-64 items-center gap-2 text-sm">
              <span className="shrink-0 text-muted">Ask</span>
              <input
                value={q}
                onChange={(e) => setQ(e.target.value)}
                className={`min-h-11 min-w-0 flex-1 rounded-lg border bg-transparent px-2 font-mono text-sm ${pats ? "border-line" : "border-bad"}`}
                spellCheck={false}
                autoCapitalize="off"
                aria-label="Query pattern, for example ?x can fly"
              />
            </label>
            <div
              className="flex flex-wrap gap-2"
              role="group"
              aria-label="Example questions"
            >
              {QUERIES.map((x) => (
                <Button key={x.q} pressed={q === x.q} onClick={() => setQ(x.q)}>
                  {x.label}
                </Button>
              ))}
            </div>
          </div>
          <div
            className="flex w-full flex-wrap items-center gap-2 text-sm"
            role="group"
            aria-label="Add your own fact"
          >
            <span className="text-muted">Teach:</span>
            <input
              value={form[0]}
              onChange={(e) => setForm([e.target.value, form[1], form[2]])}
              className="min-h-11 w-24 rounded-lg border border-line bg-transparent px-2 font-mono"
              aria-label="Subject"
              autoCapitalize="off"
            />
            <select
              value={form[1]}
              onChange={(e) => setForm([form[0], e.target.value, form[2]])}
              className="min-h-11 rounded-lg border border-line bg-surface px-2 font-mono"
              aria-label="Relation"
            >
              {PREDS.map((p) => (
                <option key={p}>{p}</option>
              ))}
            </select>
            <input
              value={form[2]}
              onChange={(e) => setForm([form[0], form[1], e.target.value])}
              className="min-h-11 w-24 rounded-lg border border-line bg-transparent px-2 font-mono"
              aria-label="Object"
              autoCapitalize="off"
            />
            <Button onClick={addMine}>Add fact</Button>
          </div>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mb-2 flex flex-wrap justify-center gap-1.5">
        <Stat label="facts" value={visible.length} />
        <Stat label="derived" value={inferredN} color="var(--accent)" />
        <Stat label="round" value={`${round}/${kb.rounds}`} />
        <Stat label="answers" value={answers.length} color="var(--link-2)" />
        {conflicts.length > 0 && (
          <Stat
            label="contradictions"
            value={conflicts.length}
            color="var(--bad)"
          />
        )}
      </div>
      <div ref={boxRef} className="w-full">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="w-full"
          role="group"
          aria-label="Knowledge graph. Each fact is an arrow; tap one to ask why."
        >
          <defs>
            {Object.entries(PRED_COLOR).map(([p, c]) => (
              <marker
                key={p}
                id={`kg-arrow-${p}`}
                viewBox="0 0 10 10"
                refX={9}
                refY={5}
                markerWidth={7}
                markerHeight={7}
                orient="auto-start-reverse"
              >
                <path d="M0,0 L10,5 L0,10 z" fill={c} />
              </marker>
            ))}
          </defs>
          {edges.map(({ f, a, b }) => {
            const k = tripleKey(f.t);
            const dx = (b.x ?? 0) - (a.x ?? 0);
            const dy = (b.y ?? 0) - (a.y ?? 0);
            const L = Math.hypot(dx, dy) || 1;
            const bend = f.inferred ? 26 : 10;
            const mx = ((a.x ?? 0) + (b.x ?? 0)) / 2 - (dy / L) * bend;
            const my = ((a.y ?? 0) + (b.y ?? 0)) / 2 + (dx / L) * bend;
            const r = 26;
            const ex =
              (b.x ?? 0) - ((b.x! - mx) / Math.hypot(b.x! - mx, b.y! - my)) * r;
            const ey =
              (b.y ?? 0) - ((b.y! - my) / Math.hypot(b.x! - mx, b.y! - my)) * r;
            const col = PRED_COLOR[f.t[1]] ?? "var(--muted)";
            const lk = linkFor[f.t[1]];
            const fresh = thought && f.inferred && f.round === round;
            const bad = conflicts.some(
              ([e, o]) =>
                e === f.t[0] &&
                o === f.t[2] &&
                (f.t[1] === "can" || f.t[1] === "cannot"),
            );
            const wide =
              (lk?.on ?? false) || (f.inferred && lInf.on) || why === k;
            return (
              <g
                key={k}
                role="button"
                tabIndex={0}
                aria-label={`${f.inferred ? "Derived" : "Told"}: ${f.t.join(" ")}. Press for why.`}
                onClick={() => setWhy(why === k ? null : k)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    setWhy(why === k ? null : k);
                  }
                }}
                className="cursor-pointer outline-none"
                {...(f.inferred ? lInf.props : (lk?.props ?? {}))}
              >
                <path
                  d={`M${a.x},${a.y} Q${mx},${my} ${ex},${ey}`}
                  fill="none"
                  stroke="transparent"
                  strokeWidth={14}
                />
                <path
                  d={`M${a.x},${a.y} Q${mx},${my} ${ex},${ey}`}
                  fill="none"
                  stroke={bad ? "var(--bad)" : col}
                  strokeWidth={wide ? 4 : fresh ? 3 : f.inferred ? 1.2 : 1.8}
                  strokeDasharray={f.inferred ? "6 4" : undefined}
                  markerEnd={`url(#kg-arrow-${f.t[1] in PRED_COLOR ? f.t[1] : "partOf"})`}
                  opacity={f.inferred && !fresh && !wide && !bad ? 0.3 : 1}
                >
                  {fresh && !st.reduced && (
                    <animate
                      attributeName="stroke-dashoffset"
                      from="40"
                      to="0"
                      dur="0.8s"
                      repeatCount="1"
                    />
                  )}
                </path>
                {(!f.inferred || fresh || wide) && (
                  <text
                    x={mx}
                    y={my - 3}
                    fontSize={11}
                    textAnchor="middle"
                    fill={bad ? "var(--bad)" : col}
                    className="font-mono"
                    paintOrder="stroke"
                    stroke="var(--surface)"
                    strokeWidth={3}
                  >
                    {f.t[1]}
                  </text>
                )}
              </g>
            );
          })}
          {[...nodes.values()].map((nd) => {
            const isAns = answerNodes.has(nd.id);
            const isBad = conflicts.some(([e]) => e === nd.id);
            const w = Math.max(44, nd.id.length * 7.6 + 16);
            const col =
              nd.kind === "thing"
                ? "var(--accent)"
                : nd.kind === "class"
                  ? "var(--link-1)"
                  : "var(--muted)";
            return (
              <g key={nd.id} transform={`translate(${nd.x} ${nd.y})`}>
                {isAns && (
                  <ellipse
                    rx={w / 2 + 9}
                    ry={21}
                    fill="var(--link-2)"
                    opacity={0.22}
                  />
                )}
                {isBad && (
                  <ellipse
                    rx={w / 2 + 12}
                    ry={24}
                    fill="none"
                    stroke="var(--bad)"
                    strokeWidth={3}
                    strokeDasharray="3 3"
                  />
                )}
                {nd.kind === "class" ? (
                  <rect
                    x={-w / 2}
                    y={-14}
                    width={w}
                    height={28}
                    rx={6}
                    fill="var(--surface)"
                    stroke={col}
                    strokeWidth={2}
                  />
                ) : nd.kind === "thing" ? (
                  <ellipse
                    rx={w / 2}
                    ry={15}
                    fill="color-mix(in srgb, var(--accent) 20%, var(--surface))"
                    stroke={col}
                    strokeWidth={2}
                  />
                ) : (
                  <rect
                    x={-w / 2}
                    y={-11}
                    width={w}
                    height={22}
                    rx={11}
                    fill="var(--surface)"
                    stroke={col}
                    strokeWidth={1.2}
                  />
                )}
                <text
                  y={4}
                  fontSize={12}
                  textAnchor="middle"
                  fill="var(--ink)"
                  fontWeight={nd.kind === "thing" ? 700 : 500}
                >
                  {nd.id}
                </text>
              </g>
            );
          })}
        </svg>
      </div>
      <p className="min-h-6 text-center text-sm" aria-live="polite">
        {whyFact ? (
          <span>Why? {explain(whyFact)}</span>
        ) : conflicts.length ? (
          <span className="text-bad">
            Contradiction!{" "}
            {conflicts
              .map(([e, o]) => `${e} can ${o} and cannot ${o}`)
              .join("; ")}{" "}
            — plain rules can&apos;t handle exceptions.
          </span>
        ) : (
          <span className="text-muted">
            Tap any arrow to ask why it is true.
          </span>
        )}
      </p>
      <div className="mt-1 text-sm">
        <p className="font-mono text-xs text-muted">answers to {q || "…"}</p>
        <ul className="mt-1 flex flex-wrap gap-1.5">
          {pats ? (
            answers.length ? (
              answers.map((b, i) => (
                <li
                  key={i}
                  className="rounded-lg border border-line px-2 py-0.5 font-mono text-xs"
                  style={{ color: "var(--link-2)" }}
                >
                  {Object.entries(b)
                    .map(([k, v]) => `${k} = ${v}`)
                    .join(", ")}
                </li>
              ))
            ) : (
              <li className="text-xs text-muted">
                none yet{thought ? "" : " — try pressing Think!"}
              </li>
            )
          ) : (
            <li className="text-xs text-bad">
              Write patterns of three words, like ?x isA Bird; join several with
              ;
            </li>
          )}
        </ul>
      </div>
      {inferredN > 0 && (
        <div className="mt-2 text-sm">
          <p className="font-mono text-xs text-muted">
            derived by the rules (tap one for why)
          </p>
          <ul className="mt-1 flex flex-wrap gap-1.5">
            {visible
              .filter((f) => f.inferred)
              .map((f) => (
                <li key={tripleKey(f.t)}>
                  <button
                    type="button"
                    onClick={() =>
                      setWhy(why === tripleKey(f.t) ? null : tripleKey(f.t))
                    }
                    aria-pressed={why === tripleKey(f.t)}
                    className="min-h-8 rounded-lg border border-dashed px-2 font-mono text-xs"
                    style={{
                      borderColor: PRED_COLOR[f.t[1]] ?? "var(--line)",
                      color: f.round === round ? "var(--ink)" : "var(--muted)",
                    }}
                  >
                    {f.t.join(" ")}
                  </button>
                </li>
              ))}
          </ul>
        </div>
      )}
      {cards && (
        <details className="mt-2" open>
          <summary className="cursor-pointer text-sm text-muted">
            Fact cards ({asserted.length} told)
          </summary>
          <ul className="mt-2 flex flex-wrap gap-1.5">
            {base.map((t, i) => (
              <li key={i}>
                <button
                  type="button"
                  aria-pressed={on[i]}
                  onClick={() => setOn(on.map((x, j) => (j === i ? !x : x)))}
                  className="min-h-11 rounded-lg border px-2 font-mono text-xs"
                  style={{
                    borderColor: on[i]
                      ? (PRED_COLOR[t[1]] ?? "var(--line)")
                      : "var(--line)",
                    opacity: on[i] ? 1 : 0.55,
                  }}
                >
                  {t.join(" ")}
                </button>
              </li>
            ))}
            {mine.map((t, i) => (
              <li key={`m${i}`}>
                <button
                  type="button"
                  onClick={() => setMine(mine.filter((_, j) => j !== i))}
                  className="min-h-11 rounded-lg border border-accent px-2 font-mono text-xs"
                  aria-label={`Remove your fact ${t.join(" ")}`}
                >
                  {t.join(" ")} ✕
                </button>
              </li>
            ))}
          </ul>
        </details>
      )}
    </Frame>
  );
}

export const demo: KnowledgeGraphExplorerProps = { cards: true };
