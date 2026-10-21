"use client";
// @visual view
// @height 700
import { useMemo, useState } from "react";
import { Button, Frame } from "../../shared";
import { NodeIcon, pc } from "./parts";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { exactMarginals, moralEdges, morningNet, snowNet, variableElimination, type BayesNet, type Evidence } from "@/lib/ml/prob";

type PresetId = "morning" | "snow";
type Preset = { label: string; net: () => BayesNet; query: number; ev: Record<number, 0 | 1>; question: string };

const PRESETS: Record<PresetId, Preset> = {
  morning: { label: "Late for school", net: () => morningNet(), query: 0, ev: { 4: 1 }, question: "Dot was late. Did it rain?" },
  snow: { label: "Snow day", net: snowNet, query: 1, ev: { 2: 1 }, question: "Ben texted “no school!”. Will Ana text too?" },
};

export type EliminationGameProps = {
  /** Which network: "morning" (6 nodes, query Rain given Late) or "snow" (a hub with six friends; query Ana given Ben). */
  preset?: PresetId;
  /** Show the preset switcher (default true). */
  picker?: boolean;
  title?: string;
  /** on: "work" = numbers multiplied in total and "biggest" = entries in the biggest table made (both NaN until every
   *  variable is eliminated); "remaining" = variables still to eliminate; "answer" = P(query = yes | evidence) once
   *  finished (NaN before). */
  task?: TaskSpec & { on?: "work" | "biggest" | "remaining" | "answer" };
};

const R = 27;

/**
 * EliminationGame — variable elimination as a game. The network is drawn as its moral graph (parents married,
 * arrows dropped); evidence nodes are greyed out, the query wears an orange "?". Tap any other node to sum it
 * out: it fades, its neighbours get joined by new pink "fill-in" edges, and a card records the table that step
 * built ("τ(bus, slept): 4 numbers"). Counters track the numbers multiplied and the biggest table. When only the
 * query is left the exact answer appears, checked against brute-force enumeration. "Smart order" plays the greedy
 * min-neighbours heuristic. On the snow-day hub, eliminating the hub first builds a 32-entry table; leaves first
 * never needs more than 2. Links: "factor" (4 pink, fill-in edges and table cards), "query" (5 accent, the query
 * node and answer), "evidence" (2 green, observed nodes), "work" (3 yellow, the work counter).
 */
export function EliminationGame({ preset: p0 = "snow", picker = true, title = "Eliminate the variables, one tap at a time", task }: EliminationGameProps) {
  const announce = useAnnounce();
  const [pid, setPid] = useState<PresetId>(p0);
  const P = PRESETS[pid];
  const net = useMemo(() => P.net(), [P]);
  const ev: Evidence = useMemo(() => net.nodes.map((_, i) => (i in P.ev ? P.ev[i] : null)), [net, P]);
  const [order, setOrder] = useState<number[]>([]);
  const lFactor = useLink("factor");
  const lQuery = useLink("query");
  const lEv = useLink("evidence");
  const lWork = useLink("work");

  const free = net.nodes.map((_, i) => i).filter((i) => i !== P.query && ev[i] == null);
  const remaining = free.filter((i) => !order.includes(i));

  // graph state after the eliminations so far: original moral edges + fill-ins among survivors
  const { edges, fills } = useMemo(() => {
    const adj = new Map<number, Set<number>>();
    net.nodes.forEach((_, i) => adj.set(i, new Set()));
    const base = moralEdges(net, ev);
    base.forEach(([a, b]) => {
      adj.get(a)!.add(b);
      adj.get(b)!.add(a);
    });
    const key = (a: number, b: number) => (a < b ? `${a},${b}` : `${b},${a}`);
    const orig = new Set(base.map(([a, b]) => key(a, b)));
    const fillSet = new Set<string>();
    for (const v of order) {
      const nb = [...adj.get(v)!];
      for (let x = 0; x < nb.length; x++)
        for (let y = x + 1; y < nb.length; y++) {
          const [a, b] = [nb[x], nb[y]];
          if (!adj.get(a)!.has(b)) {
            adj.get(a)!.add(b);
            adj.get(b)!.add(a);
            fillSet.add(key(a, b));
          }
        }
      nb.forEach((u) => adj.get(u)!.delete(v));
      adj.delete(v);
    }
    const all: { a: number; b: number; fill: boolean; gone: boolean }[] = [];
    const alive = (i: number) => !order.includes(i) && ev[i] == null;
    for (const k of new Set([...orig, ...fillSet])) {
      const [a, b] = k.split(",").map(Number);
      all.push({ a, b, fill: !orig.has(k), gone: !(alive(a) && alive(b)) });
    }
    return { edges: all, fills: fillSet.size };
  }, [net, ev, order]);

  const ve = useMemo(() => variableElimination(net, P.query, ev, order), [net, P, ev, order]);
  const steps = ve.steps.slice(0, order.length);
  const work = steps.reduce((s, x) => s + x.work, 0);
  const biggest = Math.max(1, ...steps.map((s) => s.size));
  const finished = remaining.length === 0;
  const exact = useMemo(() => exactMarginals(net, ev).marg[P.query], [net, ev, P]);
  const value = task?.on === "remaining" ? remaining.length : !finished ? NaN : task?.on === "work" ? work : task?.on === "biggest" ? biggest : ve.p;
  const done = useTask(task, value);

  const name = (i: number) => net.nodes[i].label.replace(" texts", "").toLowerCase();
  const elim = (i: number) => {
    if (!remaining.includes(i)) return;
    const next = [...order, i];
    setOrder(next);
    const st = variableElimination(net, P.query, ev, next).steps[next.length - 1];
    const left = remaining.length - 1;
    announce(`Summed out ${name(i)}: new table over ${st.scope.length ? st.scope.map(name).join(", ") : "nothing"}, ${st.size} numbers. ${left ? `${left} left.` : `Done: ${pc(variableElimination(net, P.query, ev, next).p, 1)}.`}`);
  };
  const smart = () => {
    // greedy min-neighbours on the current induced graph, replayed from the start
    const o: number[] = [];
    while (o.length < free.length) {
      let best = -1;
      let bestCost = Infinity;
      for (const v of free) {
        if (o.includes(v)) continue;
        const c = variableElimination(net, P.query, ev, [...o, v]).steps[o.length].size;
        if (c < bestCost) {
          bestCost = c;
          best = v;
        }
      }
      o.push(best);
    }
    setOrder(o);
    const r = variableElimination(net, P.query, ev, o);
    announce(`Smart order: ${o.map(name).join(", ")}. Biggest table ${r.maxSize} numbers, ${r.work} multiplied.`);
  };

  const pos = (i: number) => [net.nodes[i].x, net.nodes[i].y] as const;

  return (
    <Frame
      title={title}
      desc={`${P.question} Eliminated so far: ${order.map(name).join(", ") || "none"}. ${remaining.length} left. Numbers multiplied ${work}, biggest table ${biggest}. ${finished ? `Answer ${pc(ve.p, 1)}.` : ""}`}
      controls={
        <>
          {picker && (
            <div className="flex flex-wrap gap-2" role="group" aria-label="Network">
              {(Object.keys(PRESETS) as PresetId[]).map((k) => (
                <Button key={k} pressed={pid === k} onClick={() => { setPid(k); setOrder([]); announce(PRESETS[k].question); }}>
                  {PRESETS[k].label}
                </Button>
              ))}
            </div>
          )}
          <Button onClick={() => setOrder(order.slice(0, -1))}>↶ undo</Button>
          <Button onClick={() => setOrder([])}>↺ start again</Button>
          <Button onClick={smart}>★ smart order</Button>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <p className="mb-1 text-sm">
        <span style={{ color: "var(--accent)" }} className="font-bold">{P.question}</span>{" "}
        <span className="text-muted">Tap a white node to sum it out.</span>
      </p>
      <svg viewBox="0 0 470 384" className="w-full max-w-2xl" role="group" aria-label="Moral graph: tap a node to eliminate it">
        <g {...lFactor.props}>
          {edges.map(({ a, b, fill, gone }) => {
            const [x1, y1] = pos(a);
            const [x2, y2] = pos(b);
            if (gone && !fill) return <line key={`${a}-${b}`} x1={x1} y1={y1} x2={x2} y2={y2} stroke="var(--line)" strokeWidth={1.2} strokeDasharray="2 4" />;
            if (gone) return null;
            return (
              <line key={`${a}-${b}`} x1={x1} y1={y1} x2={x2} y2={y2} stroke={fill ? "var(--link-4)" : "var(--muted)"} strokeWidth={fill ? (lFactor.on ? 4.5 : 3) : 2} strokeDasharray={fill ? "7 4" : undefined} />
            );
          })}
        </g>
        {net.nodes.map((nd, i) => {
          const isQ = i === P.query;
          const isEv = ev[i] != null;
          const step = order.indexOf(i);
          const gone = step >= 0;
          const can = remaining.includes(i);
          const stroke = isQ ? "var(--accent)" : isEv ? "var(--link-2)" : "var(--ink)";
          const inner = (
            <>
              <circle cx={nd.x} cy={nd.y} r={R} fill="var(--surface)" stroke={stroke} strokeWidth={isQ ? (lQuery.on ? 5 : 3.5) : isEv ? (lEv.on ? 4.5 : 3) : 2} strokeDasharray={isEv ? "5 3" : undefined} opacity={gone ? 0.3 : 1} />
              <g transform={`translate(${nd.x} ${nd.y - 4})`} color={gone ? "var(--muted)" : stroke} opacity={gone ? 0.5 : 1}>
                <NodeIcon name={nd.icon} />
              </g>
              <text x={nd.x} y={nd.y + R + 18} textAnchor="middle" fontSize={17} fill={gone ? "var(--muted)" : isQ ? "var(--accent)" : isEv ? "var(--link-2)" : "var(--ink)"}>
                {nd.label}
                {isQ ? " ?" : isEv ? " ✓" : ""}
              </text>
              {gone && (
                <text x={nd.x} y={nd.y + 6} textAnchor="middle" fontSize={20} fontWeight={700} fill="var(--link-4)">
                  Σ{step + 1}
                </text>
              )}
            </>
          );
          return can ? (
            <g
              key={nd.id}
              role="button"
              tabIndex={0}
              aria-label={`Sum out ${nd.label}`}
              className="cursor-pointer outline-none [&:focus-visible>circle]:stroke-[var(--accent)]"
              onClick={() => elim(i)}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  elim(i);
                }
              }}
            >
              {inner}
            </g>
          ) : (
            <g key={nd.id} {...(isQ ? lQuery.props : isEv ? lEv.props : {})}>
              {inner}
            </g>
          );
        })}
      </svg>
      <div className="mt-2 grid gap-2 sm:grid-cols-[1fr_auto]">
        <ol className="flex min-h-11 flex-wrap gap-2" aria-label="Tables built" {...lFactor.props}>
          {steps.length === 0 && <li className="text-sm text-muted">No tables yet: each tap multiplies the tables that mention a node, then adds it away.</li>}
          {steps.map((s, k) => (
            <li key={k} className="rounded-md border px-2 py-1 font-mono text-xs tabular-nums" style={{ borderColor: "var(--link-4)", borderWidth: lFactor.on ? 2 : 1 }}>
              <span style={{ color: "var(--link-4)" }}>Σ{k + 1} {name(s.v)}</span> → τ({s.scope.map(name).join(", ") || "·"}) · {s.size} #
            </li>
          ))}
        </ol>
        <div className="font-mono text-sm tabular-nums sm:text-right" aria-live="off">
          <div {...lWork.props} style={{ color: "var(--link-3)", fontWeight: lWork.on ? 700 : undefined }}>numbers multiplied: {work}</div>
          <div>biggest table: {biggest} {fills > 0 && <span style={{ color: "var(--link-4)" }}>· {fills} new edge{fills > 1 ? "s" : ""}</span>}</div>
        </div>
      </div>
      <p className="mt-2 rounded-lg border px-3 py-2 text-sm" style={{ borderColor: finished ? "var(--accent)" : "var(--line)" }} {...lQuery.props}>
        {finished ? (
          <>
            Answer: <b style={{ color: "var(--accent)" }}>P({name(P.query)} = yes | evidence) = {pc(ve.p, 1)}</b>{" "}
            <span className="text-muted">· checking all {2 ** net.nodes.length} worlds gives {pc(exact, 1)} ✓</span>
          </>
        ) : (
          <span className="text-muted">{remaining.length} variable{remaining.length === 1 ? "" : "s"} left to sum out before the answer appears.</span>
        )}
      </p>
    </Frame>
  );
}

export const demo: EliminationGameProps = { preset: "snow" };
