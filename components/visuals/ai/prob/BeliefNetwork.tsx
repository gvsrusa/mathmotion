"use client";
// @visual view
// @height 620
import { useEffect, useId, useMemo, useRef, useState } from "react";
import { Button, Frame, useRaf } from "../../shared";
import { DotSprite, NodeIcon, pc } from "./parts";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { bpInit, bpRound, exactMarginals, morningNet, type BayesNet, type BPPulse, type BPState, type Evidence } from "@/lib/ml/prob";

export type BeliefNetworkProps = {
  /** Initially clamped evidence by node id: rain, slept, bus, shoes, late, frown → 1 (yes) or 0 (no). */
  evidence?: Record<string, 0 | 1>;
  /** Show the "add a loop" button (rain → overslept), which makes belief propagation approximate. */
  loopToggle?: boolean;
  /** Start with the loop already added. */
  loop?: boolean;
  /** Show yellow ticks at the exact (enumeration) answer on every node (default false; a toggle is always shown). */
  showExact?: boolean;
  title?: string;
  /** on: a node id (rain, slept, bus, shoes, late, frown) = its exact P(yes | evidence); "error" = largest gap between the
   *  belief-propagation answer and the exact answer (needs the loop for it to be non-zero); "clamped" = number of
   *  observed nodes. */
  task?: TaskSpec & { on?: string };
};

const R = 36;
const ROUND_MS = 520;

type Anim = { pulses: BPPulse[]; t: number };

/** Run flooding rounds until no message moves (used for the first frame and with reduced motion). */
function converge(net: BayesNet, ev: Evidence, s: BPState) {
  let st = s;
  let b: number[] = [];
  for (let r = 0; r < 200; r++) {
    const o = bpRound(net, ev, st);
    st = o.state;
    b = o.beliefs;
    if (o.change < 1e-9) break;
  }
  return { state: st, beliefs: b };
}

/**
 * BeliefNetwork — "Why is Dot late for school?" A six-node Bayesian network (rain, overslept, bus late, wet shoes,
 * late, teacher frowns). Tap a node to clamp it: unknown → yes → no → unknown. Beliefs (the orange level in each
 * tank) are recomputed by real sum-product belief propagation, one flooding round at a time: pink pulses run along
 * the edges carrying the messages that changed, and tanks fill or drain as they arrive. The panel shows the
 * selected node's probability table. Optional loop (rain also causes oversleeping) turns it into loopy BP, whose
 * answers drift from the exact ones (yellow ticks). Links: "belief" (5 accent, tank levels), "edge" (1 blue, the
 * arrows = conditional tables), "evidence" (2 green, clamped rings), "msg" (4 pink, the message pulses).
 */
export function BeliefNetwork({ evidence: ev0, loopToggle = false, loop: loop0 = false, showExact: sx0 = false, title = "Why is Dot late? Tap a node to say what you saw", task }: BeliefNetworkProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const uid = useId().replace(/[^a-zA-Z0-9_-]/g, "");
  const [loop, setLoop] = useState(loop0);
  const net = useMemo(() => morningNet(loop), [loop]);
  const [ev, setEv] = useState<Evidence>(() => net.nodes.map((nd) => (ev0 && nd.id in ev0 ? ev0[nd.id] : null)));
  const [showExact, setShowExact] = useState(sx0);
  const [sel, setSel] = useState(4);
  const lBelief = useLink("belief");
  const lEdge = useLink("edge");
  const lEv = useLink("evidence");
  const lMsg = useLink("msg");

  // live BP state: messages, displayed beliefs, round counter
  const bp = useRef<BPState>(null as unknown as BPState);
  if (bp.current === null) bp.current = bpInit(net);
  const [beliefs, setBeliefs] = useState<number[]>(() => converge(net, ev, bpInit(net)).beliefs);
  const [rounds, setRounds] = useState(0);
  const [settled, setSettled] = useState(true);
  const [anim, setAnimState] = useState<Anim | null>(null);
  const animRef = useRef<Anim | null>(null);
  const setAnim = (a: Anim | null) => {
    animRef.current = a;
    setAnimState(a);
  };
  const pending = useRef<number[] | null>(null);
  const lastNet = useRef(net);

  const exact = useMemo(() => exactMarginals(net, ev).marg, [net, ev]);

  // one flooding round: if any message moved, animate its pulses; otherwise the beliefs have settled
  const startRound = () => {
    const o = bpRound(net, ev, bp.current);
    bp.current = o.state;
    if (o.change < 1e-7 || !o.pulses.length) {
      setBeliefs(o.beliefs);
      setAnim(null);
      setSettled(true);
      return;
    }
    pending.current = o.beliefs;
    setAnim({ pulses: o.pulses, t: 0 });
    setSettled(false);
  };

  useEffect(() => {
    if (lastNet.current !== net) {
      bp.current = bpInit(net);
      lastNet.current = net;
    }
    /* eslint-disable react-hooks/set-state-in-effect -- propagation restarts whenever the evidence or graph changes */
    setRounds(0);
    if (reduced) {
      const c = converge(net, ev, bp.current);
      bp.current = c.state;
      setBeliefs(c.beliefs);
      setAnim(null);
      setSettled(true);
      return;
    }
    startRound();
    /* eslint-enable react-hooks/set-state-in-effect */
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [net, ev, reduced]);

  useRaf(!settled, (dt) => {
    const a = animRef.current;
    if (!a) return;
    const t = a.t + (dt * 1000) / ROUND_MS;
    if (t < 1) return setAnim({ ...a, t });
    // this round's messages have arrived: show its beliefs, then launch the next round
    if (pending.current) setBeliefs(pending.current);
    setRounds((r) => r + 1);
    startRound();
  });

  const err = Math.max(...beliefs.map((b, i) => Math.abs(b - exact[i])));
  const clamped = ev.filter((v) => v != null).length;
  const value = task?.on === "error" ? err : task?.on === "clamped" ? clamped : exact[Math.max(0, net.nodes.findIndex((nd) => nd.id === task?.on))];
  const done = useTask(task, settled ? value : NaN);

  const say = (e: Evidence) => {
    const ex = exactMarginals(net, e).marg;
    const seen = net.nodes.flatMap((nd, i) => (e[i] != null ? [`${nd.label} ${e[i] ? "yes" : "no"}`] : []));
    const rest = net.nodes.flatMap((nd, i) => (e[i] == null ? [`${nd.label} ${pc(ex[i])}`] : []));
    announce(`${seen.length ? `Seen: ${seen.join(", ")}.` : "Nothing seen yet."} ${rest.join(", ")}.`);
  };

  const cycle = (i: number) => {
    const next = [...ev];
    next[i] = ev[i] == null ? 1 : ev[i] === 1 ? 0 : null;
    setEv(next);
    setSel(i);
    say(next);
  };

  const edges = net.nodes.flatMap((nd, c) => nd.parents.map((p) => ({ p, c })));
  const pos = (i: number) => [net.nodes[i].x, net.nodes[i].y] as const;
  const edgeEnds = (p: number, c: number) => {
    const [x1, y1] = pos(p);
    const [x2, y2] = pos(c);
    const d = Math.hypot(x2 - x1, y2 - y1);
    const ux = (x2 - x1) / d;
    const uy = (y2 - y1) / d;
    return [x1 + ux * (R + 3), y1 + uy * (R + 3), x2 - ux * (R + 8), y2 - uy * (R + 8)] as const;
  };
  const selNode = net.nodes[sel];
  const cptRows = () => {
    const k = selNode.parents.length;
    return selNode.cpt.map((p1, j) => {
      const cond = selNode.parents.map((pa, q) => `${(j >> q) & 1 ? "" : "no "}${net.nodes[pa].label.toLowerCase()}`).join(" & ");
      return { cond: k ? `if ${cond}` : "on its own", p1 };
    });
  };
  const lateIdx = 4;

  return (
    <Frame
      title={title}
      desc={`Bayesian network. ${net.nodes.map((nd, i) => `${nd.label}: ${ev[i] != null ? (ev[i] ? "seen yes" : "seen no") : pc(beliefs[i])}`).join("; ")}. ${settled ? `Settled after ${rounds} rounds of messages.` : `Round ${rounds + 1}: messages travelling.`}`}
      controls={
        <>
          <Button onClick={() => { const e = net.nodes.map(() => null); setEv(e); say(e); }}>↺ forget everything</Button>
          {loopToggle && (
            <Button pressed={loop} onClick={() => { setLoop(!loop); announce(!loop ? "Loop added: rain now also makes oversleeping likelier. Belief propagation becomes approximate." : "Loop removed: the network is a tree again, belief propagation is exact."); }}>
              {loop ? "✓ loop: rain → overslept" : "＋ add a loop: rain → overslept"}
            </Button>
          )}
          <Button pressed={showExact} onClick={() => setShowExact(!showExact)}>
            {showExact ? "✓ exact answer ticks" : "show exact answer ticks"}
          </Button>
          <p className="w-full font-mono text-sm tabular-nums text-muted" aria-live="off">
            {settled ? `settled after ${rounds} round${rounds === 1 ? "" : "s"} of messages` : `round ${rounds + 1}: messages travelling…`}
            {showExact && <span style={{ color: err > 0.005 ? "var(--bad)" : "var(--ok)" }}> · largest gap from exact {pc(err, 1)}</span>}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox="0 0 470 372" className="w-full max-w-2xl" role="group" aria-label="Bayesian network: each node is a button that cycles unknown, yes, no">
        <defs>
          <marker id={`${uid}-arr`} viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
            <path d="M0,0 L10,5 L0,10 Z" fill="var(--link-1)" />
          </marker>
          {net.nodes.map((nd, i) => (
            <clipPath key={nd.id} id={`${uid}-c${i}`}>
              <circle cx={nd.x} cy={nd.y} r={R - 2} />
            </clipPath>
          ))}
        </defs>
        {/* edges */}
        <g {...lEdge.props}>
          {edges.map(({ p, c }) => {
            const [x1, y1, x2, y2] = edgeEnds(p, c);
            const lit = anim?.pulses.some((q) => (q.from === p && q.to === c) || (q.from === c && q.to === p));
            const isLoop = loop && p === 0 && c === 1;
            return (
              <line key={`${p}-${c}`} x1={x1} y1={y1} x2={x2} y2={y2} stroke="var(--link-1)" strokeWidth={lEdge.on ? 4 : lit ? 3 : 2} strokeOpacity={lit || lEdge.on ? 1 : 0.6} strokeDasharray={isLoop ? "6 4" : undefined} markerEnd={`url(#${uid}-arr)`} />
            );
          })}
        </g>
        {/* message pulses */}
        <g {...lMsg.props}>
          {anim?.pulses.map((q, k) => {
            const [x1, y1] = pos(q.from);
            const [x2, y2] = pos(q.to);
            const t = Math.min(1, anim.t);
            const x = x1 + (x2 - x1) * t;
            const y = y1 + (y2 - y1) * t;
            return <circle key={k} cx={x} cy={y} r={4 + Math.min(6, q.size * 18) + (lMsg.on ? 2 : 0)} fill="var(--link-4)" fillOpacity={0.9 - 0.4 * t} />;
          })}
        </g>
        {/* nodes */}
        {net.nodes.map((nd, i) => {
          const b = ev[i] != null ? (ev[i] as number) : beliefs[i];
          const top = nd.y + R - 2 - 2 * (R - 2) * b;
          const state = ev[i] == null ? "unknown" : ev[i] ? "seen: yes" : "seen: no";
          return (
            <g
              key={nd.id}
              role="button"
              tabIndex={0}
              aria-label={`${ev[i] == null ? pc(beliefs[i]) : ev[i] ? "YES" : "NO"} ${nd.label}: ${ev[i] == null ? "chance of yes" : state}. Press to change.`}
              onClick={() => cycle(i)}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  cycle(i);
                }
              }}
              onFocus={() => setSel(i)}
              onMouseEnter={() => setSel(i)}
              className="cursor-pointer outline-none [&:focus-visible>circle.ring]:stroke-[var(--accent)]"
            >
              <circle cx={nd.x} cy={nd.y} r={R} fill="var(--surface)" />
              <g clipPath={`url(#${uid}-c${i})`} {...lBelief.props}>
                <rect x={nd.x - R} y={top} width={2 * R} height={nd.y + R - top} fill="var(--accent)" fillOpacity={lBelief.on ? 0.9 : ev[i] != null ? 0.45 : 0.7} style={{ transition: reduced ? undefined : "y 260ms ease, height 260ms ease" }} />
              </g>
              <g {...lEv.props}>
                <circle className="ring" cx={nd.x} cy={nd.y} r={R} fill="none" stroke={ev[i] != null ? "var(--link-2)" : sel === i ? "var(--ink)" : "var(--line)"} strokeWidth={ev[i] != null ? (lEv.on ? 5 : 3.5) : 1.5} strokeDasharray={ev[i] === 0 ? "5 3" : undefined} />
              </g>
              {showExact && ev[i] == null && (
                <line x1={nd.x + R - 9} x2={nd.x + R + 5} y1={nd.y + R - 2 - 2 * (R - 2) * exact[i]} y2={nd.y + R - 2 - 2 * (R - 2) * exact[i]} stroke="var(--link-3)" strokeWidth={3} />
              )}
              <g transform={`translate(${nd.x} ${nd.y - 10}) scale(1.15)`} color="var(--ink)">
                <NodeIcon name={nd.icon} />
              </g>
              <text x={nd.x} y={nd.y + 24} textAnchor="middle" fontSize={17} fontWeight={700} fill="var(--ink)" className="font-mono tabular-nums">
                {ev[i] == null ? pc(beliefs[i]) : ev[i] ? "YES" : "NO"}{" "}
              </text>
              <text x={nd.x} y={nd.y + R + 21} textAnchor="middle" fontSize={19} fill={ev[i] != null ? "var(--link-2)" : "var(--ink)"}>
                {nd.label}
              </text>
            </g>
          );
        })}
        {/* Dot runs late beside the "late" node */}
        <DotSprite x={net.nodes[lateIdx].x + 72} y={net.nodes[lateIdx].y - 30} r={10} mood={ev[lateIdx] === 1 ? "oops" : "happy"} />
      </svg>
      <div className="mt-1 rounded-lg border border-line px-3 py-2 text-sm" aria-live="off">
        <span className="font-bold">{selNode.label}</span>
        <span className="text-muted"> — its table (chance of “yes”):</span>
        <ul className="mt-1 flex flex-wrap gap-x-5 gap-y-1 font-mono tabular-nums" style={{ color: "var(--link-1)" }}>
          {cptRows().map((r, k) => (
            <li key={k}>
              {r.cond}: {pc(r.p1)}
            </li>
          ))}
        </ul>
      </div>
    </Frame>
  );
}

export const demo: BeliefNetworkProps = { loopToggle: true };
