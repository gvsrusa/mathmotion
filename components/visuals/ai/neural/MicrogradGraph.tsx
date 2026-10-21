"use client";
// @visual view
// @height 780
// Scalar autodiff in the spirit of Karpathy's micrograd (MIT, https://github.com/karpathy/micrograd); the engine is
// lib/ml/neural.ts (parseExpr / evalExpr / backpropExpr), written from scratch.
import { useEffect, useId, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { backpropExpr, evalExpr, layoutExpr, numGradExpr, opSymbol, parseExpr, topoOrder, type ExprGraph } from "@/lib/ml/neural";
import { Pills } from "../aiKit";

export type MicrogradGraphProps = {
  /** the expression (default "a*b + a"); operators + − × / ^number, functions tanh relu exp sigmoid log */
  expr?: string;
  /** preset expressions offered as pills (default a small set; [] hides them) */
  presets?: string[];
  /** starting variable values, e.g. { a: 2, b: -3 } (missing ones get 1) */
  values?: Record<string, number>;
  /** let the learner type an expression (default true) */
  editable?: boolean;
  /** starting stage: 0 = nothing computed, "done" = forward and backward finished (default 0) */
  stage?: number | "done";
  autoplay?: boolean;
  /** show the backprop-vs-nudging check table when finished (default true) */
  check?: boolean;
  title?: string;
  /**
   * Visual exercise. `on`: "stage" (atLeast the total finishes backward), "out" (the output value), "d<name>" (gradient of
   * the output w.r.t. variable name, once backward has reached it), "<name>" (a variable's value), "nodes" (graph size).
   */
  task?: TaskSpec & { on?: string };
};

const PRESETS = ["a*b + a", "tanh(w1*x1 + w2*x2 + b)", "(a + b)*(a - b)", "relu(w*x + b)", "x^3 - 2*x", "sigmoid(w*x + b)"];
const NW = 92;
const NH = 62;
const GAPX = 54;
const GAPY = 22;
const STEP_S = 0.9;

/**
 * MicrogradGraph — type any small formula and watch it become a computation graph. Forward (Step / Play): values (blue)
 * appear node by node in topological order, a pulse running along each edge. Backward: the output's gradient 1 (accent)
 * flows right to left; each edge multiplies by its local derivative (yellow tag) and ADDS into the node it reaches, so a
 * variable used twice collects two contributions (shown as a sum). The narration line spells out each chain-rule step;
 * the table checks every gradient against nudging the variable by ±h. Sliders change the variables; any change resets
 * the passes. On narrow screens the graph runs top to bottom. Reduced motion: no pulses, Play jumps to the end.
 * Links: "value" (1 blue, forward values), "grad" (5 accent, gradients), "local" (3 yellow, local derivatives),
 * "fanout" (4 pink, a node feeding two others).
 */
export function MicrogradGraph({ expr: e0 = "a*b + a", presets = PRESETS, values: v0 = {}, editable = true, stage: st0 = 0, autoplay = false, check = true, title = "Build a formula, then run it backwards", task }: MicrogradGraphProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const inputId = useId();
  const [src, setSrc] = useState(e0);
  const parsed = useMemo(() => {
    try {
      return { g: parseExpr(src), err: "" };
    } catch (e) {
      return { g: null, err: (e as Error).message };
    }
  }, [src]);
  const [good, setGood] = useState<ExprGraph>(() => parseExpr(e0));
  useEffect(() => {
    if (parsed.g) setGood(parsed.g); // eslint-disable-line react-hooks/set-state-in-effect -- keep the last graph that parsed
  }, [parsed.g]);
  const g = good;
  const [vals, setVals] = useState<Record<string, number>>(v0);
  const val = (k: string) => vals[k] ?? v0[k] ?? 1;
  const env = Object.fromEntries(g.vars.map((k) => [k, val(k)]));
  const v = evalExpr(g, env); // tiny graphs (≤ 24 nodes): recomputing every render is cheaper than memo bookkeeping
  const bp = backpropExpr(g, v);
  const topo = useMemo(() => topoOrder(g), [g]);
  const ops = topo.filter((i) => g.nodes[i].inputs.length);
  const F = ops.length;
  const total = 2 * F;
  const [stage, setStage] = useState(st0 === "done" ? total : st0);
  const [playing, setPlaying] = useState(autoplay && !reduced);
  const [acc, setAcc] = useState(0);
  const lastKey = useRef(`${src}|${JSON.stringify(env)}`);
  const vL = useLink("value");
  const gL = useLink("grad");
  const lL = useLink("local");
  const fL = useLink("fanout");

  // any change of the formula or the inputs restarts the passes
  const key = `${g.nodes.length}:${topo.join(",")}|${JSON.stringify(env)}`;
  useEffect(() => {
    if (lastKey.current === key) return;
    lastKey.current = key;
    setStage(0);  
    setAcc(0);
  }, [key]);
  const st = Math.min(stage, total);

  useRaf(playing, (dt) => {
    const a = acc + dt / STEP_S;
    if (a < 1) return setAcc(a);
    setAcc(0);
    const ns = Math.min(total, st + 1);
    setStage(ns);
    if (ns >= total) {
      setPlaying(false);
      announce("Backward pass finished: every gradient is known.");
    }
  });

  const computed = new Set([...topo.filter((i) => !g.nodes[i].inputs.length), ...ops.slice(0, Math.min(st, F))]);
  const backDone = st > F ? bp.order.slice(0, st - F) : [];
  const backSet = new Set(backDone);
  const edgesDone = bp.edges.filter((e) => backSet.has(e.dst));
  const partial = new Map<number, number[]>();
  for (const e of edgesDone) partial.set(e.src, [...(partial.get(e.src) ?? []), e.carried]);
  const gradShown = (i: number) => st > F && (i === g.out || partial.has(i));
  const gradOf = (i: number) => (i === g.out ? 1 : (partial.get(i) ?? []).reduce((s2, c) => s2 + c, 0));
  const consumers = (i: number) => g.nodes.filter((n) => topo.includes(n.id) && n.inputs.includes(i)).length;

  // the step just taken (for pulses and narration)
  const cur = st === 0 ? null : st <= F ? { dir: "fwd" as const, node: ops[st - 1] } : { dir: "back" as const, node: bp.order[st - F - 1] };
  const nextStep = playing && st < total ? (st < F ? { dir: "fwd" as const, node: ops[st] } : { dir: "back" as const, node: bp.order[st - F] }) : null;
  const name = (i: number) => {
    const n = g.nodes[i];
    return n.op === "var" ? n.name! : n.op === "const" ? String(n.c) : `(${opSymbol(n)})`;
  };
  const narration = !cur
    ? "Press Step: values flow forward first."
    : cur.dir === "fwd"
      ? `Forward ${opSymbol(g.nodes[cur.node])}: ${g.nodes[cur.node].inputs.map((j) => fmt(v[j], 3)).join(", ")} → ${fmt(v[cur.node], 3)}`
      : `Backward ${opSymbol(g.nodes[cur.node])}: ` +
        bp.edges.filter((e) => e.dst === cur.node).map((e) => `∂out/∂${name(e.src)} += ${fmt(gradOf(cur.node), 3)} × ${fmt(e.local, 3)} = ${fmt(e.carried, 3)}`).join(";  ");

  // ---- layout (horizontal, or vertical when narrow)
  const wrap = useRef<HTMLDivElement>(null);
  const [vert, setVert] = useState(false);
  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setVert(e.contentRect.width < 520));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const lay = useMemo(() => layoutExpr(g), [g]);
  const pos = (i: number) => {
    const c = lay.col[i];
    const r = lay.row[i];
    return vert ? { x: r * (NW + 14) + NW / 2 + 6, y: c * (NH + GAPX * 0.7) + NH / 2 + 6 } : { x: c * (NW + GAPX) + NW / 2 + 6, y: r * (NH + GAPY) + NH / 2 + 6 };
  };
  // + half a row of room past the last row for bowed edges
  const fs = vert ? 1.25 : 1; // the vertical layout is drawn smaller on phones: larger type
  const VW = vert ? lay.rows * (NW + 14) + 12 + NW / 2 : lay.cols * (NW + GAPX) - GAPX + 12;
  const VH = vert ? lay.cols * (NH + GAPX * 0.7) - GAPX * 0.7 + 12 : lay.rows * (NH + GAPY) - GAPY + 12 + NH / 2;

  const on = task?.on ?? "stage";
  const tv: Record<string, number> = { stage: st, out: v[g.out], nodes: topo.length, ...env };
  for (const k of g.vars) {
    const id = g.nodes.findIndex((n) => n.op === "var" && n.name === k);
    tv[`d${k}`] = gradShown(id) && backDone.length === bp.order.length ? bp.grad[id] : gradShown(id) ? gradOf(id) : NaN;
  }
  const done = useTask(task, tv[on] ?? NaN);
  const finished = st >= total;

  // An edge that skips a column would run straight through the node in between: bow it into the gap between rows.
  type Edge = { x0: number; y0: number; x1: number; y1: number; c1: [number, number]; c2: [number, number] };
  const edgeEnds = (src2: number, dst: number): Edge => {
    const a = pos(src2);
    const b = pos(dst);
    const skip = lay.col[dst] - lay.col[src2] > 1;
    if (vert) {
      const e = { x0: a.x, y0: a.y + NH / 2, x1: b.x, y1: b.y - NH / 2 };
      const bow = skip ? (NW + 14) / 2 / 0.75 : 0;
      const my = (e.y0 + e.y1) / 2;
      return { ...e, c1: [e.x0 + bow, my], c2: [e.x1 + bow, my] };
    }
    const e = { x0: a.x + NW / 2, y0: a.y, x1: b.x - NW / 2, y1: b.y };
    const bow = skip ? (NH + GAPY) / 2 / 0.75 : 0;
    const mx = (e.x0 + e.x1) / 2;
    return { ...e, c1: [mx, e.y0 + bow], c2: [mx, e.y1 + bow] };
  };
  const curve = (e: Edge) => `M${e.x0},${e.y0}C${e.c1[0]},${e.c1[1]} ${e.c2[0]},${e.c2[1]} ${e.x1},${e.y1}`;
  const bez = (e: Edge, t: number): [number, number] => {
    const u = 1 - t;
    return [u ** 3 * e.x0 + 3 * u * u * t * e.c1[0] + 3 * u * t * t * e.c2[0] + t ** 3 * e.x1, u ** 3 * e.y0 + 3 * u * u * t * e.c1[1] + 3 * u * t * t * e.c2[1] + t ** 3 * e.y1];
  };

  return (
    <Frame
      title={title}
      desc={`Graph of ${src} with ${topo.length} nodes. Output ${fmt(v[g.out], 3)}. ${st <= F ? `Forward pass: ${Math.min(st, F)} of ${F} operations computed.` : `Backward pass: ${st - F} of ${F} operations done.`} ${finished ? g.vars.map((k) => `∂out/∂${k} = ${fmt(tv[`d${k}`], 3)}`).join(", ") : ""}`}
      controls={
        <>
          {presets.length > 0 && <Pills label="Formula" value={src} options={presets.map((p) => ({ v: p, label: p }))} onChange={(p) => { setSrc(p); announce(`Formula ${p}`); }} />}
          {editable && (
            <label htmlFor={inputId} className="flex w-full flex-wrap items-center gap-2 text-sm">
              <span className="text-muted">your formula</span>
              <input id={inputId} value={src} onChange={(e) => setSrc(e.target.value)} spellCheck={false} className="min-h-11 min-w-0 flex-1 rounded-lg border border-line bg-surface-2 px-3 font-mono" />
              {parsed.err && <span className="w-full text-xs" style={{ color: "var(--bad)" }} role="status">{parsed.err} (showing the last formula that worked)</span>}
            </label>
          )}
          {g.vars.slice(0, 6).map((k) => (
            <Slider key={k} label={k} value={val(k)} min={-3} max={3} step={0.1} onChange={(x) => setVals((o) => ({ ...o, [k]: x }))} format={(x) => fmt(x, 1)} color="var(--link-1)" />
          ))}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <PlayButton playing={playing} onToggle={() => { if (playing) return setPlaying(false); if (reduced) { setStage(total); return announce("Both passes done."); } if (st >= total) setStage(0); setPlaying(true); }} />
        <Button onClick={() => { setPlaying(false); setAcc(0); setStage(Math.min(total, st + 1)); }}>Step</Button>
        <Button onClick={() => { setPlaying(false); setStage(0); setAcc(0); }}>↺ Reset</Button>
        <span className="font-mono text-sm tabular-nums text-muted">
          {st <= F ? `forward ${Math.min(st, F)}/${F}` : `backward ${st - F}/${F}`} · out = <span style={{ color: "var(--link-1)" }}>{fmt(v[g.out], 3)}</span>
        </span>
      </div>
      <div ref={wrap} className="overflow-x-auto rounded-xl border border-line bg-surface-2" tabIndex={0} aria-label="Computation graph (scrolls sideways if wide)">
        <svg viewBox={`0 0 ${VW} ${VH}`} className="mx-auto block" style={{ width: "100%", maxWidth: VW * 1.25, minWidth: Math.min(VW, 340) }} role="img" aria-label={`Computation graph of ${src}`}>
          {/* edges */}
          {topo.flatMap((i) =>
            g.nodes[i].inputs.map((j, k) => {
              const e = edgeEnds(j, i);
              const fwdOn = computed.has(i);
              const edge = bp.edges.find((q) => q.src === j && q.dst === i && g.nodes[i].inputs.indexOf(j) === k) ?? bp.edges.find((q) => q.src === j && q.dst === i);
              const backOn = backSet.has(i);
              const mid = bez(e, 0.5);
              const fan = consumers(j) > 1;
              return (
                <g key={`${i}-${k}`}>
                  <path d={curve(e)} fill="none" stroke={backOn ? "var(--accent)" : fwdOn ? "var(--link-1)" : "var(--ink)"} strokeOpacity={backOn || fwdOn ? 0.8 : 0.25} strokeWidth={(backOn && gL.on) || (fan && fL.on) ? 4 : fan ? 2.6 : 1.8} strokeDasharray={fan && !backOn ? "6 3" : undefined} />
                  {backOn && edge && (
                    <g {...lL.props}>
                      <rect x={mid[0] - 22} y={mid[1] - 10} width={44} height={18} rx={5} fill="var(--surface)" stroke="var(--link-3)" strokeWidth={lL.on ? 2.5 : 1} />
                      <text x={mid[0]} y={mid[1] + 3.5} fontSize={11 * fs} textAnchor="middle" fill="var(--link-3)" className="font-mono">×{fmt(edge.local, 2)}</text>
                    </g>
                  )}
                </g>
              );
            }),
          )}
          {/* pulses for the step in progress */}
          {nextStep && !reduced &&
            (nextStep.dir === "fwd"
              ? g.nodes[nextStep.node].inputs.map((j, k) => {
                  const p = bez(edgeEnds(j, nextStep.node), Math.min(1, acc * 1.2));
                  return <circle key={`pf${k}`} cx={p[0]} cy={p[1]} r={6} fill="var(--link-1)" />;
                })
              : g.nodes[nextStep.node].inputs.map((j, k) => {
                  const p = bez(edgeEnds(j, nextStep.node), Math.max(0, 1 - acc * 1.2));
                  return <circle key={`pb${k}`} cx={p[0]} cy={p[1]} r={6} fill="var(--accent)" />;
                }))}
          {/* nodes */}
          {topo.map((i) => {
            const n = g.nodes[i];
            const p = pos(i);
            const isLeaf = !n.inputs.length;
            const hot = cur?.node === i;
            const parts = partial.get(i) ?? [];
            const gs = gradShown(i);
            const fan = consumers(i) > 1;
            return (
              <g key={i} transform={`translate(${p.x - NW / 2},${p.y - NH / 2})`}>
                <rect width={NW} height={NH} rx={10} fill="var(--surface)" stroke={hot ? "var(--ink)" : i === g.out ? "var(--accent)" : fan ? "var(--link-4)" : "var(--line)"} strokeWidth={hot ? 3 : fan && fL.on ? 3 : 1.5} {...(fan ? fL.props : {})} />
                <text x={NW / 2} y={17} fontSize={(isLeaf ? 15 : 14) * fs} textAnchor="middle" fill="var(--ink)" fontWeight={600} className="font-mono">
                  {opSymbol(n)}
                </text>
                {computed.has(i) && (
                  <text x={NW / 2} y={36} fontSize={13 * fs} textAnchor="middle" fill="var(--link-1)" fontWeight={vL.on ? 700 : 400} className="font-mono" {...vL.props}>
                    {fmt(v[i], 3)}
                  </text>
                )}
                {gs && (
                  <text x={NW / 2} y={53} fontSize={(parts.length > 1 ? 10 : 12) * fs} textAnchor="middle" fill="var(--accent)" fontWeight={gL.on ? 700 : 400} className="font-mono" {...gL.props}>
                    {i === g.out ? "∂ 1" : parts.length > 1 ? `∂ ${parts.map((c) => fmt(c, 2)).join(" + ")}` : `∂ ${fmt(gradOf(i), 3)}`}
                  </text>
                )}
              </g>
            );
          })}
        </svg>
      </div>
      <p className="mt-2 min-h-10 font-mono text-xs leading-relaxed sm:text-sm" aria-live="polite">
        {narration}
      </p>
      {check && finished && (
        <table className="mt-2 w-full max-w-md font-mono text-xs tabular-nums">
          <caption className="mb-1 text-left text-muted">Check: backprop vs nudging each input by ±0.0001</caption>
          <thead>
            <tr className="text-muted">
              <th className="text-left font-normal">input</th>
              <th className="text-right font-normal">backprop</th>
              <th className="text-right font-normal">nudge</th>
            </tr>
          </thead>
          <tbody>
            {g.vars.map((k) => {
              const id = g.nodes.findIndex((n) => n.op === "var" && n.name === k);
              return (
                <tr key={k}>
                  <td>{k}</td>
                  <td className="text-right" style={{ color: "var(--accent)" }}>{fmt(bp.grad[id], 4)}</td>
                  <td className="text-right">{fmt(numGradExpr(g, env, k, 1e-4), 4)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      )}
    </Frame>
  );
}

export const demo: MicrogradGraphProps = { expr: "tanh(w1*x1 + w2*x2 + b)", values: { w1: 0.5, x1: 2, w2: -1, x2: 1, b: 0.2 } };
