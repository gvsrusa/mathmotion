"use client";
// @visual view
// @height 720
import { useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { Arrow } from "../multivar/common";
import { GRAPHS, backward, forward, numericGrad, type Graph } from "@/lib/math/ml";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

type GraphName = keyof typeof GRAPHS;
const NW = 104;
const NH = 62;
const COLW = 170;
const ROWH = 82;
const RANGES: Record<string, [number, number]> = { y: [0, 1] };
const ETA = 0.5;

export type BackpropGraphProps = {
  /** "classic" f = (x + y)·z, or "neuron" L = (σ(w·x + b) − y)². */
  graph?: GraphName;
  /** Show the graph picker (default true). */
  picker?: boolean;
  /** Starting stage: 0 = nothing computed; "done" = forward and backward finished. */
  stage?: number | "done";
  /** Show the numeric gradient check table (default true). */
  check?: boolean;
  /** Show the "gradient step" training button (neuron graph only; default true). */
  train?: boolean;
  /** Show a slider for each input (default true; hide them when a task must be solved by training). */
  sliders?: boolean;
  autoplay?: boolean;
  title?: string;
  /**
   * Visual exercise. `on`: "stage" (pair with atLeast: number of stages = 2·ops + 1 finishes backward), "out" (output
   * value), "d<id>" (gradient of the output with respect to node id, e.g. "dw", "dx"), "<id>" (an input's value),
   * "steps" (training steps taken).
   */
  task?: TaskSpec & { on?: string };
};

/**
 * BackpropGraph — a tiny computation graph. Forward: values (blue) flow left to right, one node per Step. Backward:
 * the output's gradient 1 (accent) flows right to left; every edge multiplies the gradient arriving from above by its
 * local derivative (yellow), so each input's gradient is a chain-rule product. Sliders change the inputs; the check
 * table compares backprop with the numeric gradient (f(x+h) − f(x−h))/2h for an adjustable h (too big: truncation
 * error; too small: rounding error). Neuron graph: "Gradient step" nudges w and b downhill (w ← w − η∂L/∂w).
 * Links: "value" (1 blue, forward values), "grad" (5 accent, gradients), "local" (3 yellow, local derivatives).
 */
export function BackpropGraph({ graph: g0 = "classic", picker = true, stage: st0 = 0, check = true, train = true, sliders = true, autoplay = false, title = "Backprop: gradients flow backwards", task }: BackpropGraphProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const [name, setName] = useState<GraphName>(g0);
  const g: Graph = GRAPHS[name];
  const ops = g.nodes.filter((n) => n.op !== "input");
  const F = ops.length;
  const total = 2 * F + 1;
  const [inputs, setInputs] = useState<Record<string, number>>(g.inputs);
  const [stage, setStage] = useState(st0 === "done" ? total : st0);
  const [playing, setPlaying] = useState(autoplay);
  const [acc, setAcc] = useState(0);
  const [hExp, setHExp] = useState(-5);
  const [steps, setSteps] = useState(0);

  const v = useMemo(() => forward(g, inputs), [g, inputs]);
  const { grad, edges } = useMemo(() => backward(g, v), [g, v]);
  const num = useMemo(() => numericGrad(g, inputs, 10 ** hExp), [g, inputs, hExp]);

  useRaf(playing, (dt) => {
    const a = acc + dt;
    if (a < 0.7) return setAcc(a);
    setAcc(0);
    const ns = Math.min(total, stage + 1);
    setStage(ns);
    if (ns >= total) setPlaying(false);
  });

  const fwdShown = new Set([...g.nodes.filter((n) => n.op === "input").map((n) => n.id), ...ops.slice(0, Math.min(stage, F)).map((n) => n.id)]);
  const back = stage > F;
  const processed = new Set(back ? [...ops].reverse().slice(0, stage - F - 1).map((n) => n.id) : []);
  const gradShown = (id: string) => back && (id === g.output || g.nodes.some((n) => processed.has(n.id) && n.inputs.includes(id)));

  const on = task?.on ?? "stage";
  const tv: Record<string, number> = { stage, out: v[g.output], steps, ...inputs };
  for (const n of g.nodes) tv[`d${n.id}`] = gradShown(n.id) ? grad[n.id] : NaN;
  const done = useTask(task, tv[on] ?? NaN);

  const stageText =
    stage === 0
      ? "Press Step to run the forward pass."
      : stage <= F
        ? `Forward: ${ops[stage - 1].label} = ${fmt(v[ops[stage - 1].id], 4)}.`
        : stage === F + 1
          ? `Backward starts: ∂${g.output}/∂${g.output} = 1.`
          : (() => {
              const n = [...ops].reverse()[stage - F - 2];
              return `Backward through ${n.label}: ` + n.inputs.map((i) => `∂${g.output}/∂${i} gets ${fmt(grad[n.id], 4)} × ${fmt(edges.find((e) => e.from === i && e.to === n.id)?.local ?? NaN, 4)}`).join("; ") + ".";
            })();

  const step = () => {
    const ns = Math.min(total, stage + 1);
    setStage(ns);
    if (ns === total) announce(`Done. ${g.nodes.filter((n) => n.op === "input").map((n) => `∂${g.output}/∂${n.id} = ${fmt(grad[n.id], 4)}`).join(", ")}.`);
  };
  const pick = (n: GraphName) => {
    setName(n);
    setInputs(GRAPHS[n].inputs);
    setStage(0);
    setPlaying(false);
    setSteps(0);
  };
  const trainStep = () => {
    const ni = { ...inputs, w: inputs.w - ETA * grad.w, b: inputs.b - ETA * grad.b };
    setInputs(ni);
    setSteps((s) => s + 1);
    setStage(total);
    announce(`Gradient step: w = ${fmt(ni.w, 3)}, b = ${fmt(ni.b, 3)}, loss now ${fmt(forward(g, ni)[g.output], 4)}.`);
  };

  const desc = `${g.name} with ${Object.entries(inputs).map(([k, x]) => `${k} = ${fmt(x, 3)}`).join(", ")}. Output ${fmt(v[g.output], 4)}. Gradients: ${Object.keys(inputs).map((k) => `∂${g.output}/∂${k} = ${fmt(grad[k], 4)}`).join(", ")}. Stage ${stage} of ${total}: ${stageText}`;

  const controls = (
    <>
      <div className="flex flex-wrap gap-2" role="group" aria-label="Passes">
        <Button onClick={step}>Step</Button>
        <PlayButton playing={playing} onToggle={() => { if (reduced) return setStage(total); if (!playing && stage >= total) setStage(0); setPlaying((p) => !p); }} />
        <Button onClick={() => { setStage(0); setPlaying(false); }}>Reset</Button>
        <Button onClick={() => { setStage(total); setPlaying(false); }}>Show all</Button>
        {train && name === "neuron" && <Button onClick={trainStep}>Gradient step (η = {ETA})</Button>}
      </div>
      {sliders && Object.keys(g.inputs).map((id) => (
        <Slider key={id} label={id} value={inputs[id]} min={RANGES[id]?.[0] ?? -3} max={RANGES[id]?.[1] ?? 3} step={0.1} onChange={(x) => setInputs((s) => ({ ...s, [id]: x }))} format={(x) => fmt(x, 2)} color="var(--link-1)" />
      ))}
    </>
  );

  return (
    <Frame title={title} desc={desc} controls={controls}>
      <TaskBanner task={task} done={done} />
      {picker && (
        <div className="mb-2 flex flex-wrap gap-2" role="group" aria-label="Graph">
          {(Object.keys(GRAPHS) as GraphName[]).map((n) => (
            <Button key={n} pressed={name === n} onClick={() => pick(n)}>
              {GRAPHS[n].name}
            </Button>
          ))}
        </div>
      )}
      <GraphSvg g={g} v={v} grad={grad} edges={edges} fwdShown={fwdShown} gradShown={gradShown} processed={processed} />
      <p className="mt-2 min-h-[2.5rem] text-sm" aria-live="polite">
        <span className="font-mono text-muted">
          {stage}/{total}
        </span>{" "}
        {stageText}
        {fwdShown.has(g.output) && (
          <span className="font-mono">
            {" "}· <span style={{ color: "var(--link-5)" }}>{g.output} = {fmt(v[g.output], 4)}</span>
          </span>
        )}
        {name === "neuron" && steps > 0 && <span className="text-muted"> · {steps} training step{steps > 1 ? "s" : ""}</span>}
      </p>
      {check && <Check g={g} grad={grad} num={num} hExp={hExp} setHExp={setHExp} />}
    </Frame>
  );
}

function GraphSvg({
  g,
  v,
  grad,
  edges,
  fwdShown,
  gradShown,
  processed,
}: {
  g: Graph;
  v: Record<string, number>;
  grad: Record<string, number>;
  edges: ReturnType<typeof backward>["edges"];
  fwdShown: Set<string>;
  gradShown: (id: string) => boolean;
  processed: Set<string>;
}) {
  const vL = useLink("value");
  const gL = useLink("grad");
  const lL = useLink("local");
  const cols = Math.max(...g.nodes.map((n) => n.col)) + 1;
  const rows = Math.max(...g.nodes.map((n) => n.row)) + 1;
  const W = (cols - 1) * COLW + NW + 20;
  const H = (rows - 1) * ROWH + NH + 30;
  const pos = (id: string) => {
    const n = g.nodes.find((m) => m.id === id)!;
    return { x: 10 + n.col * COLW, y: 10 + n.row * ROWH };
  };
  return (
    <div className="overflow-x-auto" tabIndex={0} role="group" aria-label="Computation graph">
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" style={{ minWidth: Math.round(W * 0.9) }} role="img" aria-label={`Computation graph of ${g.name}`}>
        {g.nodes.flatMap((n) =>
          n.inputs.map((i) => {
            const a = pos(i);
            const b = pos(n.id);
            const x1 = a.x + NW;
            const y1 = a.y + NH / 2;
            const x2 = b.x;
            const y2 = b.y + NH / 2;
            const e = edges.find((ed) => ed.from === i && ed.to === n.id)!;
            const showB = processed.has(n.id);
            const mx = (x1 + x2) / 2;
            const my = (y1 + y2) / 2;
            return (
              <g key={`${i}-${n.id}`}>
                <Arrow x1={x1} y1={y1} x2={x2 - 2} y2={y2} color={fwdShown.has(n.id) ? "var(--link-1)" : "var(--line)"} width={1.8} />
                {showB && (
                  <g {...lL.props}>
                    <rect x={mx - 28} y={my - 10} width={56} height={20} rx={5} fill="var(--surface)" stroke="var(--link-3)" strokeWidth={lL.on ? 2.5 : 1} />
                    <text x={mx} y={my + 4} fontSize={11} textAnchor="middle" fill="var(--link-3)" fontFamily="monospace">
                      ×{fmt(e.local, 2)}
                    </text>
                  </g>
                )}
              </g>
            );
          }),
        )}
        {g.nodes.map((n) => {
          const { x, y } = pos(n.id);
          const out = n.id === g.output;
          return (
            <g key={n.id}>
              <rect x={x} y={y} width={NW} height={NH} rx={10} fill="var(--surface-2)" stroke={out ? "var(--link-5)" : n.op === "input" ? "var(--link-1)" : "var(--muted)"} strokeWidth={out ? 2.5 : 1.5} />
              <text x={x + NW / 2} y={y + 17} fontSize={13} textAnchor="middle" fill="var(--ink)">
                {n.label}
              </text>
              <text x={x + 8} y={y + 36} fontSize={13} fill="var(--link-1)" fontFamily="monospace" {...vL.props} fontWeight={vL.on ? 700 : 400}>
                {fwdShown.has(n.id) ? fmt(v[n.id], 3) : "?"}
              </text>
              <text x={x + 8} y={y + 54} fontSize={13} fill="var(--link-5)" fontFamily="monospace" {...gL.props} fontWeight={gL.on ? 700 : 400}>
                {gradShown(n.id) ? `∇ ${fmt(grad[n.id], 3)}` : ""}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

function Check({ g, grad, num, hExp, setHExp }: { g: Graph; grad: Record<string, number>; num: Record<string, number>; hExp: number; setHExp: (v: number) => void }) {
  const ids = Object.keys(g.inputs);
  return (
    <div className="mt-3 rounded-xl border border-line p-3">
      <p className="mb-2 text-sm font-semibold">Gradient check: nudge each input by ±h</p>
      <Slider label="h" value={hExp} min={-12} max={-1} step={1} onChange={setHExp} format={(e) => `1e${e}`.replace("-", "−")} />
      <div className="mt-2 overflow-x-auto" tabIndex={0} role="group" aria-label="Gradient check table">
        <table className="w-full min-w-[20rem] text-left font-mono text-xs tabular-nums">
          <thead>
            <tr className="text-muted">
              <th scope="col" className="pr-3 font-normal">input</th>
              <th scope="col" className="pr-3 font-normal" style={{ color: "var(--link-5)" }}>backprop</th>
              <th scope="col" className="pr-3 font-normal">numeric</th>
              <th scope="col" className="font-normal">difference</th>
            </tr>
          </thead>
          <tbody>
            {ids.map((id) => {
              const d = Math.abs(grad[id] - num[id]);
              return (
                <tr key={id}>
                  <td className="pr-3">∂{g.output}/∂{id}</td>
                  <td className="pr-3" style={{ color: "var(--link-5)" }}>{grad[id].toFixed(6)}</td>
                  <td className="pr-3">{num[id].toFixed(6)}</td>
                  <td style={{ color: d < 1e-4 ? "var(--ok)" : "var(--bad)" }}>{d === 0 ? "0" : d.toExponential(1).replace("-", "−")}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export const demo: BackpropGraphProps = { graph: "neuron", stage: "done" };
