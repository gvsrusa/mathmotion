"use client";
// @visual view
// @height 720
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { Pills, useThemeRGB, type RGB } from "../aiKit";
import { gcnForward, gcnInit, gcnStep, makeGraph, normAdj, spread, spreadLayers, type GraphPreset } from "@/lib/ml/graphs-ml";

export type MessagePassingPulseProps = {
  /** "spread": watch features blend layer by layer; "train": a 2-layer GCN learns friend groups from a few labels */
  mode?: "spread" | "train";
  graph?: GraphPreset;
  /** graph pills shown in spread mode (default friends, molecule, ring) */
  graphs?: GraphPreset[];
  /** starting layer (spread mode) */
  layer?: number;
  /** most layers the slider allows (default 16) */
  maxLayers?: number;
  /** train mode: starting labels as [node, class] pairs (default Ava blue, Noor orange) */
  labels?: [number, number][];
  title?: string;
  /**
   * on: "layer", "spread" (node difference relative to layer 0), "reach" (nodes the orange signal has reached),
   * "accuracy" (train: share of nodes in the right friend group), "labels" (train: labelled nodes), "epoch"
   */
  task?: TaskSpec & { on?: "layer" | "spread" | "reach" | "accuracy" | "labels" | "epoch" };
};

const SW = 420;
const SH = 300;
const P = (p: [number, number]): [number, number] => [14 + p[0] * (SW - 28), 14 + p[1] * (SH - 28)];
const AHAT = normAdj(makeGraph("friends"), "gcn");
const SLOTS = ["--link-1", "--accent", "--link-2"] as const;

function mixColour(rgb: Record<string, RGB>, h: number[]): string {
  const s = h.reduce((a, b) => a + Math.max(0, b), 0) || 1;
  const c = [0, 0, 0];
  h.forEach((v, k) => {
    const w = Math.max(0, v) / s;
    const col = rgb[SLOTS[k]];
    for (let q = 0; q < 3; q++) c[q] += w * col[q];
  });
  return `rgb(${c.map((v) => Math.round(v)).join(",")})`;
}

/**
 * MessagePassingPulse — message passing on a small graph. "spread" mode: every node holds a colour (a feature
 * vector over blue / orange / green); press "Pass messages" and glowing pulses carry each node's colour along its
 * edges, then every node becomes the average of itself and its neighbours (H ← D̃⁻¹(A + I)H, a GNN layer with the
 * weights and nonlinearity left out). Tap a node to light it orange and watch the signal reach k hops after k
 * layers. Keep going and every node turns the same colour: over-smoothing, tracked in the bar chart. Graphs:
 * friends (two groups, one bridge), molecule (ethanol: C blue, O orange, H green), ring (all nodes alike). "train"
 * mode: a two-layer GCN (Kipf & Welling 2017, X = identity, hidden 4, Adam) trained live; tap nodes to give them a
 * label (none → blue → orange); the fill shows the predicted group. Links: "h" (5 accent, node features), "messages"
 * (2 green, pulses and edges), "spread" (4 pink, the difference chart), "A" (1 blue, the neighbour lists).
 */
export function MessagePassingPulse({ mode = "spread", graph: g0 = "friends", graphs = ["friends", "molecule", "ring"], layer: k0 = 0, maxLayers = 16, labels: lab0 = [[0, 0], [13, 1]], title, task }: MessagePassingPulseProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const rgb = useThemeRGB();
  const [preset, setPreset] = useState<GraphPreset>(mode === "train" ? "friends" : g0);
  const g = useMemo(() => makeGraph(preset), [preset]);
  const [lit, setLit] = useState<boolean[]>(() => makeGraph(mode === "train" ? "friends" : g0).x0.map((r) => r[1] === 1 && (mode === "train" ? false : true)));
  const [k, setK] = useState(k0);
  const [pulse, setPulse] = useState(1); // 0..1 progress of the current message wave
  const [auto, setAuto] = useState(false);
  const [labels, setLabels] = useState<number[]>(() => {
    const l = new Array(14).fill(-1);
    for (const [i, c] of lab0) l[i] = c;
    return l;
  });
  const [training, setTraining] = useState(false);
  const gcn = useRef(gcnInit(14, 4, 1));
  const [gv, setGv] = useState(() => {
    const st = gcnInit(14, 4, 1);
    return { Y: gcnForward(AHAT, st).Y, epoch: 0, loss: 0 };
  });
  const sync = () => setGv({ Y: gcnForward(AHAT, gcn.current).Y, epoch: gcn.current.epoch, loss: gcn.current.loss });
  const lH = useLink("h");
  const lM = useLink("messages");
  const lS = useLink("spread");
  const lA = useLink("A");
  const [hover, setHover] = useState<number | null>(null);

  const X = useMemo(() => g.x0.map((r, i) => (preset === "molecule" ? (lit[i] ? [0, 1, 0] : r) : lit[i] ? [0, 1, 0] : [1, 0, 0])), [g, lit, preset]);
  const layers = useMemo(() => spreadLayers(g, X, maxLayers), [g, X, maxLayers]);
  const s0 = spread(layers[0]) || 1;
  const rel = layers.map((H) => spread(H) / s0);
  const H = layers[k];
  const Hprev = layers[Math.max(0, k - 1)];
  const reach = H.filter((r) => r[1] > 1e-9).length;

  // GCN
  const Ahat = AHAT;
  const acc = mode === "train" ? gv.Y.filter((p, i) => (p[1] > 0.5 ? 1 : 0) === g.group[i]).length / g.n : 0;
  const nLab = labels.filter((c) => c >= 0).length;
  const epoch = gv.epoch;

  useRaf(mode === "spread" && (pulse < 1 || auto), (dt) => {
    if (pulse < 1) setPulse((p) => Math.min(1, p + dt * 1.6));
    else if (auto) {
      if (k >= maxLayers) setAuto(false);
      else {
        setK(k + 1);
        setPulse(0);
      }
    }
  });
  useRaf(mode === "train" && training, () => {
    for (let e = 0; e < 2; e++) gcnStep(Ahat, gcn.current, labels);
    sync();
    if (gcn.current.epoch >= 300) setTraining(false);
  });

  const value = task?.on === "layer" ? k : task?.on === "spread" ? rel[k] : task?.on === "reach" ? reach : task?.on === "accuracy" ? acc : task?.on === "labels" ? nLab : task?.on === "epoch" ? epoch : mode === "train" ? acc : k;
  const done = useTask(task, value);

  const pass = () => {
    if (k >= maxLayers) return;
    setK(k + 1);
    setPulse(reduced ? 1 : 0);
    announce(`Layer ${k + 1}: nodes differ ${Math.round(rel[k + 1] * 100)}% as much as at the start.`);
  };
  const resetGcn = () => {
    gcn.current = gcnInit(14, 4, Math.floor(Math.random() * 1000) + 1);
    sync();
  };
  const tapNode = (i: number) => {
    if (mode === "train") {
      const nl = labels.slice();
      nl[i] = nl[i] === -1 ? 0 : nl[i] === 0 ? 1 : -1;
      setLabels(nl);
      announce(`${g.names[i]}: ${nl[i] === -1 ? "no label" : nl[i] === 0 ? "labelled blue group" : "labelled orange group"}.`);
      return;
    }
    const nl = lit.slice();
    nl[i] = !nl[i];
    setLit(nl);
    announce(`${g.names[i]} ${nl[i] ? "lit orange" : "back to its own colour"}.`);
  };

  const nodeFill = (i: number) => {
    if (mode === "train") return mixColour(rgb, [gv.Y[i][0], gv.Y[i][1], 0]);
    return mixColour(rgb, pulse < 1 ? Hprev[i] : H[i]);
  };
  const nb = useMemo(() => g.edges.flatMap(([a, b]) => [[a, b], [b, a]] as [number, number][]), [g]);
  const hoverNb = hover === null ? [] : nb.filter(([a]) => a === hover).map(([, b]) => b);

  return (
    <Frame
      title={title ?? (mode === "train" ? "Guess the friend groups" : "Messages along the edges")}
      desc={
        mode === "train"
          ? `GCN after ${epoch} epochs with ${nLab} labelled people: ${Math.round(acc * 100)}% placed in the right group.`
          : `${preset} graph, layer ${k}. The orange signal has reached ${reach} of ${g.n} nodes. Nodes differ ${Math.round(rel[k] * 100)}% as much as at layer 0.`
      }
      controls={
        mode === "train" ? (
          <div className="flex flex-wrap gap-2">
            <PlayButton playing={training} onToggle={() => { if (reduced) { for (let e = 0; e < 200; e++) gcnStep(Ahat, gcn.current, labels); sync(); } else setTraining(!training); }} />
            <Button onClick={() => { gcnStep(Ahat, gcn.current, labels); sync(); }}>Step</Button>
            <Button onClick={resetGcn}>Reset weights</Button>
          </div>
        ) : (
          <>
            <div className="flex flex-wrap gap-2">
              <Button onClick={pass}>Pass messages ▸</Button>
              <PlayButton playing={auto} onToggle={() => (reduced ? setK(maxLayers) : setAuto(!auto))} />
              <Button onClick={() => { setK(0); setPulse(1); setAuto(false); }}>Back to layer 0</Button>
            </div>
            {graphs.length > 1 && <Pills label="Graph" value={preset} options={graphs.map((q) => ({ v: q, label: q }))} onChange={(q) => { setPreset(q); setLit(makeGraph(q).x0.map((r) => q !== "molecule" && r[1] === 1)); setK(0); setPulse(1); }} />}
            <Slider label="layers" value={k} min={0} max={maxLayers} onChange={(v) => { setK(v); setPulse(1); }} color="var(--link-4)" />
          </>
        )
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="grid gap-4 md:grid-cols-[minmax(0,1fr)_14rem]">
        <svg viewBox={`0 0 ${SW} ${SH}`} className="w-full touch-manipulation select-none" role="group" aria-label={`${preset} graph with ${g.n} nodes`}>
          <g {...lM.props}>
            {g.edges.map(([a, b], e) => {
              const [x1, y1] = P(g.pos[a]);
              const [x2, y2] = P(g.pos[b]);
              const hot = hover !== null && (a === hover || b === hover);
              return <line key={e} x1={x1} y1={y1} x2={x2} y2={y2} stroke={hot || lA.on ? "var(--link-1)" : "var(--ink)"} strokeOpacity={hot || lM.on ? 0.9 : 0.3} strokeWidth={hot || lM.on ? 3 : 1.6} />;
            })}
            {mode === "spread" &&
              pulse < 1 &&
              nb.map(([a, b], e) => {
                const [x1, y1] = P(g.pos[a]);
                const [x2, y2] = P(g.pos[b]);
                const t = pulse;
                return <circle key={e} cx={x1 + (x2 - x1) * t} cy={y1 + (y2 - y1) * t} r={5} fill={mixColour(rgb, Hprev[a])} stroke="var(--ink)" strokeWidth={0.8} opacity={Math.sin(Math.PI * t) * 0.9 + 0.1} />;
              })}
          </g>
          <g {...lH.props}>
            {g.pos.map((p, i) => {
              const [x, y] = P(p);
              const lab = labels[i];
              const r = preset === "molecule" ? (g.names[i] === "H" ? 13 : 18) : 17;
              return (
                <g
                  key={i}
                  role="button"
                  tabIndex={0}
                  aria-label={`${g.names[i]}${mode === "train" ? `, ${lab === -1 ? "no label" : lab === 0 ? "labelled blue" : "labelled orange"}` : lit[i] ? ", lit" : ""}`}
                  onClick={() => tapNode(i)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      tapNode(i);
                    }
                  }}
                  onPointerEnter={() => setHover(i)}
                  onPointerLeave={() => setHover(null)}
                  onFocus={() => setHover(i)}
                  onBlur={() => setHover(null)}
                  className="cursor-pointer outline-none focus-visible:[&>circle:first-child]:stroke-[var(--ink)]"
                >
                  <circle cx={x} cy={y} r={r + 5} fill="transparent" stroke={hoverNb.includes(i) ? "var(--link-1)" : "transparent"} strokeWidth={2} strokeDasharray="3 2" />
                  <circle cx={x} cy={y} r={r} fill={nodeFill(i)} stroke={mode === "train" && lab >= 0 ? (lab === 0 ? "var(--link-1)" : "var(--accent)") : "var(--surface)"} strokeWidth={mode === "train" && lab >= 0 ? 4 : 2} />
                  {mode === "train" && lab >= 0 && <circle cx={x} cy={y} r={r + 3.5} fill="none" stroke="var(--ink)" strokeWidth={1.2} />}
                  <text x={x} y={y + 4} fontSize={preset === "friends" ? 10 : 12} textAnchor="middle" fill="var(--surface)" fontWeight={700} pointerEvents="none">
                    {g.names[i]}
                  </text>
                </g>
              );
            })}
          </g>
        </svg>
        {mode === "spread" ? (
          <div {...lS.props}>
            <p className="text-sm">
              layer <b className="font-mono text-lg">{k}</b> · reached <b className="font-mono">{reach}</b>/{g.n}
            </p>
            <p className="mb-1 mt-2 text-xs text-muted">How different are the nodes? (layer 0 = 100%)</p>
            <svg viewBox="0 0 220 110" className="w-full" role="img" aria-label={`Bar chart of node difference per layer; layer ${k}: ${Math.round(rel[k] * 100)}%`}>
              {rel.map((r, i) => {
                const w = 200 / rel.length;
                return <rect key={i} x={10 + i * w + 1} y={95 - r * 85} width={w - 2} height={Math.max(0.5, r * 85)} fill="var(--link-4)" fillOpacity={i === k ? 1 : lS.on ? 0.7 : 0.35} />;
              })}
              <line x1={10} x2={210} y1={95} y2={95} stroke="var(--line)" />
              <text x={110} y={108} fontSize={10} textAnchor="middle" fill="var(--muted)">layers →</text>
            </svg>
            <p className="font-mono text-xs tabular-nums">{Math.round(rel[k] * 100)}% {rel[k] < 0.05 ? "· over-smoothed!" : ""}</p>
          </div>
        ) : (
          <div className="flex flex-col gap-2 text-sm">
            <p>
              epoch <b className="font-mono">{epoch}</b> · loss <span className="font-mono">{fmt(gv.loss, 3)}</span>
            </p>
            <p>
              right group: <b className="font-mono text-lg" style={{ color: "var(--accent)" }}>{Math.round(acc * 100)}%</b>
            </p>
            <p className="text-xs text-muted">Thick ring = you told the network this person&apos;s group. Fill = the network&apos;s guess. Tap a person to change their label.</p>
          </div>
        )}
      </div>
    </Frame>
  );
}

export const demo: MessagePassingPulseProps = {};
