"use client";
// @visual view
// @height 560
// Beam search on the real TinyGPT, drawn as the whole tree: every candidate the beams proposed,
// which ones survived each cut, and the winning path. Width 1 = greedy. Written from scratch.
import { useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { encodeChars } from "@/lib/ml/gpt";
import { beamTree, type BeamNode } from "@/lib/ml/llm";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { Pills } from "../aiKit";
import { ModelStatus, tokLabel, tokName, useTinyGPT } from "../gptKit";

export type BeamSearchTreeProps = {
  /** Prompt the model continues (default "she saw "). */
  prompt?: string;
  /** Beam width (1 = greedy, default 3). */
  width?: number;
  /** Characters to look ahead (default 5). */
  steps?: number;
  /** Prompt presets to offer as pills. */
  prompts?: string[];
  title?: string;
  /**
   * Visual exercise. `on`: "width", "steps", "logp" (best path's total log-probability, 2 dp),
   * "gain" (best log-prob minus greedy's, 2 dp), "shown" (depth revealed so far).
   */
  task?: TaskSpec & { on?: "width" | "steps" | "logp" | "gain" | "shown" };
};

/**
 * BeamSearchTree — the search tree behind beam search. Columns are characters into the future.
 * Each kept beam (accent) proposes its few most likely next characters; all candidates are ranked by
 * total log-probability (sum of log p along the path) and only the best `width` survive (others
 * fade, pink ✗). The winning path glows. A side box compares it with greedy decoding (width 1): on
 * "she saw " greedy grabs "six" first but beam search finds "four ", a path that is more likely
 * overall. Step / Play reveal one depth at a time. Links: "beam" (5 accent: kept paths),
 * "pruned" (4 pink: cut candidates), "logp" (2 green: path scores).
 */
export function BeamSearchTree({ prompt: p0 = "she saw ", width: w0 = 3, steps: s0 = 5, prompts = ["she saw ", "in the morning, ", "zuko ", "once there was a "], title = "Beam search: keep the best few paths", task }: BeamSearchTreeProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const gpt = useTinyGPT(true);
  const [prompt, setPrompt] = useState(p0);
  const [width, setWidth] = useState(w0);
  const [steps, setSteps] = useState(s0);
  const [shown, setShown] = useState(s0);
  const [playing, setPlaying] = useState(false);
  const [acc, setAcc] = useState(0);
  const bL = useLink("beam"), xL = useLink("pruned"), lL = useLink("logp");
  const model = gpt.model;
  const vocab = useMemo(() => model?.config.vocab ?? [], [model]);
  const ids = useMemo(() => (model ? encodeChars(vocab, prompt) : []), [model, vocab, prompt]);
  const tree = useMemo(() => (model && ids.length ? beamTree(model, ids, width, steps) : null), [model, ids, width, steps]);
  const greedy = useMemo(() => (model && ids.length ? beamTree(model, ids, 1, steps) : null), [model, ids, steps]);
  const depth = Math.min(shown, steps);

  useRaf(playing, (dt) => {
    const a = acc + dt;
    if (a < 0.7) return setAcc(a);
    setAcc(0);
    if (shown >= steps) return setPlaying(false);
    setShown((s) => s + 1);
  });

  // layout: rows per depth in parent order
  const layout = useMemo(() => {
    if (!tree) return null;
    const pos = new Map<number, { x: number; y: number }>();
    const colW = 104, rowH = 30;
    const byDepth: BeamNode[][] = Array.from({ length: steps + 1 }, () => []);
    for (const nd of tree.nodes) byDepth[nd.depth].push(nd);
    const maxRows = Math.max(...byDepth.map((r) => r.length));
    const Hh = Math.max(4, maxRows) * rowH + 30;
    pos.set(0, { x: 40, y: Hh / 2 });
    for (let d = 1; d <= steps; d++) {
      const row = byDepth[d].slice().sort((a, b) => (pos.get(a.parent)!.y - pos.get(b.parent)!.y) || b.stepLogp - a.stepLogp);
      const top = (Hh - row.length * rowH) / 2 + rowH / 2;
      row.forEach((nd, i) => pos.set(nd.id, { x: 40 + d * colW, y: top + i * rowH }));
    }
    const onBest = new Set<number>();
    for (let id = tree.best; id >= 0; id = tree.nodes[id].parent) onBest.add(id);
    return { pos, W: 40 + steps * colW + 70, H: Hh, onBest };
  }, [tree, steps]);

  const gain = tree && greedy ? tree.logp - greedy.logp : 0;
  const bestText = tree ? tree.tokens.map((t) => vocab[t]).join("") : "";
  const greedyText = greedy ? greedy.tokens.map((t) => vocab[t]).join("") : "";
  const value = { width, steps, logp: Math.round((tree?.logp ?? 0) * 100) / 100, gain: Math.round(gain * 100) / 100, shown: depth }[task?.on ?? "width"];
  const done = useTask(task, tree ? value : NaN);
  const desc = tree
    ? `Beam width ${width}, ${steps} characters ahead. Best path "${bestText}" with log-probability ${fmt(tree.logp, 2)}; greedy gives "${greedyText}" with ${fmt(greedy?.logp ?? 0, 2)}.`
    : "Loading the model.";

  const controls = (
    <>
      <PlayButton playing={playing} onToggle={() => { if (reduced) return setShown(steps); if (shown >= steps) setShown(0); setPlaying((p) => !p); }} />
      <Button onClick={() => setShown((s) => (s >= steps ? 0 : s + 1))}>{shown >= steps ? "Restart" : "Step"}</Button>
      <Slider label="beam width" value={width} min={1} max={4} onChange={(v) => { setWidth(v); announce(v === 1 ? "Width 1: greedy decoding." : `Beam width ${v}.`); }} format={(v) => (v === 1 ? "1 greedy" : String(v))} />
      <Slider label="look-ahead" value={steps} min={2} max={7} onChange={(v) => { setSteps(v); setShown(v); }} />
      <ModelStatus state={gpt} />
    </>
  );

  return (
    <Frame title={title} desc={desc} controls={controls}>
      <TaskBanner task={task} done={done} />
      <div className="mb-2 flex flex-wrap items-center gap-2">
        <Pills label="prompt" value={prompt} options={prompts.map((p) => ({ v: p, label: p.trim() + "…" }))} onChange={(p) => { setPrompt(p); setShown(steps); }} />
      </div>
      {!tree || !layout ? (
        <div className="grid h-60 place-items-center text-sm text-muted">{gpt.error ?? "loading TinyGPT…"}</div>
      ) : (
        <>
          <div className="overflow-x-auto rounded-lg border border-line bg-surface-2" tabIndex={0} role="group" aria-label="Beam search tree (scrolls sideways on small screens)">
            <svg viewBox={`0 0 ${layout.W} ${layout.H}`} style={{ minWidth: Math.min(layout.W, 560) }} className="w-full" aria-hidden>
              <text x={8} y={16} fontSize={11} fill="var(--muted)">“{prompt.trim()}…”</text>
              {Array.from({ length: depth }, (_, d) => (
                <text key={d} x={40 + (d + 1) * 104} y={16} fontSize={10} textAnchor="middle" fill="var(--muted)">char {d + 1}</text>
              ))}
              {tree.nodes.filter((nd) => nd.depth >= 1 && nd.depth <= depth).map((nd) => {
                const a = layout.pos.get(nd.parent)!, b = layout.pos.get(nd.id)!;
                const best = layout.onBest.has(nd.id) && depth === steps;
                return <path key={`e${nd.id}`} d={`M${a.x + 14},${a.y} C${(a.x + b.x) / 2},${a.y} ${(a.x + b.x) / 2},${b.y} ${b.x - 16},${b.y}`} fill="none" stroke={nd.kept ? "var(--accent)" : "var(--link-4)"} strokeWidth={best ? 3.5 : nd.kept ? (bL.on ? 2.4 : 1.6) : xL.on ? 1.6 : 0.8} opacity={nd.kept ? 1 : 0.45} />;
              })}
              <circle cx={40} cy={layout.pos.get(0)!.y} r={12} fill="var(--surface)" stroke="var(--ink)" />
              <text x={40} y={layout.pos.get(0)!.y + 4} fontSize={10} textAnchor="middle" fill="var(--ink)">start</text>
              {tree.nodes.filter((nd) => nd.depth >= 1 && nd.depth <= depth).map((nd) => {
                const { x, y } = layout.pos.get(nd.id)!;
                const best = layout.onBest.has(nd.id) && depth === steps;
                return (
                  <g key={nd.id} opacity={nd.kept ? 1 : 0.55}>
                    <rect x={x - 15} y={y - 11} width={30} height={22} rx={5} fill={best ? "var(--accent)" : "var(--surface)"} stroke={nd.kept ? "var(--accent)" : "var(--link-4)"} strokeWidth={nd.kept ? 1.5 : 1} strokeDasharray={nd.kept ? undefined : "3 2"} />
                    <text x={x} y={y + 4.5} fontSize={13} textAnchor="middle" fontFamily="ui-monospace, monospace" fill={best ? "var(--surface)" : "var(--ink)"}>{tokLabel(vocab[nd.token])}</text>
                    <text x={x + 18} y={y - 2} fontSize={8.5} fill={lL.on ? "var(--link-2)" : "var(--muted)"}>{fmt(Math.exp(nd.stepLogp) * 100, 0)}%</text>
                    <text x={x + 18} y={y + 8} fontSize={8.5} fill="var(--link-2)">{nd.kept ? fmt(nd.logp, 1) : "✗"}</text>
                  </g>
                );
              })}
            </svg>
          </div>
          <div className="mt-2 grid gap-2 text-sm sm:grid-cols-2">
            <div className="rounded-lg border border-accent p-2">
              <div className="font-mono text-xs text-muted">beam (width {width}) best</div>
              <div className="font-mono">
                {prompt}
                <b className="text-accent">{bestText}</b>
              </div>
              <div className="font-mono text-xs" style={{ color: "var(--link-2)" }}>
                log p = {fmt(tree.logp, 2)} · p = {fmt(Math.exp(tree.logp) * 100, 2)}%
              </div>
            </div>
            <div className="rounded-lg border border-line p-2">
              <div className="font-mono text-xs text-muted">greedy (always the top pick)</div>
              <div className="font-mono">
                {prompt}
                <b>{greedyText}</b>
              </div>
              <div className="font-mono text-xs" style={{ color: "var(--link-2)" }}>
                log p = {fmt(greedy?.logp ?? 0, 2)} · p = {fmt(Math.exp(greedy?.logp ?? 0) * 100, 2)}%
              </div>
            </div>
          </div>
          <p className="mt-2 text-xs text-muted">
            {gain > 0.005 ? `Beam search found a path ${fmt(Math.exp(gain), 2)}× more likely than greedy's.` : "Here greedy and beam agree."} Numbers: <span style={{ color: "var(--link-2)" }}>green</span> = total log p of the path, small % = that one step; <span style={{ color: "var(--link-4)" }}>✗</span> = cut. Characters: {tree.tokens.map((t) => tokName(vocab[t])).join(", ")}.
          </p>
        </>
      )}
    </Frame>
  );
}

export const demo: BeamSearchTreeProps = {};
