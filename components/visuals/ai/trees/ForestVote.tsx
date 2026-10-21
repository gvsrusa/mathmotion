"use client";
// @visual view
// @height 900
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { splitData, type Pt } from "@/lib/ml/nn";
import { argmax, findLeaf, growForest, leafProbs, makeTreeData, probGrid, toPaint, type TreeDataName } from "@/lib/ml/trees";
import { Heatmap, PX, PY, Pills, classColor, contourPath } from "../aiKit";
import { Axes, Legend, Stat, TREE_DATA_LABELS, lin, pct, polyPts } from "./parts";

export type ForestVoteProps = {
  /** dataset (default "spiral"): boxes | steps | circle | xor | spiral | moons | gauss | blobs | linear | rings */
  preset?: TreeDataName;
  presets?: TreeDataName[];
  points?: Pt[];
  n?: number;
  noise?: number;
  seed?: number;
  /** held-out fraction (default 0.35), drawn hollow; all errors on the chart are measured on it */
  testFraction?: number;
  /** trees in the forest at the start (default 1) and the most you can add (default 60) */
  trees?: number;
  maxTrees?: number;
  /** each tree's depth limit (default 12 = fully grown) */
  depth?: number;
  /** start with bootstrap bags on (default true) and random features on (default true) */
  bootstrap?: boolean;
  randomFeatures?: boolean;
  title?: string;
  /**
   * Visual exercise. `on`: "trees" (forest size), "testAccuracy" (forest, 0–1), "singleAccuracy" (average single
   * tree, 0–1), "gain" (forest minus average single tree accuracy), "oob" (out-of-bag error), "agreement" (0–1).
   */
  task?: TaskSpec & { on?: "trees" | "testAccuracy" | "singleAccuracy" | "gain" | "oob" | "agreement" };
};

const G = 50;

/**
 * ForestVote — a random forest grows tree by tree. Each new tree learns from its own bootstrap bag of the dots and
 * looks at one random feature per question, so every tree draws a different jagged map (the gallery of thumbnails).
 * The big plane is the forest's vote: the average of all trees so far, with its 50/50 boundary line. Add trees one at a
 * time (or Play) and watch the boundary smooth out and the held-out error fall below the average single tree.
 * Break it: switch off "random rows" and "random features" and every tree is the same tree, so voting adds nothing.
 * Links: "vote" (5 accent, forest boundary and error curve), "single" (4 pink, average single-tree error),
 * "trees" (2 green, the gallery and tree count), "agreement" (3 yellow, how often two trees agree).
 */
export function ForestVote({
  preset = "spiral", presets = [], points: given, n = 200, noise = 0.1, seed = 4, testFraction = 0.35, trees: t0 = 1, maxTrees = 60, depth: d0 = 12,
  bootstrap: b0 = true, randomFeatures: r0 = true, title = "Many trees, one vote", task,
}: ForestVoteProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [name, setName] = useState(preset);
  const [m, setM] = useState(Math.max(1, Math.min(t0, maxTrees)));
  const [depth, setDepth] = useState(d0);
  const [boot, setBoot] = useState(b0);
  const [rf, setRf] = useState(r0);
  const [playing, setPlaying] = useState(false);
  const acc = useRef(0);

  const data = useMemo(() => splitData(given ?? makeTreeData(name, n, noise, seed), testFraction, seed), [given, name, n, noise, seed, testFraction]);
  const K = Math.max(2, ...data.train.map((p) => p.label + 1), ...data.test.map((p) => p.label + 1));
  const forest = useMemo(() => growForest(data.train, K, { nTrees: maxTrees, bootstrap: boot, mtry: rf ? 1 : 2, maxDepth: depth, seed }), [data.train, K, maxTrees, boot, rf, depth, seed]);

  // per-tree probabilities on the grid and on the test points (computed once per forest)
  const pre = useMemo(() => {
    const grids = forest.trees.map((t) => probGrid((x, y) => leafProbs(findLeaf(t, x, y)), G, K));
    const testP = forest.trees.map((t) => data.test.map((p) => leafProbs(findLeaf(t, p.x, p.y))));
    // forest test error after 1..B trees, and each tree's own error
    const B = forest.trees.length;
    const sum = data.test.map(() => new Array(K).fill(0));
    const forestErr: number[] = [];
    const ownErr: number[] = [];
    for (let b = 0; b < B; b++) {
      let wrong = 0;
      let own = 0;
      data.test.forEach((p, i) => {
        for (let k = 0; k < K; k++) sum[i][k] += testP[b][i][k];
        if (argmax(sum[i]) !== p.label) wrong++;
        if (argmax(testP[b][i]) !== p.label) own++;
      });
      forestErr.push(data.test.length ? wrong / data.test.length : NaN);
      ownErr.push(data.test.length ? own / data.test.length : NaN);
    }
    // out-of-bag error after 1..B trees
    const oob: number[] = [];
    const votes = data.train.map(() => new Array(K).fill(0));
    const seen = data.train.map(() => false);
    for (let b = 0; b < B; b++) {
      const inBag = new Uint8Array(data.train.length);
      for (const i of forest.bags[b]) inBag[i] = 1;
      data.train.forEach((p, i) => {
        if (inBag[i]) return;
        seen[i] = true;
        const q = leafProbs(findLeaf(forest.trees[b], p.x, p.y));
        for (let k = 0; k < K; k++) votes[i][k] += q[k];
      });
      let used = 0;
      let wrong = 0;
      data.train.forEach((p, i) => {
        if (!seen[i]) return;
        used++;
        if (argmax(votes[i]) !== p.label) wrong++;
      });
      oob.push(used ? wrong / used : NaN);
    }
    return { grids, testP, forestErr, ownErr, oob };
  }, [forest, data, K]);

  const vote = useMemo(() => {
    const g = new Float32Array(G * G * K);
    for (let b = 0; b < m; b++) {
      const gb = pre.grids[b];
      for (let c = 0; c < g.length; c++) g[c] += gb[c] / m;
    }
    return toPaint(g, G, K);
  }, [pre, m, K]);
  const boundary = useMemo(() => (K === 2 ? contourPath(vote, G, 0.5) : ""), [vote, K]);
  const thumbs = useMemo(() => {
    const from = Math.max(0, m - 8);
    return Array.from({ length: m - from }, (_, i) => ({ b: from + i, grid: toPaint(pre.grids[from + i], G, K) }));
  }, [pre, m, K]);

  const forestAcc = 1 - pre.forestErr[m - 1];
  const singleAcc = 1 - pre.ownErr.slice(0, m).reduce((a, b) => a + b, 0) / m;
  const oob = pre.oob[m - 1];
  // agreement: share of test points where two trees (among the first m, up to 10) predict the same class
  const agreement = useMemo(() => {
    const T = Math.min(m, 10);
    if (T < 2 || !data.test.length) return NaN;
    let same = 0;
    let tot = 0;
    for (let a = 0; a < T; a++)
      for (let b = a + 1; b < T; b++)
        data.test.forEach((_, i) => {
          tot++;
          if (argmax(pre.testP[a][i]) === argmax(pre.testP[b][i])) same++;
        });
    return same / tot;
  }, [pre, m, data.test]);

  const tv: Record<string, number> = { trees: m, testAccuracy: forestAcc, singleAccuracy: singleAcc, gain: forestAcc - singleAcc, oob, agreement };
  const done = useTask(task, tv[task?.on ?? "testAccuracy"]);
  const lVote = useLink("vote");
  const lSingle = useLink("single");
  const lTrees = useLink("trees");
  const lAgree = useLink("agreement");

  const add = (k: number) => {
    const v = Math.min(maxTrees, m + k);
    setM(v);
    if (v !== m) announce(`${v} trees. Forest test accuracy ${pct(1 - pre.forestErr[v - 1])}, average single tree ${pct(1 - pre.ownErr.slice(0, v).reduce((a, b) => a + b, 0) / v)}.`);
  };
  useRaf(playing, (dt) => {
    acc.current += dt;
    if (acc.current > 0.22) {
      acc.current = 0;
      if (m >= maxTrees) setPlaying(false);
      else setM(m + 1);
    }
  });

  // error chart
  const W = 360;
  const H = 170;
  const sx = lin(1, maxTrees, 40, W - 10);
  const allE = [...pre.forestErr, ...pre.ownErr, ...pre.oob].filter(Number.isFinite);
  const yMax = Math.min(1, Math.max(0.1, Math.ceil(Math.max(...allE) * 10) / 10));
  const sy = lin(0, yMax, H - 30, 10);
  const xs = pre.forestErr.map((_, i) => i + 1);
  const avgOwn = pre.ownErr.reduce((a, b) => a + b, 0) / pre.ownErr.length;

  const desc = `Random forest with ${m} of ${maxTrees} trees (depth ≤ ${depth}, ${boot ? "bootstrap bags" : "all rows"}, ${rf ? "one random feature per question" : "both features"}). Forest test accuracy ${pct(forestAcc)}; average single tree ${pct(singleAcc)}. Out-of-bag error ${Number.isFinite(oob) ? pct(oob) : "not available"}. ${Number.isFinite(agreement) ? `Trees agree on ${pct(agreement)} of test dots.` : ""}`;

  return (
    <Frame
      title={title}
      desc={desc}
      controls={
        <>
          <Slider label="trees" value={m} min={1} max={maxTrees} onChange={setM} color="var(--link-2)" />
          <Slider label="tree depth" value={depth} min={1} max={12} onChange={setDepth} format={(v) => (v >= 12 ? "full" : String(v))} />
          <Button pressed={boot} onClick={() => setBoot((b) => !b)}>🎲 Random rows (bootstrap)</Button>
          <Button pressed={rf} onClick={() => setRf((b) => !b)}>🎲 Random features</Button>
          {presets.length > 0 && <Pills label="Data" value={name} options={presets.map((v) => ({ v, label: TREE_DATA_LABELS[v] }))} onChange={(v) => { setName(v); setM(1); }} />}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <Button onClick={() => add(1)}>🌳 Add a tree</Button>
        <Button onClick={() => add(10)}>+10</Button>
        {!reduced && <PlayButton playing={playing} onToggle={() => { if (m >= maxTrees) setM(1); setPlaying((p) => !p); }} />}
        <Button onClick={() => { setM(1); setPlaying(false); }}>↺ One tree</Button>
        <span className="font-mono text-sm tabular-nums" {...lTrees.props} style={{ color: "var(--link-2)" }}>
          B = {m}
        </span>
      </div>
      <div className="mb-3 grid grid-cols-4 gap-1.5 sm:grid-cols-8" {...lTrees.props} aria-label={`The ${thumbs.length} newest trees`} role="img">
        {thumbs.map(({ b, grid }) => (
          <div key={b} className={`relative aspect-square overflow-hidden rounded-md border ${lTrees.on ? "border-link-2" : "border-line"} bg-surface-2 ${b === m - 1 && !reduced ? "animate-[pop_400ms_ease-out]" : ""}`} style={lTrees.on ? { borderColor: "var(--link-2)" } : undefined}>
            <Heatmap grid={grid} n={G} mode={K > 2 ? "multiclass" : "binary"} strength={0.75} className="absolute inset-0 h-full w-full" />
            <span className="absolute bottom-0 left-0.5 font-mono text-[10px] text-ink">#{b + 1}</span>
          </div>
        ))}
      </div>
      <style>{`@keyframes pop{0%{transform:scale(.4);opacity:0}70%{transform:scale(1.08)}100%{transform:scale(1);opacity:1}}`}</style>
      <div className="grid gap-4 md:grid-cols-2">
        <div className="relative aspect-square w-full overflow-hidden rounded-xl border border-line bg-surface-2">
          <Heatmap grid={vote} n={G} mode={K > 2 ? "multiclass" : "binary"} strength={0.5} className="absolute inset-0 h-full w-full" />
          <svg viewBox="0 0 400 400" className="absolute inset-0 h-full w-full" aria-hidden>
            {boundary && <path d={boundary} {...lVote.props} fill="none" stroke="var(--ink)" strokeWidth={lVote.on ? 4.5 : 2.2} strokeOpacity={0.9} strokeLinecap="round" />}
            {data.test.map((p, i) => (
              <circle key={`t${i}`} cx={PX(p.x)} cy={PY(p.y)} r={4.5} fill="none" stroke={classColor(p.label)} strokeWidth={1.8} />
            ))}
            {data.train.map((p, i) => (
              <circle key={i} cx={PX(p.x)} cy={PY(p.y)} r={4.5} fill={classColor(p.label)} stroke="var(--surface)" strokeWidth={1} />
            ))}
          </svg>
          <p className="pointer-events-none absolute left-2 top-2 rounded-md border border-line bg-surface px-2 py-1 font-mono text-xs">
            vote of {m} tree{m > 1 ? "s" : ""}
          </p>
        </div>
        <div>
          <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={`Test error against number of trees: forest ${pct(1 - forestAcc)} at ${m} trees, average single tree ${pct(1 - singleAcc)}`}>
            <Axes sx={sx} sy={sy} xTicks={[1, Math.round(maxTrees / 2), maxTrees]} yTicks={[0, yMax / 2, yMax]} xLabel="number of trees B" yLabel="test error" fmtX={(v) => String(v)} />
            <line x1={sx(1)} x2={sx(maxTrees)} y1={sy(avgOwn)} y2={sy(avgOwn)} {...lSingle.props} stroke="var(--link-4)" strokeWidth={lSingle.on ? 4 : 2} strokeDasharray="6 4" />
            {boot && <polyline points={polyPts(xs, pre.oob, sx, sy)} fill="none" stroke="var(--link-1)" strokeWidth={1.5} strokeDasharray="2 3" />}
            <polyline points={polyPts(xs.slice(0, m), pre.forestErr.slice(0, m), sx, sy)} {...lVote.props} fill="none" stroke="var(--accent)" strokeWidth={lVote.on ? 4.5 : 2.5} />
            <polyline points={polyPts(xs.slice(m - 1), pre.forestErr.slice(m - 1), sx, sy)} fill="none" stroke="var(--accent)" strokeOpacity={0.25} strokeWidth={1.5} />
            <circle cx={sx(m)} cy={sy(pre.forestErr[m - 1])} r={5} fill="var(--accent)" />
          </svg>
          <Legend
            items={[
              { label: "forest (vote)", color: "var(--accent)" },
              { label: "one tree, on average", color: "var(--link-4)", dash: true },
              ...(boot ? [{ label: "out-of-bag estimate", color: "var(--link-1)", dash: true }] : []),
            ]}
          />
          <div className="mt-3 grid grid-cols-2 gap-2">
            <Stat label="forest test acc" value={pct(forestAcc)} color="var(--accent)" />
            <Stat label="one tree (avg)" value={pct(singleAcc)} color="var(--link-4)" />
            <Stat label="trees agree" value={Number.isFinite(agreement) ? pct(agreement) : "–"} color="var(--link-3)" note={<span {...lAgree.props}>{lAgree.on ? "← correlation ρ" : "on test dots"}</span>} />
            <Stat label="OOB error" value={boot && Number.isFinite(oob) ? pct(oob) : "–"} color="var(--link-1)" note={boot ? "free test set" : "needs bags"} />
          </div>
          <p className="mt-2 text-xs text-muted">Filled dots train the trees; hollow ones are a test set nobody trains on. {fmt(m)} tree{m > 1 ? "s" : ""} so far.</p>
        </div>
      </div>
    </Frame>
  );
}

export const demo: ForestVoteProps = { preset: "spiral", presets: ["spiral", "moons", "circle", "xor"], trees: 12 };
