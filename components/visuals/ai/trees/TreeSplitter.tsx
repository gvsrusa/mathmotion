"use client";
// @visual view
// @height 860
import { useMemo, useRef, useState } from "react";
import { Button, Frame, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { splitData, type Pt } from "@/lib/ml/nn";
import {
  bestLeafSplit, bestSplit, buildTree, evalSplit, findLeaf, leafProbs, leavesOf, makeTreeData, nodesOf, treeAccuracy, treeDepth, treeGrid, weightedLeafImpurity,
  argmax, type Box, type Criterion, type Split, type TreeDataName, type TreeNode,
} from "@/lib/ml/trees";
import { CLASS_NAMES, Heatmap, PX, PY, Pills, classColor } from "../aiKit";
import { Stat, TREE_DATA_LABELS, arrowNudge, pct, planeFromEvent } from "./parts";

export type TreeSplitterProps = {
  /** dataset: boxes | steps | circle | xor | spiral | moons | gauss | blobs | linear | rings (default "boxes") */
  preset?: TreeDataName;
  /** datasets offered as buttons (default none) */
  presets?: TreeDataName[];
  /** explicit points [{x, y, label}] instead of a preset */
  points?: Pt[];
  n?: number;
  /** label noise for boxes/steps, position noise for the others (default 0.04) */
  noise?: number;
  seed?: number;
  classes?: number;
  /** impurity measure: "entropy" (bits, default) or "gini"; the learner can switch unless `fixedCriterion` */
  criterion?: Criterion;
  fixedCriterion?: boolean;
  /** greedy best-first splits made before the learner starts (default 0) */
  start?: number;
  /** deepest allowed node (default 8) */
  maxDepth?: number;
  /** held-out fraction drawn hollow (default 0); shows test accuracy */
  testFraction?: number;
  /** show the "computer's pick" ghost line from the start (default false) */
  hint?: boolean;
  title?: string;
  /**
   * Visual exercise. `on`: "leaves", "depth", "accuracy" (training, 0–1), "testAccuracy", "gain" (gain of the last
   * split you made), "impurity" (weighted leaf impurity of the whole tree), "ratio" (your last gain ÷ the best
   * possible gain in that box, 0–1).
   */
  task?: TaskSpec & { on?: "leaves" | "depth" | "accuracy" | "testAccuracy" | "gain" | "impurity" | "ratio" };
};

type Cut = { path: string; split: Split; gain: number; best: number };

/**
 * TreeSplitter — build a decision tree by asking yes/no questions. The plane shows the data and the tree's current
 * boxes (each box is a leaf, tinted by its majority class). Hover or drag on the plane to preview a cut through the
 * box under the pointer (vertical "is x < t?" or horizontal "is y < t?"): the readout shows the impurity of the box,
 * of the yes-side and no-side, and the information gain. Click / release (or Enter) to make the cut; the tree diagram
 * grows in sync. "Computer's pick" shows the greedy best cut for the box as a green ghost; "Best split" lets the
 * greedy algorithm make the next cut anywhere (best-first by weighted gain) and "Grow it all" keeps going.
 * Keyboard: the plane is one Tab stop; arrows move the cursor, C flips the cut direction, Enter cuts, U undoes.
 * Links: "split" (5 accent, the candidate cut), "yes" (2 green, the yes side), "no" (4 pink, the no side),
 * "parent" (3 yellow, the box being cut), "gain" (5 accent, the gain readout).
 */
export function TreeSplitter({
  preset = "boxes", presets = [], points: given, n = 120, noise = 0.04, seed = 3, classes = 2, criterion = "entropy", fixedCriterion = false,
  start = 0, maxDepth = 8, testFraction = 0, hint = false, title = "Ask yes/no questions to sort the dots", task,
}: TreeSplitterProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [name, setName] = useState<TreeDataName>(preset);
  const [crit, setCrit] = useState<Criterion>(criterion);
  const data = useMemo(() => {
    const all = given ?? makeTreeData(name, n, noise, seed, classes);
    return testFraction > 0 ? splitData(all, testFraction, seed) : { train: all, test: [] as Pt[] };
  }, [given, name, n, noise, seed, classes, testFraction]);
  const K = Math.max(2, ...data.train.map((p) => p.label + 1));

  const initial = useMemo(() => {
    const cuts: Cut[] = [];
    const splits: Record<string, Split> = {};
    for (let i = 0; i < start; i++) {
      const b = bestLeafSplit(data.train, buildTree(data.train, splits, K, crit), K, crit, maxDepth);
      if (!b) break;
      splits[b.path] = { f: b.s.f, t: b.s.t };
      cuts.push({ path: b.path, split: splits[b.path], gain: b.s.gain, best: b.s.gain });
    }
    return cuts;
    // the initial tree is rebuilt only when the data changes
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [data]);
  const [cuts, setCuts] = useState<Cut[]>(initial);
  const [dataKey, setDataKey] = useState(data);
  if (dataKey !== data) {
    setDataKey(data);
    setCuts(initial);
  }
  const [axis, setAxis] = useState<0 | 1>(0);
  const [cursor, setCursor] = useState<[number, number] | null>(null);
  const [showBest, setShowBest] = useState(hint);
  const [growing, setGrowing] = useState(false);
  const acc = useRef(0);
  const armed = useRef(false);
  const plane = useRef<HTMLDivElement>(null);

  const splits = useMemo(() => Object.fromEntries(cuts.map((c) => [c.path, c.split])), [cuts]);
  const tree = useMemo(() => buildTree(data.train, splits, K, crit), [data.train, splits, K, crit]);
  const grid = useMemo(() => treeGrid(tree, 50, K), [tree, K]);
  const leaves = leavesOf(tree);
  const depth = treeDepth(tree);
  const trainAcc = treeAccuracy(tree, data.train);
  const testAcc = data.test.length ? treeAccuracy(tree, data.test) : NaN;
  const wImp = weightedLeafImpurity(tree);

  // candidate cut under the cursor
  const leaf = cursor ? findLeaf(tree, cursor[0], cursor[1]) : null;
  const cand = useMemo(() => {
    if (!leaf || !cursor || leaf.depth >= maxDepth) return null;
    const [x0, x1, y0, y1] = leaf.box;
    const lo = axis === 0 ? x0 : y0;
    const hi = axis === 0 ? x1 : y1;
    const t = Math.min(hi - 0.01, Math.max(lo + 0.01, cursor[axis]));
    const e = evalSplit(data.train, leaf.idx, { f: axis, t }, K, crit);
    return e.nL > 0 && e.nR > 0 ? e : { ...e, gain: NaN };
  }, [leaf, cursor, axis, data.train, K, crit, maxDepth]);
  const best = useMemo(() => (leaf && leaf.depth < maxDepth ? bestSplit(data.train, leaf.idx, K, crit) : null), [leaf, data.train, K, crit, maxDepth]);

  const unit = crit === "entropy" ? "bits" : "";
  const q = (s: Split) => `${s.f === 0 ? "x" : "y"} < ${fmt(s.t)}`;
  const commit = () => {
    if (!leaf || !cand || !Number.isFinite(cand.gain)) return;
    const split = { f: cand.f, t: cand.t };
    const bestGain = best?.gain ?? cand.gain;
    setCuts((c) => [...c, { path: leaf.path, split, gain: cand.gain, best: bestGain }]);
    announce(`Question "is ${q(split)}?" Gain ${fmt(cand.gain, 3)} ${unit}${bestGain > 1e-9 ? `, ${Math.round((100 * cand.gain) / bestGain)}% of the best possible here` : ""}. ${leaves.length + 1} leaves.`);
  };
  const greedyStep = () => {
    const b = bestLeafSplit(data.train, tree, K, crit, maxDepth);
    if (!b) {
      setGrowing(false);
      announce(`Done: every box is pure or at depth ${maxDepth}. ${leaves.length} leaves, training accuracy ${pct(trainAcc)}.`);
      return false;
    }
    setCuts((c) => [...c, { path: b.path, split: { f: b.s.f, t: b.s.t }, gain: b.s.gain, best: b.s.gain }]);
    return true;
  };
  const growAll = () => {
    if (reduced) {
      const sp = { ...splits };
      const out = cuts.slice();
      for (;;) {
        const b = bestLeafSplit(data.train, buildTree(data.train, sp, K, crit), K, crit, maxDepth);
        if (!b) break;
        sp[b.path] = { f: b.s.f, t: b.s.t };
        out.push({ path: b.path, split: sp[b.path], gain: b.s.gain, best: b.s.gain });
      }
      setCuts(out);
    } else setGrowing((g) => !g);
  };
  useRaf(growing, (dt) => {
    acc.current += dt;
    if (acc.current > 0.32) {
      acc.current = 0;
      greedyStep();
    }
  });
  const undo = () => setCuts((c) => c.slice(0, -1));

  const last = cuts[cuts.length - 1];
  const ratio = last && last.best > 1e-9 ? last.gain / last.best : NaN;
  const tv: Record<string, number> = { leaves: leaves.length, depth, accuracy: trainAcc, testAccuracy: testAcc, gain: last?.gain ?? NaN, impurity: wImp, ratio };
  const done = useTask(task, tv[task?.on ?? "accuracy"]);
  const lSplit = useLink("split");
  const lYes = useLink("yes");
  const lNo = useLink("no");
  const lPar = useLink("parent");
  const lGain = useLink("gain");

  const onKey = (e: React.KeyboardEvent) => {
    const c = cursor ?? [0, 0];
    const m = arrowNudge(e, c);
    if (m) return setCursor(m);
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      commit();
    } else if (e.key === "c" || e.key === "C") {
      setAxis((a) => (a === 0 ? 1 : 0));
      announce(axis === 0 ? "Horizontal cuts: is y < t?" : "Vertical cuts: is x < t?");
    } else if (e.key === "u" || e.key === "U") undo();
  };

  // geometry of the candidate in the 400-box
  const candLine = (s: Split, box: TreeNode["box"]) =>
    s.f === 0 ? { x1: PX(s.t), x2: PX(s.t), y1: PY(box[3]), y2: PY(box[2]) } : { x1: PX(box[0]), x2: PX(box[1]), y1: PY(s.t), y2: PY(s.t) };
  const sideRect = (box: TreeNode["box"]) => ({ x: PX(box[0]), y: PY(box[3]), width: PX(box[1]) - PX(box[0]), height: PY(box[2]) - PY(box[3]) });
  const yesBox = cand && leaf ? (cand.f === 0 ? ([leaf.box[0], cand.t, leaf.box[2], leaf.box[3]] as Box) : ([leaf.box[0], leaf.box[1], leaf.box[2], cand.t] as Box)) : null;
  const noBox = cand && leaf ? (cand.f === 0 ? ([cand.t, leaf.box[1], leaf.box[2], leaf.box[3]] as Box) : ([leaf.box[0], leaf.box[1], cand.t, leaf.box[3]] as Box)) : null;
  const cc = (c: number[]) => c.map((v, k) => `${v} ${CLASS_NAMES[k]}`).join(", ");

  const desc =
    `Decision tree with ${leaves.length} leaves, depth ${depth}. Training accuracy ${pct(trainAcc)}${data.test.length ? `, test accuracy ${pct(testAcc)}` : ""}. ` +
    (cand && leaf && Number.isFinite(cand.gain) ? `Preview: is ${q(cand)}? in a box with ${cc(leaf.counts)}; yes side ${cc(cand.cL)}, no side ${cc(cand.cR)}, gain ${fmt(cand.gain, 3)}.` : "Move the cursor over the plane to preview a cut.");

  return (
    <Frame
      title={title}
      desc={desc}
      controls={
        <>
          <Pills label="Cut" value={axis} options={[{ v: 0, label: "│ vertical (x)" }, { v: 1, label: "─ horizontal (y)" }]} onChange={setAxis} />
          {!fixedCriterion && <Pills label="Impurity" value={crit} options={[{ v: "entropy", label: "entropy" }, { v: "gini", label: "Gini" }]} onChange={setCrit} />}
          {presets.length > 0 && <Pills label="Data" value={name} options={presets.map((v) => ({ v, label: TREE_DATA_LABELS[v] }))} onChange={(v) => { setName(v); setGrowing(false); }} />}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <Button pressed={showBest} onClick={() => setShowBest((s) => !s)}>💡 Computer’s pick</Button>
        <Button onClick={() => greedyStep()}>🤖 Best split</Button>
        <Button pressed={growing} onClick={growAll}>{growing ? "❚❚ Stop" : "🌳 Grow it all"}</Button>
        <Button onClick={undo}>↶ Undo</Button>
        <Button onClick={() => { setCuts([]); setGrowing(false); }}>↺ Reset</Button>
      </div>
      <div className="grid gap-4 md:grid-cols-2">
        <div>
          <div
            ref={plane}
            role="group"
            tabIndex={0}
            aria-label={`Plane with ${data.train.length} dots. Arrow keys move the cursor, C flips the cut direction, Enter cuts the box under the cursor, U undoes.`}
            onKeyDown={onKey}
            onFocus={() => setCursor((c) => c ?? [0, 0])}
            onPointerMove={(e) => setCursor(planeFromEvent(e, e.currentTarget))}
            onPointerDown={(e) => {
              armed.current = true;
              setCursor(planeFromEvent(e, e.currentTarget));
              e.currentTarget.setPointerCapture(e.pointerId);
            }}
            onPointerUp={() => {
              if (armed.current) commit();
              armed.current = false;
            }}
            onPointerLeave={(e) => e.pointerType === "mouse" && setCursor(null)}
            className="relative aspect-square w-full cursor-crosshair touch-none select-none overflow-hidden rounded-xl border border-line bg-surface-2 outline-offset-2"
          >
            <Heatmap grid={grid} n={50} mode={K > 2 ? "multiclass" : "binary"} strength={0.38} className="absolute inset-0 h-full w-full" />
            <svg viewBox="0 0 400 400" className="absolute inset-0 h-full w-full" aria-hidden>
              {leaves.map((l) => (
                <rect key={l.path} {...sideRect(l.box)} fill="none" stroke="var(--ink)" strokeOpacity={0.55} strokeWidth={1.5} />
              ))}
              {leaf && (
                <rect {...sideRect(leaf.box)} {...lPar.props} fill="none" stroke="var(--link-3)" strokeWidth={lPar.on ? 5 : 2.5} />
              )}
              {yesBox && Number.isFinite(cand?.gain) && <rect {...sideRect(yesBox)} {...lYes.props} fill="var(--link-2)" fillOpacity={lYes.on ? 0.3 : 0.14} />}
              {noBox && Number.isFinite(cand?.gain) && <rect {...sideRect(noBox)} {...lNo.props} fill="var(--link-4)" fillOpacity={lNo.on ? 0.3 : 0.14} />}
              {data.test.map((p, i) => (
                <circle key={`t${i}`} cx={PX(p.x)} cy={PY(p.y)} r={5} fill="none" stroke={classColor(p.label)} strokeWidth={2} />
              ))}
              {data.train.map((p, i) => (
                <circle key={i} cx={PX(p.x)} cy={PY(p.y)} r={5.5} fill={classColor(p.label)} stroke="var(--surface)" strokeWidth={1.2} />
              ))}
              {showBest && best && leaf && <line {...candLine(best, leaf.box)} stroke="var(--link-2)" strokeWidth={3} strokeDasharray="7 5" />}
              {cand && leaf && Number.isFinite(cand.gain) && (
                <g {...lSplit.props}>
                  <line {...candLine(cand, leaf.box)} stroke="var(--accent)" strokeWidth={lSplit.on ? 6 : 3.5} strokeLinecap="round" />
                </g>
              )}
              {cursor && <circle cx={PX(cursor[0])} cy={PY(cursor[1])} r={4} fill="var(--ink)" />}
            </svg>
            {cand && leaf && Number.isFinite(cand.gain) && (
              <p className="pointer-events-none absolute left-2 top-2 rounded-md border border-line bg-surface px-2 py-1 font-mono text-xs">
                is <span style={{ color: "var(--accent)" }}>{q(cand)}</span>?
              </p>
            )}
          </div>
          <div className="mt-2 rounded-lg border border-line p-2 font-mono text-xs leading-relaxed">
            {cand && leaf && Number.isFinite(cand.gain) ? (
              <>
                <div {...lPar.props} style={{ color: "var(--link-3)" }}>box: {cc(leaf.counts)} → impurity {fmt(cand.imp, 3)} {unit}</div>
                <div {...lYes.props} style={{ color: "var(--link-2)" }}>yes ({cand.nL}): {fmt(cand.impL, 3)}</div>
                <div {...lNo.props} style={{ color: "var(--link-4)" }}>no ({cand.nR}): {fmt(cand.impR, 3)}</div>
                <div {...lGain.props} style={{ color: "var(--accent)", fontWeight: lGain.on ? 700 : 400 }}>
                  gain = {fmt(cand.gain, 3)} {unit}
                  {best && best.gain > 1e-9 && <span className="text-muted"> · best here {fmt(best.gain, 3)}</span>}
                </div>
              </>
            ) : (
              <span className="text-muted">{leaf && leaf.depth >= maxDepth ? `This box is at the depth limit (${maxDepth}).` : leaf && leaf.imp < 1e-12 ? "This box is pure: nothing to gain." : "Point at a box to preview a question. Click to cut."}</span>
            )}
          </div>
        </div>
        <div>
          <TreeDiagram tree={tree} hot={leaf?.path ?? null} K={K} />
          <div className="mt-2 grid grid-cols-2 gap-2 sm:grid-cols-3">
            <Stat label="leaves" value={leaves.length} />
            <Stat label="depth" value={depth} />
            <Stat label="train acc" value={pct(trainAcc)} />
            {data.test.length > 0 && <Stat label="test acc" value={pct(testAcc)} color="var(--link-1)" />}
            <Stat label={`impurity${unit ? " (bits)" : ""}`} value={fmt(wImp, 3)} color="var(--link-3)" />
            <Stat label="last gain" value={last ? fmt(last.gain, 3) : "–"} color="var(--accent)" note={last && last.best > 1e-9 ? `${Math.round(100 * ratio)}% of best` : undefined} />
          </div>
        </div>
      </div>
    </Frame>
  );
}

/** The tree as a node-link diagram: questions at internal nodes, leaves as class-coloured bars. */
function TreeDiagram({ tree, hot, K }: { tree: TreeNode; hot: string | null; K: number }) {
  const nodes = nodesOf(tree);
  const leaves = leavesOf(tree);
  const depth = treeDepth(tree);
  const W = 360;
  const rowH = depth > 5 ? 34 : 46;
  const H = Math.max(80, (depth + 1) * rowH + 24);
  const lx = new Map<string, number>();
  const gap = W / (leaves.length + 1);
  leaves.forEach((l, i) => lx.set(l.path, gap * (i + 1)));
  const xOf = (n: TreeNode): number => {
    if (lx.has(n.path)) return lx.get(n.path)!;
    const v = (xOf(n.left!) + xOf(n.right!)) / 2;
    lx.set(n.path, v);
    return v;
  };
  const yOf = (n: TreeNode) => 18 + n.depth * rowH;
  const small = leaves.length > 10;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={`Tree diagram: ${nodes.length - leaves.length} questions, ${leaves.length} leaves, depth ${depth}`}>
      {nodes.filter((n) => n.split).map((n) =>
        [n.left!, n.right!].map((c, s) => (
          <g key={c.path}>
            <line x1={xOf(n)} y1={yOf(n)} x2={xOf(c)} y2={yOf(c)} stroke={s === 0 ? "var(--link-2)" : "var(--link-4)"} strokeWidth={1.6} strokeOpacity={0.8} />
            {!small && n.depth < 3 && (
              <text x={(xOf(n) + xOf(c)) / 2 + (s === 0 ? -6 : 6)} y={(yOf(n) + yOf(c)) / 2} fontSize={9} textAnchor={s === 0 ? "end" : "start"} fill={s === 0 ? "var(--link-2)" : "var(--link-4)"}>
                {s === 0 ? "yes" : "no"}
              </text>
            )}
          </g>
        )),
      )}
      {nodes.map((n) => {
        const x = xOf(n);
        const y = yOf(n);
        const tot = n.idx.length || 1;
        if (n.split) {
          const label = `${n.split.f === 0 ? "x" : "y"}<${fmt(n.split.t, 2)}`;
          const w = small ? 8 : label.length * 5.6 + 8;
          return (
            <g key={n.path}>
              <rect x={x - w / 2} y={y - 9} width={w} height={18} rx={5} fill="var(--surface)" stroke="var(--ink)" strokeOpacity={0.6} />
              {!small && (
                <text x={x} y={y + 3.5} fontSize={10} textAnchor="middle" fill="var(--ink)" fontFamily="var(--font-mono, monospace)">
                  {label}
                </text>
              )}
            </g>
          );
        }
        const bw = Math.min(26, gap * 0.8);
        let acc = 0;
        const win = argmax(leafProbs(n));
        return (
          <g key={n.path}>
            {n.counts.map((c, k) => {
              const w = (bw * c) / tot;
              const r = <rect key={k} x={x - bw / 2 + acc} y={y - 7} width={w} height={14} fill={classColor(k)} />;
              acc += w;
              return r;
            })}
            <rect x={x - bw / 2 - 2} y={y - 9} width={bw + 4} height={18} rx={3} fill="none" stroke={n.path === hot ? "var(--link-3)" : classColor(win)} strokeWidth={n.path === hot ? 3 : 1.2} />
            {!small && (
              <text x={x} y={y + 22} fontSize={9} textAnchor="middle" fill="var(--muted)">
                {n.idx.length}
              </text>
            )}
          </g>
        );
      })}
      {K > 0 && nodes.length === 1 && (
        <text x={W / 2} y={H - 8} fontSize={11} textAnchor="middle" fill="var(--muted)">
          one box, no questions yet
        </text>
      )}
    </svg>
  );
}

export const demo: TreeSplitterProps = { preset: "boxes", presets: ["boxes", "xor", "circle", "steps"], start: 1 };
