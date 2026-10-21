"use client";
// @visual view
// @height 900
import { useMemo, useState } from "react";
import { Frame, Slider, Button, fmt } from "../../shared";
import { Mascot } from "../../Mascot";
import { useLink } from "@/components/lesson/LessonContext";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { knnAccuracy, knnPredict, makeBlobs, makeRng, permutation, splitIdx, type P2 } from "@/lib/ml/foundations";
import { Stat, lin, pct } from "./parts";

export type SplitShuffleProps = {
  /** Number of examples (default 60). */
  n?: number;
  /** Starting k for the k-nearest-neighbour model (default 1: a pure memoriser). */
  k?: number;
  /** Start with the leak switched on (default false). */
  leak?: boolean;
  /** Start with the deck already shuffled and dealt (default false). */
  dealt?: boolean;
  /** Show the scatter plot with the model's coloured regions (default true). */
  scatter?: boolean;
  title?: string;
  /**
   * on: "val" (validation accuracy, 0–1), "test" (test accuracy, 0–1; counts only once the envelope is open),
   * "gap" (test accuracy − brand-new-data accuracy: how much the score is lying), "k".
   */
  task?: TaskSpec & { on?: "val" | "test" | "gap" | "k" };
};

const SEED = 11;
const COLS = 12;
type Bin = "train" | "val" | "test";
const BIN_C: Record<Bin, string> = { train: "var(--link-1)", val: "var(--link-2)", test: "var(--accent)" };

/**
 * SplitShuffle — shuffle a deck of example cards and deal them into Train (60%), Validation (20%) and a sealed Test
 * envelope (20%). A k-nearest-neighbour model learns from the training cards; validation picks k; the test envelope
 * is opened once at the end. Break it: the "Leak" switch copies the test cards into the training pile, and the
 * test score jumps to near-perfect while the score on brand-new data (400 fresh examples from the same source) does
 * not move: a fake great score. Scatter: two overlapping classes (circles / triangles) over the model's coloured
 * regions. Links: "train" (1 blue), "val" (2 green), "test" (5 accent), "leak" (4 pink, the leaked cards).
 */
export function SplitShuffle({ n = 60, k: k0 = 1, leak: leak0 = false, dealt: dealt0 = false, scatter = true, title = "Shuffle, deal, and keep the test sealed", task }: SplitShuffleProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const data = useMemo(() => makeBlobs(makeRng(SEED), n), [n]);
  const fresh = useMemo(() => makeBlobs(makeRng(SEED + 1000), 400), []);
  const [shuffle, setShuffle] = useState(dealt0 ? 1 : 0); // 0 = unshuffled deck
  const [k, setK] = useState(k0);
  const [leak, setLeak] = useState(leak0);
  const [opened, setOpened] = useState(false);
  const [shipped, setShipped] = useState(false);
  const [peeks, setPeeks] = useState(0);

  const order = useMemo(() => (shuffle ? permutation(n, makeRng(SEED * 7 + shuffle)) : Array.from({ length: n }, (_, i) => i)), [n, shuffle]);
  const split = useMemo(() => splitIdx(order, 0.6, 0.2), [order]);
  const binOf = useMemo(() => {
    const b: Bin[] = new Array(n);
    split.train.forEach((i) => (b[i] = "train"));
    split.val.forEach((i) => (b[i] = "val"));
    split.test.forEach((i) => (b[i] = "test"));
    return b;
  }, [split, n]);
  const dealt = shuffle > 0;

  const pick = (ix: number[]) => [ix.map((i) => data.pts[i]), ix.map((i) => data.lab[i])] as [P2[], number[]];
  const trainIx = leak ? [...split.train, ...split.test] : split.train;
  const [TX, TY] = pick(trainIx);
  const [VX, VY] = pick(split.val);
  const [SX, SY] = pick(split.test);
  const acc = useMemo(
    () => ({
      train: knnAccuracy(TX, TY, pick(split.train)[0], pick(split.train)[1], k),
      val: knnAccuracy(TX, TY, VX, VY, k),
      test: knnAccuracy(TX, TY, SX, SY, k),
      fresh: knnAccuracy(TX, TY, fresh.pts, fresh.lab, k),
    }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [split, leak, k, fresh],
  );
  const gap = acc.test - acc.fresh;
  const tv = task?.on === "val" ? acc.val : task?.on === "test" ? (opened ? acc.test : NaN) : task?.on === "gap" ? (opened && shipped ? gap : NaN) : k;
  const done = useTask(task, tv);

  const lTrain = useLink("train");
  const lVal = useLink("val");
  const lTest = useLink("test");
  const lLeak = useLink("leak");

  const changeK = (v: number) => {
    setK(v);
    if (opened) setPeeks((p) => p + 1);
  };
  const dot =
    leak && opened && shipped && gap > 0.08
      ? { pose: "oops" as const, say: `Test said ${pct(acc.test)}, real life says ${pct(acc.fresh)}. The test cards were in the homework!` }
      : opened && peeks > 0
        ? { pose: "think" as const, say: "You tuned k after opening the envelope: the test score is now a little bit fibbing." }
        : !dealt
          ? { pose: "point" as const, say: "Press Shuffle & deal to split the deck." }
          : !opened
            ? { pose: "idle" as const, say: "Pick k using the validation score. Keep the envelope shut!" }
            : { pose: "cheer" as const, say: `Honest test score: ${pct(acc.test)}.` };

  // deck geometry
  const W = 360;
  const cw = 24;
  const ch = 30;
  const homeX = (pos: number) => 12 + (pos % COLS) * 28;
  const homeY = (pos: number) => 28 + Math.floor(pos / COLS) * 36;
  const binX: Record<Bin, number> = { train: 6, val: 210, test: 290 };
  const binCols: Record<Bin, number> = { train: 7, val: 2, test: 2 };
  const deckH = 28 + Math.ceil(n / COLS) * 36 + 6;
  const binsH = 30 + Math.ceil(split.train.length / binCols.train) * 22 + 10;
  const H = dealt ? Math.max(binsH, 30 + Math.ceil(split.val.length / 2) * 22 + 10) : deckH;
  const place = (i: number): [number, number] => {
    if (!dealt) return [homeX(i), homeY(i)];
    const b = binOf[i];
    const list = split[b];
    const j = list.indexOf(i);
    const c = binCols[b];
    return [binX[b] + (j % c) * 28, 30 + Math.floor(j / c) * 22];
  };

  const sx = lin(-1.5, 1.5, 6, W - 6);
  const sy = lin(-1.2, 1.2, 214, 6);
  const regions = useMemo(() => {
    const out: { x: number; y: number; c: number }[] = [];
    for (let gx = 0; gx < 30; gx++)
      for (let gy = 0; gy < 20; gy++) {
        const x = -1.5 + (gx + 0.5) * 0.1;
        const y = -1.2 + (gy + 0.5) * 0.12;
        out.push({ x, y, c: knnPredict(TX, TY, [x, y], k) });
      }
    return out;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [split, leak, k]);

  const desc = `${dealt ? `Dealt ${split.train.length} training, ${split.val.length} validation and ${split.test.length} test cards.` : "Deck not dealt yet."} k = ${k}. Training accuracy ${pct(acc.train)}, validation ${pct(acc.val)}${opened ? `, test ${pct(acc.test)}` : ", test sealed"}${shipped ? `, brand-new data ${pct(acc.fresh)}` : ""}.${leak ? " Leak is on: test cards were copied into training." : ""}`;

  return (
    <Frame
      title={title}
      desc={desc}
      controls={
        <>
          <Button
            onClick={() => {
              setShuffle((s) => s + 1);
              setOpened(false);
              setShipped(false);
              setPeeks(0);
              announce("Shuffled and dealt: 60% train, 20% validation, 20% test.");
            }}
          >
            {dealt ? "↻ Reshuffle" : "Shuffle & deal"}
          </Button>
          <Slider label="k neighbours" value={k} min={1} max={15} step={2} onChange={changeK} />
          <Button
            pressed={leak}
            onClick={() => {
              setLeak(!leak);
              announce(!leak ? "Leak on: the test cards are now also in the training pile." : "Leak off.");
            }}
          >
            {leak ? "Leak: ON" : "Leak test into training"}
          </Button>
          <Button
            pressed={opened}
            onClick={() => {
              if (!dealt) return;
              setOpened(true);
              announce(`Test envelope opened: ${pct(acc.test)}.`);
            }}
          >
            {opened ? "Envelope open" : "Open the test envelope"}
          </Button>
          <Button
            pressed={shipped}
            onClick={() => {
              if (!opened) return;
              setShipped(true);
              announce(`On brand-new data the model scores ${pct(acc.fresh)}.`);
            }}
          >
            Ship it: try brand-new data
          </Button>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={dealt ? "Cards dealt into train, validation and test piles" : "An unshuffled deck of example cards"} style={{ transition: reduced ? undefined : "height .5s" }}>
        {dealt && (
          <g fontSize={12} fontWeight={600}>
            <text x={binX.train} y={18} fill={BIN_C.train} {...lTrain.props}>
              Train {split.train.length}
            </text>
            <text x={binX.val} y={18} fill={BIN_C.val} {...lVal.props}>
              Validate {split.val.length}
            </text>
            <text x={binX.test} y={18} fill={BIN_C.test} {...lTest.props}>
              Test {split.test.length}
            </text>
            {!opened && <rect x={binX.test - 4} y={24} width={64} height={Math.ceil(split.test.length / 2) * 22 + 6} rx={6} fill="var(--surface)" stroke="var(--accent)" strokeDasharray="4 3" opacity={0.92} />}
            {!opened && (
              <text x={binX.test + 28} y={24 + (Math.ceil(split.test.length / 2) * 22) / 2 + 8} textAnchor="middle" fontSize={11} fill="var(--accent)">
                sealed
              </text>
            )}
          </g>
        )}
        {data.pts.map((_, i) => {
          const [x, y] = place(i);
          const b = binOf[i];
          const color = dealt ? BIN_C[b] : "var(--muted)";
          const hidden = dealt && b === "test" && !opened;
          const leaked = dealt && leak && b === "test";
          const on = (b === "train" && lTrain.on) || (b === "val" && lVal.on) || (b === "test" && lTest.on) || (leaked && lLeak.on);
          return (
            <g key={i} style={{ transform: `translate(${x}px, ${y}px)`, transition: reduced ? undefined : `transform .7s cubic-bezier(.3,1.3,.5,1) ${(i % 20) * 0.02}s` }} opacity={hidden ? 0.25 : 1}>
              <rect width={cw} height={dealt ? 18 : ch} rx={4} fill="var(--surface)" stroke={leaked ? "var(--link-4)" : color} strokeWidth={on ? 3 : 1.5} strokeDasharray={leaked ? "3 2" : undefined} />
              {data.lab[i] ? (
                <path d={`M${cw / 2},${dealt ? 4 : 9} l5,${dealt ? 10 : 11} h-10z`} fill="var(--ink)" />
              ) : (
                <circle cx={cw / 2} cy={dealt ? 9 : 15} r={dealt ? 4.5 : 6} fill="none" stroke="var(--ink)" strokeWidth={2} />
              )}
            </g>
          );
        })}
      </svg>
      <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Stat label="train" value={dealt ? pct(acc.train) : "—"} color={BIN_C.train} note={k === 1 ? "memorised" : undefined} />
        <Stat label="validation" value={dealt ? pct(acc.val) : "—"} color={BIN_C.val} note="use it to pick k" />
        <Stat label="test" value={opened ? pct(acc.test) : "sealed"} color={BIN_C.test} note={leak && opened ? "leaky!" : peeks ? `peeked ${peeks}×` : "open once"} />
        <Stat label="brand-new data" value={shipped ? pct(acc.fresh) : "?"} color="var(--ink)" note="the truth" />
      </div>
      <div className="mt-2 flex items-end gap-2">
        <Mascot pose={dot.pose} say={dot.say} size={48} />
      </div>
      {scatter && (
        <svg viewBox={`0 0 ${W} 220`} className="mt-3 w-full" role="img" aria-label={`Scatter of the two classes with the ${k}-nearest-neighbour model's regions`}>
          {dealt && regions.map((g, i) => (
            <rect key={i} x={sx(g.x - 0.05)} y={sy(g.y + 0.06)} width={sx(0.1) - sx(0) + 0.5} height={sy(0) - sy(0.12) + 0.5} fill={g.c ? "var(--link-3)" : "var(--link-1)"} opacity={0.16} />
          ))}
          {dealt &&
            data.pts.map((p, i) => {
              const b = binOf[i];
              if (b === "test" && !opened && !leak) return null;
              const color = b === "test" && leak ? "var(--link-4)" : BIN_C[b];
              return data.lab[i] ? (
                <path key={i} d={`M${sx(p[0])},${sy(p[1]) - 5} l5,9 h-10z`} fill={color} />
              ) : (
                <circle key={i} cx={sx(p[0])} cy={sy(p[1])} r={4.5} fill="none" stroke={color} strokeWidth={2} />
              );
            })}
          {!dealt && <text x={W / 2} y={110} textAnchor="middle" fill="var(--muted)" fontSize={13}>Deal the cards to train the model</text>}
          <text x={8} y={16} fontSize={11} fill="var(--muted)">
            ○ class A · △ class B · shaded: the model&apos;s guess (k = {k})
          </text>
        </svg>
      )}
      {leak && <p className="mt-1 text-xs" style={{ color: "var(--link-4)" }}>Pink dashed cards: test examples that leaked into training ({fmt(split.test.length, 0)} copies).</p>}
    </Frame>
  );
}

export const demo: SplitShuffleProps = { k: 1 };
