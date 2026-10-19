"use client";
// @visual view
// @height 720
import { useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, useRaf } from "../shared";
import { SORT_ALGOS, makeArray, meanComparisons, sortRun, type InputKind, type SortAlgo } from "@/lib/math/computation";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type SortRaceProps = {
  /** array size (4–64) */
  n?: number;
  /** starting arrangement */
  kind?: InputKind;
  /** which racers (default all four) */
  algos?: SortAlgo[];
  /** show the growth chart (comparisons vs n with n²/2 and n·log₂n guides) */
  chart?: boolean;
  /** allow changing n and the arrangement */
  editable?: boolean;
  seed?: number;
  title?: string;
  /** on: "n" = array size; "finished" = racers done; "bubble" | "insertion" | "merge" | "quick" = that racer's
   *  comparisons once it has finished (NaN before) */
  task?: TaskSpec & { on?: "n" | "finished" | SortAlgo };
};

const COLOR: Record<SortAlgo, string> = { bubble: "var(--link-2)", insertion: "var(--link-3)", merge: "var(--link-1)", quick: "var(--link-4)" };
const NAME: Record<SortAlgo, string> = { bubble: "bubble", insertion: "insertion", merge: "merge", quick: "quick" };
const KINDS: InputKind[] = ["random", "nearly", "sorted", "reversed"];
const SPEEDS = [4, 15, 60, 240];

/** Racing sorts: the same array is sorted by bubble, insertion, merge and quick sort side by side. One clock tick =
 *  one comparison for every racer, so the lane that finishes first used the fewest comparisons. Orange bars are
 *  the pair being compared. The chart plots measured comparisons (mean of 5 seeded arrays) against n²/2 and n·log₂n.
 *  Links: "n2" (2, the n²/2 guide), "nlogn" (5, the n·log₂n guide), "cmp" (accent, comparison counters). */
export function SortRace({ n: n0 = 16, kind: k0 = "random", algos = SORT_ALGOS, chart = true, editable = true, seed = 3, title = "Sorting race", task }: SortRaceProps) {
  const [n, setN] = useState(Math.max(4, Math.min(64, n0)));
  const [kind, setKind] = useState<InputKind>(k0);
  const [shuffle, setShuffle] = useState(seed);
  const reduced = useReducedMotion();
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const announce = useAnnounce();
  const lN2 = useLink("n2");
  const lNlog = useLink("nlogn");
  const lCmp = useLink("cmp");

  const input = useMemo(() => makeArray(n, kind, shuffle), [n, kind, shuffle]);
  const runs = useMemo(() => algos.map((a) => ({ a, ...sortRun(a, input) })), [algos, input]);
  const maxT = Math.max(...runs.map((r) => r.frames.length - 1));
  const ranking = [...runs].sort((x, y) => x.cmp - y.cmp);

  useRaf(playing, (dt) => {
    setT((x) => {
      const nx = Math.min(maxT, x + dt * SPEEDS[speed]);
      if (nx >= maxT) {
        setPlaying(false);
        announce(`Race over. ${ranking.map((r) => `${NAME[r.a]} ${r.cmp}`).join(", ")} comparisons.`);
      }
      return nx;
    });
  });
  const tick = Math.floor(t);
  const finished = runs.filter((r) => tick >= r.frames.length - 1).length;

  const value = !task?.on || task.on === "n" ? n : task.on === "finished" ? finished : (() => {
    const r = runs.find((x) => x.a === task.on);
    return r && tick >= r.frames.length - 1 ? r.cmp : NaN;
  })();
  const done = useTask(task, value);

  const reset = (fn?: () => void) => {
    setPlaying(false);
    setT(0);
    fn?.();
  };

  // ---------- lanes
  const W = 400;
  const laneH = 64;
  const lanes = runs.map((r, li) => {
    const f = r.frames[Math.min(tick, r.frames.length - 1)];
    const fin = tick >= r.frames.length - 1;
    const bw = (W - 20) / n;
    const y0 = li * (laneH + 22) + 18;
    const place = ranking.findIndex((x) => x.a === r.a) + 1;
    return (
      <g key={r.a}>
        <text x={10} y={y0 - 5} fontSize={14} fill={COLOR[r.a]}>
          {NAME[r.a]} sort
        </text>
        <text x={W - 10} y={y0 - 5} fontSize={14} textAnchor="end" fill={lCmp.on ? "var(--accent)" : "var(--ink)"} className="font-mono" {...lCmp.props}>
          {f.cmp} comparison{f.cmp === 1 ? "" : "s"}{fin ? ` ✓ ${["", "1st", "2nd", "3rd", "4th"][place]}` : ""}
        </text>
        {f.a.map((v, i) => {
          const h = (v / n) * (laneH - 4);
          const hot = f.hi && (f.hi[0] === i || f.hi[1] === i);
          return <rect key={i} x={10 + i * bw + bw * 0.1} y={y0 + laneH - h} width={Math.max(1, bw * 0.8)} height={h} fill={hot ? "var(--accent)" : fin ? COLOR[r.a] : "var(--muted)"} />;
        })}
        <line x1={10} x2={W - 10} y1={y0 + laneH + 0.5} y2={y0 + laneH + 0.5} stroke="var(--line)" />
      </g>
    );
  });
  const H = runs.length * (laneH + 22) + 6;

  // ---------- growth chart
  const pts = useMemo(() => {
    const ns = Array.from({ length: 16 }, (_, i) => 4 * (i + 1));
    return { ns, data: algos.map((a) => ({ a, ys: ns.map((m) => meanComparisons(a, m, kind, 5, seed)) })) };
  }, [algos, kind, seed]);
  const CX0 = 44,
    CX1 = 390,
    CY0 = 190,
    CY1 = 16;
  const yMax = 64 * 63 * 0.5 + 40;
  const cx = (m: number) => CX0 + ((m - 4) / 60) * (CX1 - CX0);
  const cy = (v: number) => CY0 - (Math.min(v, yMax) / yMax) * (CY0 - CY1);
  const curve = (f: (m: number) => number) =>
    Array.from({ length: 61 }, (_, i) => 4 + i).map((m, i) => `${i ? "L" : "M"}${cx(m).toFixed(1)},${cy(f(m)).toFixed(1)}`).join("");

  return (
    <Frame
      title={title}
      desc={`${n} items, ${kind} order. ${runs.map((r) => `${NAME[r.a]} sort: ${r.frames[Math.min(tick, r.frames.length - 1)].cmp} of ${r.cmp} comparisons`).join("; ")}.`}
      controls={
        <>
          <div className="flex flex-wrap gap-2">
            <PlayButton
              playing={playing}
              onToggle={() => {
                if (reduced) return setT(maxT); // no animation: jump to the finish line
                if (t >= maxT) setT(0);
                setPlaying(!playing);
              }}
            />
            <Button onClick={() => setT((x) => Math.min(maxT, Math.floor(x) + 1))}>+1 comparison</Button>
            <Button
              onClick={() => {
                setPlaying(false);
                setT(maxT);
                announce(`Finished. ${ranking.map((r) => `${NAME[r.a]} ${r.cmp}`).join(", ")} comparisons.`);
              }}
            >
              ⏭ finish
            </Button>
            <Button onClick={() => reset()}>↺ restart</Button>
          </div>
          <Slider label="speed" value={speed} min={0} max={3} onChange={setSpeed} format={(v) => `${SPEEDS[v]}/s`} />
          {editable && (
            <>
              <Slider label="n" value={n} min={4} max={64} step={1} onChange={(v) => reset(() => setN(v))} />
              <div className="flex flex-wrap gap-2" role="group" aria-label="starting order">
                {KINDS.map((k) => (
                  <Button key={k} pressed={kind === k} onClick={() => reset(() => setKind(k))}>
                    {k === "nearly" ? "nearly sorted" : k}
                  </Button>
                ))}
                {(kind === "random" || kind === "nearly") && <Button onClick={() => reset(() => setShuffle((s) => s + 1))}>🔀 new shuffle</Button>}
              </div>
            </>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full">
        {lanes}
      </svg>
      {chart && (
        <svg viewBox="0 0 400 228" className="mt-2 w-full" aria-label="Comparisons against n">
          <line x1={CX0} x2={CX1} y1={CY0} y2={CY0} stroke="var(--line)" />
          <line x1={CX0} x2={CX0} y1={CY0} y2={CY1} stroke="var(--line)" />
          {[0, 500, 1000, 1500, 2000].map((v) => (
            <text key={v} x={CX0 - 4} y={cy(v) + 4} fontSize={13} textAnchor="end" fill="var(--muted)" className="font-mono">
              {v}
            </text>
          ))}
          {[4, 16, 32, 48, 64].map((m) => (
            <text key={m} x={cx(m)} y={CY0 + 14} fontSize={13} textAnchor="middle" fill="var(--muted)" className="font-mono">
              {m}
            </text>
          ))}
          <text x={CX1} y={CY0 + 30} fontSize={13} textAnchor="end" fill="var(--muted)">
            n (items) — mean comparisons, {kind}
          </text>
          <line x1={cx(n)} x2={cx(n)} y1={CY0} y2={CY1} stroke="var(--accent)" strokeDasharray="2 3" />
          <g {...lN2.props}>
            <path d={curve((m) => (m * (m - 1)) / 2)} fill="none" stroke="var(--link-2)" strokeWidth={lN2.on ? 3.5 : 1.5} strokeDasharray="6 4" />
            <text x={cx(58)} y={cy((58 * 57) / 2) - 6} fontSize={14} fill="var(--link-2)" textAnchor="end">
              n²/2
            </text>
          </g>
          <g {...lNlog.props}>
            <path d={curve((m) => m * Math.log2(m))} fill="none" stroke="var(--link-5)" strokeWidth={lNlog.on ? 3.5 : 1.5} strokeDasharray="6 4" />
            <text x={cx(64) - 2} y={cy(384) - 8} fontSize={14} fill="var(--link-5)" textAnchor="end">
              n·log₂n
            </text>
          </g>
          {pts.data.map(({ a, ys }) => (
            <g key={a}>
              <path d={ys.map((v, i) => `${i ? "L" : "M"}${cx(pts.ns[i])},${cy(v)}`).join("")} fill="none" stroke={COLOR[a]} strokeWidth={1.5} />
              {ys.map((v, i) => (
                <circle key={i} cx={cx(pts.ns[i])} cy={cy(v)} r={2.2} fill={COLOR[a]} />
              ))}
            </g>
          ))}
          {pts.data.map(({ a }, i) => (
            <text key={a} x={CX0 + 8} y={CY1 + 6 + i * 16} fontSize={13.5} fill={COLOR[a]}>
              ● {NAME[a]}
            </text>
          ))}
        </svg>
      )}
    </Frame>
  );
}

export const demo: SortRaceProps = { n: 16 };
