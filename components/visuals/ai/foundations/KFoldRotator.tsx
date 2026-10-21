"use client";
// @visual view
// @height 900
import { useMemo, useState } from "react";
import { Frame, Slider, Button, PlayButton, useRaf, fmt } from "../../shared";
import { useLink } from "@/components/lesson/LessonContext";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { cvPoly, foldAssign, grid, makeRng, mean, mseOf, permutation, polyEval, polyFit, sampleData, wave } from "@/lib/ml/foundations";
import { Axes, Legend, Stat, clamp, lin, logScale, pts } from "./parts";

export type KFoldRotatorProps = {
  /** Number of data points (default 20). */
  n?: number;
  /** Number of folds k (2–n; n = leave-one-out). Default 5. */
  k?: number;
  /** Polynomial degree of the model (0–9). Default 3. */
  degree?: number;
  /** Show the "score vs degree" chart comparing one split with k-fold CV (default true). */
  chooser?: boolean;
  title?: string;
  /** on: "degree", "k", "rounds" (folds completed in the current rotation), "cv" (mean CV error once all rounds are done). */
  task?: TaskSpec & { on?: "degree" | "k" | "rounds" | "cv" };
};

const SEED = 21;
const NOISE = 0.3;
const MAXD = 9;

/**
 * KFoldRotator — k-fold cross-validation as a rotating duty roster. The data strip is cut into k folds; each round one
 * fold sits out as the validation set (orange) while a degree-d polynomial learns from the rest (blue), then the round's
 * validation error is posted as a bar. Play rotates through all k rounds; the CV score is the mean bar (± spread).
 * The chooser chart compares picking the degree by ONE random 80/20 split (jumpy, depends on luck) with picking by
 * k-fold CV (steadier). Links: "train" (1 blue), "val" (5 accent), "cv" (2 green, the mean CV score), "single" (4 pink).
 */
export function KFoldRotator({ n = 20, k: k0 = 5, degree: d0 = 3, chooser = true, title = "Everybody takes a turn as the test", task }: KFoldRotatorProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [k, setKRaw] = useState(k0);
  const [degree, setDegree] = useState(d0);
  const [shuf, setShuf] = useState(1);
  const [round, setRound] = useState(reduced ? k0 - 1 : 0);
  const [doneRounds, setDoneRounds] = useState(reduced ? k0 : 1);
  const [playing, setPlaying] = useState(false);
  const [acc, setAcc] = useState(0);

  const data = useMemo(() => sampleData(makeRng(SEED), n, NOISE), [n]);
  const order = useMemo(() => permutation(n, makeRng(SEED + shuf * 31)), [n, shuf]);
  const fold = useMemo(() => foldAssign(n, k, order), [n, k, order]);
  const cv = useMemo(() => cvPoly(data.x, data.y, degree, fold, k), [data, degree, fold, k]);
  const kk = cv.scores.length;
  const all = doneRounds >= kk;

  const setK = (v: number) => {
    setKRaw(v);
    setRound(0);
    setDoneRounds(1);
  };
  const step = () => {
    const next = (round + 1) % kk;
    const nd = Math.min(kk, doneRounds + 1);
    setRound(next);
    setDoneRounds(nd);
    if (nd === kk && doneRounds < kk) announce(`All ${kk} rounds done: cross-validation error ${fmt(cv.mean, 3)}.`);
    return nd;
  };
  useRaf(playing, (dt) => {
    const a = acc + dt;
    if (a > 0.9) {
      setAcc(0);
      if (step() >= kk) setPlaying(false);
    } else setAcc(a);
  });

  // fit of the current round
  const tx: number[] = [], ty: number[] = [], vx: number[] = [], vy: number[] = [];
  data.x.forEach((x, i) => (fold[i] === round ? (vx.push(x), vy.push(data.y[i])) : (tx.push(x), ty.push(data.y[i]))));
  const c = polyFit(tx, ty, degree);
  const gx = grid(121);
  const fit = gx.map((x) => polyEval(c, x));

  // chooser: single split vs CV over degrees
  const chooserData = useMemo(() => {
    const single: number[] = [];
    const cvm: number[] = [];
    const sOrder = permutation(n, makeRng(SEED + shuf * 31 + 5));
    const cut = Math.round(n * 0.8);
    const trI = sOrder.slice(0, cut);
    const vaI = sOrder.slice(cut);
    for (let d = 0; d <= MAXD; d++) {
      const cc = polyFit(trI.map((i) => data.x[i]), trI.map((i) => data.y[i]), d);
      single.push(mseOf(vaI.map((i) => polyEval(cc, data.x[i])), vaI.map((i) => data.y[i])));
      cvm.push(cvPoly(data.x, data.y, d, fold, k).mean);
    }
    return { single, cv: cvm };
  }, [data, n, shuf, fold, k]);
  const best = (arr: number[]) => arr.indexOf(Math.min(...arr));

  const tv = task?.on === "degree" ? degree : task?.on === "k" ? k : task?.on === "rounds" ? doneRounds : all ? cv.mean : NaN;
  const done = useTask(task, tv);
  const lTrain = useLink("train");
  const lVal = useLink("val");
  const lCv = useLink("cv");
  const lSingle = useLink("single");

  const W = 360;
  // roster strip
  const cell = (W - 36) / n;
  const rowH = kk > 10 ? 9 : 16;
  const rosterH = kk * (rowH + 3) + 18;
  // scatter
  const sx = lin(-1, 1, 30, W - 8);
  const sy = lin(-2, 2, 200, 8);
  // bars
  const bMax = Math.max(0.3, ...cv.scores) * 1.1;
  const bx = (i: number) => 34 + (i * (W - 44)) / kk;
  const bw = Math.max(2, (W - 44) / kk - 3);
  const by = lin(0, bMax, 120, 12);
  const shown = cv.scores.map((s, i) => (i < doneRounds || all ? s : NaN));
  const partialMean = mean(shown.filter(Number.isFinite));

  const desc = `${k}-fold cross-validation of a degree ${degree} polynomial on ${n} points. Round ${round + 1} of ${kk}: validation error ${fmt(cv.scores[round] ?? NaN, 3)}. ${all ? `Mean CV error ${fmt(cv.mean, 3)} ± ${fmt(cv.sd, 3)}.` : `${doneRounds} rounds done.`}`;

  return (
    <Frame
      title={title}
      desc={desc}
      controls={
        <>
          <PlayButton
            playing={playing}
            onToggle={() => {
              if (!playing && all) {
                setRound(0);
                setDoneRounds(1);
              }
              setPlaying(!playing);
            }}
          />
          <Button onClick={step}>Next round →</Button>
          <Button
            onClick={() => {
              setShuf((s) => s + 1);
              setRound(0);
              setDoneRounds(1);
            }}
          >
            Reshuffle folds
          </Button>
          <Slider label="folds k" value={k} min={2} max={n} step={1} onChange={setK} format={(v) => (v === n ? `${v} (LOO)` : String(v))} />
          <Slider label="degree" value={degree} min={0} max={MAXD} step={1} onChange={setDegree} color="var(--link-1)" />
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox={`0 0 ${W} ${rosterH}`} className="w-full" role="img" aria-label={`Fold roster: ${kk} rounds, round ${round + 1} highlighted`}>
        <text x={4} y={11} fontSize={11} fill="var(--muted)">
          each row is one round · <tspan fill="var(--accent)">■ validation</tspan> · <tspan fill="var(--link-1)">■ training</tspan>
        </text>
        {Array.from({ length: kk }, (_, r) => (
          <g key={r} transform={`translate(0 ${18 + r * (rowH + 3)})`} opacity={r === round ? 1 : r < doneRounds || all ? 0.55 : 0.25}>
            <text x={4} y={rowH - 3} fontSize={rowH > 10 ? 10 : 7} fill={r === round ? "var(--ink)" : "var(--muted)"}>
              {r + 1}
            </text>
            {order.map((idx, pos) => (
              <rect
                key={idx}
                x={30 + pos * cell}
                y={0}
                width={cell - 1.5}
                height={rowH}
                rx={2}
                fill={fold[idx] === r ? "var(--accent)" : "var(--link-1)"}
                opacity={fold[idx] === r ? 1 : 0.45}
                stroke={r === round ? "var(--ink)" : "none"}
                strokeWidth={0.6}
              />
            ))}
          </g>
        ))}
      </svg>
      <svg viewBox={`0 0 ${W} 216`} className="mt-2 w-full" role="img" aria-label={`Round ${round + 1}: polynomial fitted to the blue training points, tested on the orange ones`}>
        <Axes sx={sx} sy={sy} xTicks={[-1, 0, 1]} yTicks={[-2, 0, 2]} />
        <polyline points={pts(gx, gx.map(wave), sx, sy)} fill="none" stroke="var(--muted)" strokeDasharray="3 4" />
        <polyline points={pts(gx, fit.map((v) => (Math.abs(v) < 2.2 ? v : NaN)), sx, sy)} fill="none" stroke="var(--link-1)" strokeWidth={lTrain.on ? 4.5 : 2.5} {...lTrain.props} />
        {vx.map((x, i) => (
          <line key={`r${i}`} x1={sx(x)} x2={sx(x)} y1={sy(vy[i])} y2={sy(clamp(polyEval(c, x), -2, 2))} stroke="var(--accent)" strokeWidth={1.5} strokeDasharray="2 2" />
        ))}
        {tx.map((x, i) => (
          <circle key={`t${i}`} cx={sx(x)} cy={sy(ty[i])} r={4} fill="var(--link-1)" />
        ))}
        {vx.map((x, i) => (
          <circle key={`v${i}`} cx={sx(x)} cy={sy(vy[i])} r={lVal.on ? 7 : 5.5} fill="var(--surface)" stroke="var(--accent)" strokeWidth={2.5} {...lVal.props} />
        ))}
        <text x={W - 8} y={20} textAnchor="end" fontSize={11} fill="var(--muted)">
          round {round + 1}/{kk}: error {fmt(cv.scores[round] ?? NaN, 3)}
        </text>
      </svg>
      <svg viewBox={`0 0 ${W} 140`} className="mt-2 w-full" role="img" aria-label={`Validation error per round; mean ${fmt(partialMean, 3)}`}>
        <Axes sx={lin(0, 1, 34, W - 10)} sy={by} xTicks={[0, 1]} yTicks={[0, Math.round(bMax * 10) / 20, Math.round(bMax * 10) / 10]} fmtX={() => ""} />
        {shown.map((s, i) =>
          Number.isFinite(s) ? (
            <rect key={i} x={bx(i) + 1} y={by(Math.min(s, bMax))} width={bw} height={by(0) - by(Math.min(s, bMax))} fill={i === round ? "var(--accent)" : "var(--link-1)"} opacity={i === round ? 1 : 0.7} />
          ) : null,
        )}
        {Number.isFinite(partialMean) && (
          <g {...lCv.props}>
            <line x1={34} x2={W - 10} y1={by(partialMean)} y2={by(partialMean)} stroke="var(--link-2)" strokeWidth={lCv.on ? 4 : 2} />
            <text x={W - 12} y={by(partialMean) - 4} textAnchor="end" fontSize={11} fill="var(--link-2)">
              {all ? "CV score" : "running mean"} {fmt(partialMean, 3)}
            </text>
          </g>
        )}
      </svg>
      <div className="mt-2 grid grid-cols-3 gap-2">
        <Stat label="rounds" value={`${Math.min(doneRounds, kk)}/${kk}`} />
        <Stat label="CV error" value={all ? fmt(cv.mean, 3) : "…"} color="var(--link-2)" />
        <Stat label="spread ±" value={all ? fmt(cv.sd, 3) : "…"} />
      </div>
      {chooser && <Chooser single={chooserData.single} cv={chooserData.cv} degree={degree} bestS={best(chooserData.single)} bestC={best(chooserData.cv)} lCv={lCv} lSingle={lSingle} />}
    </Frame>
  );
}

function Chooser({ single, cv, degree, bestS, bestC, lCv, lSingle }: { single: number[]; cv: number[]; degree: number; bestS: number; bestC: number; lCv: ReturnType<typeof useLink>; lSingle: ReturnType<typeof useLink> }) {
  const W = 360;
  const H = 180;
  const ds = Array.from({ length: MAXD + 1 }, (_, i) => i);
  const sx = lin(0, MAXD, 34, W - 10);
  const sy = logScale(0.03, 10, H - 34, 10);
  return (
    <div className="mt-3">
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={`Error against degree: one split picks degree ${bestS}, cross-validation picks degree ${bestC}`}>
        <Axes sx={sx} sy={sy} xTicks={ds} yTicks={[0.03, 0.1, 1, 10]} yLog xLabel="polynomial degree" yLabel="validation error (log)" />
        <line x1={sx(degree)} x2={sx(degree)} y1={sy(0.03)} y2={sy(10)} stroke="var(--link-1)" strokeOpacity={0.5} />
        <polyline points={pts(ds, single, sx, sy)} fill="none" stroke="var(--link-4)" strokeWidth={lSingle.on ? 4 : 2} strokeDasharray="5 3" {...lSingle.props} />
        <polyline points={pts(ds, cv, sx, sy)} fill="none" stroke="var(--link-2)" strokeWidth={lCv.on ? 4.5 : 2.5} {...lCv.props} />
        <circle cx={sx(bestS)} cy={sy(single[bestS])} r={6} fill="none" stroke="var(--link-4)" strokeWidth={2} />
        <circle cx={sx(bestC)} cy={sy(cv[bestC])} r={6} fill="var(--link-2)" />
      </svg>
      <Legend
        items={[
          { label: `one 80/20 split → picks degree ${bestS}`, color: "var(--link-4)", dash: true },
          { label: `k-fold CV → picks degree ${bestC}`, color: "var(--link-2)" },
        ]}
      />
    </div>
  );
}

export const demo: KFoldRotatorProps = { k: 5, degree: 3 };
