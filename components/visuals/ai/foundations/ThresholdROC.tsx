"use client";
// @visual view
// @height 980
import { useMemo, useRef, useState } from "react";
import { Frame, Slider, Button, fmt } from "../../shared";
import { Mascot } from "../../Mascot";
import { useLink } from "@/components/lesson/LessonContext";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useAnnounce } from "@/components/ui/Providers";
import { aucRank, averagePrecision, confusion, makeRng, makeScores, prCurve, rates, rocCurve } from "@/lib/ml/foundations";
import { Axes, clamp, lin, pct, sliderKeys, svgPoint } from "./parts";

export type ThresholdROCProps = {
  /** Starting threshold (score units, default 1). */
  threshold?: number;
  /** How far apart the two classes' scores are (0–3, default 1.5). */
  separation?: number;
  /** Fraction of positives, 0.02–0.5 (default 0.3). */
  prevalence?: number;
  /** Show the separation / prevalence sliders (default true). */
  knobs?: boolean;
  /** Words for the classes (default spam / not spam). */
  positive?: string;
  negative?: string;
  title?: string;
  /** on: "t" (threshold), "recall", "precision", "fpr", "accuracy", "f1", "auc". */
  task?: TaskSpec & { on?: "t" | "recall" | "precision" | "fpr" | "accuracy" | "f1" | "auc" };
};

const N = 200;
const LO = -3.5;
const HI = 5.5;
const BIN = 0.25;

/**
 * ThresholdROC — one threshold, four views. Each dot is an example with a model score (pink triangles = positives,
 * blue circles = negatives); dots at or right of the draggable threshold are flagged (filled). The confusion matrix,
 * the ROC curve (TPR vs FPR) and the precision–recall curve all move together, with the current threshold marked on
 * both curves. Sliders change class separation (a better or worse model) and prevalence (rare or common positives):
 * ROC ignores prevalence, PR does not. "Always say no" shows the accuracy trap. Links: "t" (5 accent, threshold and
 * curve markers), "tpr" (2 green, recall/TPR), "fpr" (3 yellow, false-positive rate), "precision" (4 pink).
 */
export function ThresholdROC({ threshold = 1, separation = 1.5, prevalence = 0.3, knobs = true, positive = "spam", negative = "not spam", title = "One threshold, four views", task }: ThresholdROCProps) {
  const announce = useAnnounce();
  const [t, setT] = useState(threshold);
  const [sep, setSep] = useState(separation);
  const [prev, setPrev] = useState(prevalence);
  const [seed, setSeed] = useState(3);
  const data = useMemo(() => {
    const nPos = Math.max(1, Math.round(N * prev));
    return makeScores(makeRng(seed), nPos, N - nPos, sep);
  }, [seed, sep, prev]);
  const curves = useMemo(
    () => ({ roc: rocCurve(data.scores, data.labels), pr: prCurve(data.scores, data.labels), auc: aucRank(data.scores, data.labels), ap: averagePrecision(data.scores, data.labels) }),
    [data],
  );
  const cm = confusion(data.scores, data.labels, t);
  const r = rates(cm);
  const tv = task?.on === "t" ? t : task?.on === "auc" ? curves.auc : task?.on ? (r as Record<string, number>)[task.on === "recall" ? "recall" : task.on] : t;
  const done = useTask(task, tv);
  const lT = useLink("t");
  const lTpr = useLink("tpr");
  const lFpr = useLink("fpr");
  const lPrec = useLink("precision");

  // dot plot layout
  const W = 360;
  const sx = lin(LO, HI, 12, W - 12);
  const stacks = useMemo(() => {
    const up = new Map<number, number>();
    const down = new Map<number, number>();
    return data.scores.map((s, i) => {
      const b = Math.floor((clamp(s, LO, HI - 1e-9) - LO) / BIN);
      const m = data.labels[i] ? up : down;
      const h = m.get(b) ?? 0;
      m.set(b, h + 1);
      return { b, h, pos: !!data.labels[i], s };
    });
  }, [data]);
  const maxUp = Math.max(1, ...stacks.filter((d) => d.pos).map((d) => d.h + 1));
  const maxDown = Math.max(1, ...stacks.filter((d) => !d.pos).map((d) => d.h + 1));
  const dy = Math.min(7, 150 / (maxUp + maxDown));
  const axisY = 16 + maxUp * dy + 4;
  const H = axisY + maxDown * dy + 26;
  const svg = useRef<SVGSVGElement>(null);
  const drag = useRef(false);
  const setFromPointer = (e: React.PointerEvent) => setT(Math.round(clamp(sx.inv(svgPoint(e, svg.current, W, H)[0]), LO, HI) * 20) / 20);

  const accAlwaysNo = 1 - data.labels.filter(Boolean).length / N;
  const dot =
    t > HI - 0.1
      ? { pose: "oops" as const, say: `Never flag anything: ${pct(r.accuracy)} accuracy… and it catches zero ${positive}!` }
      : r.recall > 0.95 && r.precision < 0.6
        ? { pose: "think" as const, say: `You catch almost every ${positive}, but lots of ${negative} gets flagged too.` }
        : r.precision > 0.95 && r.recall < 0.5
          ? { pose: "think" as const, say: "Everything flagged is right… but you miss most of them." }
          : { pose: "point" as const, say: "Drag the orange line. Watch all four pictures move together." };

  const desc = `Threshold ${fmt(t)}. True positives ${cm.tp}, false positives ${cm.fp}, false negatives ${cm.fn}, true negatives ${cm.tn}. Recall ${pct(r.recall)}, precision ${pct(r.precision)}, false-positive rate ${pct(r.fpr)}, accuracy ${pct(r.accuracy)}. AUC ${fmt(curves.auc, 3)}.`;

  return (
    <Frame
      title={title}
      desc={desc}
      controls={
        <>
          <Slider label="threshold" value={t} min={LO} max={HI} step={0.05} onChange={setT} format={(v) => fmt(v)} color="var(--accent)" />
          {knobs && <Slider label="separation" value={sep} min={0} max={3} step={0.1} onChange={setSep} format={(v) => fmt(v, 1)} />}
          {knobs && <Slider label={`${positive} share`} value={prev} min={0.02} max={0.5} step={0.01} onChange={setPrev} format={(v) => pct(v)} />}
          <Button
            onClick={() => {
              setT(HI);
              announce(`Always say ${negative}: accuracy ${pct(accAlwaysNo)}, recall 0.`);
            }}
          >
            Always say “{negative}”
          </Button>
          <Button onClick={() => setSeed((s) => s + 1)}>New examples</Button>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg
        ref={svg}
        viewBox={`0 0 ${W} ${H}`}
        className="w-full touch-none select-none"
        role="group"
        aria-label={`Scores of ${N} examples with the threshold`}
        onPointerDown={(e) => {
          drag.current = true;
          (e.target as Element).setPointerCapture?.(e.pointerId);
          setFromPointer(e);
        }}
        onPointerMove={(e) => drag.current && setFromPointer(e)}
        onPointerUp={() => {
          drag.current = false;
          announce(`Threshold ${fmt(t)}: recall ${pct(r.recall)}, precision ${pct(r.precision)}.`);
        }}
      >
        <rect x={sx(t)} y={8} width={Math.max(0, sx(HI) - sx(t))} height={H - 30} fill="var(--accent)" opacity={0.07} />
        <line x1={sx(LO)} x2={sx(HI)} y1={axisY} y2={axisY} stroke="var(--muted)" />
        {[0, 2, 4].map((v) => (
          <text key={v} x={sx(v)} y={H - 8} textAnchor="middle" fontSize={11} fill="var(--muted)">
            {fmt(v)}
          </text>
        ))}
        <text x={sx(LO)} y={H - 8} fontSize={11} fill="var(--muted)">
          score →
        </text>
        <text x={W - 12} y={16} textAnchor="end" fontSize={11} fill="var(--link-4)">
          ▲ {positive}
        </text>
        <text x={W - 12} y={H - 22} textAnchor="end" fontSize={11} fill="var(--link-1)">
          ● {negative}
        </text>
        {stacks.map((d, i) => {
          const cx = sx(LO + (d.b + 0.5) * BIN);
          const flagged = d.s >= t;
          const cy = d.pos ? axisY - 4 - d.h * dy - dy / 2 : axisY + 4 + d.h * dy + dy / 2;
          const rr = dy * 0.42 + 0.4;
          return d.pos ? (
            <path key={i} d={`M${cx},${cy - rr} l${rr},${rr * 1.7} h${-2 * rr}z`} fill={flagged ? "var(--link-4)" : "none"} stroke="var(--link-4)" strokeWidth={1.2} />
          ) : (
            <circle key={i} cx={cx} cy={cy} r={rr} fill={flagged ? "var(--link-1)" : "none"} stroke="var(--link-1)" strokeWidth={1.2} />
          );
        })}
        <g
          role="slider"
          tabIndex={0}
          aria-label="Threshold"
          aria-valuemin={LO}
          aria-valuemax={HI}
          aria-valuenow={t}
          aria-valuetext={`threshold ${fmt(t)}`}
          onKeyDown={sliderKeys(t, 0.05, LO, HI, setT)}
          className="cursor-ew-resize outline-none focus-visible:[&>circle]:stroke-[var(--ink)]"
          {...lT.props}
        >
          <line x1={sx(t)} x2={sx(t)} y1={6} y2={H - 24} stroke="var(--accent)" strokeWidth={lT.on ? 5 : 3} />
          <circle cx={sx(t)} cy={8} r={8} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} />
          <text x={sx(t) + (sx(t) > W - 70 ? -12 : 12)} y={12} textAnchor={sx(t) > W - 70 ? "end" : "start"} fontSize={11} fill="var(--accent)">
            flag ≥ {fmt(t)}
          </text>
        </g>
      </svg>
      <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-[1fr_1.3fr]">
        <ConfusionGrid cm={cm} positive={positive} negative={negative} />
        <div className="grid grid-cols-2 gap-1.5 text-sm sm:grid-cols-3">
          <Metric label="recall (TPR)" v={pct(r.recall)} c="var(--link-2)" l={lTpr} />
          <Metric label="precision" v={pct(r.precision)} c="var(--link-4)" l={lPrec} />
          <Metric label="false-pos. rate" v={pct(r.fpr)} c="var(--link-3)" l={lFpr} />
          <Metric label="accuracy" v={pct(r.accuracy)} c="var(--ink)" />
          <Metric label="F1" v={fmt(r.f1, 2)} c="var(--ink)" />
          <Metric label="AUC" v={fmt(curves.auc, 3)} c="var(--ink)" />
        </div>
      </div>
      <div className="mt-3 grid grid-cols-2 gap-2">
        <CurvePlot kind="roc" curve={curves.roc} at={[r.fpr, r.recall]} area={curves.auc} lT={lT} lX={lFpr} lY={lTpr} />
        <CurvePlot kind="pr" curve={curves.pr} at={[r.recall, r.precision]} area={curves.ap} base={data.labels.filter(Boolean).length / N} lT={lT} lX={lTpr} lY={lPrec} />
      </div>
      <div className="mt-2">
        <Mascot pose={dot.pose} say={dot.say} size={48} />
      </div>
    </Frame>
  );
}

function Metric({ label, v, c, l }: { label: string; v: string; c: string; l?: ReturnType<typeof useLink> }) {
  return (
    <div className="rounded-lg border px-2 py-1" style={{ borderColor: l?.on ? c : "var(--line)" }} {...(l?.props ?? {})}>
      <div className="truncate text-[11px] text-muted">{label}</div>
      <div className="font-mono tabular-nums" style={{ color: c }}>
        {v}
      </div>
    </div>
  );
}

function ConfusionGrid({ cm, positive, negative }: { cm: { tp: number; fp: number; tn: number; fn: number }; positive: string; negative: string }) {
  const cell = (n: number, name: string, good: boolean) => (
    <div className="rounded-md border px-2 py-1.5 text-center" style={{ borderColor: good ? "var(--ok)" : "var(--bad)" }}>
      <div className="font-mono text-xl tabular-nums" style={{ color: good ? "var(--ok)" : "var(--bad)" }}>
        {n}
      </div>
      <div className="text-[11px] text-muted">{name}</div>
    </div>
  );
  return (
    <div className="text-xs" role="table" aria-label="Confusion matrix">
      <div role="row" className="grid grid-cols-[4.5rem_1fr_1fr] items-end gap-1.5">
        <span role="columnheader" className="text-muted">
          <span className="sr-only">actual class</span>
        </span>
        <span role="columnheader" className="text-center text-muted">
          flagged
        </span>
        <span role="columnheader" className="text-center text-muted">
          not flagged
        </span>
      </div>
      <div role="row" className="mt-1 grid grid-cols-[4.5rem_1fr_1fr] items-center gap-1.5">
        <span role="rowheader" style={{ color: "var(--link-4)" }}>
          really {positive}
        </span>
        <div role="cell">{cell(cm.tp, "true positive", true)}</div>
        <div role="cell">{cell(cm.fn, "missed (FN)", false)}</div>
      </div>
      <div role="row" className="mt-1.5 grid grid-cols-[4.5rem_1fr_1fr] items-center gap-1.5">
        <span role="rowheader" style={{ color: "var(--link-1)" }}>
          really {negative}
        </span>
        <div role="cell">{cell(cm.fp, "false alarm (FP)", false)}</div>
        <div role="cell">{cell(cm.tn, "true negative", true)}</div>
      </div>
    </div>
  );
}

function CurvePlot({
  kind,
  curve,
  at,
  area,
  base,
  lT,
  lX,
  lY,
}: {
  kind: "roc" | "pr";
  curve: [number, number][];
  at: [number, number];
  area: number;
  base?: number;
  lT: ReturnType<typeof useLink>;
  lX: ReturnType<typeof useLink>;
  lY: ReturnType<typeof useLink>;
}) {
  const S = 180;
  const sx = lin(0, 1, 30, S - 8);
  const sy = lin(0, 1, S - 30, 8);
  const roc = kind === "roc";
  const poly = curve.map(([x, y]) => `${sx(x).toFixed(1)},${sy(y).toFixed(1)}`).join(" ");
  const fill = roc ? `${sx(0)},${sy(0)} ${poly} ${sx(1)},${sy(0)}` : `${sx(curve[0][0])},${sy(0)} ${poly} ${sx(1)},${sy(0)}`;
  return (
    <div className="min-w-0 rounded-lg border border-line p-1.5">
      <div className="px-1 text-[11px] uppercase tracking-wider text-muted">
        {roc ? "ROC curve" : "precision–recall"} · {roc ? "AUC" : "AP"} {fmt(area, 2)}
      </div>
      <svg viewBox={`0 0 ${S} ${S}`} className="w-full" role="img" aria-label={`${roc ? "ROC" : "Precision-recall"} curve; current point at ${pct(at[0])}, ${pct(at[1])}`}>
        <Axes sx={sx} sy={sy} xTicks={[0, 0.5, 1]} yTicks={[0, 0.5, 1]} />
        <text x={(sx(0) + sx(1)) / 2} y={S - 4} textAnchor="middle" fontSize={11} fill={roc ? "var(--link-3)" : "var(--link-2)"} {...lX.props}>
          {roc ? "false-positive rate" : "recall"}
        </text>
        <text x={sx(0) + 4} y={sy(1) + 10} fontSize={11} fill={roc ? "var(--link-2)" : "var(--link-4)"} {...lY.props}>
          {roc ? "recall (TPR)" : "precision"}
        </text>
        {roc ? (
          <line x1={sx(0)} y1={sy(0)} x2={sx(1)} y2={sy(1)} stroke="var(--muted)" strokeDasharray="3 4" />
        ) : (
          <line x1={sx(0)} y1={sy(base ?? 0)} x2={sx(1)} y2={sy(base ?? 0)} stroke="var(--muted)" strokeDasharray="3 4" />
        )}
        <polygon points={fill} fill="var(--accent)" opacity={0.1} />
        <polyline points={poly} fill="none" stroke="var(--ink)" strokeWidth={2} strokeLinejoin="round" />
        <line x1={sx(at[0])} x2={sx(at[0])} y1={sy(0)} y2={sy(at[1])} stroke={roc ? "var(--link-3)" : "var(--link-2)"} strokeWidth={lX.on ? 3 : 1} strokeDasharray="2 2" />
        <line x1={sx(0)} x2={sx(at[0])} y1={sy(at[1])} y2={sy(at[1])} stroke={roc ? "var(--link-2)" : "var(--link-4)"} strokeWidth={lY.on ? 3 : 1} strokeDasharray="2 2" />
        <circle cx={sx(at[0])} cy={sy(at[1])} r={lT.on ? 8 : 6} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} />
      </svg>
    </div>
  );
}

export const demo: ThresholdROCProps = { threshold: 1, separation: 1.5, prevalence: 0.3 };
