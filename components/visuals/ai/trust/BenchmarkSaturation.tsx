"use client";
// @visual view
// @height 900
import { useEffect, useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { SATURATION, saturationScore, simulateExam, wilson, yearsToHuman } from "@/lib/ml/trust";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type BenchmarkSaturationProps = {
  /** show the timeline of (illustrative) benchmark lifecycles (default true) */
  timeline?: boolean;
  /** show the contamination lab (default true) */
  lab?: boolean;
  /** model's real skill on unseen questions (default 0.55) */
  skill?: number;
  /** share of test questions leaked into training data (default 0) */
  leak?: number;
  title?: string;
  /**
   * on: "gap" (public − fresh score, in points 0–1), "public", "fresh", "leak", "skill", "year" (timeline year),
   * "runs" (exams run).
   */
  task?: TaskSpec & { on?: "gap" | "public" | "fresh" | "leak" | "skill" | "year" | "runs" };
};

const CURVE_COLORS = ["var(--link-1)", "var(--link-2)", "var(--link-3)", "var(--link-4)", "var(--accent)"];
const Y0 = 1996;
const Y1 = 2026;

/**
 * BenchmarkSaturation — why a test score can stop meaning anything. Top: a timeline of five ILLUSTRATIVE benchmark
 * lifecycles (made-up curves, labelled as such; shape after Kiela et al. 2021) climbing to and past the human baseline,
 * each faster than the last; press play to sweep the years. Bottom: the contamination lab — a 100-question exam where
 * a share of questions leaked into the training data. The model answers leaked questions from memory and the rest with
 * its real skill; the same exam freshly reworded (never seen) reveals the real skill. Toggles: leak %, skill, "rephrase
 * the questions" (memory stops matching), "new exam" (new random draw); each score carries a 95% Wilson interval.
 * Links: "leak" (4 pink, leaked tiles and slider), "skill" (2 green, fresh-test score), "public" (5 accent, public
 * score), "human" (3 yellow, the human baseline).
 */
export function BenchmarkSaturation({ timeline = true, lab = true, skill: k0 = 0.55, leak: l0 = 0, title = "When a benchmark stops measuring", task }: BenchmarkSaturationProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const [year, setYear] = useState(reduced ? 2025 : 2006);
  const [playing, setPlaying] = useState(false);
  const [skill, setSkill] = useState(k0);
  const [leak, setLeak] = useState(l0);
  const [rephrase, setRephrase] = useState(false);
  const [seed, setSeed] = useState(1);
  const [runs, setRuns] = useState(0);
  const [shown, setShown] = useState(100);

  useRaf(playing, (dt) =>
    setYear((y) => {
      const n = y + dt * 2.2;
      if (n >= 2025) { setPlaying(false); return 2025; }
      return n;
    }),
  );

  const exam = useMemo(() => simulateExam({ skill, leak, rephrase, seed }), [skill, leak, rephrase, seed]);
  // reveal answers tile by tile after "New exam"
  useRaf(shown < 100, (dt) => setShown((s) => Math.min(100, s + dt * 120)));
  const newExam = () => {
    setSeed((s) => s + 1);
    setRuns((r) => r + 1);
    setShown(reduced ? 100 : 0);
  };
  useEffect(() => {
    if (shown >= 100 && runs > 0) announce(`Public test ${Math.round(exam.score * 100)}%, fresh test ${Math.round(exam.freshScore * 100)}%.`);
  }, [shown >= 100]); // eslint-disable-line react-hooks/exhaustive-deps

  const gap = exam.score - exam.freshScore;
  const value = (() => {
    switch (task?.on) {
      case "public": return exam.score;
      case "fresh": return exam.freshScore;
      case "leak": return leak;
      case "skill": return skill;
      case "year": return year;
      case "runs": return runs;
      default: return gap;
    }
  })();
  const done = useTask(task, value);

  return (
    <div>
      {timeline && (
        <Frame
          title={`${title} — the life of a benchmark`}
          desc={`Year ${Math.floor(year)}. ${SATURATION.map((c) => `${c.name}: ${Number.isFinite(saturationScore(c, year)) ? `${Math.round(saturationScore(c, year) * 100)}% of human level` : "not yet made"}`).join("; ")}.`}
          controls={
            <>
              <PlayButton playing={playing} onToggle={() => { if (year >= 2025) setYear(Y0 + 2); setPlaying((p) => !p); }} />
              <Slider label="Year" value={Math.floor(year)} min={1998} max={2025} step={1} onChange={(v) => { setPlaying(false); setYear(v); }} />
            </>
          }
        >
          {!lab && <TaskBanner task={task} done={done} />}
          <Timeline year={year} />
          <ul className="mt-1 flex flex-wrap gap-x-4 gap-y-1 text-xs">
            {SATURATION.map((c, i) => (
              <li key={c.name} style={{ color: CURVE_COLORS[i] }}>● {c.name} ({c.launch}{year - c.launch >= yearsToHuman(c) ? `, passed people in ${fmt(yearsToHuman(c), 0)} yr` : ""})</li>
            ))}
          </ul>
          <p className="mt-1 text-xs text-muted">Illustrative curves with made-up numbers, not real scores. Real benchmarks such as handwritten digits (MNIST), ImageNet, SQuAD and GLUE followed this shape, each reaching the human baseline sooner than the last.</p>
        </Frame>
      )}
      {lab && (
        <Frame
          title="Contamination lab: did the model study the answers?"
          desc={`${Math.round(leak * 100)} of 100 questions leaked. Public test score ${Math.round(exam.score * 100)}%, fresh test ${Math.round(exam.freshScore * 100)}%.${rephrase ? " Questions rephrased." : ""}`}
          controls={
            <>
              <Slider label="Leaked" value={leak} min={0} max={0.6} step={0.05} onChange={setLeak} format={(v) => `${Math.round(v * 100)}%`} color="var(--link-4)" />
              <Slider label="Real skill" value={skill} min={0.2} max={0.9} step={0.05} onChange={setSkill} format={(v) => `${Math.round(v * 100)}%`} color="var(--link-2)" />
              <Button pressed={rephrase} onClick={() => { setRephrase((r) => !r); announce(rephrase ? "Original wording." : "Questions rephrased: memory no longer matches."); }}>Rephrase the questions</Button>
              <Button onClick={newExam}>↻ New exam</Button>
            </>
          }
        >
          <TaskBanner task={task} done={done} />
          <Lab exam={exam} shown={shown} />
        </Frame>
      )}
    </div>
  );
}

function Timeline({ year }: { year: number }) {
  const lh = useLink("human");
  const W = 400, H = 212, L = 34, R = 12, T = 12, B = 190;
  const X = (y: number) => L + ((y - Y0) / (Y1 - Y0)) * (W - L - R);
  const Y = (s: number) => B - (s / 1.15) * (B - T);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label="Illustrative benchmark scores rising over the years towards a dashed human-level line">
      <line x1={L} x2={W - R} y1={B} y2={B} stroke="var(--line)" />
      <line x1={L} x2={L} y1={T} y2={B} stroke="var(--line)" />
      {[2000, 2005, 2010, 2015, 2020, 2025].map((y) => (
        <text key={y} x={X(y)} y={B + 14} fontSize={12} textAnchor="middle" fill="var(--muted)">{y}</text>
      ))}
      <text x={12} y={(T + B) / 2} fontSize={12} textAnchor="middle" fill="var(--muted)" transform={`rotate(-90 12 ${(T + B) / 2})`}>score vs people</text>
      <g {...lh.props}>
        <line x1={L} x2={W - R} y1={Y(1)} y2={Y(1)} stroke="var(--link-3)" strokeDasharray="5 4" strokeWidth={lh.on ? 3 : 1.5} />
        <text x={L + 4} y={Y(1) - 4} fontSize={12} fill="var(--link-3)">people</text>
      </g>
      {SATURATION.map((c, i) => {
        if (year < c.launch) return null;
        const pts: string[] = [];
        for (let y = c.launch; y <= Math.min(year, Y1); y += 0.1) pts.push(`${X(y)},${Y(saturationScore(c, y))}`);
        const end = Math.min(year, Y1);
        return (
          <g key={c.name}>
            <polyline points={pts.join(" ")} fill="none" stroke={CURVE_COLORS[i]} strokeWidth={2.5} strokeLinejoin="round" />
            <circle cx={X(end)} cy={Y(saturationScore(c, end))} r={3.5} fill={CURVE_COLORS[i]} />
            <circle cx={X(c.launch)} cy={Y(saturationScore(c, c.launch))} r={2.5} fill="none" stroke={CURVE_COLORS[i]} />
          </g>
        );
      })}
      <text x={W - R} y={B - 6} fontSize={13} textAnchor="end" fill="var(--ink)" className="font-mono">{Math.floor(year)}</text>
    </svg>
  );
}

function Lab({ exam, shown }: { exam: ReturnType<typeof simulateExam>; shown: number }) {
  const ll = useLink("leak");
  const ls = useLink("skill");
  const lp = useLink("public");
  const S = 17, G = 2;
  const grid = (cells: boolean[], leaked: boolean[] | null, x0: number) =>
    cells.map((ok, i) => {
      const x = x0 + (i % 10) * (S + G);
      const y = 2 + Math.floor(i / 10) * (S + G);
      const visible = i < shown;
      const isLeak = leaked?.[i];
      return (
        <g key={i}>
          <rect x={x} y={y} width={S} height={S} rx={3} fill={visible ? (ok ? "var(--ok)" : "var(--bad)") : "var(--line)"} fillOpacity={visible ? (ok ? 0.75 : 0.3) : 0.4} />
          {isLeak && <path d={`M${x + 3},${y + S - 3} L${x + S - 3},${y + 3}`} stroke="var(--link-4)" strokeWidth={ll.on ? 3.5 : 2.2} strokeLinecap="round" />}
        </g>
      );
    });
    const k = Math.round(exam.score * 100);
  const kf = Math.round(exam.freshScore * 100);
  const [plo, phi] = wilson(k, 100);
  const [flo, fhi] = wilson(kf, 100);
  const done = shown >= 100;
  return (
    <>
      <p className="grid grid-cols-2 gap-2 text-sm font-semibold"><span style={{ color: "var(--accent)" }}>Public (maybe leaked)</span><span style={{ color: "var(--link-2)" }}>Fresh (reworded)</span></p>
      <svg viewBox="0 0 400 192" className="w-full" role="img" aria-label="Two grids of 100 questions: right answers green, wrong ones dim red, leaked questions crossed with a pink stroke">
        <g {...ll.props}>{grid(exam.correct, exam.leaked, 2)}</g>
        <g {...ls.props}>{grid(exam.fresh, null, 210)}</g>
      </svg>
      <div className="mt-2 grid gap-2 font-mono text-sm tabular-nums" aria-live="polite">
        <ScoreBar label="Public" color="var(--accent)" v={done ? k / 100 : NaN} lo={plo} hi={phi} on={lp.on} linkProps={lp.props} />
        <ScoreBar label="Fresh" color="var(--link-2)" v={done ? kf / 100 : NaN} lo={flo} hi={fhi} on={ls.on} linkProps={ls.props} />
        <p className="text-xs text-muted">
          <span style={{ color: "var(--link-4)" }}>╱ pink stroke = leaked question.</span>{" "}
          {done ? <>Gap: <strong className={k - kf > 9 ? "text-bad" : "text-ink"}>{k - kf > 0 ? "+" : ""}{k - kf} points</strong>. Bars show 95% ranges: on 100 questions, luck alone moves a score by about ±10.</> : "Marking…"}
        </p>
      </div>
    </>
  );
}

function ScoreBar({ label, color, v, lo, hi, on, linkProps }: { label: string; color: string; v: number; lo: number; hi: number; on: boolean; linkProps: object }) {
  const ok = Number.isFinite(v);
  return (
    <div className="flex items-center gap-2" {...linkProps}>
      <span className="w-14 shrink-0" style={{ color }}>{label}</span>
      <span className="relative block h-4 flex-1 rounded bg-line/50">
        {ok && <span className="absolute inset-y-0 left-0 rounded" style={{ width: `${v * 100}%`, background: color, opacity: on ? 1 : 0.8 }} />}
        {ok && <span className="absolute top-1/2 h-0.5 -translate-y-1/2 bg-ink" style={{ left: `${lo * 100}%`, width: `${(hi - lo) * 100}%` }} />}
      </span>
      <span className="w-12 shrink-0 text-right">{ok ? `${Math.round(v * 100)}%` : "…"}</span>
    </div>
  );
}

export const demo: BenchmarkSaturationProps = { leak: 0.3 };
