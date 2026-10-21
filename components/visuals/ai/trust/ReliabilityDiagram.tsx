"use client";
// @visual view
// @height 700
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, Slider, fmt } from "../../shared";
import { ece, ensembleForecasts, fitTemperature, makeCalibrationData, nll, reliabilityBins, scaled, type Forecast } from "@/lib/ml/trust";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

type Mode = "one" | "ensemble";

export type ReliabilityDiagramProps = {
  /** "one" = a single forecaster (temperature slider), "ensemble" = average of 5 forecasters (default "one") */
  mode?: Mode;
  /** starting temperature T (default 1 = raw, overconfident) */
  T?: number;
  /** how many times too sure the raw model is (default 2.5) */
  overconf?: number;
  /** starting data shift at test time, 0–1.5 (default 0) */
  shift?: number;
  /** show the mode buttons and shift slider (default true) */
  full?: boolean;
  title?: string;
  /** on: "ece" (expected calibration error of what is shown), "T", "shift", "nll" */
  task?: TaskSpec & { on?: "ece" | "T" | "shift" | "nll" };
};

const W = 400;
const H = 300;
const L = 46;
const R = 10;
const TOP = 12;
const BOT = 250;
const BINS = 10;

/**
 * ReliabilityDiagram — a weather forecaster's report card. 1,500 test days are sorted into ten jars by the forecast
 * chance of rain; each jar fills with water up to how often it really rained, and an orange tick marks what was
 * promised (the mean forecast). Perfect calibration = every water line meets its tick (the diagonal). Controls: the
 * temperature T that softens the forecaster's logits (σ(z/T)), a "Fit T" button that runs golden-section search on a
 * separate validation set live (Guo et al. 2017), an ensemble of 5 noisy forecasters whose average is less
 * overconfident (a readout shows their average disagreement, the SD of their forecasts), and a data-shift slider (a new town) that breaks calibration tuned at
 * home. Bars underneath count the days per jar. Links: "acc" (1 blue, water = observed frequency), "conf" (5 accent,
 * promised chance), "gap" (4 pink, the miscalibration gaps), "T" (3 yellow, the temperature readout).
 */
export function ReliabilityDiagram({ mode: m0 = "one", T: T0 = 1, overconf = 2.5, shift: s0 = 0, full = true, title = "The forecaster's report card", task }: ReliabilityDiagramProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const [mode, setMode] = useState<Mode>(m0);
  const [T, setT] = useState(T0);
  const [shift, setShift] = useState(s0);
  const [fitting, setFitting] = useState(false);
  const val = useMemo(() => makeCalibrationData({ seed: 3, overconf, memberNoise: 3 }), [overconf]);
  const test = useMemo(() => makeCalibrationData({ seed: 9, overconf, shift, memberNoise: 3 }), [overconf, shift]);
  const fit = useMemo(() => fitTemperature(val.logits, val.ys), [val]);
  const fs: Forecast[] = useMemo(() => (mode === "one" ? scaled(test.logits, test.ys, T) : ensembleForecasts(test)), [mode, test, T]);
  const bins = reliabilityBins(fs, BINS);
  const E = ece(fs, BINS);
  const NLL = nll(fs);
  const top = bins[BINS - 1];
  const spread = fs.reduce((a, f) => a + (f.spread ?? 0), 0) / (fs.length || 1);

  // animate the golden-section path of the temperature fit
  const timer = useRef<ReturnType<typeof setInterval> | null>(null);
  useEffect(() => () => { if (timer.current) clearInterval(timer.current); }, []);
  const runFit = () => {
    setMode("one");
    if (timer.current) clearInterval(timer.current);
    if (reduced) {
      setT(fit.T);
      announce(`Fitted temperature ${fmt(fit.T)}.`);
      return;
    }
    let k = 0;
    setFitting(true);
    timer.current = setInterval(() => {
      setT(fit.path[k]);
      k++;
      if (k >= 24) {
        clearInterval(timer.current!);
        timer.current = null;
        setT(fit.T);
        setFitting(false);
        announce(`Fitted temperature ${fmt(fit.T)} on the validation days.`);
      }
    }, 70);
  };

  const value = task?.on === "T" ? T : task?.on === "shift" ? shift : task?.on === "nll" ? NLL : E;
  const done = useTask(task, value);

  const lAcc = useLink("acc");
  const lConf = useLink("conf");
  const lGap = useLink("gap");
  const lT = useLink("T");
  const bw = (W - L - R) / BINS;
  const X = (p: number) => L + p * (W - L - R);
  const Y = (v: number) => BOT - v * (BOT - TOP);
  const maxN = Math.max(...bins.map((b) => b.n), 1);

  const desc = `${mode === "one" ? `One forecaster at temperature ${fmt(T)}` : "Average of 5 forecasters"}${shift ? `, data shift ${fmt(shift)}` : ""}. Expected calibration error ${fmt(E * 100, 1)} points. ${bins
    .filter((b) => b.n)
    .map((b) => `Jar ${Math.round(b.lo * 100)}–${Math.round(b.hi * 100)}%: promised ${Math.round(b.conf * 100)}%, rained ${Math.round(b.acc * 100)}%`)
    .join("; ")}.`;

  return (
    <Frame
      title={title}
      desc={desc}
      controls={
        <>
          {full && (
            <div className="flex flex-wrap gap-2" role="group" aria-label="Forecaster">
              <Button pressed={mode === "one"} onClick={() => setMode("one")}>One forecaster</Button>
              <Button pressed={mode === "ensemble"} onClick={() => { setMode("ensemble"); announce("Ensemble: the average of five forecasters."); }}>Panel of 5 (ensemble)</Button>
            </div>
          )}
          {mode === "one" && (
            <>
              <Slider label="Temperature T" value={T} min={0.5} max={5} step={0.05} onChange={setT} format={(v) => fmt(v)} color="var(--link-3)" />
              <Button onClick={runFit}>{fitting ? "Fitting…" : "Fit T automatically"}</Button>
            </>
          )}
          {full && <Slider label="New town (shift)" value={shift} min={0} max={1.5} step={0.1} onChange={setShift} format={(v) => fmt(v, 1)} />}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label="Reliability diagram drawn as ten jars of rain water">
        {/* axes */}
        <line x1={L} x2={W - R} y1={BOT} y2={BOT} stroke="var(--line)" />
        <line x1={L} x2={L} y1={TOP} y2={BOT} stroke="var(--line)" />
        {[0, 0.5, 1].map((v) => (
          <text key={v} x={L - 5} y={Y(v) + 4} fontSize={12} textAnchor="end" fill="var(--muted)">{v * 100}%</text>
        ))}
        <text x={12} y={(TOP + BOT) / 2} fontSize={12} textAnchor="middle" fill="var(--muted)" transform={`rotate(-90 12 ${(TOP + BOT) / 2})`}>how often it rained</text>
        <line x1={X(0)} y1={Y(0)} x2={X(1)} y2={Y(1)} stroke="var(--muted)" strokeDasharray="4 4" />
        {bins.map((b, i) => {
          const x = L + i * bw + 3;
          const w = bw - 6;
          const has = b.n > 0;
          return (
            <g key={i}>
              {/* jar */}
              <rect x={x} y={TOP} width={w} height={BOT - TOP} rx={4} fill="none" stroke="var(--line)" />
              {has && (
                <>
                  <rect
                    x={x + 1}
                    y={TOP}
                    width={w - 2}
                    height={BOT - TOP}
                    rx={3}
                    fill="var(--link-1)"
                    fillOpacity={lAcc.on ? 0.85 : 0.55}
                    style={{ transform: `scaleY(${b.acc})`, transformOrigin: "bottom", transformBox: "fill-box", transition: reduced ? "none" : "transform 500ms cubic-bezier(.3,1.4,.6,1)" }}
                    {...lAcc.props}
                  />
                  {/* gap between promise and reality */}
                  <rect x={x + w / 2 - 3} y={Math.min(Y(b.acc), Y(b.conf))} width={6} height={Math.abs(Y(b.acc) - Y(b.conf))} fill="var(--link-4)" fillOpacity={lGap.on ? 1 : 0.75} {...lGap.props} />
                  {/* promise tick */}
                  <line x1={x - 2} x2={x + w + 2} y1={Y(b.conf)} y2={Y(b.conf)} stroke="var(--accent)" strokeWidth={lConf.on ? 4.5 : 2.5} {...lConf.props} />
                </>
              )}
              {/* day counts */}
              <rect x={x + 2} y={H - 4 - (b.n / maxN) * 26} width={w - 4} height={(b.n / maxN) * 26} fill="var(--muted)" fillOpacity={0.45} />
              <text x={x + w / 2} y={BOT + 13} fontSize={12} textAnchor="middle" fill="var(--muted)">{i * 10}</text>
            </g>
          );
        })}
        <text x={W - R} y={BOT + 13} fontSize={12} textAnchor="end" fill="var(--muted)">%</text>
      </svg>
      <p className="mt-1 text-xs text-muted">Jars sorted by the forecast chance of rain (0–100%). Grey bars below: number of days in each jar.</p>
      <dl className="mt-3 grid grid-cols-2 gap-2 font-mono text-sm tabular-nums sm:grid-cols-4" aria-live="polite">
        <div><dt className="text-xs text-muted">calibration error</dt><dd style={{ color: E < 0.05 ? "var(--ok)" : "var(--bad)" }}>{fmt(E * 100, 1)} pts</dd></div>
        <div><dt className="text-xs text-muted">log loss</dt><dd>{fmt(NLL, 3)}</dd></div>
        {mode === "one" ? (
          <div {...lT.props}><dt className="text-xs text-muted">temperature</dt><dd style={{ color: "var(--link-3)", fontWeight: lT.on ? 700 : 400 }}>{fmt(T)}</dd></div>
        ) : (
          <div><dt className="text-xs text-muted">the 5 disagree by</dt><dd>±{Math.round(spread * 100)} pts</dd></div>
        )}
        <div><dt className="text-xs text-muted">said 90%+ → rained</dt><dd>{top.n ? `${Math.round(top.acc * 100)}%` : "—"}</dd></div>
      </dl>
    </Frame>
  );
}

export const demo: ReliabilityDiagramProps = { mode: "one", T: 1 };
