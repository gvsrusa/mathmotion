"use client";
// @visual view
// @height 700
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { Curve, Legend, Plot, Pt, Rule, Txt, type R2 } from "./kit";
import { doublingTime, expGrowth, harvestEquilibria, harvestRate, solve1 } from "@/lib/math/dynamics";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type GrowthModelsProps = {
  /** Starting population. Default 10. */
  P0?: number;
  /** Growth rate r per unit time (slider 0.1–1.5). Default 0.6. */
  r?: number;
  /** Carrying capacity K (slider 20–200). Default 100. */
  K?: number;
  /** Harvest per unit time H (slider 0 – 0.4·rK when `harvest`). Default 0. */
  H?: number;
  /** Show the harvesting slider and its equilibria. Default false. */
  harvest?: boolean;
  /** Which curves: "exp", "logistic" or "both" (default). */
  show?: "exp" | "logistic" | "both";
  /** Time window. Default 16. */
  T?: number;
  /** Also draw the rate graph dP/dt against P (the phase line). Default false. */
  rate?: boolean;
  /** Show the jar of dots that fills up as time runs. Default true. */
  jar?: boolean;
  title?: string;
  /**
   * on: "r" | "K" | "H" | "P0" (sliders) | "P" (logistic P at the end T) | "doubling" (ln2/r) |
   * "equilibria" (number of positive equilibria with harvesting) | "t" (time cursor).
   */
  task?: TaskSpec & { on?: "r" | "K" | "H" | "P0" | "P" | "doubling" | "equilibria" | "t" };
};

/**
 * Exponential growth P' = rP explodes; logistic growth P' = rP(1 − P/K) bends over and levels off
 * at the carrying capacity K. A jar of dots fills as time runs (the exponential one overflows).
 * Optional harvesting P' = rP(1 − P/K) − H shows two equilibria merging and vanishing at the
 * maximum sustainable yield H = rK/4; `rate` adds the dP/dt-vs-P graph with stable (filled) and
 * unstable (hollow) equilibria. Links: "exp" (4 pink), "logistic" (5 accent), "K" (2 green),
 * "r" (1 blue, initial slope), "H" (3 yellow, harvest line / equilibria).
 */
export function GrowthModels({ P0: P00 = 10, r: r0 = 0.6, K: K0 = 100, H: H0 = 0, harvest = false, show = "both", T = 16, rate = false, jar = true, title = "Populations hitting a ceiling", task }: GrowthModelsProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [P0, setP0] = useState(P00);
  const [r, setR] = useState(r0);
  const [K, setK] = useState(K0);
  const [H, setH] = useState(H0);
  const [t, setT] = useState(reduced ? T : 0);
  const [playing, setPlaying] = useState(false);
  const tRef = useRef(t);
  useRaf(playing, (dt) => {
    const nt = Math.min(T, tRef.current + dt * (T / 8));
    tRef.current = nt;
    setT(nt);
    if (nt >= T) setPlaying(false);
  });
  const tt = reduced && !playing ? T : t;

  const showE = show !== "logistic";
  const showL = show !== "exp";
  const logi = useMemo(() => solve1(harvestRate(r, K, H), 0, P0, T, T / 400).map(([a, b]): R2 => [a, Math.max(0, b)]), [r, K, H, P0, T]);
  const expo = useMemo(() => Array.from({ length: 201 }, (_, i): R2 => [(T * i) / 200, expGrowth(P0, r, (T * i) / 200)]), [P0, r, T]);
  const yMax = Math.max(K * 1.35, P0 * 1.2);
  const at = (pts: R2[], time: number) => {
    const i = Math.min(pts.length - 1, Math.max(0, Math.round((time / T) * (pts.length - 1))));
    return pts[i][1];
  };
  const PL = at(logi, tt);
  const PE = expGrowth(P0, r, tt);
  const eqs = harvest ? harvestEquilibria(r, K, H).filter((e) => e > 1e-9) : [K];
  const extinct = harvest && logi.at(-1)![1] < 1e-6;
  const msy = (r * K) / 4;

  const value = { r, K, H, P0, P: logi.at(-1)![1], doubling: doublingTime(r), equilibria: eqs.length, t: tt }[task?.on ?? "P"];
  const done = useTask(task, value);
  const lK = useLink("K");

  const ratePts = useMemo(() => Array.from({ length: 121 }, (_, i): R2 => {
    const P = (yMax * i) / 120;
    return [P, r * P * (1 - P / K) - H];
  }), [r, K, H, yMax]);
  const rMax = Math.max(r * K * 0.3, (r * K) / 4) * 1.15;

  const reset = () => {
    tRef.current = 0;
    setT(0);
  };

  return (
    <Frame
      title={title}
      desc={`P0 = ${fmt(P0)}, r = ${fmt(r)}, K = ${fmt(K)}${harvest ? `, harvest ${fmt(H)}` : ""}. At t = ${fmt(tt, 1)}: logistic ${fmt(PL, 1)}${showE ? `, exponential ${fmt(PE, 1)}` : ""}.${harvest ? ` ${eqs.length} positive equilibria${extinct ? "; the population dies out" : ""}.` : ""}`}
      controls={
        <>
          <PlayButton
            playing={playing}
            onToggle={() => {
              if (!playing && tRef.current >= T) reset();
              setPlaying(!playing);
            }}
          />
          <Button
            onClick={() => {
              setPlaying(false);
              reset();
            }}
          >
            ↺ Reset
          </Button>
          <Slider label="r" color="var(--link-1)" value={r} min={0.1} max={1.5} step={0.05} format={(v) => fmt(v)} onChange={(v) => { setR(v); announce(`r = ${fmt(v)}, doubling time ${fmt(doublingTime(v), 1)}`); }} />
          {showL && <Slider label="K" color="var(--link-2)" value={K} min={20} max={200} step={5} format={(v) => fmt(v, 0)} onChange={(v) => setK(v)} />}
          <Slider label="P₀" value={P0} min={1} max={150} step={1} format={(v) => fmt(v, 0)} onChange={(v) => setP0(v)} />
          {harvest && (
            <Slider
              label="harvest H"
              color="var(--link-3)"
              value={H}
              min={0}
              max={Math.round(0.4 * r * K)}
              step={0.5}
              format={(v) => fmt(v, 1)}
              onChange={(v) => {
                setH(v);
                const e = harvestEquilibria(r, K, v).filter((x) => x > 0).length;
                announce(e === 0 ? `H = ${fmt(v, 1)}: above the maximum sustainable yield, no equilibrium` : `H = ${fmt(v, 1)}: ${e} equilibria`);
              }}
            />
          )}
          <div className="w-full space-y-0.5 font-mono text-sm tabular-nums" aria-live="polite">
            <p>
              t = {fmt(tt, 1)} · {showL && <span style={{ color: "var(--accent)" }}>logistic {fmt(PL, 1)}</span>}
              {showE && (
                <>
                  {showL && " · "}
                  <span style={{ color: "var(--link-4)" }}>exponential {PE > 1e5 ? PE.toExponential(1) : fmt(PE, 1)}</span>
                </>
              )}
            </p>
            <p className="text-muted">
              doubling time ln2/r = {fmt(doublingTime(r), 2)}
              {harvest && (
                <>
                  {" · "}
                  <span style={{ color: "var(--link-3)" }}>max sustainable yield rK/4 = {fmt(msy, 1)}</span>
                  {" · "}equilibria: {eqs.length ? eqs.map((e) => fmt(e, 1)).join(", ") : "none"}
                  {extinct && <span style={{ color: "var(--bad)" }}> · collapse!</span>}
                </>
              )}
            </p>
          </div>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className={`grid gap-3 ${jar ? (showE && showL ? "sm:grid-cols-[1fr_13rem]" : "sm:grid-cols-[1fr_8rem]") : ""}`}>
        <Plot x={[0, T]} y={[0, yMax]} H={300} label={`Population over time; carrying capacity ${fmt(K)}`} xLabel="t" yLabel="P">
          {showL && <Rule y={K} color="var(--link-2)" width={lK.on ? 4 : 2} link="K" label={`K = ${fmt(K, 0)}`} />}
          {harvest && eqs.length === 2 && <Rule y={eqs[0]} color="var(--link-3)" link="H" label="threshold" />}
          {showE && <Curve pts={expo} color="var(--link-4)" width={2.5} link="exp" />}
          {showL && <Curve pts={logi} color="var(--accent)" width={3} link="logistic" />}
          <Curve pts={[[0, P0], [T * 0.12, P0 + r * P0 * T * 0.12]]} color="var(--link-1)" width={2} dash="4 3" link="r" />
          <Rule x={tt} color="var(--ink)" dash="2 4" width={1} />
          {showL && <Pt at={[tt, PL]} color="var(--accent)" r={5} link="logistic" />}
          {showE && PE < yMax && <Pt at={[tt, PE]} color="var(--link-4)" r={5} link="exp" />}
          {showE && PE >= yMax && (
            <Txt at={[tt, yMax]} dy={14} dx={-4} anchor="end" color="var(--link-4)">
              ↑ off the chart
            </Txt>
          )}
        </Plot>
        {jar && (
          <div className="mx-auto flex w-full max-w-[16rem] items-start justify-center gap-2">
            {showE && <Jar P={PE} K={K} over={PE > K * 1.25} color="var(--link-4)" name="exponential" />}
            {showL && <Jar P={PL} K={K} over={false} color="var(--accent)" name="logistic" />}
          </div>
        )}
      </div>
      {rate && (
        <div className="mt-3">
          <Plot x={[0, yMax]} y={[-rMax, rMax]} H={200} label="Rate of change dP/dt against population P" xLabel="P" yLabel="dP/dt">
            <Curve pts={ratePts} color="var(--accent)" width={2.5} link="logistic" />
            {harvest && H > 0 && <Rule y={0} color="var(--link-3)" dash="1 0" width={1} />}
            {eqs.map((e, i) => (
              <Pt key={i} at={[e, 0]} r={6} color="var(--link-3)" hollow={harvest ? i === 0 && eqs.length === 2 : false} link="H" />
            ))}
            <Pt at={[PL, r * PL * (1 - PL / K) - H]} r={5} color="var(--ink)" />
          </Plot>
          <p className="mt-1 text-xs text-muted">Above the axis P grows, below it shrinks. Filled dots attract, hollow dots repel.</p>
        </div>
      )}
      <div className="mt-2">
        <Legend items={[...(showE ? ([["var(--link-4)", "exponential rP"]] as [string, string][]) : []), ...(showL ? ([["var(--accent)", harvest ? "logistic − harvest" : "logistic"], ["var(--link-2)", "carrying capacity K"]] as [string, string][]) : [])]} />
      </div>
    </Frame>
  );
}

/** A jar of up to 100 dots; the dashed line marks K. */
function Jar({ P, K, over, color, name }: { P: number; K: number; over: boolean; color: string; name: string }) {
  const cap = K * 1.25;
  const N = Math.round(Math.min(1, Math.max(0, P / cap)) * 100);
  const cols = 10;
  const kLine = 200 - (K / cap) * 190;
  return (
    <svg viewBox="0 0 120 210" className="block w-full max-w-[8rem] flex-1" role="img" aria-label={`${name} jar holding ${Math.round(P)}; the line marks K = ${Math.round(K)}`}>
      <rect x={4} y={4} width={112} height={200} rx={10} fill="none" stroke="var(--muted)" strokeWidth={2} />
      {Array.from({ length: N }, (_, i) => {
        const cx = 12 + (i % cols) * 10.6;
        const cy = 196 - Math.floor(i / cols) * 19;
        return <circle key={i} cx={cx} cy={cy} r={4} fill={color} />;
      })}
      <line x1={4} x2={116} y1={kLine} y2={kLine} stroke="var(--link-2)" strokeDasharray="5 4" strokeWidth={2} />
      {over && (
        <text x={60} y={22} textAnchor="middle" fontSize={13} fill="var(--bad)" className="font-mono">
          overflow!
        </text>
      )}
    </svg>
  );
}

export const demo: GrowthModelsProps = { harvest: true, rate: true };
