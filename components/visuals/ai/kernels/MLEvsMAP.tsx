"use client";
// @visual view
// @height 820
import { useEffect, useMemo, useRef, useState } from "react";
import { motion } from "motion/react";
import { Button, Frame, Slider, fmt } from "../../shared";
import { Mascot } from "../../Mascot";
import { useLink } from "@/components/lesson/LessonContext";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { makeRng } from "@/lib/ml/nn";
import { betaPdf, coinEstimates, glmIRLS, glmLogLik, glmMean, type Family } from "@/lib/ml/kernels";
import { Heatmap, Pills } from "../aiKit";
import { Readout, clamp, svgXY } from "./parts";

type XY = { x: number; y: number };

export type MLEvsMAPProps = {
  /** "coin": flip a coin, estimate its heads-chance p; "glm": fit a 1-feature GLM and see its likelihood surface. Default "coin". */
  mode?: "coin" | "glm";
  /** show the mode switch (default false) */
  modes?: boolean;
  /** coin: starting flips as a string of H/T (default "") */
  flips?: string;
  /** coin: the hidden real heads-chance used by "Toss" (default 0.7) */
  pTrue?: number;
  /** coin: Beta(a, b) prior (default [4, 4]) */
  prior?: [number, number];
  /** glm: family gaussian | bernoulli | poisson (default "poisson"), show the family switch (default true) */
  family?: Family;
  families?: boolean;
  /** glm: Gaussian prior precision λ on (β₀, β₁) (default 0 = plain MLE) */
  lambda?: number;
  /** glm: data points (x ∈ [−2.5, 2.5]); default depends on the family */
  points?: XY[];
  title?: string;
  /** on: "mle", "map", "flips", "heads", "gap" (|MLE − MAP|; glm: distance between the two β's), "beta1" (glm MLE slope), "ll" (glm log-lik of your click) */
  task?: TaskSpec & { on?: "mle" | "map" | "flips" | "heads" | "gap" | "beta1" | "ll" };
};

const PRIORS: { v: string; label: string; ab: [number, number] }[] = [
  { v: "flat", label: "No hunch · Beta(1,1)", ab: [1, 1] },
  { v: "fair", label: "Probably fair · Beta(4,4)", ab: [4, 4] },
  { v: "stubborn", label: "Sure it's fair · Beta(30,30)", ab: [30, 30] },
];

const DEFAULT_DATA: Record<Family, XY[]> = {
  poisson: [-2, -1.5, -1.1, -0.6, -0.2, 0.3, 0.7, 1.1, 1.5, 2].map((x, i) => ({ x, y: [0, 1, 0, 1, 2, 1, 3, 4, 5, 8][i] })),
  bernoulli: [-2, -1.6, -1.1, -0.7, -0.3, 0.1, 0.4, 0.9, 1.3, 1.9].map((x, i) => ({ x, y: [0, 0, 0, 1, 0, 1, 0, 1, 1, 1][i] })),
  gaussian: [-2, -1.4, -0.9, -0.4, 0, 0.5, 1, 1.4, 2].map((x, i) => ({ x, y: [-2.1, -1.5, -0.4, -0.9, 0.3, 0.6, 1.7, 1.2, 2.6][i] })),
};
const YR: Record<Family, [number, number]> = { poisson: [-0.5, 10], bernoulli: [-0.25, 1.25], gaussian: [-4, 4] };
const snap = (f: Family, y: number) => (f === "bernoulli" ? (y >= 0.5 ? 1 : 0) : f === "poisson" ? Math.max(0, Math.round(y)) : Math.round(y * 10) / 10);
const BR = 4; // β range ±BR
const NG = 64;

/**
 * MLEvsMAP — the most likely answer versus the most believable one. "coin": flip (H / T buttons or Toss a
 * coin with a hidden bias); the orange likelihood p^h(1−p)^t peaks at the MLE h/n, the blue dashed prior is
 * your hunch Beta(a, b), and the green posterior ∝ likelihood × prior peaks at the MAP (h + a − 1)/(n + a + b − 2).
 * Three heads in a row: the MLE says tails are impossible; the MAP stays sensible. "glm": drag data points for
 * a Gaussian (identity link), Bernoulli (logit) or Poisson (log) GLM; the right panel is the log-likelihood
 * surface over (β₀, β₁) with the prior's circles (λ slider), IRLS's Newton steps marching to the MLE (orange star)
 * and the MAP (green). Click the surface to try your own (β₀, β₁). Links: "lik" and "mle" (5 accent),
 * "prior" (1 blue), "post" and "map" (2 green).
 */
export function MLEvsMAP(props: MLEvsMAPProps) {
  const { mode: mode0 = "coin", modes = false, title } = props;
  const [mode, setMode] = useState(mode0);
  return (
    <Frame
      title={title ?? (mode === "coin" ? "Most likely vs most believable" : "The likelihood landscape")}
      desc={mode === "coin" ? "Coin flipping: likelihood, prior and posterior over the heads-chance p." : "A generalized linear model: data, fitted mean curves and the log-likelihood surface."}
      controls={
        modes ? (
          <Pills
            label="Show"
            value={mode}
            options={[
              { v: "coin", label: "Coin" },
              { v: "glm", label: "GLM" },
            ]}
            onChange={setMode}
          />
        ) : undefined
      }
    >
      {mode === "coin" ? <Coin {...props} /> : <Glm {...props} />}
    </Frame>
  );
}

function Coin({ flips: f0 = "", pTrue = 0.7, prior = [4, 4], task }: MLEvsMAPProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const [flips, setFlips] = useState<number[]>(() => [...f0.toUpperCase()].filter((c) => c === "H" || c === "T").map((c) => (c === "H" ? 1 : 0)));
  const [ab, setAb] = useState<[number, number]>(prior);
  const rng = useRef(makeRng(5));
  const h = flips.filter(Boolean).length;
  const n = flips.length;
  const est = coinEstimates(h, n, ab[0], ab[1]);
  const gap = Number.isFinite(est.mle) && Number.isFinite(est.map) ? Math.abs(est.mle - est.map) : NaN;
  const value = task?.on === "mle" ? est.mle : task?.on === "map" ? est.map : task?.on === "flips" ? n : task?.on === "heads" ? h : gap;
  const done = useTask(task, value);
  const lLik = useLink("lik");
  const lPrior = useLink("prior");
  const lPost = useLink("post");
  const lMle = useLink("mle");
  const lMap = useLink("map");

  const add = (v: number[]) => {
    setFlips((f) => [...f, ...v]);
    const nh = h + v.filter(Boolean).length;
    announce(`${n + v.length} flips, ${nh} heads.`);
  };
  const W = 400;
  const Hc = 230;
  const PS = Array.from({ length: 201 }, (_, i) => i / 200);
  const X = (p: number) => 20 + p * (W - 40);
  const Y = (v: number) => Hc - 40 - v * (Hc - 80);
  const norm = (ys: number[]) => {
    const m = Math.max(...ys.filter(Number.isFinite));
    return ys.map((v) => (m > 0 ? v / m : 0));
  };
  const logLik = PS.map((p) => (n ? h * Math.log(Math.max(p, 1e-300)) + (n - h) * Math.log(Math.max(1 - p, 1e-300)) : 0));
  const mx = Math.max(...logLik);
  const lik = norm(logLik.map((l) => Math.exp(l - mx)));
  const pri = norm(PS.map((p) => betaPdf(Math.min(1 - 1e-6, Math.max(1e-6, p)), ab[0], ab[1])));
  const pst = norm(PS.map((p) => betaPdf(Math.min(1 - 1e-6, Math.max(1e-6, p)), h + ab[0], n - h + ab[1])));
  const line = (ys: number[]) => ys.map((v, i) => `${i ? "L" : "M"}${X(PS[i]).toFixed(1)},${Y(v).toFixed(1)}`).join("");
  const dot =
    n === 0
      ? { pose: "wave" as const, say: "Flip the coin! Is it fair, or is it a trick coin?" }
      : n - h === 0 && n <= 5
        ? { pose: "oops" as const, say: `${n} head${n > 1 ? "s" : ""}, no tails. The MLE now swears the coin can NEVER land tails. Your hunch (MAP) disagrees.` }
        : n >= 40
          ? { pose: "cheer" as const, say: `With ${n} flips the data drown the hunch: MLE ${fmt(est.mle, 2)} and MAP ${fmt(est.map, 2)} nearly agree.` }
          : { pose: "point" as const, say: "Orange: what the flips alone say. Green: flips plus your hunch. Flip more and watch them meet." };
  const shown = flips.slice(-24);
  return (
    <>
      <TaskBanner task={task} done={done} />
      <div className="mb-2 flex min-h-12 flex-wrap items-center gap-1" aria-label={`Last flips: ${shown.map((v) => (v ? "H" : "T")).join(" ")}`} role="img">
        {shown.length === 0 && <span className="text-sm text-muted">no flips yet</span>}
        {shown.map((v, i) => (
          <motion.span
            key={flips.length - shown.length + i}
            initial={reduced ? false : { rotateY: 540, y: -18, opacity: 0 }}
            animate={{ rotateY: 0, y: 0, opacity: 1 }}
            transition={{ duration: 0.6, ease: "easeOut" }}
            className="grid h-8 w-8 place-items-center rounded-full border-2 font-mono text-sm font-bold"
            style={{ borderColor: v ? "var(--accent)" : "var(--link-1)", color: v ? "var(--accent)" : "var(--link-1)" }}
          >
            {v ? "H" : "T"}
          </motion.span>
        ))}
      </div>
      <svg viewBox={`0 0 ${W} ${Hc}`} className="mx-auto w-full max-w-[560px]" role="img" aria-label={`Curves over p. MLE ${Number.isFinite(est.mle) ? fmt(est.mle, 2) : "undefined"}, MAP ${Number.isFinite(est.map) ? fmt(est.map, 2) : "undefined"}.`}>
        <line x1={X(0)} x2={X(1)} y1={Y(0)} y2={Y(0)} stroke="var(--muted)" />
        {[0, 0.25, 0.5, 0.75, 1].map((p) => (
          <text key={p} x={X(p)} y={Hc - 24} textAnchor="middle" fontSize={11} fill="var(--muted)">
            {p}
          </text>
        ))}
        <text x={X(0.5)} y={Hc - 6} textAnchor="middle" fontSize={11} fill="var(--muted)">
          p = chance of heads →
        </text>
        <path d={`${line(pri)}L${X(1)},${Y(0)}L${X(0)},${Y(0)}Z`} fill="var(--link-1)" opacity={0.1} />
        <path d={line(pri)} fill="none" stroke="var(--link-1)" strokeWidth={lPrior.on ? 4 : 2} strokeDasharray="6 4" {...lPrior.props} />
        {n > 0 && <path d={line(lik)} fill="none" stroke="var(--accent)" strokeWidth={lLik.on ? 5 : 3} {...lLik.props} />}
        {n > 0 && <path d={line(pst)} fill="none" stroke="var(--link-2)" strokeWidth={lPost.on ? 5 : 3} {...lPost.props} />}
        {n > 0 && Number.isFinite(est.mle) && (
          <g {...lMle.props}>
            <line x1={X(est.mle)} x2={X(est.mle)} y1={Y(0)} y2={Y(1.04)} stroke="var(--accent)" strokeWidth={lMle.on ? 3 : 1.5} strokeDasharray="2 3" />
            <text x={X(est.mle)} y={12} textAnchor={est.mle > 0.85 ? "end" : est.mle < 0.15 ? "start" : "middle"} fontSize={11} fill="var(--accent)">
              MLE {fmt(est.mle, 2)}
            </text>
          </g>
        )}
        {n > 0 && Number.isFinite(est.map) && (
          <g {...lMap.props}>
            <line x1={X(est.map)} x2={X(est.map)} y1={Y(0)} y2={Y(1.04)} stroke="var(--link-2)" strokeWidth={lMap.on ? 3 : 1.5} strokeDasharray="2 3" />
            <text x={X(est.map)} y={26} textAnchor={est.map > 0.85 ? "end" : est.map < 0.15 ? "start" : "middle"} fontSize={11} fill="var(--link-2)">
              MAP {fmt(est.map, 2)}
            </text>
          </g>
        )}
      </svg>
      <div className="mt-2 flex flex-wrap items-center gap-2">
        <Button onClick={() => add([1])}>Heads</Button>
        <Button onClick={() => add([0])}>Tails</Button>
        <Button onClick={() => add([rng.current() < pTrue ? 1 : 0])}>🪙 Toss</Button>
        <Button onClick={() => add(Array.from({ length: 10 }, () => (rng.current() < pTrue ? 1 : 0)))}>Toss ×10</Button>
        <Button onClick={() => setFlips([])}>Clear</Button>
      </div>
      <div className="mt-2">
        <Pills
          label="Your hunch"
          value={PRIORS.find((p) => p.ab[0] === ab[0] && p.ab[1] === ab[1])?.v ?? "custom"}
          options={PRIORS.map((p) => ({ v: p.v, label: p.label }))}
          onChange={(v) => setAb(PRIORS.find((p) => p.v === v)!.ab)}
        />
      </div>
      <div className="mt-3 grid grid-cols-2 gap-1.5 text-sm sm:grid-cols-4">
        <Readout label="heads / flips" value={`${h} / ${n}`} color="var(--ink)" />
        <Readout label="MLE  h/n" value={Number.isFinite(est.mle) ? fmt(est.mle, 3) : "—"} color="var(--accent)" linkProps={lMle.props} on={lMle.on} />
        <Readout label="MAP" value={Number.isFinite(est.map) ? fmt(est.map, 3) : "—"} color="var(--link-2)" linkProps={lMap.props} on={lMap.on} />
        <Readout label="posterior mean" value={fmt(est.mean, 3)} color="var(--link-2)" />
      </div>
      <div className="mt-2">
        <Mascot pose={dot.pose} say={dot.say} size={48} />
      </div>
    </>
  );
}

function Glm({ family: fam0 = "poisson", families = true, lambda: lam0 = 0, points: given, task }: MLEvsMAPProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const [fam, setFam] = useState<Family>(fam0);
  const [data, setData] = useState<XY[]>(given ?? DEFAULT_DATA[fam0]);
  const [lam, setLam] = useState(lam0);
  const [guess, setGuess] = useState<[number, number] | null>(null);
  const [steps, setSteps] = useState(99);
  useEffect(() => {
    if (steps >= 25 || reduced) return;
    const id = setTimeout(() => setSteps((s) => s + 1), 450);
    return () => clearTimeout(id);
  }, [steps, reduced]);
  const x = data.map((d) => d.x);
  const y = data.map((d) => d.y);
  const mle = useMemo(() => glmIRLS(fam, x, y, 0), [fam, x, y]);  
  const map = useMemo(() => glmIRLS(fam, x, y, lam), [fam, x, y, lam]);  
  const grid = useMemo(() => {
    const g = new Float32Array(NG * NG);
    let best = -Infinity;
    for (let j = 0; j < NG; j++)
      for (let i = 0; i < NG; i++) {
        const b0 = -BR + (2 * BR * (i + 0.5)) / NG;
        const b1 = BR - (2 * BR * (j + 0.5)) / NG;
        const v = glmLogLik(fam, x, y, b0, b1);
        g[j * NG + i] = v;
        best = Math.max(best, v);
      }
    const T = 2 + 1.5 * x.length; // temper so the hill is visible, not a pin-point
    for (let k = 0; k < g.length; k++) g[k] = Math.exp((g[k] - best) / T);
    return g;
  }, [fam, x, y]);  
  const escaped = !mle.converged || Math.max(Math.abs(mle.beta[0]), Math.abs(mle.beta[1])) > BR;
  const guessLL = guess ? glmLogLik(fam, x, y, guess[0], guess[1]) : NaN;
  const gap = Math.hypot(mle.beta[0] - map.beta[0], mle.beta[1] - map.beta[1]);
  const value = task?.on === "beta1" ? mle.beta[1] : task?.on === "ll" ? guessLL : task?.on === "map" ? map.beta[1] : task?.on === "mle" ? mle.beta[1] : gap;
  const done = useTask(task, value);
  const lLik = useLink("lik");
  const lPrior = useLink("prior");
  const lMle = useLink("mle");
  const lMap = useLink("map");

  // scatter
  const W = 300;
  const Hs = 240;
  const [y0, y1] = YR[fam];
  const SX = (v: number) => 22 + ((v + 2.5) / 5) * (W - 32);
  const SY = (v: number) => Hs - 20 - ((v - y0) / (y1 - y0)) * (Hs - 30);
  const ISX = (px: number) => clamp(((px - 22) / (W - 32)) * 5 - 2.5, -2.5, 2.5);
  const ISY = (py: number) => y0 + ((Hs - 20 - py) / (Hs - 30)) * (y1 - y0);
  const curve = (b: [number, number]) =>
    Array.from({ length: 81 }, (_, i) => -2.5 + (5 * i) / 80)
      .map((v, i) => `${i ? "L" : "M"}${SX(v).toFixed(1)},${SY(clamp(glmMean(fam, b[0] + b[1] * v), y0 - 2, y1 + 2)).toFixed(1)}`)
      .join("");
  const svg = useRef<SVGSVGElement>(null);
  const drag = useRef<number | null>(null);
  const [sel, setSel] = useState(0);
  const move = (i: number, nx: number, ny: number) => setData((d) => d.map((p, j) => (j === i ? { x: Math.round(nx * 20) / 20, y: snap(fam, ny) } : p)));

  // surface
  const B = 240;
  const BX = (b: number) => ((b + BR) / (2 * BR)) * B;
  const BY = (b: number) => ((BR - b) / (2 * BR)) * B;
  const shownPath = map.path.slice(0, Math.min(map.path.length, steps + 1));
  const surf = useRef<SVGSVGElement>(null);

  const dot = escaped
    ? lam > 0
      ? { pose: "point" as const, say: "The data can be split perfectly, so the MLE runs off to infinity. The prior's pull keeps the MAP (green) home." }
      : { pose: "oops" as const, say: "Perfectly separable data: the likelihood keeps climbing forever. The MLE escapes off the map! Try a prior." }
    : lam > 0
      ? { pose: "think" as const, say: "The prior (blue circles) pulls the answer toward 0. Green = MAP: a little less likely, a lot more stable." }
      : { pose: "point" as const, say: "Brighter = more likely. IRLS takes Newton steps uphill to the brightest spot: the MLE." };

  return (
    <>
      <TaskBanner task={task} done={done} />
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-[1.2fr_1fr]">
        <div>
          <div className="mb-1 text-[11px] uppercase tracking-wider text-muted">data and fitted mean</div>
          <div
            role="group"
            tabIndex={0}
            aria-label={`${data.length} data points. Tab here, then left and right arrows pick a point, up and down change its value.`}
            onKeyDown={(e) => {
              const p = data[sel];
              if (!p) return;
              const step = fam === "gaussian" ? 0.2 : 1;
              if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
                e.preventDefault();
                setSel((s) => (s + (e.key === "ArrowRight" ? 1 : data.length - 1)) % data.length);
              } else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
                e.preventDefault();
                move(sel, p.x, p.y + (e.key === "ArrowUp" ? step : -step));
              }
            }}
            className="rounded-lg outline-offset-2"
          >
            <svg
              ref={svg}
              viewBox={`0 0 ${W} ${Hs}`}
              className="w-full touch-none select-none rounded-lg border border-line"
              aria-hidden
              onPointerDown={(e) => {
                const [px, py] = svgXY(e, svg.current, W, Hs);
                let best = -1;
                let bd = 18;
                data.forEach((p, i) => {
                  const d = Math.hypot(SX(p.x) - px, SY(p.y) - py);
                  if (d < bd) {
                    bd = d;
                    best = i;
                  }
                });
                if (best >= 0) {
                  drag.current = best;
                  setSel(best);
                  (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
                }
              }}
              onPointerMove={(e) => {
                if (drag.current === null) return;
                const [px, py] = svgXY(e, svg.current, W, Hs);
                move(drag.current, ISX(px), ISY(py));
              }}
              onPointerUp={() => {
                drag.current = null;
                announce(`MLE slope ${fmt(mle.beta[1], 2)}.`);
              }}
            >
              <line x1={SX(-2.5)} x2={SX(2.5)} y1={SY(0)} y2={SY(0)} stroke="var(--muted)" />
              {(fam === "bernoulli" ? [0, 1] : fam === "poisson" ? [0, 5, 10] : [-4, 0, 4]).map((v) => (
                <text key={v} x={18} y={SY(v) + 4} textAnchor="end" fontSize={10} fill="var(--muted)">
                  {v}
                </text>
              ))}
              {guess && <path d={curve(guess)} fill="none" stroke="var(--ink)" strokeWidth={1.5} strokeDasharray="4 4" />}
              {!escaped && <path d={curve(mle.beta)} fill="none" stroke="var(--accent)" strokeWidth={lMle.on ? 5 : 3} {...lMle.props} />}
              {lam > 0 && <path d={curve(map.beta)} fill="none" stroke="var(--link-2)" strokeWidth={lMap.on ? 5 : 3} {...lMap.props} />}
              {data.map((p, i) => (
                <circle key={i} cx={SX(p.x)} cy={SY(p.y)} r={i === sel ? 8 : 6.5} fill="var(--ink)" stroke={i === sel ? "var(--accent)" : "var(--surface)"} strokeWidth={2} />
              ))}
            </svg>
          </div>
        </div>
        <div>
          <div className="mb-1 text-[11px] uppercase tracking-wider text-muted">log-likelihood over (β₀, β₁)</div>
          <div className="relative mx-auto aspect-square w-full max-w-[280px] overflow-hidden rounded-lg border border-line" {...lLik.props}>
            <Heatmap grid={grid} n={NG} mode="regression" strength={lLik.on ? 0.95 : 0.75} className="absolute inset-0 h-full w-full" />
            <svg
              ref={surf}
              viewBox={`0 0 ${B} ${B}`}
              className="absolute inset-0 h-full w-full cursor-crosshair touch-none"
              role="group"
              aria-label="Likelihood surface: click to try your own intercept and slope"
              onPointerDown={(e) => {
                const [px, py] = svgXY(e, surf.current, B, B);
                const g: [number, number] = [(px / B) * 2 * BR - BR, BR - (py / B) * 2 * BR];
                setGuess(g);
                announce(`Your guess: intercept ${fmt(g[0])}, slope ${fmt(g[1])}, log-likelihood ${fmt(glmLogLik(fam, x, y, g[0], g[1]), 1)}.`);
              }}
            >
              <line x1={BX(0)} x2={BX(0)} y1={0} y2={B} stroke="var(--ink)" strokeOpacity={0.25} />
              <line y1={BY(0)} y2={BY(0)} x1={0} x2={B} stroke="var(--ink)" strokeOpacity={0.25} />
              <text x={B - 4} y={BY(0) - 4} textAnchor="end" fontSize={10} fill="var(--muted)">
                β₀ →
              </text>
              <text x={BX(0) + 4} y={11} fontSize={10} fill="var(--muted)">
                β₁ ↑
              </text>
              {lam > 0 &&
                [1, 2, 3].map((k) => (
                  <circle key={k} cx={BX(0)} cy={BY(0)} r={(k / Math.sqrt(lam)) * (B / (2 * BR))} fill="none" stroke="var(--link-1)" strokeWidth={lPrior.on ? 3 : 1.5} strokeDasharray="5 4" {...lPrior.props} />
                ))}
              {shownPath.length > 1 && (
                <polyline points={shownPath.map((b) => `${BX(clamp(b[0], -BR * 1.5, BR * 1.5))},${BY(clamp(b[1], -BR * 1.5, BR * 1.5))}`).join(" ")} fill="none" stroke="var(--ink)" strokeWidth={1.5} />
              )}
              {shownPath.map((b, i) => (
                <circle key={i} cx={BX(clamp(b[0], -BR * 1.5, BR * 1.5))} cy={BY(clamp(b[1], -BR * 1.5, BR * 1.5))} r={2.5} fill="var(--ink)" />
              ))}
              {!escaped && (
                <path
                  d={`M${BX(mle.beta[0])},${BY(mle.beta[1]) - 9}l2.6,5.4 6,0.9 -4.3,4.2 1,6 -5.3,-2.8 -5.3,2.8 1,-6 -4.3,-4.2 6,-0.9z`}
                  fill="var(--accent)"
                  stroke="var(--surface)"
                  {...lMle.props}
                />
              )}
              {lam > 0 && <circle cx={BX(clamp(map.beta[0], -BR, BR))} cy={BY(clamp(map.beta[1], -BR, BR))} r={6} fill="var(--link-2)" stroke="var(--surface)" strokeWidth={2} {...lMap.props} />}
              {guess && <circle cx={BX(guess[0])} cy={BY(guess[1])} r={5} fill="none" stroke="var(--ink)" strokeWidth={2} />}
            </svg>
          </div>
        </div>
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-3">
        {families && (
          <Pills
            label="Family"
            value={fam}
            options={[
              { v: "gaussian", label: "Gaussian · identity" },
              { v: "bernoulli", label: "Bernoulli · logit" },
              { v: "poisson", label: "Poisson · log" },
            ]}
            onChange={(f) => {
              setFam(f);
              setData(DEFAULT_DATA[f]);
              setGuess(null);
            }}
          />
        )}
        <span {...lPrior.props} className="contents">
          <Slider label="prior λ" value={lam} min={0} max={5} step={0.1} onChange={setLam} format={(v) => fmt(v, 1)} color="var(--link-1)" />
        </span>
        <Button onClick={() => setSteps(reduced ? 99 : 0)}>▶ Newton steps (IRLS)</Button>
        {fam === "bernoulli" && <Button onClick={() => setData(DEFAULT_DATA.bernoulli.map((p) => ({ ...p, y: p.x > 0 ? 1 : 0 })))}>Make it separable</Button>}
        <Button onClick={() => { setData(DEFAULT_DATA[fam]); setGuess(null); }}>Reset data</Button>
      </div>
      <div className="mt-3 grid grid-cols-2 gap-1.5 text-sm sm:grid-cols-4">
        <Readout label="MLE (β₀, β₁)" value={escaped ? "→ ∞" : `${fmt(mle.beta[0], 2)}, ${fmt(mle.beta[1], 2)}`} color="var(--accent)" linkProps={lMle.props} on={lMle.on} />
        <Readout label="MAP (β₀, β₁)" value={lam > 0 ? `${fmt(map.beta[0], 2)}, ${fmt(map.beta[1], 2)}` : "= MLE (λ = 0)"} color="var(--link-2)" linkProps={lMap.props} on={lMap.on} />
        <Readout label="max log-lik" value={escaped ? "→ 0" : fmt(glmLogLik(fam, x, y, ...mle.beta), 2)} color="var(--accent)" />
        <Readout label="your click" value={guess ? fmt(guessLL, 2) : "click the map"} color="var(--ink)" />
      </div>
      <div className="mt-2">
        <Mascot pose={dot.pose} say={dot.say} size={48} />
      </div>
    </>
  );
}

export const demo: MLEvsMAPProps = { mode: "coin", flips: "HHT", modes: true };
