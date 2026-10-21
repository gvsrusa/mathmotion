"use client";
// @visual view
// @height 980
import { useMemo, useState } from "react";
import { motion } from "motion/react";
import { Frame, Slider, Button, PlayButton, useRaf, fmt } from "../../shared";
import { Mascot } from "../../Mascot";
import { useLink } from "@/components/lesson/LessonContext";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { biasVariance, grid, makeRng, mean, polyEval, polyFit, sampleData, wave } from "@/lib/ml/foundations";
import { Axes, Legend, Stat, clamp, lin, logScale, pts } from "./parts";

export type BiasVarianceDartsProps = {
  /** Starting polynomial degree 0–10 (default 1). */
  degree?: number;
  /** Training points per throw (default 14). */
  n?: number;
  /** Noise σ on the labels (default 0.3). */
  noise?: number;
  /** Darts already thrown when the visual appears (default 8; reduced motion always starts with 20). */
  start?: number;
  /** Show the U-curve chart (default true). */
  curve?: boolean;
  title?: string;
  /** on: "degree", "throws", "bias2" / "variance" / "test" (the Monte-Carlo values at the current degree). */
  task?: TaskSpec & { on?: "degree" | "throws" | "bias2" | "variance" | "test" };
};

const XA = -0.55;
const XB = 0.6;
const MAX_THROWS = 30;
const DEG_MAX = 10;
const BOARD = 0.9; // dartboard radius in error units

/**
 * BiasVarianceDarts — every "throw" draws a brand-new noisy training set from the same hidden curve and fits a
 * degree-d polynomial to it. Left: the hidden curve (dashed), the latest fit (orange), earlier fits (faint grey) and
 * their average (blue). Right: a dartboard where each fit becomes a dart — its sideways miss is the fit's error at
 * point A, its up-down miss the error at point B; the bullseye is the truth. Low degree: darts land together but
 * off-centre (bias). High degree: centred on average but scattered (variance). Change the degree and every past
 * throw is refitted. Below: Monte-Carlo bias², variance, test and training error against degree (the U-curve).
 * Links: "bias" (1 blue), "variance" (4 pink), "test" (5 accent), "train" (2 green), "noise" (3 yellow, σ²).
 */
export function BiasVarianceDarts({ degree: d0 = 1, n = 14, noise = 0.3, start = 8, curve = true, title = "Throwing darts with models", task }: BiasVarianceDartsProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [degree, setDegree] = useState(d0);
  const [throws, setThrows] = useState(reduced ? 20 : start);
  const [playing, setPlaying] = useState(false);
  const [acc, setAcc] = useState(0);

  const sets = useMemo(() => Array.from({ length: MAX_THROWS }, (_, i) => sampleData(makeRng(500 + i), n, noise)), [n, noise]);
  const fits = useMemo(() => sets.map((d) => polyFit(d.x, d.y, degree)), [sets, degree]);
  const curveData = useMemo(() => Array.from({ length: DEG_MAX + 1 }, (_, d) => biasVariance(d, { n, noise, trials: 60 })), [n, noise]);
  const bv = curveData[degree];

  const used = fits.slice(0, throws);
  const darts = used.map((c) => [polyEval(c, XA) - wave(XA), polyEval(c, XB) - wave(XB)] as [number, number]);
  const cx = mean(darts.map((d) => d[0]));
  const cy = mean(darts.map((d) => d[1]));
  const dBias2 = (cx ** 2 + cy ** 2) / 2;
  const dVar = darts.length > 1 ? mean(darts.map((d) => ((d[0] - cx) ** 2 + (d[1] - cy) ** 2) / 2)) : 0;

  const throwOne = () => {
    if (throws >= MAX_THROWS) return false;
    setThrows((t) => t + 1);
    return true;
  };
  useRaf(playing, (dt) => {
    const a = acc + dt;
    if (a > 0.35) {
      setAcc(0);
      if (!throwOne() || throws + 1 >= MAX_THROWS) setPlaying(false);
    } else setAcc(a);
  });

  const tv = task?.on === "throws" ? throws : task?.on === "bias2" ? bv.bias2 : task?.on === "variance" ? bv.variance : task?.on === "test" ? bv.test : degree;
  const done = useTask(task, tv);
  const lBias = useLink("bias");
  const lVar = useLink("variance");
  const lTest = useLink("test");
  const lTrain = useLink("train");
  const lNoise = useLink("noise");

  const verdict =
    bv.bias2 > 2 * bv.variance && bv.bias2 > 0.03
      ? { pose: "think" as const, say: "Darts bunch together but miss the middle: too simple (high bias)." }
      : bv.variance > 2 * bv.bias2 && bv.variance > 0.1
        ? { pose: "oops" as const, say: "Darts fly everywhere: the wiggly model copies the noise (high variance)." }
        : { pose: "cheer" as const, say: "Close to the bullseye and tight. That's the sweet spot!" };

  // fit panel
  const W = 360;
  const FH = 230;
  const sx = lin(-1, 1, 26, W - 8);
  const sy = lin(-2.2, 2.2, FH - 18, 8);
  const gx = grid(121);
  const last = used[used.length - 1];
  const avg = gx.map((x) => mean(used.map((c) => polyEval(c, x))));
  const cut = (v: number) => (Math.abs(v) <= 2.25 ? v : NaN);
  const latest = sets[Math.max(0, throws - 1)];

  // board
  const B = 220;
  const bs = (v: number) => B / 2 + (clamp(v, -BOARD, BOARD) / BOARD) * (B / 2 - 10);
  const bsy = (v: number) => B / 2 - (clamp(v, -BOARD, BOARD) / BOARD) * (B / 2 - 10);
  const onRim = (d: [number, number]) => Math.abs(d[0]) > BOARD || Math.abs(d[1]) > BOARD;

  const desc = `Degree ${degree}, ${throws} throws. Darts centre off by ${fmt(Math.sqrt(cx * cx + cy * cy), 2)}; spread ${fmt(Math.sqrt(dVar), 2)}. Monte-Carlo bias squared ${fmt(bv.bias2, 3)}, variance ${fmt(bv.variance, 3)}, test error ${fmt(bv.test, 3)}.`;

  return (
    <Frame
      title={title}
      desc={desc}
      controls={
        <>
          <Slider
            label="degree"
            value={degree}
            min={0}
            max={DEG_MAX}
            step={1}
            onChange={(v) => {
              setDegree(v);
              announce(`Degree ${v}: bias squared ${fmt(curveData[v].bias2, 3)}, variance ${fmt(curveData[v].variance, 3)}.`);
            }}
            color="var(--accent)"
          />
          <Button onClick={() => throwOne()}>Throw a dart (new data)</Button>
          <PlayButton playing={playing} onToggle={() => setPlaying(!playing && throws < MAX_THROWS)} />
          <Button onClick={() => setThrows(1)}>Clear board</Button>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="grid grid-cols-1 items-start gap-3 sm:grid-cols-[1.5fr_1fr]">
        <svg viewBox={`0 0 ${W} ${FH}`} className="w-full" role="img" aria-label={`Degree ${degree} fits to ${throws} different training sets`}>
          <Axes sx={sx} sy={sy} xTicks={[-1, 0, 1]} yTicks={[-2, 0, 2]} />
          {[XA, XB].map((x, i) => (
            <g key={x}>
              <line x1={sx(x)} x2={sx(x)} y1={sy(2.2)} y2={sy(-2.2)} stroke="var(--muted)" strokeDasharray="1 3" />
              <text x={sx(x)} y={sy(-2.2) - 3} textAnchor="middle" fontSize={11} fill="var(--muted)">
                {i ? "B" : "A"}
              </text>
            </g>
          ))}
          {used.slice(0, -1).map((c, i) => (
            <polyline key={i} points={pts(gx, gx.map((x) => cut(polyEval(c, x))), sx, sy)} fill="none" stroke="var(--muted)" strokeOpacity={0.45} strokeWidth={1.2} />
          ))}
          <polyline points={pts(gx, gx.map(wave), sx, sy)} fill="none" stroke="var(--ink)" strokeWidth={2} strokeDasharray="5 4" />
          {throws > 1 && <polyline points={pts(gx, avg.map(cut), sx, sy)} fill="none" stroke="var(--link-1)" strokeWidth={lBias.on ? 4.5 : 2.5} {...lBias.props} />}
          {latest.x.map((x, i) => (
            <circle key={i} cx={sx(x)} cy={sy(latest.y[i])} r={3.5} fill="var(--accent)" opacity={0.75} />
          ))}
          {last && <polyline points={pts(gx, gx.map((x) => cut(polyEval(last, x))), sx, sy)} fill="none" stroke="var(--accent)" strokeWidth={2.8} />}
        </svg>
        <div className="mx-auto w-full max-w-64">
          <svg viewBox={`0 0 ${B} ${B}`} className="w-full" role="img" aria-label={`Dartboard with ${throws} darts; their centre is ${fmt(Math.sqrt(cx * cx + cy * cy), 2)} from the bullseye`}>
            {[5, 4, 3, 2, 1].map((k) => (
              <circle key={k} cx={B / 2} cy={B / 2} r={(k / 5) * (B / 2 - 10)} fill={k % 2 ? "var(--surface)" : "var(--line)"} fillOpacity={k % 2 ? 1 : 0.5} stroke="var(--line)" />
            ))}
            <circle cx={B / 2} cy={B / 2} r={8} fill="var(--ink)" />
            <text x={6} y={B - 6} fontSize={10} fill="var(--muted)">
              ← miss at A →
            </text>
            <text x={B - 6} y={14} textAnchor="end" fontSize={10} fill="var(--muted)">
              ↕ miss at B
            </text>
            <g {...lVar.props}>
              {darts.length > 1 && (
                <circle cx={bs(cx)} cy={bsy(cy)} r={(Math.sqrt(dVar * 2) / BOARD) * (B / 2 - 10)} fill="var(--link-4)" fillOpacity={0.12} stroke="var(--link-4)" strokeWidth={lVar.on ? 3 : 1.2} strokeDasharray="3 3" />
              )}
            </g>
            {darts.map((d, i) => {
              const newest = i === darts.length - 1;
              return (
                <motion.g key={`${i}-${degree}`} initial={newest && !reduced ? { opacity: 0, scale: 3 } : false} animate={{ opacity: 1, scale: 1 }} transition={{ duration: 0.35 }} style={{ transformOrigin: `${bs(d[0])}px ${bsy(d[1])}px` }}>
                  <line x1={bs(d[0]) - 5} x2={bs(d[0]) + 5} y1={bsy(d[1]) - 5} y2={bsy(d[1]) + 5} stroke={newest ? "var(--accent)" : "var(--ink)"} strokeWidth={newest ? 3 : 2} />
                  <line x1={bs(d[0]) - 5} x2={bs(d[0]) + 5} y1={bsy(d[1]) + 5} y2={bsy(d[1]) - 5} stroke={newest ? "var(--accent)" : "var(--ink)"} strokeWidth={newest ? 3 : 2} />
                  {onRim(d) && <circle cx={bs(d[0])} cy={bsy(d[1])} r={7} fill="none" stroke="var(--bad)" />}
                </motion.g>
              );
            })}
            {darts.length > 1 && (
              <g {...lBias.props}>
                <line x1={B / 2} y1={B / 2} x2={bs(cx)} y2={bsy(cy)} stroke="var(--link-1)" strokeWidth={lBias.on ? 4 : 2.5} />
                <circle cx={bs(cx)} cy={bsy(cy)} r={5} fill="var(--link-1)" stroke="var(--surface)" strokeWidth={1.5} />
              </g>
            )}
          </svg>
          <div className="mt-1 grid grid-cols-2 gap-1.5">
            <Stat label="average miss²" value={fmt(dBias2, 3)} color="var(--link-1)" note="bias² (your darts)" />
            <Stat label="spread²" value={fmt(dVar, 3)} color="var(--link-4)" note="variance (your darts)" />
          </div>
        </div>
      </div>
      <Legend
        items={[
          { label: "hidden rule", color: "var(--ink)", dash: true },
          { label: "latest fit", color: "var(--accent)" },
          { label: "earlier fits", color: "var(--muted)" },
          { label: "average fit (its gap to the rule is bias)", color: "var(--link-1)" },
        ]}
      />
      <div className="mt-2">
        <Mascot pose={verdict.pose} say={verdict.say} size={48} />
      </div>
      {curve && <UCurve data={curveData} degree={degree} noise={noise} links={{ lBias, lVar, lTest, lTrain, lNoise }} />}
    </Frame>
  );
}

function UCurve({
  data,
  degree,
  noise,
  links,
}: {
  data: ReturnType<typeof biasVariance>[];
  degree: number;
  noise: number;
  links: Record<"lBias" | "lVar" | "lTest" | "lTrain" | "lNoise", ReturnType<typeof useLink>>;
}) {
  const W = 360;
  const H = 200;
  const ds = data.map((d) => d.degree);
  const sx = lin(0, DEG_MAX, 36, W - 10);
  const sy = logScale(0.001, 10, H - 34, 10);
  const series = [
    { k: "bias2" as const, label: "bias²", c: "var(--link-1)", l: links.lBias },
    { k: "variance" as const, label: "variance", c: "var(--link-4)", l: links.lVar },
    { k: "test" as const, label: "test error", c: "var(--accent)", l: links.lTest },
    { k: "train" as const, label: "training error", c: "var(--link-2)", l: links.lTrain, dash: true },
  ];
  const best = data.reduce((b, d) => (d.test < data[b].test ? d.degree : b), 0);
  return (
    <div className="mt-3">
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={`Bias squared falls and variance rises with degree; test error is lowest at degree ${best}`}>
        <Axes sx={sx} sy={sy} xTicks={ds} yTicks={[0.001, 0.01, 0.1, 1, 10]} yLog xLabel="polynomial degree (model wiggliness)" yLabel="error (log scale)" />
        <line x1={sx(0)} x2={sx(DEG_MAX)} y1={sy(noise * noise)} y2={sy(noise * noise)} stroke="var(--link-3)" strokeDasharray="2 3" strokeWidth={links.lNoise.on ? 3.5 : 1.2} {...links.lNoise.props} />
        <text x={sx(0.1)} y={sy(noise * noise) + 12} textAnchor="start" fontSize={10} fill="var(--link-3)">
          noise σ² (no model can beat it)
        </text>
        <line x1={sx(degree)} x2={sx(degree)} y1={sy(0.001)} y2={sy(10)} stroke="var(--accent)" strokeOpacity={0.45} strokeWidth={6} />
        {series.map((s) => (
          <polyline key={s.k} points={pts(ds, data.map((d) => d[s.k]), sx, sy)} fill="none" stroke={s.c} strokeWidth={s.l.on ? 4.5 : 2.3} strokeDasharray={s.dash ? "5 3" : undefined} {...s.l.props} />
        ))}
        {series.map((s) => (
          <circle key={s.k} cx={sx(degree)} cy={sy(data[degree][s.k])} r={4.5} fill={s.c} stroke="var(--surface)" strokeWidth={1.5} />
        ))}
      </svg>
      <Legend items={series.map((s) => ({ label: `${s.label} ${fmt(data[degree][s.k], 3)}`, color: s.c, dash: s.dash }))} />
    </div>
  );
}

export const demo: BiasVarianceDartsProps = { degree: 1 };
