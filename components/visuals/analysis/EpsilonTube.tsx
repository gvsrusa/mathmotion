"use client";
// @visual view
// @height 640
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { SEQUENCES, firstUniformN, supDistance, type SeqPreset } from "@/lib/math/analysis";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { useMinFont } from "./useMinFont";

const W = 600;
const H = 300;
const NMAX = 60;
const SUB = "₀₁₂₃₄₅₆₇₈₉";
const sub = (k: number) => String(k).split("").map((d) => SUB[Number(d)]).join("");
const VIEW: Record<SeqPreset, [number, number]> = { pow: [-0.15, 1.2], powc: [-0.15, 1.2], bump: [-0.15, 0.6], sinn: [-1.1, 1.1], taylor: [-1, 8] };

export type EpsilonTubeProps = {
  /** "pow" xⁿ on [0,1] (not uniform), "powc" xⁿ on [0, 0.9] (uniform), "bump" n·x·e^(−nx) (not uniform), "sinn" sin(nx)/n (uniform), "taylor" Taylor polynomials of eˣ on [−2, 2] (uniform). */
  preset?: SeqPreset;
  n?: number;
  eps?: number;
  /** Show the preset buttons (default true). */
  switchable?: boolean;
  title?: string;
  /** `on`: "n", "eps", "sup" (sup |f_n − f|), "inside" (1 if the whole graph of f_n lies in the tube). */
  task?: TaskSpec & { on?: "n" | "eps" | "sup" | "inside" };
};

/**
 * Uniform convergence as an ε-tube. The limit f (orange) is wrapped in the band f ± ε; the graph
 * of f_n (blue) is solid inside the tube and dashed on a red glow where it escapes. The vertical bar marks
 * where |f_n − f| is largest — its length is sup |f_n − f|. f_n → f uniformly when, for every ε,
 * all f_n from some N on fit entirely inside the tube. The strip chart underneath plots
 * sup |f_n − f| against n with the ε line (green bars are below ε): it must drop below ε and stay there.
 * Links: "f" (5) the limit, "fn" (1) the current f_n, "eps" (3) the tube, "sup" (4) the sup bar.
 */
export function EpsilonTube({ preset = "pow", n: n0 = 5, eps: eps0 = 0.1, switchable = true, title = "The ε-tube", task }: EpsilonTubeProps) {
  const [pre, setPre] = useState<SeqPreset>(preset);
  const [n, setN] = useState(n0);
  const [eps, setEps] = useState(eps0);
  const [playing, setPlaying] = useState(false);
  const acc = useRef(0);
  const announce = useAnnounce();
  const lk = { f: useLink("f"), fn: useLink("fn"), eps: useLink("eps"), sup: useLink("sup") };
  const [svgRef, fs] = useMinFont(W, 17);
  const fam = SEQUENCES[pre];
  const [a, b] = fam.domain;
  const [y0, y1] = VIEW[pre];
  const sx = (x: number) => 30 + ((W - 50) * (x - a)) / (b - a);
  const sy = (y: number) => H - 20 - ((H - 40) * (y - y0)) / (y1 - y0);
  const clampY = (y: number) => Math.max(-50, Math.min(H + 50, sy(y)));

  const { sup, at } = useMemo(() => supDistance(fam, n), [fam, n]);
  const sups = useMemo(() => Array.from({ length: NMAX }, (_, k) => supDistance(fam, k + 1, 801).sup), [fam]);
  const N = useMemo(() => firstUniformN(fam, eps, NMAX), [fam, eps]);
  const inside = sup < eps;
  const value = task?.on === "eps" ? eps : task?.on === "sup" ? sup : task?.on === "inside" ? (inside ? 1 : 0) : n;
  const done = useTask(task, value);

  useRaf(playing, (dt) => {
    acc.current += dt;
    if (acc.current > 0.25) {
      acc.current = 0;
      setN((v) => (v >= NMAX ? 1 : v + 1));
    }
  });

  const samples = 500;
  const { fPath, tubeTop, tubeBot, ok, bad } = useMemo(() => {
    const xs = Array.from({ length: samples + 1 }, (_, i) => a + ((b - a) * i) / samples);
    // the limit of xⁿ on [0,1] jumps at 1: draw it as two pieces
    const fPath = xs.map((x, i) => `${i && !(pre === "pow" && x === 1) ? "L" : "M"}${sx(x).toFixed(1)},${clampY(fam.f(x)).toFixed(1)}`).join("");
    const tubeTop = xs.map((x) => `${sx(x).toFixed(1)},${clampY(fam.f(x) + eps).toFixed(1)}`);
    const tubeBot = xs.map((x) => `${sx(x).toFixed(1)},${clampY(fam.f(x) - eps).toFixed(1)}`).reverse();
    let ok = "";
    let bad = "";
    let prevIn: boolean | null = null;
    xs.forEach((x, i) => {
      const y = fam.fn(n, x);
      const isIn = Math.abs(y - fam.f(x)) < eps;
      const pt = `${sx(x).toFixed(1)},${clampY(y).toFixed(1)}`;
      if (i === 0 || isIn !== prevIn) {
        if (i > 0) {
          // continue the previous run to this point so the curve has no holes
          if (prevIn) ok += `L${pt}`;
          else bad += `L${pt}`;
        }
        if (isIn) ok += `M${pt}`;
        else bad += `M${pt}`;
      } else if (isIn) ok += `L${pt}`;
      else bad += `L${pt}`;
      prevIn = isIn;
    });
    return { fPath, tubeTop, tubeBot, ok, bad };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [fam, n, eps, pre]);

  const fAt = pre === "pow" ? 0 : fam.f(at);
  const fnAt = fam.fn(n, at);
  const ticks = pre === "sinn" ? [0, Math.PI, 2 * Math.PI] : pre === "taylor" ? [-2, -1, 0, 1, 2] : pre === "bump" ? [0, 1, 2, 3] : pre === "powc" ? [0, 0.3, 0.6, 0.9] : [0, 0.5, 1];

  // sup-norm strip chart
  const CW = W;
  const CH = Math.round(92 + fs);
  const smax = Math.max(eps * 1.5, ...sups.slice(0, 6)) * 1.05;
  const cx = (k: number) => 30 + ((CW - 50) * (k - 1)) / (NMAX - 1);
  const cy = (v: number) => CH - 18 - ((CH - 44) * Math.min(v, smax)) / smax;

  return (
    <Frame
      title={title}
      desc={`f_n = ${fam.label}, limit ${fam.limitLabel}. n = ${n}, ε = ${fmt(eps, 3)}. sup |f_n − f| = ${fmt(sup, 4)} at x ≈ ${fmt(at, 3)}; ${inside ? "the whole graph is inside the tube" : "the graph escapes the tube"}. ${N === null ? `No N ≤ ${NMAX} works for this ε.` : `From n = ${N} on, every f_n fits.`}`}
      controls={
        <>
          {switchable && (
            <div className="flex w-full flex-wrap gap-2" role="group" aria-label="Sequence of functions">
              {(Object.keys(SEQUENCES) as SeqPreset[]).map((p) => (
                <Button key={p} onClick={() => setPre(p)} pressed={pre === p}>
                  {SEQUENCES[p].label}
                </Button>
              ))}
            </div>
          )}
          <Slider label="n" value={n} min={1} max={NMAX} onChange={(v) => { setN(v); setPlaying(false); }} color="var(--link-1)" />
          <Slider label="ε" value={Number(Math.log10(eps).toFixed(3))} min={-2} max={0} step={0.01} onChange={(v) => setEps(10 ** v)} format={(v) => fmt(10 ** v, 3)} color="var(--link-3)" />
          <PlayButton playing={playing} onToggle={() => setPlaying(!playing)} />
          {!task && (
            <Button
              onClick={() => {
                setPlaying(false);
                if (N !== null) setN(N);
                announce(N === null ? `No N up to ${NMAX}: the sup never drops below ε = ${fmt(eps, 3)}.` : `n = N = ${N}: from here on sup |f_n − f| < ${fmt(eps, 3)}.`);
              }}
            >
              Jump to N(ε)
            </Button>
          )}
          <p className="w-full font-mono text-sm tabular-nums" aria-live="polite">
            <span style={{ color: "var(--link-4)" }} {...lk.sup.props}>sup|f{sub(n)} − f| = {fmt(sup, 4)}</span>
            <span className="text-muted"> vs </span>
            <span style={{ color: "var(--link-3)" }} {...lk.eps.props}>ε = {fmt(eps, 3)}</span>
            <span className={inside ? "text-ok" : "text-bad"}>{inside ? " · inside the tube ✓" : " · escapes"}</span>
            <br />
            <span className="text-muted">{N === null ? `no N ≤ ${NMAX} works — ${fam.uniform ? "try larger n" : "not uniform"}` : `N(ε) = ${N}`}</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg ref={svgRef} viewBox={`0 0 ${W} ${H}`} className="w-full rounded-xl border border-line" role="img" aria-label={`Graph of f_${n} and the ε-tube around the limit on [${fmt(a, 2)}, ${fmt(b, 2)}]`}>
        <defs>
          <clipPath id="et-clip">
            <rect x={0} y={0} width={W} height={H} />
          </clipPath>
        </defs>
        <g clipPath="url(#et-clip)">
          {y0 < 0 && <line x1={20} x2={W - 10} y1={sy(0)} y2={sy(0)} stroke="var(--muted)" strokeOpacity={0.6} />}
          {ticks.map((t) => (
            <g key={t}>
              <line x1={sx(t)} x2={sx(t)} y1={10} y2={H - 20} stroke="var(--line)" strokeOpacity={0.6} />
              <text x={sx(t)} y={H - 4} fontSize={fs} textAnchor="middle" fill="var(--muted)" className="font-mono">{pre === "sinn" ? ["0", "π", "2π"][ticks.indexOf(t)] : fmt(t, 2)}</text>
            </g>
          ))}
          <polygon points={[...tubeTop, ...tubeBot].join(" ")} fill="var(--link-3)" fillOpacity={lk.eps.on ? 0.32 : 0.16} stroke="none" {...lk.eps.props} />
          <path d={fPath} fill="none" stroke="var(--accent)" strokeWidth={lk.f.on ? 4.5 : 3} {...lk.f.props} />
          {pre === "pow" && <circle cx={sx(1)} cy={sy(1)} r={5} fill="var(--accent)" />}
          {pre === "pow" && <circle cx={sx(1)} cy={sy(0)} r={5} fill="var(--surface)" stroke="var(--accent)" strokeWidth={2} />}
          <g {...lk.fn.props}>
            <path d={bad} fill="none" stroke="var(--bad)" strokeOpacity={0.45} strokeWidth={11} strokeLinecap="round" />
            <path d={ok} fill="none" stroke="var(--link-1)" strokeWidth={lk.fn.on ? 4.5 : 3} />
            <path d={bad} fill="none" stroke="var(--link-1)" strokeWidth={lk.fn.on ? 4.5 : 3} strokeDasharray="7 4" />
          </g>
          <g {...lk.sup.props}>
            <line x1={sx(at)} x2={sx(at)} y1={clampY(fAt)} y2={clampY(fnAt)} stroke="var(--link-4)" strokeWidth={lk.sup.on ? 5 : 3} />
            <circle cx={sx(at)} cy={clampY(fnAt)} r={4} fill="var(--link-4)" />
          </g>
          <text x={W - 12} y={8 + fs} fontSize={fs + 1} textAnchor="end" fill="var(--link-1)">f{sub(n)}</text>
        </g>
      </svg>
      <svg viewBox={`0 0 ${CW} ${CH}`} className="mt-2 w-full rounded-xl border border-line" role="img" aria-label={`sup |f_n − f| for n = 1 to ${NMAX}`}>
        <line x1={30} x2={CW - 20} y1={cy(0)} y2={cy(0)} stroke="var(--muted)" />
        <line x1={30} x2={CW - 20} y1={cy(eps)} y2={cy(eps)} stroke="var(--link-3)" strokeDasharray="5 4" strokeWidth={1.5} />
        <text x={CW - 22} y={cy(eps) - 4} fontSize={fs} textAnchor="end" fill="var(--link-3)">ε</text>
        {sups.map((v, k) => (
          <rect key={k} x={cx(k + 1) - 3} y={cy(v)} width={6} height={Math.max(1, cy(0) - cy(v))} fill={k + 1 === n ? "var(--link-4)" : v < eps ? "var(--ok)" : "var(--muted)"} fillOpacity={k + 1 === n ? 1 : 0.6} />
        ))}
        {N !== null && <line x1={cx(N) - 5} x2={cx(N) - 5} y1={8} y2={cy(0)} stroke="var(--ink)" strokeDasharray="3 3" />}
        <text x={34} y={3 + fs * 0.8} fontSize={fs} fill="var(--muted)">sup |fₙ − f| for n = 1 … {NMAX}</text>
        <text x={cx(1)} y={CH - 2} fontSize={fs - 1} fill="var(--muted)" textAnchor="middle">1</text>
        <text x={cx(NMAX)} y={CH - 2} fontSize={fs - 1} fill="var(--muted)" textAnchor="middle">{NMAX}</text>
      </svg>
    </Frame>
  );
}

export const demo: EpsilonTubeProps = {};
