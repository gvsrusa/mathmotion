"use client";
// @visual view
// @height 720
import { useMemo, useState } from "react";
import { Button, Frame } from "../../shared";
import { SimButtons } from "../../probability/parts";
import { useSim } from "../../probability/useSim";
import { NodeIcon, pc } from "./parts";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { exactMarginals, gibbsSweep, lwSample, morningNet, priorSample, type Evidence } from "@/lib/ml/prob";
import type { Rng } from "@/lib/math/probability";

type EvId = "late" | "wet" | "rare";
const EVIDENCE: Record<EvId, { label: string; ev: Record<number, 0 | 1> }> = {
  late: { label: "Dot was late", ev: { 4: 1 } },
  wet: { label: "late + wet shoes", ev: { 4: 1, 3: 1 } },
  rare: { label: "rare: wet shoes, overslept, no frown", ev: { 3: 1, 1: 1, 5: 0 } },
};

export type SamplerRaceProps = {
  /** Evidence preset: "late", "wet" (late and wet shoes) or "rare" (an unlikely combination: P(e) ≈ 1.2%). */
  evidence?: EvId;
  /** Show the evidence picker (default true). */
  picker?: boolean;
  seed?: number;
  title?: string;
  /** on: "samples" = mornings imagined; "kept" = share of rejection samples kept; "errRej" / "errLW" / "errGibbs" =
   *  |estimate − exact| for that method (NaN until it has an estimate). */
  task?: TaskSpec & { on?: "samples" | "kept" | "errRej" | "errLW" | "errGibbs" };
};

const QUERY = 0; // rain
const STRIP = 28;
const CHECKS = (() => {
  const s = new Set<number>();
  for (let k = 0; k <= 60; k++) s.add(Math.round(10 ** ((k / 60) * 4.4)));
  return s;
})();

type Morning = { x: number[]; kept: boolean; w: number };
type State = {
  n: number;
  rej: { kept: number; hits: number };
  lw: { sw: number; swx: number; sw2: number };
  gibbs: { x: number[]; hits: number };
  hist: { n: number; rej: number; lw: number; gibbs: number }[];
  strip: Morning[];
};

/**
 * SamplerRace — three ways to answer "did it rain?" by imagining mornings, raced against the exact answer.
 * Rejection sampling imagines whole mornings from the network and throws away the ones that disagree with what was
 * seen (faded columns with ✗ in the strip); likelihood weighting forces the evidence and weights each morning by how
 * likely that evidence was; Gibbs sampling changes one fact at a time in a single evolving morning (MCMC). The chart
 * plots each running estimate against the number of mornings (log scale) with the exact answer as the orange line.
 * The "rare" evidence keeps only about 1 morning in 80, so rejection sampling starves. Links: "exact" (5 accent),
 * "rej" (1 blue), "lw" (2 green), "gibbs" (4 pink).
 */
export function SamplerRace({ evidence: e0 = "late", picker = true, seed = 21, title = "Imagine mornings until the answer settles", task }: SamplerRaceProps) {
  const announce = useAnnounce();
  const net = useMemo(() => morningNet(), []);
  const [eid, setEid] = useState<EvId>(e0);
  const ev: Evidence = useMemo(() => net.nodes.map((_, i) => (i in EVIDENCE[eid].ev ? EVIDENCE[eid].ev[i] : null)), [net, eid]);
  const exact = useMemo(() => exactMarginals(net, ev), [net, ev]);
  const lExact = useLink("exact");
  const lRej = useLink("rej");
  const lLW = useLink("lw");
  const lGibbs = useLink("gibbs");

  const init = (): State => ({
    n: 0,
    rej: { kept: 0, hits: 0 },
    lw: { sw: 0, swx: 0, sw2: 0 },
    gibbs: { x: net.nodes.map((_, i) => (ev[i] != null ? (ev[i] as number) : 0)), hits: 0 },
    hist: [],
    strip: [],
  });
  const step = (s: State, rng: Rng) => {
    s.n++;
    const x = priorSample(net, rng);
    const kept = x.every((v, i) => ev[i] == null || ev[i] === v);
    if (kept) {
      s.rej.kept++;
      s.rej.hits += x[QUERY];
    }
    const { x: xl, w } = lwSample(net, ev, rng);
    s.lw.sw += w;
    s.lw.swx += w * xl[QUERY];
    s.lw.sw2 += w * w;
    gibbsSweep(net, s.gibbs.x, ev, rng);
    s.gibbs.hits += s.gibbs.x[QUERY];
    s.strip.push({ x, kept, w });
    if (s.strip.length > STRIP) s.strip.shift();
    if (CHECKS.has(s.n)) s.hist.push({ n: s.n, rej: s.rej.kept ? s.rej.hits / s.rej.kept : NaN, lw: s.lw.swx / s.lw.sw, gibbs: s.gibbs.hits / s.n });
  };
  const sim = useSim<State>({ seed, init, step });
  const s = sim.state;
  const est = {
    rej: s.rej.kept ? s.rej.hits / s.rej.kept : NaN,
    lw: s.lw.sw ? s.lw.swx / s.lw.sw : NaN,
    gibbs: s.n ? s.gibbs.hits / s.n : NaN,
  };
  const ex = exact.marg[QUERY];
  const kept = s.n ? s.rej.kept / s.n : NaN;
  const ess = s.lw.sw2 ? (s.lw.sw * s.lw.sw) / s.lw.sw2 : 0;
  const value =
    task?.on === "samples" ? s.n : task?.on === "kept" ? kept : task?.on === "errRej" ? Math.abs(est.rej - ex) : task?.on === "errLW" ? Math.abs(est.lw - ex) : task?.on === "errGibbs" ? Math.abs(est.gibbs - ex) : NaN;
  const done = useTask(task, value);

  // chart geometry
  const X0 = 52;
  const X1 = 455;
  const Y0 = 26;
  const Y1 = 196;
  const LOGMAX = 4.4;
  const sx = (n: number) => X0 + ((X1 - X0) * Math.log10(Math.max(1, n))) / LOGMAX;
  const sy = (p: number) => Y1 - (Y1 - Y0) * p;
  const line = (k: "rej" | "lw" | "gibbs") => {
    let d = "";
    for (const h of s.hist) if (Number.isFinite(h[k])) d += `${d ? "L" : "M"}${sx(h.n).toFixed(1)},${sy(h[k]).toFixed(1)}`;
    return d;
  };
  const series = [
    { k: "rej" as const, c: "var(--link-1)", l: lRej, name: "rejection" },
    { k: "lw" as const, c: "var(--link-2)", l: lLW, name: "likelihood weighting" },
    { k: "gibbs" as const, c: "var(--link-4)", l: lGibbs, name: "Gibbs (MCMC)" },
  ];

  const pick = (k: EvId) => {
    setEid(k);
    sim.reset();
    const e2 = net.nodes.map((_, i) => (i in EVIDENCE[k].ev ? EVIDENCE[k].ev[i] : null));
    const ex2 = exactMarginals(net, e2);
    announce(`${EVIDENCE[k].label}. Exact chance of rain ${pc(ex2.marg[QUERY], 1)}. Rejection sampling will keep about ${pc(ex2.pe, 1)} of mornings.`);
  };

  // strip of imagined mornings
  const SX = 138;
  const SW = (455 - SX) / STRIP;
  const SY = 244;
  const CH = 26;

  return (
    <Frame
      title={title}
      desc={`Query: rain. Evidence: ${EVIDENCE[eid].label}. Exact ${pc(ex, 1)}. After ${s.n} mornings: rejection ${pc(est.rej, 1)} (kept ${s.rej.kept}), likelihood weighting ${pc(est.lw, 1)}, Gibbs ${pc(est.gibbs, 1)}.`}
      controls={
        <>
          {picker && (
            <div className="flex flex-wrap gap-2" role="group" aria-label="What was seen">
              {(Object.keys(EVIDENCE) as EvId[]).map((k) => (
                <Button key={k} pressed={eid === k} onClick={() => pick(k)}>
                  {EVIDENCE[k].label}
                </Button>
              ))}
            </div>
          )}
          <SimButtons count={s.n} running={sim.running} onRun={sim.run} onReset={() => sim.reset()} onStop={sim.stop} steps={[1, 100, 1000, 20000]} noun="mornings" slow={12} />
          <div className="grid w-full gap-x-6 gap-y-1 font-mono text-sm tabular-nums sm:grid-cols-2" aria-live="off">
            <span {...lExact.props} style={{ color: "var(--accent)", fontWeight: lExact.on ? 700 : undefined }}>exact P(rain | seen) = {pc(ex, 1)}</span>
            <span {...lRej.props} style={{ color: "var(--link-1)", fontWeight: lRej.on ? 700 : undefined }}>rejection {pc(est.rej, 1)} · kept {s.rej.kept}/{s.n}</span>
            <span {...lLW.props} style={{ color: "var(--link-2)", fontWeight: lLW.on ? 700 : undefined }}>weighting {pc(est.lw, 1)} · worth ≈ {Math.round(ess)} samples</span>
            <span {...lGibbs.props} style={{ color: "var(--link-4)", fontWeight: lGibbs.on ? 700 : undefined }}>Gibbs {pc(est.gibbs, 1)}</span>
          </div>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox="0 0 470 430" className="w-full max-w-2xl" aria-hidden>
        {/* axes */}
        {[0, 0.25, 0.5, 0.75, 1].map((p) => (
          <g key={p}>
            <line x1={X0} x2={X1} y1={sy(p)} y2={sy(p)} stroke="var(--line)" />
            <text x={X0 - 6} y={sy(p) + 5} fontSize={16} textAnchor="end" fill="var(--muted)">{pc(p)}</text>
          </g>
        ))}
        {[1, 10, 100, 1000, 10000].map((n) => (
          <text key={n} x={sx(n)} y={Y1 + 19} fontSize={16} textAnchor="middle" fill="var(--muted)">{n >= 1000 ? `${n / 1000}k` : n}</text>
        ))}
        <text x={X1} y={Y0 - 8} fontSize={15} textAnchor="end" fill="var(--muted)">guess for P(rain) vs mornings imagined →</text>
        <g {...lExact.props}>
          <line x1={X0} x2={X1} y1={sy(ex)} y2={sy(ex)} stroke="var(--accent)" strokeWidth={lExact.on ? 4 : 2.5} strokeDasharray="8 5" />
        </g>
        {series.map(({ k, c, l }) => (
          <g key={k} {...l.props}>
            <path d={line(k)} fill="none" stroke={c} strokeWidth={l.on ? 4 : 2.2} strokeLinejoin="round" />
          </g>
        ))}
        {/* imagined mornings: rejection sampling's raw draws */}
        <text x={8} y={SY - 8} fontSize={16} fill="var(--link-1)">imagined mornings (✗ = thrown away):</text>
        {net.nodes.map((nd, i) => (
          <g key={nd.id}>
            <g transform={`translate(18 ${SY + i * CH + CH / 2}) scale(0.72)`} color={ev[i] != null ? "var(--link-2)" : i === QUERY ? "var(--accent)" : "var(--muted)"}>
              <NodeIcon name={nd.icon} />
            </g>
            <text x={34} y={SY + i * CH + CH / 2 + 5} fontSize={15.5} fill={ev[i] != null ? "var(--link-2)" : i === QUERY ? "var(--accent)" : "var(--muted)"}>
              {nd.label.replace(" for school", "").replace("Teacher ", "")}
              {ev[i] != null ? (ev[i] ? " = y" : " = n") : ""}
            </text>
          </g>
        ))}
        {s.strip.map((m, c) => (
          <g key={s.n - s.strip.length + c} opacity={m.kept ? 1 : 0.28}>
            {m.x.map((v, i) => (
              <rect key={i} x={SX + c * SW + 1} y={SY + i * CH + 2} width={SW - 2} height={CH - 4} rx={2} fill={v ? (i === QUERY ? "var(--accent)" : "var(--ink)") : "none"} stroke="var(--line)" />
            ))}
            {!m.kept && (
              <text x={SX + c * SW + SW / 2} y={SY + 6 * CH + 16} fontSize={14} textAnchor="middle" fill="var(--bad)">✗</text>
            )}
          </g>
        ))}
      </svg>
    </Frame>
  );
}

export const demo: SamplerRaceProps = { evidence: "late" };
