"use client";
// @visual view
// @height 760
// Mixture of experts, live: a softmax router sends each token to its top-k experts, experts learn
// from the tokens they get, and the Switch Transformer load-balancing loss (Fedus et al. 2022) keeps
// everyone busy. Turn the balance loss off and give one expert a head start, and the router
// collapses onto it (the rich-get-richer failure Shazeer et al. 2017 warned about). The router and
// experts train in the browser (lib/ml/llm.ts). Written from scratch.
import { useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { MOE_DEFAULTS, createMoE, deadExperts, kindCentre, loadBalance, route, routerProbs, sampleTokens, trainStep, type MoEConfig, type MoEState, type Routed } from "@/lib/ml/llm";
import { mulberry32 } from "@/lib/ml/gpt";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { Pills } from "../aiKit";

export type MoERouterProps = {
  /** Number of experts: 2, 4 (default) or 8. */
  experts?: number;
  /** Experts per token: 1 (default, Switch) or 2 (Mixtral). */
  k?: number;
  /** Load-balancing loss weight α (default 0.5). */
  balance?: number;
  /** Capacity factor (default 1.25). */
  capacity?: number;
  /** Token kinds in the data: 4 (default) or 6. */
  kinds?: number;
  /** Start with expert 1 given a head start (the collapse demo). */
  headStart?: boolean;
  /** Train automatically when the visual appears (default false). */
  autoplay?: boolean;
  seed?: number;
  title?: string;
  /**
   * Visual exercise. `on`: "balance" (load balance 0–1, 2 dp), "quality" (0–1, 2 dp), "dead"
   * (experts with no tokens), "dropped" (tokens over capacity), "steps", "experts", "k".
   */
  task?: TaskSpec & { on?: "balance" | "quality" | "dead" | "dropped" | "steps" | "experts" | "k" };
};

const EXPERT_COL = ["var(--link-1)", "var(--link-2)", "var(--link-3)", "var(--link-4)", "var(--accent)", "color-mix(in srgb, var(--link-1) 55%, var(--link-4))", "color-mix(in srgb, var(--link-2) 50%, var(--link-3))", "var(--ink)"];
const WORDS = [
  ["cat", "dog", "owl", "fox", "hen", "cow"],
  ["one", "two", "six", "ten", "five", "nine"],
  ["red", "blue", "pink", "gold", "grey", "green"],
  ["run", "jump", "sing", "swim", "hop", "nap"],
  [".", ",", "!", "?", ":", "\""],
  ["jugu", "pim", "zola", "bex", "wren", "kavo"],
];
const KIND_NAME = ["animals", "numbers", "colours", "actions", "punctuation", "names"];

/**
 * MoERouter — a sparse mixture-of-experts layer you can train and break. Left: the token plane
 * (2-D stand-ins for hidden vectors; clusters = animals, numbers, colours, actions …). Shaded
 * regions show where the router would send a token; dots are this batch's tokens coloured by their
 * first expert (hollow = dropped, over capacity); ringed circles are the experts' skill centres.
 * Right: each expert's load with the capacity line, and meters for load balance (normalised entropy:
 * 1 = even, 0 = one expert does all), quality (how well tokens are served) and the Switch auxiliary
 * loss E·Σ f_e P_e (1 = balanced). Controls: Train / Step, number of experts, top-k, balance-loss
 * weight α, capacity factor, and "Break it" (α = 0 and a head start for expert 1 → collapse).
 * Links: "router" (1 blue: gate regions), "experts" (2 green: expert loads), "balance" (3 yellow:
 * balance meter and α), "dropped" (4 pink), "gate" (5 accent: top-k gate weights).
 */
export function MoERouter({ experts: e0 = 4, k: k0 = 1, balance: b0 = 0.5, capacity: c0 = 1.25, kinds: kd0 = 4, headStart: h0 = false, autoplay = false, seed = 3, title = "A router sends each token to an expert", task }: MoERouterProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const [cfg, setCfg] = useState<MoEConfig>({ ...MOE_DEFAULTS, experts: e0, k: k0, balance: b0, capacity: c0, kinds: kd0, headStart: h0, seed });
  const [sim, setSim] = useState<MoEState>(() => createMoE({ ...MOE_DEFAULTS, experts: e0, k: k0, balance: b0, capacity: c0, kinds: kd0, headStart: h0, seed }));
  const [routed, setRouted] = useState<Routed | null>(null);
  const [hist, setHist] = useState<{ bal: number; q: number }[]>([]);
  const [playing, setPlaying] = useState(autoplay && !reduced);
  const [acc, setAcc] = useState(0);
  const rL = useLink("router"), xL = useLink("experts"), bL = useLink("balance"), dL = useLink("dropped"), gL = useLink("gate");

  const preview = useMemo(() => {
    // an untrained look at the first batch, so the picture is never empty
    const s = createMoE(cfg);
    return route(s, sampleTokens(cfg.batch, cfg.kinds, mulberry32(cfg.seed + 99)));
  }, [cfg]);
  const r = routed ?? preview;
  const steps = sim.step;

  const doSteps = (count: number) => {
    const st = sim;
    let last: Routed | null = null;
    const h: { bal: number; q: number }[] = [];
    for (let i = 0; i < count; i++) {
      last = trainStep(st);
      h.push({ bal: loadBalance(last.load), q: last.quality });
    }
    setRouted(last);
    setHist((old) => [...old, ...h].slice(-200));
  };
  useRaf(playing, (dt) => {
    const a = acc + dt;
    if (a < 0.06) return setAcc(a);
    setAcc(0);
    doSteps(1);
    if (sim.step >= 400) {
      setPlaying(false);
      announce("Trained 400 steps.");
    }
  });

  const update = (c: Partial<MoEConfig>) => {
    const next = { ...cfg, ...c };
    setCfg(next);
    setSim(createMoE(next));
    setRouted(null);
    setHist([]);
  };

  const bal = loadBalance(r.load);
  const dead = deadExperts(r.load);
  const E = cfg.experts;
  const value = { balance: Math.round(bal * 100) / 100, quality: Math.round(r.quality * 100) / 100, dead, dropped: r.dropped, steps, experts: E, k: cfg.k }[task?.on ?? "balance"];
  const done = useTask(task, value);

  // ---- token plane
  const S = 300, toX = (x: number) => ((x + 1) / 2) * S, toY = (y: number) => ((1 - y) / 2) * S;
  const regions = useMemo(() => {
    const st = sim;
    const n = 20, out: { x: number; y: number; e: number }[] = [];
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++) {
        const x = -1 + (2 * (j + 0.5)) / n, y = 1 - (2 * (i + 0.5)) / n;
        const p = routerProbs(st, { x, y });
        let e = 0;
        for (let q = 1; q < p.length; q++) if (p[q] > p[e]) e = q;
        out.push({ x, y, e });
      }
    return out;
    // eslint-disable-next-line react-hooks/exhaustive-deps -- recompute when a new batch is routed
  }, [routed, sim]);
  const mus = sim.mu;
  const belt = r.tokens.slice(0, 8).map((t, i) => ({ t, i }));
  const desc = `${E} experts, top-${cfg.k}, balance loss weight ${fmt(cfg.balance, 2)}, after ${steps} training steps. Loads: ${r.load.join(", ")} (capacity ${r.cap}). Balance ${fmt(bal, 2)}, quality ${fmt(r.quality, 2)}, ${dead} idle experts, ${r.dropped} dropped tokens.`;
  const pickWord = (t: { x: number; y: number; kind: number }, i: number) => WORDS[t.kind][i % 6];

  const controls = (
    <>
      <PlayButton playing={playing} onToggle={() => (reduced ? doSteps(50) : setPlaying((p) => !p))} />
      <Button onClick={() => doSteps(reduced ? 50 : 1)}>{reduced ? "Train 50 steps" : "Step"}</Button>
      <Button onClick={() => { update({}); setPlaying(false); }}>Reset</Button>
      <Button onClick={() => { update({ balance: 0, headStart: true }); setPlaying(!reduced); announce("Balance loss off and expert 1 gets a head start. Watch the router collapse."); }} pressed={cfg.headStart && cfg.balance === 0}>Break it: no balance + head start</Button>
      <Pills label="experts" value={E} options={[2, 4, 8].map((v) => ({ v, label: String(v) }))} onChange={(v) => update({ experts: v })} />
      <Pills label="top-k" value={cfg.k} options={[1, 2].map((v) => ({ v, label: String(v) }))} onChange={(v) => update({ k: v })} />
      <Pills label="token kinds" value={cfg.kinds} options={[4, 6].map((v) => ({ v, label: String(v) }))} onChange={(v) => update({ kinds: v })} />
      <span className="contents" {...bL.props}>
        <Slider label="balance loss α" value={cfg.balance} min={0} max={1} step={0.05} onChange={(v) => { setCfg((c) => ({ ...c, balance: v })); tune(sim, { balance: v }); }} color="var(--link-3)" />
      </span>
      <Slider label="capacity" value={cfg.capacity} min={0.5} max={3} step={0.25} onChange={(v) => { setCfg((c) => ({ ...c, capacity: v })); tune(sim, { capacity: v }); }} format={(v) => `${fmt(v, 2)}×`} />
    </>
  );

  const spark = (vals: number[]) => vals.map((v, i) => `${i ? "L" : "M"}${((i / Math.max(1, vals.length - 1)) * 200).toFixed(1)},${(38 - v * 36).toFixed(1)}`).join("") || "M0,38";

  return (
    <Frame title={title} desc={desc} controls={controls}>
      <TaskBanner task={task} done={done} />
      <div className="mb-2 flex flex-wrap items-center gap-1.5 font-mono text-xs" aria-label="Some tokens of this batch and where they went">
        {belt.map(({ t, i }) => {
          const ex = r.chosen[i], ok = r.accepted[i];
          return (
            <span key={i} className="inline-flex items-center gap-1 rounded-md border border-line px-1.5 py-0.5">
              <span>{pickWord(t, i)}</span>
              <span aria-hidden>→</span>
              {ex.map((e, j) => (
                <span key={e} className="rounded px-1" style={{ background: ok[j] ? EXPERT_COL[e] : "transparent", color: ok[j] ? "var(--surface)" : "var(--link-4)", border: ok[j] ? undefined : "1px dashed var(--link-4)" }} {...(j === 0 ? gL.props : {})}>
                  E{e + 1}
                  {cfg.k > 1 ? ` ${fmt(r.gates[i][j], 2)}` : ""}
                  {ok[j] ? "" : " dropped"}
                </span>
              ))}
            </span>
          );
        })}
      </div>
      <div className="grid gap-3 sm:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <svg viewBox={`0 0 ${S} ${S}`} className="w-full rounded-lg border border-line" role="img" aria-label="Token plane: router regions, tokens and expert centres">
          <g {...rL.props} opacity={rL.on ? 0.45 : 0.22}>
            {regions.map((g, i) => (
              <rect key={i} x={toX(g.x) - S / 40} y={toY(g.y) - S / 40} width={S / 20 + 0.5} height={S / 20 + 0.5} style={{ fill: EXPERT_COL[g.e] }} />
            ))}
          </g>
          {Array.from({ length: cfg.kinds }, (_, c) => {
            const [cx, cy] = kindCentre(c, cfg.kinds);
            return (
              <text key={c} x={Math.max(34, Math.min(S - 34, toX(cx)))} y={toY(cy + 0.2)} fontSize={11} textAnchor="middle" fill="var(--ink)" opacity={0.8}>
                {KIND_NAME[c]}
              </text>
            );
          })}
          {r.tokens.map((t, i) => {
            const e = r.chosen[i][0], ok = r.accepted[i][0];
            return <circle key={i} cx={toX(t.x)} cy={toY(t.y)} r={4} style={{ fill: ok ? EXPERT_COL[e] : "transparent", stroke: ok ? "var(--surface)" : "var(--link-4)" }} strokeWidth={ok ? 0.8 : dL.on ? 2.2 : 1.4} {...(!ok ? dL.props : {})} />;
          })}
          {mus.map((m, e) => (
            <g key={e}>
              <circle cx={toX(m[0])} cy={toY(m[1])} r={11} style={{ fill: "var(--surface)", stroke: EXPERT_COL[e] }} strokeWidth={3} />
              <text x={toX(m[0])} y={toY(m[1]) + 4} fontSize={10} textAnchor="middle" fill="var(--ink)">E{e + 1}</text>
            </g>
          ))}
        </svg>
        <div className="flex flex-col gap-2 text-sm">
          <svg viewBox="0 0 300 180" className="w-full" role="img" aria-label={`Expert loads: ${r.load.join(", ")}; capacity ${r.cap}`} {...xL.props}>
            {r.load.map((l, e) => {
              const bw = 280 / E, x = 14 + e * bw, maxL = Math.max(r.cap * 1.15, ...r.load);
              const h = (l / maxL) * 140;
              return (
                <g key={e}>
                  <rect x={x + 3} y={150 - h} width={bw - 6} height={Math.max(1, h)} rx={3} style={{ fill: EXPERT_COL[e] }} opacity={xL.on ? 1 : 0.9} />
                  <text x={x + bw / 2} y={150 - h - 4} fontSize={10} textAnchor="middle" fill="var(--ink)">{l}</text>
                  <text x={x + bw / 2} y={166} fontSize={10.5} textAnchor="middle" fill="var(--ink)">E{e + 1}</text>
                  {l === 0 && <text x={x + bw / 2} y={177} fontSize={9} textAnchor="middle" fill="var(--link-4)">idle</text>}
                </g>
              );
            })}
            {(() => {
              const maxL = Math.max(r.cap * 1.15, ...r.load), y = 150 - (r.cap / maxL) * 140;
              return (
                <g>
                  <line x1={10} x2={296} y1={y} y2={y} stroke="var(--link-4)" strokeDasharray="5 3" strokeWidth={1.4} />
                  <text x={12} y={y - 4} fontSize={9.5} fill="var(--link-4)">capacity {r.cap}</text>
                </g>
              );
            })()}
            <line x1={10} x2={296} y1={150.5} y2={150.5} stroke="var(--muted)" />
          </svg>
          <div {...bL.props}>
            <div className="flex justify-between font-mono text-xs">
              <span style={{ color: "var(--link-3)" }}>load balance</span>
              <span className="tabular-nums">{fmt(bal * 100, 0)}%</span>
            </div>
            <div className="h-3 rounded-full bg-surface-2" role="meter" aria-label="Load balance" aria-valuemin={0} aria-valuemax={1} aria-valuenow={Math.round(bal * 100) / 100}>
              <div className="h-3 rounded-full transition-[width] duration-200 motion-reduce:transition-none" style={{ width: `${bal * 100}%`, background: bal < 0.5 ? "var(--bad)" : "var(--link-3)" }} />
            </div>
          </div>
          <div>
            <div className="flex justify-between font-mono text-xs">
              <span className="text-accent">quality (tokens well served)</span>
              <span className="tabular-nums">{fmt(r.quality * 100, 0)}%</span>
            </div>
            <div className="h-3 rounded-full bg-surface-2" role="meter" aria-label="Quality" aria-valuemin={0} aria-valuemax={1} aria-valuenow={Math.round(r.quality * 100) / 100}>
              <div className="h-3 rounded-full bg-accent transition-[width] duration-200 motion-reduce:transition-none" style={{ width: `${r.quality * 100}%` }} />
            </div>
          </div>
          <p className="font-mono text-xs">
            step {steps} · aux loss E·Σf·P = {fmt(r.aux, 2)} · <span style={{ color: "var(--link-4)" }}>dropped {r.dropped}</span> · idle experts {dead}
          </p>
          <svg viewBox="0 0 200 40" className="w-full" role="img" aria-label="History of balance (yellow) and quality (orange)">
            <path d="M0,38.5H200" stroke="var(--line)" />
            <path d={spark(hist.map((h) => h.bal))} fill="none" stroke="var(--link-3)" strokeWidth={1.5} />
            <path d={spark(hist.map((h) => h.q))} fill="none" stroke="var(--accent)" strokeWidth={1.5} />
          </svg>
        </div>
      </div>
      <p className="mt-2 text-xs text-muted">
        {steps === 0 ? "Press Play: the router learns where to send tokens while each expert learns from the tokens it gets." : bal < 0.3 ? "Collapse! One expert gets almost everything; the others never see a token, so they never learn and stay useless." : bal > 0.85 && r.quality > 0.6 ? "Balanced and specialised: each expert has made one kind of token its own." : "Training…"}
      </p>
    </Frame>
  );
}

/** Change a live setting of the running simulation without restarting it. */
function tune(s: MoEState, patch: Partial<MoEConfig>) {
  s.cfg = { ...s.cfg, ...patch };
}

export const demo: MoERouterProps = {};
