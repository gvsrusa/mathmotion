"use client";
// @visual view
// @height 900
import { useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { ARCHS, ARCH_PARAMS, DEGRADATION, HUMAN_TOP5, stackVsBig } from "@/lib/ml/vision";

const BLOCK: Record<string, { c: string; label: string }> = {
  c: { c: "var(--accent)", label: "conv" },
  p: { c: "var(--link-1)", label: "pool" },
  f: { c: "var(--link-2)", label: "dense" },
  i: { c: "var(--link-4)", label: "inception (≈2 conv deep)" },
  r: { c: "var(--link-3)", label: "residual block (3 conv)" },
};
/** Label placement that keeps the crowded 2014–2015 corner readable. */
function labelPos(id: string, x: number, y: number, r: number): { x: number; y: number; textAnchor: "start" | "middle" | "end" } {
  if (id === "vgg16") return { x: x - r - 4, y: y + 5, textAnchor: "end" };
  if (id === "googlenet") return { x, y: y - r - 8, textAnchor: "middle" };
  if (id === "resnet") return { x: x - r - 6, y: y + 5, textAnchor: "end" };
  if (id === "nec") return { x: x + r + 4, y: y + 5, textAnchor: "start" };
  return { x: x + r + 4, y: y - 6, textAnchor: "start" };
}
const human = (n: number) => (n >= 1e6 ? `${fmt(n / 1e6, 1)} M` : n >= 1e3 ? `${fmt(n / 1e3, 1)} k` : String(n));

export type ArchitectureTimelineProps = {
  /** Selected architecture id: lenet, nec, xrce, alexnet, zfnet, vgg16, googlenet, resnet. Default "alexnet". */
  pick?: string;
  /** Last year shown (2010–2015); Play reveals the years one by one. Default 2015. */
  year?: number;
  /** Which extra panels: "degradation" (plain vs residual), "vgg" (stacked 3×3 vs big kernel). Default both. */
  panels?: ("degradation" | "vgg")[];
  title?: string;
  /**
   * on: "year", "depth" / "params" / "top5" (of the selected net), "n" (stacked 3×3 layers in the VGG panel),
   * "saving" (% of weights saved by stacking), "residual" (1 when skip connections are switched on).
   */
  task?: TaskSpec & { on?: "year" | "depth" | "params" | "top5" | "n" | "saving" | "residual" };
};

/**
 * ArchitectureTimeline — ImageNet (ILSVRC) top-5 error by year, 2010–2015, with the published numbers: hand-made
 * features (28.2%, 25.8%) → AlexNet 15.3% → ZFNet 11.7% → VGG 7.3% / GoogLeNet 6.67% → ResNet 3.57%, against the
 * human estimate 5.1%. Dot size grows with depth (8 → 152 weight layers). Pick a network to see its block tower and its
 * parameter count, computed here from the paper's layer table (LeNet-5 61,706; AlexNet 60,965,224; VGG-16 138,357,544…).
 * Panel "degradation": He et al.'s Table 2 — plain 18 → 34 layers gets worse, residual gets better. Panel "vgg": n stacked
 * 3×3 convs vs one (2n+1)×(2n+1) conv — same receptive field, fewer weights. Links: "error" (5 accent), "depth" (3),
 * "human" (2 green), "params" (1 blue), "skip" (4 pink).
 */
export function ArchitectureTimeline({ pick = "alexnet", year = 2015, panels = ["degradation", "vgg"], title = "From LeNet to ResNet", task }: ArchitectureTimelineProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const [sel, setSel] = useState(pick);
  const [yr, setYr] = useState(year);
  const [playing, setPlaying] = useState(false);
  const [acc, setAcc] = useState(0);
  const [skip, setSkip] = useState(false);
  const [nStack, setNStack] = useState(2);
  const lE = useLink("error");
  const lD = useLink("depth");
  const lH = useLink("human");
  const lP = useLink("params");
  const lS = useLink("skip");
  const a = ARCHS.find((q) => q.id === sel) ?? ARCHS[0];
  const sv = stackVsBig(nStack, 64);
  const saving = 100 * (1 - sv.stacked / sv.big);

  useRaf(playing, (dt) => {
    const t = acc + dt;
    if (t < 1.1) return setAcc(t);
    setAcc(0);
    if (yr >= 2015) return setPlaying(false);
    const ny = yr + 1;
    setYr(ny);
    const w = ARCHS.filter((q) => q.year === ny && q.top5 !== null).sort((p, q) => p.top5! - q.top5!)[0];
    if (w) {
      setSel(w.id);
      announce(`${ny}: ${w.name}, top-5 error ${w.top5}%`);
    }
  });

  const tv: Record<string, number> = { year: yr, depth: a.depth, params: a.params, top5: a.top5 ?? NaN, n: nStack, saving, residual: skip ? 1 : 0 };
  const done = useTask(task, tv[task?.on ?? "year"]);

  // chart geometry
  const W = 640;
  const H = 300;
  const P = { l: 46, r: 14, t: 16, b: 40 };
  const X = (y: number) => P.l + ((y - 2009.5) / 6) * (W - P.l - P.r);
  const Y = (e: number) => P.t + (1 - e / 30) * (H - P.t - P.b);
  const shown = ARCHS.filter((q) => q.top5 !== null && q.year <= yr);
  const winners = [2010, 2011, 2012, 2013, 2014, 2015].filter((y) => y <= yr).map((y) => ARCHS.filter((q) => q.year === y && q.top5 !== null).sort((p, q) => p.top5! - q.top5!)[0]).filter(Boolean);
  const rad = (d: number) => (d ? 5 + 2.2 * Math.log2(d) : 6);

  const desc = `Timeline up to ${yr}. Selected ${a.name} (${a.year})${a.top5 !== null ? `, ImageNet top-5 error ${a.top5}%` : ""}${a.depth ? `, ${a.depth} weight layers` : ""}${a.params ? `, ${a.params.toLocaleString("en-US")} parameters` : ""}. Human error about ${HUMAN_TOP5}%.`;

  return (
    <Frame title={title} desc={desc}>
      <TaskBanner task={task} done={done} />
      <div className="overflow-x-auto" tabIndex={0} role="group" aria-label="ImageNet top-5 error by year">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" style={{ minWidth: 480 }} aria-hidden>
          {[0, 10, 20, 30].map((e) => (
            <g key={e}>
              <line x1={P.l} x2={W - P.r} y1={Y(e)} y2={Y(e)} stroke="var(--line)" />
              <text x={P.l - 6} y={Y(e) + 4} fontSize={14} textAnchor="end" fill="var(--muted)">{e}%</text>
            </g>
          ))}
          {[2010, 2011, 2012, 2013, 2014, 2015].map((y) => (
            <text key={y} x={X(y)} y={H - P.b + 20} fontSize={14} textAnchor="middle" fill={y <= yr ? "var(--ink)" : "var(--muted)"}>{y}</text>
          ))}
          <text x={14} y={P.t + 120} fontSize={12} fill="var(--muted)" transform={`rotate(-90 14 ${P.t + 120})`} textAnchor="middle">top-5 error</text>
          <g {...lH.props}>
            <line x1={P.l} x2={W - P.r} y1={Y(HUMAN_TOP5)} y2={Y(HUMAN_TOP5)} stroke="var(--link-2)" strokeDasharray="6 4" strokeWidth={lH.on ? 3 : 1.5} />
            <text x={P.l + 6} y={Y(HUMAN_TOP5) - 6} fontSize={14} fill="var(--link-2)">a trained human ≈ {HUMAN_TOP5}%</text>
          </g>
          <line x1={X(2011.5)} x2={X(2011.5)} y1={P.t} y2={H - P.b} stroke="var(--muted)" strokeDasharray="2 4" />
          <text x={X(2011.5) + 6} y={P.t + 12} fontSize={13} fill="var(--muted)">deep learning →</text>
          <polyline points={winners.map((q) => `${X(q.year)},${Y(q.top5!)}`).join(" ")} fill="none" stroke="var(--accent)" strokeOpacity={0.5} strokeWidth={lE.on ? 4 : 2} {...lE.props} />
          {shown.map((q) => {
            const isSel = q.id === sel;
            const dx = q.id === "vgg16" ? -14 : q.id === "googlenet" ? 14 : 0;
            return (
              <g key={q.id} onClick={() => setSel(q.id)} className="cursor-pointer">
                <circle cx={X(q.year) + dx} cy={Y(q.top5!)} r={rad(q.depth)} fill={q.cnn ? "var(--accent)" : "var(--surface)"} fillOpacity={q.cnn ? 0.85 : 1} stroke={isSel ? "var(--link-3)" : q.cnn ? "var(--accent)" : "var(--muted)"} strokeWidth={isSel || lD.on ? 3 : 1.5} />
                <text {...labelPos(q.id, X(q.year) + dx, Y(q.top5!), rad(q.depth))} fontSize={14} fill={isSel ? "var(--link-3)" : "var(--ink)"}>
                  {q.name.replace(" (pre-CNN)", "").replace(" / Clarifai", "")} {q.top5}%
                </text>
              </g>
            );
          })}
        </svg>
      </div>
      <div className="mt-2 flex flex-wrap items-center gap-x-5 gap-y-3">
        <Slider label="Year" value={yr} min={2010} max={2015} onChange={(v) => { setYr(v); setPlaying(false); }} />
        <PlayButton playing={playing} onToggle={() => { if (reduced) return setYr(2015); if (!playing && yr >= 2015) setYr(2010); setPlaying((p) => !p); }} />
      </div>
      <div className="mt-3 flex flex-wrap gap-2" role="group" aria-label="Network">
        {ARCHS.map((q) => (
          <Button key={q.id} pressed={sel === q.id} onClick={() => { setSel(q.id); announce(`${q.name}: ${q.idea}`); }}>
            {q.name.replace(" (pre-CNN)", "*")} <span className="text-xs text-muted">{q.year}</span>
          </Button>
        ))}
      </div>

      <div className="mt-3 rounded-xl border border-line p-3 text-sm">
        <p className="font-medium">
          {a.name} <span className="text-muted">· {a.year} · {a.cite}</span>
        </p>
        <p className="mt-1">{a.kid}</p>
        <p className="mt-1 text-muted">{a.idea}</p>
        <p className="mt-2 flex flex-wrap gap-x-5 gap-y-1 font-mono text-xs">
          {a.depth > 0 && <span {...lD.props} style={{ color: "var(--link-3)" }}>depth {a.depth} weight layers</span>}
          {a.params > 0 && <span {...lP.props} style={{ color: "var(--link-1)" }}>{a.params.toLocaleString("en-US")} parameters ({human(a.params)})</span>}
          {a.top5 !== null && <span style={{ color: "var(--link-5)" }}>top-5 error {a.top5}%</span>}
          {a.id === "lenet" && <span className="text-muted">MNIST digits, not ImageNet</span>}
          {!a.cnn && <span className="text-muted">* not a neural network</span>}
        </p>
        {a.blocks && (
          <div className="mt-2 flex flex-wrap gap-0.5" aria-label={`Block diagram: ${a.blocks.length} blocks`}>
            {[...a.blocks].map((b, i) => (
              <span key={i} title={BLOCK[b].label} className="inline-block h-4 w-3 rounded-sm" style={{ background: BLOCK[b].c, opacity: 0.9 }} />
            ))}
          </div>
        )}
        {a.blocks && (
          <p className="mt-1 flex flex-wrap gap-x-3 text-[11px] text-muted">
            {Object.entries(BLOCK).filter(([k]) => a.blocks.includes(k)).map(([k, v]) => (
              <span key={k}><span className="mr-1 inline-block h-2 w-2 rounded-sm" style={{ background: v.c }} />{v.label}</span>
            ))}
          </p>
        )}
      </div>

      {panels.includes("degradation") && (
        <div className="mt-3 rounded-xl border border-line p-3 text-sm">
          <p className="mb-2 text-muted">Is deeper always better? He et al. trained 18- and 34-layer nets on ImageNet (top-1 validation error, lower is better):</p>
          <div className="space-y-1.5" {...lS.props}>
            {([[`plain`, 18], [`plain`, 34], [`resnet`, 18], [`resnet`, 34]] as const).map(([kind, d]) => {
              const e = DEGRADATION[kind][d];
              const on = (kind === "resnet") === skip;
              return (
                <div key={`${kind}${d}`} className={`flex items-center gap-2 text-xs ${on ? "" : "text-muted"}`}>
                  <span className="w-28 shrink-0">{kind === "plain" ? "plain" : "with skips"}, {d} layers</span>
                  <span className="relative h-3 min-w-0 flex-1 rounded bg-surface-2">
                    <span className="absolute inset-y-0 left-0 rounded" style={{ width: `${((e - 20) / 10) * 100}%`, background: kind === "plain" ? "var(--muted)" : "var(--link-4)", opacity: on ? 1 : 0.3 }} />
                  </span>
                  <span className="w-12 shrink-0 text-right font-mono">{e}%</span>
                </div>
              );
            })}
          </div>
          <p className="mt-1 text-[11px] text-muted">bars start at 20%</p>
          <div className="mt-2 flex flex-wrap items-center gap-3">
            <Button pressed={skip} onClick={() => { setSkip((v) => !v); announce(skip ? "Plain networks: 34 layers is worse than 18." : "Residual networks: 34 layers beats 18."); }}>
              Skip connections {skip ? "on" : "off"}
            </Button>
            <span>{skip ? "With skips, 16 more layers cut the error by 2.85 points." : "Without skips, 16 more layers made it worse (+0.6), even on the training set."}</span>
          </div>
        </div>
      )}

      {panels.includes("vgg") && (
        <div className="mt-3 rounded-xl border border-line p-3 text-sm">
          <p className="mb-2 text-muted">The VGG trick: stack small 3×3 convs instead of one big kernel (64 channels in and out).</p>
          <Slider label="3×3 layers" value={nStack} min={1} max={4} onChange={setNStack} />
          <div className="mt-2 grid gap-1 font-mono text-xs sm:grid-cols-2">
            <span>{nStack} × 3×3: {sv.stacked.toLocaleString("en-US")} weights, sees {sv.rf}×{sv.rf}</span>
            <span>one {sv.rf}×{sv.rf}: {sv.big.toLocaleString("en-US")} weights, sees {sv.rf}×{sv.rf}</span>
          </div>
          <p className="mt-1 text-xs">Same view, <span className="text-accent">{fmt(saving, 0)}% fewer weights</span>, and {nStack - 1} extra ReLU{nStack === 2 ? "" : "s"} in between.</p>
        </div>
      )}
      <p className="mt-2 text-[11px] text-muted">Parameter counts computed from the layer tables (ResNet-50: {ARCH_PARAMS.resnet50.toLocaleString("en-US")}). Errors: ILSVRC results and the papers cited.</p>
    </Frame>
  );
}

export const demo: ArchitectureTimelineProps = { pick: "resnet" };
