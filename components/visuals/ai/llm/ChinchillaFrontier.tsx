"use client";
// @visual view
// @height 700
// The Chinchilla frontier: at a fixed compute budget C ≈ 6·N·D, trade model size N against
// training tokens D and watch the loss predicted by a published scaling-law fit (Hoffmann et al.
// 2022; Besiroglu et al. 2024 re-fit) trace a valley. A second log-log panel places real training
// runs against Kaplan's (2020) and Chinchilla's compute-optimal lines. Written from scratch.
import { useMemo, useState } from "react";
import { Button, Frame, Slider, fmt } from "../../shared";
import { EPOCH, FAMOUS_RUNS, HOFFMANN, TINY_RUN, chinchillaOptimal, isoFlopLoss, kaplanOptimalN, trainFlops, type ChinchillaFit } from "@/lib/ml/llm";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { Pills } from "../aiKit";
import { fmtSI, pow10 } from "./llmKit";

export type ChinchillaFrontierProps = {
  /** log₁₀ of the compute budget in FLOPs (default 23.76 ≈ Chinchilla's 5.76·10²³). */
  compute?: number;
  /** log₁₀ of the model size (default 11.24 ≈ Gopher's 175–280 B range). */
  size?: number;
  /** Which fit: "epoch" (Besiroglu et al. 2024 re-fit, default) or "hoffmann" (as published). */
  fit?: "epoch" | "hoffmann";
  /** Show the second panel with real training runs (default true). */
  runs?: boolean;
  title?: string;
  /**
   * Visual exercise. `on`: "ratio" (tokens per parameter, 0 dp), "loss" (predicted loss, 3 dp),
   * "gap" (loss above the optimum for this budget, 3 dp), "compute" (log₁₀ C, 1 dp), "size" (log₁₀ N, 2 dp).
   */
  task?: TaskSpec & { on?: "ratio" | "loss" | "gap" | "compute" | "size" };
};

const FITS: Record<"epoch" | "hoffmann", ChinchillaFit> = { epoch: EPOCH, hoffmann: HOFFMANN };

/**
 * ChinchillaFrontier — "bigger brain or more reading?" With a fixed compute budget C (FLOPs,
 * C = 6·N·D), choosing the model size N fixes the tokens D = C / 6N. Top panel: predicted loss
 * L(N, D) = E + A/N^α + B/D^β along that iso-FLOP line, a U-shaped valley; drag the orange point
 * (or use the N slider / arrow keys) and the star marks the compute-optimal N*. Budget bar: how the
 * budget splits between brain (N, blue) and reading (D, green), with tokens per parameter.
 * Bottom panel: model size vs compute, log-log, with the Chinchilla-optimal line, Kaplan's 2020
 * line N ≈ 1.3·10⁹ (C / PF-day)^0.73, real runs (GPT-3, Gopher, Chinchilla, LLaMA, Llama 2, Llama 3)
 * and our TinyGPT. Buttons: "Kaplan's advice" (sets N to Kaplan's choice), "Best size" (N*).
 * Fits: "epoch" = Besiroglu et al. 2024 (≈ 20 tokens/param), "hoffmann" = Hoffmann et al. 2022 eq. 10
 * as printed. Links: "N" (1 blue), "D" (2 green), "C" (3 yellow), "E" (4 pink: irreducible loss),
 * "loss" (5 accent).
 */
export function ChinchillaFrontier({ compute: c0 = 23.76, size: n0 = 11.24, fit: f0 = "epoch", runs = true, title = "Bigger brain or more reading? The compute-optimal frontier", task }: ChinchillaFrontierProps) {
  const announce = useAnnounce();
  const [lc, setLc] = useState(c0);
  const [ln, setLn] = useState(n0);
  const [fitName, setFitName] = useState<"epoch" | "hoffmann">(f0);
  const fit = FITS[fitName];
  const nL = useLink("N"), dL = useLink("D"), cL = useLink("C"), eL = useLink("E"), lL = useLink("loss");
  const C = 10 ** lc, N = 10 ** ln, D = C / (6 * N);
  const loss = isoFlopLoss(C, N, fit);
  const opt = useMemo(() => chinchillaOptimal(C, fit), [C, fit]);
  const gap = loss - opt.loss;
  const ratio = D / N;
  const kap = kaplanOptimalN(C);

  // ---- panel A geometry: x = log10 N ∈ [6, 13], y = loss
  const W = 640, H = 260, pad = { l: 46, r: 14, t: 16, b: 34 };
  const xA = (lnv: number) => pad.l + ((lnv - 6) / 7) * (W - pad.l - pad.r);
  const yMax = Math.min(6, Math.max(3, opt.loss + 1.4)), yMin = fit.E - 0.05;
  const yA = (L: number) => pad.t + (1 - (Math.min(yMax, L) - yMin) / (yMax - yMin)) * (H - pad.t - pad.b);
  const curve = (cc: number) => {
    let d = "", pen = false;
    for (let v = 6; v <= 13.001; v += 0.05) {
      const L = isoFlopLoss(10 ** cc, 10 ** v, fit);
      if (10 ** cc / (6 * 10 ** v) < 1 || L > yMax) {
        pen = false;
        continue;
      }
      d += `${pen ? "L" : "M"}${xA(v).toFixed(1)},${yA(L).toFixed(1)}`;
      pen = true;
    }
    return d;
  };

  // ---- panel B geometry: x = log10 C ∈ [12, 26.5], y = log10 N ∈ [4, 13]
  const H2 = 250;
  const xB = (v: number) => pad.l + ((v - 21.5) / 4) * (W - pad.l - pad.r);
  const yB = (v: number) => pad.t + (1 - (v - 9) / 3) * (H2 - pad.t - pad.b);
  const line = (f: (c: number) => number) => {
    const pts: string[] = [];
    for (let v = 21.5; v <= 25.5; v += 0.1) pts.push(`${xB(v).toFixed(1)},${yB(Math.log10(f(10 ** v))).toFixed(1)}`);
    return "M" + pts.join("L");
  };

  const setN = (v: number) => setLn(Math.max(5, Math.min(13, Math.round(v * 100) / 100)));
  const value = { ratio: Math.round(ratio), loss: Math.round(loss * 1000) / 1000, gap: Math.round(gap * 1000) / 1000, compute: Math.round(lc * 10) / 10, size: Math.round(ln * 100) / 100 }[task?.on ?? "gap"];
  const done = useTask(task, value);
  const desc = `Compute ${fmtSI(C)}FLOPs. Model size ${fmtSI(N)} parameters, so ${fmtSI(D)} tokens, ${fmt(ratio, 0)} tokens per parameter. Predicted loss ${fmt(loss, 3)}; the best size for this budget is ${fmtSI(opt.N)} with loss ${fmt(opt.loss, 3)}.`;
  const lnLog = Math.log10(N), ldLog = Math.log10(Math.max(1, D));

  const controls = (
    <>
      <span className="contents" {...cL.props}>
        <Slider label="compute C" value={lc} min={18} max={26} step={0.1} onChange={(v) => setLc(v)} format={(v) => `${fmt(10 ** (v - Math.floor(v)), 1)}·${pow10(Math.floor(v))}`} color="var(--link-3)" />
      </span>
      <span className="contents" {...nL.props}>
        <Slider label="model size N" value={ln} min={5} max={13} step={0.02} onChange={setN} format={(v) => fmtSI(10 ** v, 2)} color="var(--link-1)" />
      </span>
      <Button onClick={() => { setN(Math.log10(opt.N)); announce(`Best size for this budget: ${fmtSI(opt.N)} parameters.`); }}>★ Best size</Button>
      <Button onClick={() => { setN(Math.log10(kap)); announce(`Kaplan 2020 would pick ${fmtSI(kap)} parameters: ${fmt(kap / opt.N, 1)} times bigger than the Chinchilla optimum.`); }}>Kaplan&apos;s advice</Button>
      <Pills label="fit" value={fitName} options={[{ v: "epoch", label: "Chinchilla re-fit (2024)" }, { v: "hoffmann", label: "Chinchilla as printed (2022)" }]} onChange={setFitName} />
    </>
  );

  return (
    <Frame title={title} desc={desc} controls={controls}>
      <TaskBanner task={task} done={done} />
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="group" aria-label="Loss versus model size at fixed compute">
        {[6, 7, 8, 9, 10, 11, 12, 13].map((v) => (
          <g key={v}>
            <line x1={xA(v)} x2={xA(v)} y1={pad.t} y2={H - pad.b} stroke="var(--line)" strokeWidth={0.6} />
            <text x={xA(v)} y={H - pad.b + 14} fontSize={10} textAnchor="middle" fill="var(--muted)">{pow10(v)}</text>
          </g>
        ))}
        <text x={(W + pad.l) / 2} y={H - 4} fontSize={10.5} textAnchor="middle" fill="var(--link-1)">model size N (parameters) →</text>
        {[2, 2.5, 3, 3.5, 4, 5, 6].filter((v) => v > yMin && v <= yMax).map((v) => (
          <g key={v}>
            <line x1={pad.l} x2={W - pad.r} y1={yA(v)} y2={yA(v)} stroke="var(--line)" strokeWidth={0.6} />
            <text x={pad.l - 6} y={yA(v) + 3} fontSize={10} textAnchor="end" fill="var(--muted)">{v}</text>
          </g>
        ))}
        <text x={12} y={pad.t + 70} fontSize={10.5} fill="var(--accent)" transform={`rotate(-90 12 ${pad.t + 70})`} textAnchor="middle">loss (nats/token)</text>
        <g {...eL.props}>
          <line x1={pad.l} x2={W - pad.r} y1={yA(fit.E)} y2={yA(fit.E)} stroke="var(--link-4)" strokeDasharray="5 4" strokeWidth={eL.on ? 2.5 : 1.2} />
          <text x={pad.l + 4} y={yA(fit.E) - 5} fontSize={10} fill="var(--link-4)">E = {fit.E}: loss no model can beat</text>
        </g>
        {[-2, -1, 1, 2].map((d) => (
          <path key={d} d={curve(lc + d)} fill="none" stroke="var(--muted)" strokeWidth={0.8} opacity={0.5} />
        ))}
        {[-2, -1, 1, 2].map((d) => {
          const o = chinchillaOptimal(10 ** (lc + d), fit);
          return Math.log10(o.N) > 6 && Math.log10(o.N) < 13 ? <circle key={d} cx={xA(Math.log10(o.N))} cy={yA(o.loss)} r={2.5} fill="var(--muted)" /> : null;
        })}
        <path d={curve(lc)} fill="none" stroke="var(--accent)" strokeWidth={lL.on ? 4 : 2.5} {...lL.props} />
        <text x={xA(Math.log10(opt.N))} y={yA(opt.loss) - 14} fontSize={11} textAnchor="middle" fill="var(--link-3)">★ {fmtSI(opt.N, 2)}</text>
        <path d={star(xA(Math.log10(opt.N)), yA(opt.loss), 8)} fill="var(--link-3)" stroke="var(--ink)" strokeWidth={0.6} />
        {/* Kaplan marker */}
        {Math.log10(kap) < 13 && (
          <g>
            <line x1={xA(Math.log10(kap))} x2={xA(Math.log10(kap))} y1={yA(isoFlopLoss(C, kap, fit)) - 12} y2={yA(isoFlopLoss(C, kap, fit)) + 12} stroke="var(--link-4)" strokeWidth={2} />
            <text x={xA(Math.log10(kap))} y={yA(isoFlopLoss(C, kap, fit)) - 16} fontSize={9.5} textAnchor="middle" fill="var(--link-4)">Kaplan&apos;s pick</text>
          </g>
        )}
        <g
          role="slider"
          tabIndex={0}
          aria-label="Model size N"
          aria-valuemin={5}
          aria-valuemax={13}
          aria-valuenow={Math.round(ln * 100) / 100}
          aria-valuetext={`${fmtSI(N)} parameters, loss ${fmt(loss, 3)}`}
          onKeyDown={(e) => {
            if (e.key === "ArrowRight" || e.key === "ArrowUp") { e.preventDefault(); setN(ln + 0.05); }
            if (e.key === "ArrowLeft" || e.key === "ArrowDown") { e.preventDefault(); setN(ln - 0.05); }
          }}
          onPointerDown={(e) => (e.currentTarget as Element).setPointerCapture(e.pointerId)}
          onPointerMove={(e) => {
            if (!(e.buttons & 1)) return;
            const svg = (e.currentTarget as SVGGElement).ownerSVGElement!;
            const r = svg.getBoundingClientRect();
            const px = ((e.clientX - r.left) / r.width) * W;
            setN(6 + ((px - pad.l) / (W - pad.l - pad.r)) * 7);
          }}
          style={{ cursor: "ew-resize", touchAction: "none" }}
        >
          <line x1={xA(ln)} x2={xA(ln)} y1={pad.t} y2={H - pad.b} stroke="var(--link-1)" strokeDasharray="3 3" strokeWidth={nL.on ? 2.5 : 1} />
          <circle cx={xA(ln)} cy={yA(loss)} r={16} fill="transparent" />
          <circle cx={xA(ln)} cy={yA(loss)} r={8} fill="var(--accent)" stroke="var(--ink)" strokeWidth={1.5} />
          <text x={Math.min(W - 120, xA(ln) + 12)} y={Math.max(pad.t + 12, yA(loss) - 12)} fontSize={11.5} fill="var(--ink)">loss {fmt(loss, 3)}{gap > 0.0005 ? ` (+${fmt(gap, 3)})` : " ✓"}</text>
        </g>
      </svg>

      {/* budget bar */}
      <div className="mt-2 text-sm">
        <div className="mb-1 flex flex-wrap justify-between gap-x-3 font-mono text-xs">
          <span style={{ color: "var(--link-1)", fontWeight: nL.on ? 700 : 400 }}>brain N = {fmtSI(N)} params</span>
          <span style={{ color: "var(--link-2)", fontWeight: dL.on ? 700 : 400 }} {...dL.props}>reading D = {fmtSI(D)} tokens</span>
          <span>
            <b>{fmt(ratio, ratio < 10 ? 1 : 0)}</b> tokens per parameter <span className="text-muted">(best here ≈ {fmt(opt.tokensPerParam, 0)})</span>
          </span>
        </div>
        <div className="flex h-5 overflow-hidden rounded-full border border-line" aria-hidden>
          <div style={{ width: `${(lnLog / (lnLog + ldLog)) * 100}%`, background: "var(--link-1)" }} />
          <div style={{ width: `${(ldLog / (lnLog + ldLog)) * 100}%`, background: "var(--link-2)" }} />
        </div>
        <p className="mt-1 text-xs text-muted">Bar = how the budget splits on a log scale: log N vs log D. Slide N right and D must shrink, because N × D is fixed by the budget.</p>
      </div>

      {runs && (
        <>
          <p className="mt-4 mb-1 font-mono text-xs text-muted">who followed which advice? model size vs training compute (6·N·D)</p>
          <svg viewBox={`0 0 ${W} ${H2}`} className="w-full" role="img" aria-label="Model size versus compute for real training runs (numbered, listed below), with Kaplan and Chinchilla optimal lines">
            {[22, 23, 24, 25].map((v) => (
              <g key={v}>
                <line x1={xB(v)} x2={xB(v)} y1={pad.t} y2={H2 - pad.b} stroke="var(--line)" strokeWidth={0.6} />
                <text x={xB(v)} y={H2 - pad.b + 14} fontSize={10} textAnchor="middle" fill="var(--muted)">{pow10(v)}</text>
              </g>
            ))}
            <text x={(W + pad.l) / 2} y={H2 - 4} fontSize={10.5} textAnchor="middle" fill="var(--link-3)">training compute C (FLOPs) →</text>
            {[9, 10, 11, 12].map((v) => (
              <g key={v}>
                <line x1={pad.l} x2={W - pad.r} y1={yB(v)} y2={yB(v)} stroke="var(--line)" strokeWidth={0.6} />
                <text x={pad.l - 6} y={yB(v) + 3} fontSize={10} textAnchor="end" fill="var(--muted)">{pow10(v)}</text>
              </g>
            ))}
            <text x={12} y={pad.t + 80} fontSize={10.5} fill="var(--link-1)" transform={`rotate(-90 12 ${pad.t + 80})`} textAnchor="middle">parameters N</text>
            <path d={line((c) => chinchillaOptimal(c, fit).N)} fill="none" stroke="var(--link-3)" strokeWidth={2.2} />
            <path d={line(kaplanOptimalN)} fill="none" stroke="var(--link-4)" strokeWidth={1.8} strokeDasharray="6 4" />
            <text x={xB(22.6)} y={yB(Math.log10(chinchillaOptimal(10 ** 22.6, fit).N)) + 16} fontSize={10} fill="var(--link-3)">Chinchilla-optimal</text>
            <text x={xB(22.1)} y={yB(Math.log10(kaplanOptimalN(10 ** 22.1))) - 8} fontSize={10} fill="var(--link-4)">Kaplan 2020</text>
            {FAMOUS_RUNS.map((r, i) => {
              const x = xB(Math.log10(trainFlops(r.N, r.D))), y = yB(Math.log10(r.N));
              const tiny = r.name === "TinyGPT";
              return (
                <g key={r.name}>
                  <circle cx={x} cy={y} r={tiny ? 4 : 7.5} fill={tiny ? "var(--accent)" : "var(--surface)"} stroke={tiny ? "none" : "var(--ink)"} opacity={tiny ? 1 : 0.85} />
                  {tiny ? <text x={x + 7} y={y + 4} fontSize={10} fill="var(--accent)">TinyGPT</text> : <text x={x} y={y + 3.5} fontSize={9} textAnchor="middle" fill="var(--ink)">{i + 1}</text>}
                </g>
              );
            })}
            {lc >= 21.5 && lc <= 25.5 && ln >= 9 && ln <= 12 && (
              <g>
                <circle cx={xB(lc)} cy={yB(ln)} r={10} fill="none" stroke="var(--accent)" strokeWidth={2.5} />
                <text x={xB(lc) + 12} y={yB(ln) - 8} fontSize={10} fill="var(--accent)">you</text>
              </g>
            )}
          </svg>
          <ol className="mt-1 grid gap-x-4 gap-y-0.5 font-mono text-[11px] sm:grid-cols-2" aria-label="Training runs">
            {FAMOUS_RUNS.map((r, i) => (
              <li key={r.name}>
                {i + 1}. {r.name}: {fmtSI(r.N)} params, {fmtSI(r.D)} tokens, <b>{fmt(r.D / r.N, 1)}</b> tok/param
              </li>
            ))}
          </ol>
          <p className="mt-1 text-xs text-muted">
            Real runs: parameters and training tokens from each paper; C = 6ND. Off this chart, far bottom-left: our TinyGPT read {fmtSI(TINY_RUN.D)} characters with {fmtSI(TINY_RUN.N)} weights ({fmtSI(trainFlops(TINY_RUN.N, TINY_RUN.D))}FLOPs), {fmt(TINY_RUN.D / TINY_RUN.N, 0)} per weight, far past “optimal”, like Llama 3. Loss values are only comparable within one dataset and tokenizer, so this panel compares choices, not scores.
          </p>
        </>
      )}
    </Frame>
  );
}

function star(cx: number, cy: number, r: number) {
  const p: string[] = [];
  for (let i = 0; i < 10; i++) {
    const a = -Math.PI / 2 + (i * Math.PI) / 5, rr = i % 2 ? r * 0.45 : r;
    p.push(`${(cx + rr * Math.cos(a)).toFixed(1)},${(cy + rr * Math.sin(a)).toFixed(1)}`);
  }
  return "M" + p.join("L") + "Z";
}

export const demo: ChinchillaFrontierProps = {};
