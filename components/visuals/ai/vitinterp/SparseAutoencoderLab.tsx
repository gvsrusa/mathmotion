"use client";
// @visual view
// @height 860
// Sparse dictionary learning, live (lib/ml/interp.ts): an SAE trained on the toy model of
// superposition (recovering its hidden feature arrows) or on the real TinyGPT's residual stream
// (features become readable). Recipe after Bricken et al. 2023 and Cunningham et al. 2023:
// ReLU encoder, unit-norm decoder rows, L1 penalty. Written from scratch.
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt } from "../../shared";
import { Choice } from "../../fourier/kit";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { makeRng } from "@/lib/ml/nn";
import {
  SAE_PROMPTS, createSAE, createToy, dictionaryMatch, featureCard, importance, normalizeActs, saeEncode, saeFVU, saeStep, sampleActivations,
  sparseInput, toyColumn, toyHidden, toyStep, type ActSample, type FeatureCard, type SAERun,
} from "@/lib/ml/interp";
import { ModelStatus, tokLabel, useIdle, useTinyGPT } from "../gptKit";
import { Stat, useBudgetLoop, useInView } from "./kit";

export type SparseAutoencoderLabProps = {
  /** "toy": hidden activations of the toy model (2-D, 5 true features). "gpt": TinyGPT's residual stream. */
  source?: "toy" | "gpt";
  /** L1 strength λ (0–8 for gpt, 0–1 for toy). Default 2 (gpt) / 0.3 (toy). */
  lambda?: number;
  /** Dictionary size (toy: 3–10, default 6; gpt: fixed 128). */
  latents?: number;
  /** Train on first view (default true). */
  autoplay?: boolean;
  title?: string;
  /**
   * on: "fvu" (unexplained variance, 0–1), "l0" (average active latents), "matched" (toy: true
   * features found with |cos| > 0.95), "purity" (gpt: mean purity of live features), "lambda", "steps".
   */
  task?: TaskSpec & { on?: "fvu" | "l0" | "matched" | "purity" | "lambda" | "steps" };
};

const SAMPLES = 4096;
const K_GPT = 128;
const SUMMARY = 1600;

/**
 * SparseAutoencoderLab — untangling superposition. An SAE rewrites each activation as a few
 * active "dictionary" directions: x ≈ b + Σ fᵢ dᵢ with f = ReLU(W(x − b) + c) and an L1 penalty
 * λΣfᵢ keeping most fᵢ at zero. Toy: the dots are the toy model's 2-D hidden vectors (a starfish
 * along the 5 hidden feature arrows, dashed); the SAE's dictionary arrows (accent) swing onto
 * them as it trains. GPT: activations streamed from the real TinyGPT's text; each card is one
 * learned feature with the contexts that excite it most (highlighted letter, brightness =
 * activation). Toggle "neurons" to see the raw residual dimensions instead: their top contexts
 * are mixed (polysemantic); the features are mostly about one thing (purity). Break it: λ = 0
 * (dense, tangled) or λ too big (dead features, poor reconstruction).
 * Links: "enc" (1 blue: encoder / activations f), "dec" (5 accent: dictionary directions),
 * "l1" (3 yellow: λ), "recon" (2 green: reconstruction / FVU), "act" (4 pink: L0, active latents).
 */
export function SparseAutoencoderLab({ source = "toy", lambda, latents = 6, autoplay = true, title, task }: SparseAutoencoderLabProps) {
  const reduced = useReducedMotion();
  const [vref, inView] = useInView<HTMLDivElement>();
  const announce = useAnnounce();
  const gptMode = source === "gpt";
  const [lam, setLam] = useState(lambda ?? (gptMode ? 2 : 0.3));
  const [k, setK] = useState(gptMode ? K_GPT : Math.max(3, Math.min(10, latents)));
  const [playing, setPlaying] = useState(autoplay && !reduced);
  const [view, setView] = useState<{ run: SAERun | null; steps: number; fvu: number; l0: number }>({ run: null, steps: 0, fvu: 1, l0: 0 });
  const [neurons, setNeurons] = useState(false);
  const [openCard, setOpenCard] = useState<number | null>(null);
  const [collected, setCollected] = useState(0);
  const [ready, setReady] = useState(false);
  const [cards, setCards] = useState<{ feats: FeatureCard[]; neur: FeatureCard[]; purityF: number; purityN: number; dead: number } | null>(null);
  const lEnc = useLink("enc"), lDec = useLink("dec"), lL1 = useLink("l1"), lRec = useLink("recon"), lAct = useLink("act");
  const idle = useIdle();
  const gpt = useTinyGPT(gptMode && idle);

  // ---------------- data
  const toy = useMemo(() => {
    if (gptMode) return null;
    const r = createToy(5, 2, 1);
    const rng = makeRng(5);
    for (let s = 0; s < 3000; s++) toyStep(r, rng, 0.97, importance(5, 0.7), 256);
    const truth = Array.from({ length: 5 }, (_, i) => toyColumn(r.toy, i));
    const X: Float32Array[] = [];
    while (X.length < 3000) {
      const x = sparseInput(rng, 5, 0.97);
      if (x.some((v) => v > 0)) X.push(toyHidden(r.toy, x));
    }
    return { truth, X };
  }, [gptMode]);
  const gptData = useRef<{ samples: ActSample[]; Y: Float32Array[]; mean: Float32Array } | null>(null);
  const rawSamples = useRef<ActSample[]>([]);
  const genRng = useRef(makeRng(7));

  const runRef = useRef<SAERun | null>(null);
  const rng = useRef(makeRng(11));
  const lamRef = useRef(lam);
  const frame = useRef(0);
  const perFrame = useRef(0);
  const data = (): Float32Array[] | null => (gptMode ? gptData.current?.Y ?? null : toy?.X ?? null);

  const reset = useCallback(() => {
    rng.current = makeRng(11);
    if (gptMode) {
      runRef.current = gptData.current ? createSAE(64, K_GPT, 2, 2e-3, gptData.current.mean) : null;
    } else {
      runRef.current = createSAE(2, k, 2, 0.01);
      if (reduced && toy) for (let i = 0; i < 2000; i++) saeStep(runRef.current, Array.from({ length: 64 }, () => toy.X[Math.floor(rng.current() * toy.X.length)]), lamRef.current);
    }
    setView({ run: runRef.current, steps: runRef.current?.steps ?? 0, fvu: 1, l0: 0 });
    setCards(null);
  }, [gptMode, k, reduced, toy]);
  useEffect(() => reset(), [reset]);

  const summarise = useCallback(() => {
    const g = gptData.current, r = runRef.current;
    if (!g || !r) return;
    const sub = g.samples.slice(0, SUMMARY);
    const A = sub.map((_, i) => saeEncode(r.sae, g.Y[i]));
    const all = Array.from({ length: r.sae.k }, (_, f) => featureCard(f, A.map((a) => a[f]), sub, 10));
    const alive = all.filter((c) => c.freq > 0.002);
    const neur = Array.from({ length: 64 }, (_, j) => featureCard(j, sub.map((_, i) => g.Y[i][j] - g.mean[j]), sub, 10));
    const pick = (cs: FeatureCard[]) => [...cs].sort((a, b) => b.purity - a.purity || b.freq - a.freq);
    // neurons: show a spread (not cherry-picked): every 5th dimension
    setCards({
      feats: pick(alive).slice(0, 12),
      neur: neur.filter((_, j) => j % 5 === 0).slice(0, 12),
      purityF: alive.length ? alive.reduce((s, c) => s + c.purity, 0) / alive.length : 0,
      purityN: neur.reduce((s, c) => s + c.purity, 0) / neur.length,
      dead: r.sae.k - alive.length,
    });
  }, []);

  const step = useCallback(() => {
    // gpt: first stream activations from the model, one sequence per call
    if (gptMode && !gptData.current) {
      const m = gpt.model;
      if (!m) return false;
      const t0 = performance.now();
      while (rawSamples.current.length < SAMPLES && performance.now() - t0 < 10) {
        const p = SAE_PROMPTS[Math.floor(rawSamples.current.length / 64) % SAE_PROMPTS.length];
        rawSamples.current.push(...sampleActivations(m, p, genRng.current));
      }
      if (rawSamples.current.length >= SAMPLES) {
        const samples = rawSamples.current.slice(0, SAMPLES);
        const { Y, mean } = normalizeActs(samples.map((s) => s.act));
        gptData.current = { samples, Y, mean };
        runRef.current = createSAE(64, K_GPT, 2, 2e-3, mean);
        setReady(true);
        setView({ run: runRef.current, steps: 0, fvu: 1, l0: 0 });
      }
      return false;
    }
    const r = runRef.current, X = data();
    if (!r || !X) return false;
    if (r.steps >= (gptMode ? 4000 : 6000)) return false;
    if (!gptMode && ++perFrame.current > 6) return false; // slow enough to watch the arrows swing
    saeStep(r, Array.from({ length: 64 }, () => X[Math.floor(rng.current() * X.length)]), lamRef.current);
  }, [gptMode, gpt.model]); // eslint-disable-line react-hooks/exhaustive-deps

  const paint = useCallback(() => {
    frame.current++;
    perFrame.current = 0;
    if (gptMode && !gptData.current) {
      setCollected(rawSamples.current.length);
      return;
    }
    const r = runRef.current, X = data();
    if (!r || !X) return;
    const every = frame.current % 15 === 0;
    setView({ run: r, steps: r.steps, fvu: every ? saeFVU(r.sae, X.slice(0, 600)) : view.fvu, l0: r.l0 });
    if (gptMode && (frame.current % 90 === 0 || r.steps >= 4000)) summarise();
    if (r.steps >= (gptMode ? 4000 : 6000)) {
      setPlaying(false);
      setView({ run: r, steps: r.steps, fvu: saeFVU(r.sae, X.slice(0, 1000)), l0: r.l0 });
      if (gptMode) summarise();
      announce("Training finished.");
    }
  }, [gptMode, summarise, announce, view.fvu]); // eslint-disable-line react-hooks/exhaustive-deps
  const collecting = gptMode && !ready;
  useBudgetLoop(inView && ((playing || collecting) && (!gptMode || !!gpt.model)), step, paint, 8);

  const burst = () => {
    for (let i = 0; i < 1500; i++) {
      perFrame.current = 0;
      if (step() === false && !(gptMode && !gptData.current)) break;
    }
    paint();
    if (gptMode) summarise();
  };
  const setL = (v: number) => {
    setLam(v);
    lamRef.current = v;
  };

  const run = view.run;
  const matchArr = useMemo(() => (!gptMode && run && toy ? dictionaryMatch(run.sae, toy.truth) : []), [gptMode, run, toy, view]); // eslint-disable-line react-hooks/exhaustive-deps
  const matched = matchArr.filter((m) => m > 0.95).length;

  const value = (() => {
    switch (task?.on) {
      case "l0": return view.l0;
      case "matched": return matched;
      case "purity": return cards?.purityF ?? 0;
      case "lambda": return lam;
      case "steps": return view.steps;
      default: return view.fvu;
    }
  })();
  const done = useTask(task, value);

  const desc = gptMode
    ? collecting
      ? `Collecting TinyGPT activations: ${collected} of ${SAMPLES}.`
      : `Sparse autoencoder with ${K_GPT} features on TinyGPT's residual stream, λ = ${fmt(lam, 2)}, ${view.steps} steps: ${fmt(view.l0, 1)} features active on average, ${Math.round(view.fvu * 100)}% of variance unexplained.${cards ? ` Mean purity: features ${Math.round(cards.purityF * 100)}%, raw neurons ${Math.round(cards.purityN * 100)}%.` : ""}`
    : `Toy activations in 2-D along 5 hidden feature directions. SAE with ${k} dictionary arrows, λ = ${fmt(lam, 2)}: ${matched} of 5 true directions found, ${fmt(view.l0, 2)} active per point, ${Math.round(view.fvu * 100)}% unexplained.`;

  const R = 120;
  return (
    <Frame
      title={title ?? (gptMode ? "Find the features inside TinyGPT" : "An SAE finds the hidden arrows")}
      desc={desc}
      controls={
        <>
          {reduced ? <Button onClick={burst}>Train 1,500 steps</Button> : <PlayButton playing={playing} onToggle={() => setPlaying((v) => !v)} />}
          <Button onClick={() => { reset(); if (!reduced) setPlaying(true); }}>Reset</Button>
          <span {...lL1.props} className="contents">
            <Slider label="sparsity λ" value={lam} min={0} max={gptMode ? 8 : 1} step={gptMode ? 0.1 : 0.01} onChange={setL} format={(v) => fmt(v, 2)} color="var(--link-3)" />
          </span>
          {!gptMode && <Choice label="dictionary size" value={String(k)} options={[3, 4, 5, 6, 8, 10].map((v) => ({ id: String(v), label: String(v) }))} onChange={(v) => setK(+v)} />}
          {gptMode && <Button onClick={() => setNeurons((v) => !v)} pressed={neurons}>show raw neurons instead</Button>}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div ref={vref}>
      <div className="mb-2 flex flex-wrap gap-2">
        <span {...lRec.props}><Stat label="unexplained variance" value={`${Math.round(view.fvu * 100)}%`} color="var(--link-2)" /></span>
        <span {...lAct.props}><Stat label="active per input (L0)" value={fmt(view.l0, gptMode ? 1 : 2)} color="var(--link-4)" /></span>
        <Stat label="steps" value={String(view.steps)} />
        {!gptMode && <Stat label="true arrows found" value={`${matched} / 5`} color="var(--accent)" />}
        {gptMode && cards && <Stat label="purity: features vs neurons" value={`${Math.round(cards.purityF * 100)}% vs ${Math.round(cards.purityN * 100)}%`} color="var(--accent)" />}
        {gptMode && cards && <Stat label="dead features" value={`${cards.dead} / ${K_GPT}`} />}
        {gptMode && <ModelStatus state={gpt} />}
      </div>

      {!gptMode && toy && run && (
        <svg viewBox={`${-R - 16} ${-R - 16} ${2 * R + 32} ${2 * R + 32}`} className="mx-auto w-full max-w-[340px]" role="img" aria-label="toy activations and dictionary arrows">
          <circle r={R / 1.3} fill="none" stroke="var(--line)" strokeDasharray="3 4" />
          {toy.X.slice(0, 700).map((h, i) => (
            <circle key={i} cx={(h[0] / 1.3) * R} cy={(-h[1] / 1.3) * R} r={1.6} fill="var(--link-1)" fillOpacity={0.45} {...(i === 0 ? lEnc.props : {})} />
          ))}
          {toy.truth.map((c, i) => {
            const n = Math.hypot(c[0], c[1]) || 1;
            return <line key={`t${i}`} x1={0} y1={0} x2={(c[0] / n) * R * 1.08} y2={(-c[1] / n) * R * 1.08} stroke="var(--ink)" strokeOpacity={0.55} strokeDasharray="4 3" strokeWidth={1.2} />;
          })}
          <g {...lDec.props}>
            {Array.from({ length: run.sae.k }, (_, i) => {
              const d = run.sae.p.Wd.subarray(i * 2, i * 2 + 2);
              const fired = run.fired[i] > 0.002;
              const px = d[0] * R * 0.95, py = -d[1] * R * 0.95;
              return (
                <g key={i} opacity={fired ? 1 : 0.3}>
                  <line x1={0} y1={0} x2={px} y2={py} stroke="var(--accent)" strokeWidth={lDec.on ? 4 : 2.6} strokeLinecap="round" />
                  <circle cx={px} cy={py} r={4} fill="var(--accent)" />
                </g>
              );
            })}
          </g>
        </svg>
      )}
      {!gptMode && (
        <p className="mt-1 text-center text-xs text-muted">
          blue dots: the toy&apos;s hidden activations · dashed: its true feature arrows · <span style={{ color: "var(--accent)" }}>orange: the SAE&apos;s dictionary</span> (faded = dead)
        </p>
      )}

      {gptMode && collecting && (
        <div className="rounded-lg border border-line p-3 text-sm">
          {gpt.model ? `TinyGPT is writing text so we can record its thoughts… ${collected} / ${SAMPLES} letters` : "Loading TinyGPT…"}
          <div className="mt-2 h-2 overflow-hidden rounded-full border border-line">
            <div className="h-full" style={{ width: `${(collected / SAMPLES) * 100}%`, background: "var(--accent)" }} />
          </div>
        </div>
      )}
      {gptMode && !collecting && !cards && <p className="text-sm text-muted">Training… feature cards appear in a moment.</p>}
      {gptMode && cards && (
        <ul className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
          {(neurons ? cards.neur : cards.feats).map((c) => {
            const open = openCard === c.index;
            return (
              <li key={`${neurons}-${c.index}`} className="rounded-lg border p-2" style={{ borderColor: neurons ? "var(--line)" : "color-mix(in srgb, var(--accent) 50%, var(--line))" }}>
                <button type="button" aria-expanded={open} onClick={() => setOpenCard(open ? null : c.index)} className="flex w-full min-h-11 items-center justify-between gap-2 text-left text-xs">
                  <span>
                    <b className="font-mono">{neurons ? `neuron ${c.index}` : `feature ${c.index}`}</b>{" "}
                    <span className="text-muted">mostly on</span> <b className="font-mono" style={{ color: "var(--accent)" }}>{tokLabel(c.label)}</b>
                  </span>
                  <span className="font-mono text-muted">{Math.round(c.purity * 100)}% pure · fires {fmt(c.freq * 100, 1)}%</span>
                </button>
                <ul className="mt-1 flex flex-col gap-0.5 font-mono text-[12px]">
                  {c.top.slice(0, open ? 10 : 4).map((t, j) => (
                    <li key={j} className="truncate">
                      <span className="text-muted">{tokLabel(t.text.slice(Math.max(0, t.pos - 12), t.pos))}</span>
                      <span className="rounded px-0.5" style={{ background: `color-mix(in srgb, var(--accent) ${Math.round(25 + 65 * (t.a / (c.max || 1)))}%, var(--surface))`, color: "var(--ink)" }}>{tokLabel(t.text[t.pos])}</span>
                      <span className="text-muted opacity-60">{tokLabel(t.text.slice(t.pos + 1, t.pos + 4))}</span>
                    </li>
                  ))}
                </ul>
              </li>
            );
          })}
        </ul>
      )}
    </div>
    </Frame>
  );
}

export const demo: SparseAutoencoderLabProps = { source: "toy" };
