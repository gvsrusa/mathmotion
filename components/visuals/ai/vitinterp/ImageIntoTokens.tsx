"use client";
// @visual view
// @height 760
// A multimodal model in miniature: picture patches are projected into the same space as word
// tokens and join the text stream ("<9 picture tokens> what colour"); one real attention block
// answers from the last word (lib/ml/interp.ts TinyTx, VQA config), trained live. Like Fuyu
// (raw patches → linear projector → decoder); LLaVA puts a CLIP ViT in front of the projector.
// Written from scratch.
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton } from "../../shared";
import { Choice } from "../../fourier/kit";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { makeRng } from "@/lib/ml/nn";
import {
  ANSWERS, QUESTIONS, SIZE, VQA_TEXT, answersFor, createTrainer, evalAccuracy, patchify, randomScene, renderScene, trainStep,
  txForward, vqaAnswer, vqaConfig, vqaExample, type Question, type Scene, type Trainer,
} from "@/lib/ml/interp";
import { PatchThumb, PixelCanvas, ProbBars, Stat, useBudgetLoop, useInView } from "./kit";
import { useWidth } from "../gptKit";

export type ImageIntoTokensProps = {
  /** First question: "colour", "shape", "side" or "size". Default "colour". */
  question?: Question;
  /** Start training when shown (default false). */
  autoplay?: boolean;
  /** Start blindfolded (picture tokens zeroed). Default false. */
  blind?: boolean;
  title?: string;
  /**
   * on: "accuracy" (held-out, all questions, 0–1), "steps", "blind" (1 = blindfold on),
   * "right" (1 when the current answer is correct), "tokens" (sequence length).
   */
  task?: TaskSpec & { on?: "accuracy" | "steps" | "blind" | "right" | "tokens" };
};

const P = 8;
const MAX_STEPS = 3000;
const Q_LABEL: Record<Question, string> = { colour: "what colour?", shape: "what shape?", side: "which side?", size: "what size?" };

/**
 * ImageIntoTokens — how a chatbot "sees". The picture is cut into 9 patches; a projector turns
 * each into a token (blue) that sits in the same stream as the words "what colour" (green). One
 * attention block reads the stream from the last word and answers (pink). Ribbons show where the
 * answer looks; the glow on the picture shows the same weights. Press Train to teach it from
 * random pictures and questions; ask different questions and watch the attention move. Break it:
 * Blindfold zeroes the picture tokens and the answers fall to guessing.
 * Links: "vis" (1 blue: picture tokens), "txt" (2 green: word tokens), "proj" (3 yellow: the
 * projector W), "attn" (5 accent: attention from the answer slot), "answer" (4 pink).
 */
export function ImageIntoTokens({ question = "colour", autoplay = false, blind: blind0 = false, title = "Picture tokens join the words", task }: ImageIntoTokensProps) {
  const reduced = useReducedMotion();
  const [vref, inView] = useInView<HTMLDivElement>();
  const announce = useAnnounce();
  const [wrap, width] = useWidth<HTMLDivElement>();
  const [q, setQ] = useState<Question>(question);
  const [blind, setBlind] = useState(blind0);
  const [scene, setScene] = useState<Scene>({ shape: "boat", colour: "blue", big: true, x: 0.68, y: 0.5, bg: 2, seed: 9 });
  const [playing, setPlaying] = useState(autoplay && !reduced);
  const [view, setView] = useState<{ tr: Trainer | null; steps: number }>({ tr: null, steps: 0 });
  const [acc, setAcc] = useState<Record<Question, number>>({ colour: 0, shape: 0, side: 0, size: 0 });
  const lVis = useLink("vis"), lTxt = useLink("txt"), lProj = useLink("proj"), lAttn = useLink("attn"), lAns = useLink("answer");

  const trRef = useRef<Trainer | null>(null);
  const rngRef = useRef(makeRng(3));
  const sceneRng = useRef(makeRng(12));
  const frame = useRef(0);
  const testSet = useMemo(() => {
    const r = makeRng(41);
    return QUESTIONS.flatMap((qq) => Array.from({ length: 40 }, () => vqaExample(r, P, qq)));
  }, []);
  const blindRef = useRef(blind0);
  const measure = useCallback((tr: Trainer, b = blindRef.current) => {
    const out = {} as Record<Question, number>;
    for (const qq of QUESTIONS) out[qq] = evalAccuracy(tr.model, testSet.filter((e) => e.q === qq).map((e) => ({ ...e, blind: b })));
    setAcc(out);
  }, [testSet]);
  const reset = useCallback(() => {
    trRef.current = createTrainer(vqaConfig(P), 1);
    rngRef.current = makeRng(3);
    setView({ tr: trRef.current, steps: 0 });
    measure(trRef.current);
  }, [measure]);
  useEffect(() => reset(), [reset]);
  const toggleBlind = () => {
    const b = !blind;
    blindRef.current = b;
    setBlind(b);
    if (trRef.current) measure(trRef.current, b);
    announce(b ? "Blindfold on: the picture tokens are all zeros." : "Blindfold off.");
  };

  const step = useCallback(() => {
    const tr = trRef.current;
    if (!tr || tr.steps >= MAX_STEPS) return false;
    trainStep(tr, Array.from({ length: 8 }, () => vqaExample(rngRef.current, P)));
  }, []);
  const paint = useCallback(() => {
    const tr = trRef.current;
    if (!tr) return;
    frame.current++;
    if (frame.current % 12 === 0 || tr.steps >= MAX_STEPS) measure(tr);
    setView({ tr, steps: tr.steps });
    if (tr.steps >= MAX_STEPS) setPlaying(false);
  }, [measure]);
  useBudgetLoop(inView && (playing), step, paint, 7);
  const burst = () => {
    for (let i = 0; i < 400; i++) if (step() === false) break;
    paint();
    if (trRef.current) measure(trRef.current);
  };

  const img = useMemo(() => renderScene(scene), [scene]);
  const patches = useMemo(() => patchify(img, SIZE, P), [img]);
  const text = useMemo(() => [0, 1 + QUESTIONS.indexOf(q)], [q]);
  const cache = useMemo(() => (view.tr ? txForward(view.tr.model, { patches, text, blind }) : null), [view, patches, text, blind]);
  const T = patches.length + text.length;
  const attn = useMemo(() => {
    if (!cache) return new Float32Array(T);
    const a = new Float32Array(T);
    for (const h of cache.attn) for (let t = 0; t < T; t++) a[t] += h[t] / cache.attn.length;
    return a;
  }, [cache, T]);
  const probs = useMemo(() => {
    if (!cache) return null;
    const mx = Math.max(...cache.out), e = Array.from(cache.out, (v) => Math.exp(v - mx)), z = e.reduce((s, v) => s + v, 0);
    return e.map((v) => v / z);
  }, [cache]);
  const options = answersFor(q);
  const truth = vqaAnswer(scene, q);
  const guess = probs ? options.reduce((b, i) => (probs[i] > probs[b] ? i : b), options[0]) : -1;
  const right = guess === truth;
  const meanAcc = (acc.colour + acc.shape + acc.side + acc.size) / 4;

  const value = (() => {
    switch (task?.on) {
      case "steps": return view.steps;
      case "blind": return blind ? 1 : 0;
      case "right": return right ? 1 : 0;
      case "tokens": return T;
      default: return meanAcc;
    }
  })();
  const done = useTask(task, value);

  // token row geometry
  const w = Math.max(300, width || 640);
  const picW = w < 560 ? Math.min(200, w - 24) : 200;
  const rowW = w < 560 ? w - 8 : w - picW - 32;
  const wordW = 46;
  const cw = Math.max(18, Math.min(40, Math.floor((rowW - 12 - text.length * (wordW + 4)) / patches.length) - 4));
  const cx = (t: number) => (t < patches.length ? t * (cw + 4) + cw / 2 : patches.length * (cw + 4) + 10 + (t - patches.length) * (wordW + 4) + wordW / 2);
  const rowSvgW = cx(T - 1) + wordW / 2 + 4;
  const arcH = 64;

  const ask = (qq: Question) => {
    setQ(qq);
    if (view.tr) {
      const c = txForward(view.tr.model, { patches, text: [0, 1 + QUESTIONS.indexOf(qq)], blind });
      const ops = answersFor(qq);
      const g = ops.reduce((b, i) => (c.out[i] > c.out[b] ? i : b), ops[0]);
      announce(`Asked ${Q_LABEL[qq]} The model answers ${ANSWERS[g]}.`);
    }
  };
  const desc = `Stream of ${patches.length} picture tokens and ${text.length} word tokens: what ${q}. ${view.steps} training steps. The model answers ${guess >= 0 ? ANSWERS[guess] : "…"} (${right ? "right" : "wrong"}; the truth is ${ANSWERS[truth]}). Held-out accuracy: colour ${Math.round(acc.colour * 100)}%, shape ${Math.round(acc.shape * 100)}%, side ${Math.round(acc.side * 100)}%, size ${Math.round(acc.size * 100)}%.${blind ? " Blindfold on." : ""}`;

  return (
    <Frame
      title={title}
      desc={desc}
      controls={
        <>
          {reduced ? <Button onClick={burst}>Train 400 steps</Button> : <PlayButton playing={playing} onToggle={() => setPlaying((v) => !v)} />}
          <Button onClick={() => { setPlaying(false); reset(); }}>Reset</Button>
          <Button onClick={toggleBlind} pressed={blind}>Blindfold</Button>
          <Button onClick={() => setScene(randomScene(sceneRng.current))}>New picture</Button>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div ref={vref}>
      <div ref={wrap} className="flex flex-wrap items-start gap-4">
        <div className="flex flex-col items-center gap-1" style={{ width: picW }}>
          <PixelCanvas img={img} width={picW} grid={P} glow={view.steps > 0 && !blind ? attn.subarray(0, patches.length) : null} label={`picture: a ${scene.big ? "big" : "small"} ${scene.colour} ${scene.shape} on the ${scene.x < 0.5 ? "left" : "right"}`} />
          <p className="text-center text-xs text-muted">glow = where the answer looks</p>
        </div>
        <div className="min-w-0 flex-1 basis-64">
          <Choice label="ask" value={q} options={QUESTIONS.map((qq) => ({ id: qq, label: Q_LABEL[qq] }))} onChange={ask} />
          <div className="mt-2 overflow-x-auto" tabIndex={0} aria-label="token stream">
            <svg width={rowSvgW} height={arcH} aria-hidden className="block" {...lAttn.props}>
              {Array.from(attn).map((a, t) => {
                if (t === T - 1) return null;
                const x0 = cx(T - 1), x1 = cx(t), mid = (x0 + x1) / 2, top = Math.max(4, arcH - 8 - Math.abs(x0 - x1) * 0.28);
                return <path key={t} d={`M ${x0} ${arcH} Q ${mid} ${top} ${x1} ${arcH}`} fill="none" stroke="var(--accent)" strokeWidth={0.6 + 9 * a} strokeOpacity={view.steps ? 0.25 + 0.75 * Math.min(1, a * 3) : 0.15} strokeLinecap="round" />;
              })}
            </svg>
            <div className="flex items-end" style={{ width: rowSvgW }}>
              {patches.map((v, t) => (
                <span key={`${t}-${scene.seed}-${blind}`} {...lVis.props} className="vqa-chip mr-1 flex flex-col items-center rounded-md border p-0.5" style={{ width: cw, borderColor: lVis.on ? "var(--link-1)" : "color-mix(in srgb, var(--link-1) 55%, var(--line))", opacity: blind ? 0.25 : 1, animationDelay: reduced ? undefined : `${t * 40}ms` }}>
                  <PatchThumb v={v} p={P} px={cw - 6} label={`picture token ${t + 1}`} />
                </span>
              ))}
              <span style={{ width: 10 }} aria-hidden />
              {text.map((id, k) => (
                <span key={k} {...lTxt.props} className="mr-1 flex items-center justify-center rounded-md border font-mono text-[10px]" style={{ width: wordW, height: Math.max(cw, 22), borderColor: "var(--link-2)", color: "var(--link-2)", fontWeight: lTxt.on ? 700 : 400 }}>
                  {VQA_TEXT[id]}
                </span>
              ))}
            </div>
            <style>{`@keyframes vitfly2{from{opacity:0;transform:translateX(-24px)}to{opacity:1;transform:none}}.vqa-chip{animation:vitfly2 .35s ease-out both}@media (prefers-reduced-motion: reduce){.vqa-chip{animation:none}}`}</style>
          </div>
          <p className="mt-1 text-xs text-muted">
            <span style={{ color: "var(--link-1)" }}>{patches.length} picture tokens</span> (each 8×8×3 = 192 numbers →{" "}
            <span {...lProj.props} style={{ color: "var(--link-3)", fontWeight: lProj.on ? 700 : 400 }}>projector</span> → 48) +{" "}
            <span style={{ color: "var(--link-2)" }}>{text.length} word tokens</span> → 1 attention block → answer
          </p>
          <div className="mt-2 flex flex-wrap items-start gap-3">
            <div className="min-w-0 flex-1 basis-48 rounded-lg border p-2" {...lAns.props} style={{ borderColor: lAns.on ? "var(--link-4)" : "var(--line)" }}>
              <p className="mb-1 text-xs">
                Answer: <b style={{ color: "var(--link-4)" }}>{view.steps === 0 ? "(untrained) " : ""}{guess >= 0 ? ANSWERS[guess] : "…"}</b>{" "}
                {view.steps > 0 && <span style={{ color: right ? "var(--ok)" : "var(--bad)" }}>{right ? "✓" : `✗ (it is ${ANSWERS[truth]})`}</span>}
              </p>
              {probs && <ProbBars items={options.map((i) => ({ label: ANSWERS[i], p: probs[i] }))} highlight={options.indexOf(guess)} color="var(--link-4)" />}
            </div>
            <div className="flex flex-wrap gap-2">
              <Stat label="training steps" value={String(view.steps)} />
              {QUESTIONS.map((qq) => (
                <Stat key={qq} label={`${qq} right`} value={`${Math.round(acc[qq] * 100)}%`} color={qq === q ? "var(--accent)" : undefined} />
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
    </Frame>
  );
}

export const demo: ImageIntoTokensProps = { question: "colour" };
