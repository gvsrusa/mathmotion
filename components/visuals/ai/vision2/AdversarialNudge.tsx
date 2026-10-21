"use client";
// @visual view
// @height 720
import { useMemo, useState } from "react";
import { Button, Frame, Slider, fmt } from "../../shared";
import { Pills } from "../aiKit";
import { CLS_LAYOUT, IMG, argmax, classify, clsLossGrad, fgsm, flipEpsilon, makeSample, pgd, rng32, signNoise, type Params } from "@/lib/ml/vision2";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { Loading, PixelImage, ProbBars, SHAPE_ICON, className, shapeColor, useModel } from "./parts";

type Attack = "fgsm" | "pgd" | "targeted" | "random";
type ModelName = "standard" | "robust";
export type AdversarialNudgeProps = {
  /** starting picture: 0 ring, 1 square, 2 triangle, 3 plus (default 0) */
  shape?: number;
  /** starting ε (L∞ budget in pixel brightness, 0–0.3; default 0) */
  eps?: number;
  /** "fgsm" (one signed gradient step), "pgd" (10 projected steps), "targeted" (10 PGD steps toward `target`), "random" (±ε coin-flip noise). Default "fgsm". */
  attack?: Attack;
  /** target class for the targeted attack (default 2, triangle) */
  target?: number;
  /** "standard" or "robust" (adversarially trained with PGD) model (default "standard") */
  model?: ModelName;
  /** show the attack / model pickers (default true) */
  pickers?: boolean;
  title?: string;
  /** on: "flipped" (1 when the guess differs from the true shape), "eps", "trueProb" (probability of the true shape),
   * "flipEps" (smallest FGSM ε that flips this picture; Infinity if none ≤ 0.4), "targetHit" (1 when the guess is the target) */
  task?: TaskSpec & { on?: "flipped" | "eps" | "trueProb" | "flipEps" | "targetHit" };
};

/**
 * AdversarialNudge — adversarial examples computed live on a tiny trained CNN (ShapeNet, 20×20 shapes). The picture,
 * the perturbation δ (shown magnified: orange brightens a pixel, blue darkens it) and x + δ sit side by side with the
 * model's class probabilities. ε is the L∞ budget: no pixel moves more than ε. FGSM (Goodfellow et al. 2015) takes
 * δ = ε·sign(∇ₓ loss); PGD (Madry et al. 2018) iterates and projects; "targeted" runs PGD downhill on the loss of a chosen class;
 * "random" uses ±ε coin-flip noise of the same size (the control: it rarely flips anything). The robust model was
 * adversarially trained and needs a much bigger ε. Readouts: prediction, "flips at ε ≈ …" (FGSM scan).
 * Links: "eps" (3 yellow, the ε slider), "delta" (5 accent, the noise panel), "grad" (1 blue, ∇ₓ / sign), "pred" (2 green, the adversarial guess).
 */
export function AdversarialNudge(props: AdversarialNudgeProps) {
  const std = useModel("vision2-cls", CLS_LAYOUT);
  const rob = useModel("vision2-cls-robust", CLS_LAYOUT);
  return (
    <Frame title={props.title ?? "Nudge the pixels, fool the network"} desc="An adversarial example: a tiny, carefully chosen change to every pixel flips the network's answer.">
      {std && rob ? <Nudge std={std} rob={rob} {...props} /> : <Loading />}
    </Frame>
  );
}

function Nudge({ std, rob, shape: s0 = 0, eps: e0 = 0, attack: a0 = "fgsm", target: t0 = 2, model: m0 = "standard", pickers = true, task }: AdversarialNudgeProps & { std: Params; rob: Params }) {
  const announce = useAnnounce();
  const [shape, setShape] = useState(Math.max(0, Math.min(3, s0)));
  const [seed, setSeed] = useState(1);
  const [eps, setEps] = useState(e0);
  const [attack, setAttack] = useState<Attack>(a0);
  const [target, setTarget] = useState(t0 === s0 ? (s0 + 1) % 4 : t0);
  const [which, setWhich] = useState<ModelName>(m0);
  const [showGrad, setShowGrad] = useState(false);
  const model = which === "robust" ? rob : std;
  const x = useMemo(() => makeSample(rng32(seed * 31 + shape), shape, 0.03), [seed, shape]);
  const adv = useMemo(() => {
    if (eps === 0) return x;
    if (attack === "random") return signNoise(x, eps, rng32(seed + 9));
    if (attack === "pgd" || attack === "targeted") return pgd(model, x, shape, eps, 10, eps / 4, attack === "targeted" ? target : -1);
    return fgsm(model, x, shape, eps).adv;
  }, [x, eps, attack, model, shape, target, seed]);
  const delta = useMemo(() => Float32Array.from(adv, (v, i) => v - x[i]), [adv, x]);
  const grad = useMemo(() => clsLossGrad(model, x, shape, null).dx, [model, x, shape]);
  const gmax = useMemo(() => Math.max(1e-9, ...Array.from(grad, Math.abs)), [grad]);
  const p0 = useMemo(() => classify(model, x), [model, x]);
  const p1 = useMemo(() => classify(model, adv), [model, adv]);
  const flipAt = useMemo(() => flipEpsilon(model, x, shape, 0.4, 0.005), [model, x, shape]);
  const guess = argmax(p1);
  const flipped = guess !== shape;
  const lE = useLink("eps"), lD = useLink("delta"), lG = useLink("grad"), lP = useLink("pred");

  const value = (() => {
    switch (task?.on) {
      case "eps": return eps;
      case "trueProb": return p1[shape];
      case "flipEps": return flipAt;
      case "targetHit": return attack === "targeted" && guess === target ? 1 : 0;
      default: return flipped ? 1 : 0;
    }
  })();
  const done = useTask(task, value);
  const setE = (v: number) => {
    setEps(v);
    const g = argmax(classify(model, v === 0 ? x : attack === "random" ? signNoise(x, v, rng32(seed + 9)) : attack === "fgsm" ? fgsm(model, x, shape, v).adv : pgd(model, x, shape, v, 10, v / 4, attack === "targeted" ? target : -1)));
    if (g !== guess) announce(`At ε ${fmt(v, 3)} the model now says ${className(g)}.`);
  };

  return (
    <div>
      <TaskBanner task={task} done={done} />
      <div className="grid grid-cols-[minmax(0,1fr)_auto_minmax(0,1fr)_auto_minmax(0,1fr)] items-center gap-1.5 sm:gap-3">
        <figure className="m-0">
          <PixelImage img={x} W={IMG} H={IMG} label={`Original picture: a ${className(shape)}`} />
          <figcaption className="mt-1 text-center text-xs text-muted">picture</figcaption>
        </figure>
        <span aria-hidden className="text-lg text-muted">+</span>
        <figure className="m-0" {...(showGrad ? lG.props : lD.props)}>
          <PixelImage
            img={showGrad ? grad : delta}
            W={IMG}
            H={IMG}
            mode="diverge"
            scale={showGrad ? gmax : Math.max(eps, 1e-6)}
            label={showGrad ? "Gradient of the loss with respect to each pixel" : `Nudge, magnified: every pixel moves by at most ${fmt(eps, 3)}`}
            style={{ outline: (showGrad ? lG.on : lD.on) ? `3px solid ${showGrad ? "var(--link-1)" : "var(--accent)"}` : undefined }}
          />
          <figcaption className="mt-1 text-center text-xs text-muted">{showGrad ? "gradient ∇ₓ" : `nudge ×${eps > 0 ? fmt(1 / eps, 0) : "—"}`}</figcaption>
        </figure>
        <span aria-hidden className="text-lg text-muted">=</span>
        <figure className="m-0" {...lP.props}>
          <PixelImage img={adv} W={IMG} H={IMG} label={`Nudged picture; the model says ${className(guess)}`} style={{ outline: flipped ? "3px solid var(--bad)" : lP.on ? "3px solid var(--link-2)" : undefined }} />
          <figcaption className="mt-1 text-center text-xs text-muted">what the model sees</figcaption>
        </figure>
      </div>

      <p className="mt-3 text-center text-lg" aria-live="polite">
        The model says{" "}
        <strong style={{ color: shapeColor(guess) }}>
          {SHAPE_ICON[guess]} {className(guess)} {fmt(p1[guess] * 100, 0)}%
        </strong>
        {flipped ? <span className="text-bad"> — fooled! It is still a {className(shape)}.</span> : <span className="text-muted"> ✓</span>}
      </p>

      <div className="mt-3" {...lE.props}>
        <Slider label="ε (nudge size)" value={eps} min={0} max={0.3} step={0.005} onChange={setE} format={(v) => fmt(v, 3)} color="var(--link-3)" />
      </div>
      <p className="mt-1 font-mono text-xs text-muted tabular-nums">
        Each pixel changes by at most {fmt(eps * 255, 0)} out of 255 brightness levels.{" "}
        {Number.isFinite(flipAt) ? <>A one-step FGSM nudge flips this picture at ε ≈ <span className="text-ink">{fmt(flipAt, 3)}</span>.</> : <>No FGSM nudge up to ε = 0.4 flips this picture.</>}
      </p>

      <div className="mt-3 grid gap-4 sm:grid-cols-2">
        <div>
          <p className="mb-1 text-xs text-muted">Guess for the picture</p>
          <ProbBars probs={p0} highlight={shape} compact />
        </div>
        <div>
          <p className="mb-1 text-xs text-muted">Guess for the nudged picture</p>
          <ProbBars probs={p1} highlight={guess} compact />
        </div>
      </div>

      <div className="mt-4 flex flex-wrap items-center gap-x-5 gap-y-3">
        <div className="flex flex-wrap gap-1.5" role="group" aria-label="Picture">
          {[0, 1, 2, 3].map((k) => (
            <button key={k} type="button" aria-pressed={shape === k} onClick={() => { setShape(k); if (k === target) setTarget((k + 1) % 4); }} className="min-h-11 rounded-lg border border-line px-3 text-sm hover:border-accent aria-pressed:border-accent aria-pressed:text-accent">
              <span style={{ color: shapeColor(k) }}>{SHAPE_ICON[k]}</span> {className(k)}
            </button>
          ))}
          <Button onClick={() => setSeed((s) => s + 1)}>↻ Another one</Button>
        </div>
        <Button pressed={showGrad} onClick={() => setShowGrad((g) => !g)}>{showGrad ? "Show the nudge" : "Show the raw gradient"}</Button>
        {pickers && (
          <>
            <Pills label="Attack" value={attack} onChange={setAttack} options={[{ v: "fgsm", label: "FGSM (1 step)" }, { v: "pgd", label: "PGD (10 steps)" }, { v: "targeted", label: "Targeted (10 steps)" }, { v: "random", label: "Random noise" }]} />
            {attack === "targeted" && (
              <Pills label="Target" value={target} onChange={setTarget} options={[0, 1, 2, 3].filter((k) => k !== shape).map((k) => ({ v: k, label: `${SHAPE_ICON[k]} ${className(k)}` }))} />
            )}
            <Pills label="Model" value={which} onChange={setWhich} options={[{ v: "standard", label: "Standard" }, { v: "robust", label: "Robust (adversarially trained)" }]} />
          </>
        )}
      </div>
    </div>
  );
}

export const demo: AdversarialNudgeProps = { shape: 0, eps: 0.06 };
