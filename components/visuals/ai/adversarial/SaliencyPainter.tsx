"use client";
// @visual view
// @height 720
import { useMemo, useState } from "react";
import { Button, Frame, Slider, fmt } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { Pills } from "../aiKit";
import { LineChart } from "../training/parts";
import { EYES, MOUTH, gradTimesInput, integratedGradients, pathValues, saliency, shapleyPixels, smileModel } from "@/lib/ml/adversarial";

type Method = "gradient" | "gradxinput" | "ig" | "shapley";
const METHODS: { v: Method; label: string }[] = [
  { v: "gradient", label: "Gradient" },
  { v: "gradxinput", label: "Gradient × input" },
  { v: "ig", label: "Integrated gradients" },
  { v: "shapley", label: "Shapley" },
];

export type SaliencyPainterProps = {
  /** starting picture: 25 numbers in [0, 1] row-major, or a preset "smile", "smile-mess", "eyes", "blank" */
  image?: number[] | "smile" | "smile-mess" | "eyes" | "blank";
  method?: Method;
  /** which method pills to show (default all four) */
  methods?: Method[];
  /** integrated-gradients steps (default 64) */
  steps?: number;
  /** show the "wiring" overlay toggle (default true) */
  truth?: boolean;
  title?: string;
  /**
   * on: "f" (smile score), "sum" (total attribution), "gap" (|Σ attributions − (f(x) − f(blank))|, 0 = complete),
   * "painted" (pixels on), "max" (largest |attribution|)
   */
  task?: TaskSpec & { on?: "f" | "sum" | "gap" | "painted" | "max" };
};

const PRESET: Record<string, number[]> = {
  blank: new Array(25).fill(0),
  eyes: Array.from({ length: 25 }, (_, i) => (EYES.includes(i) ? 1 : 0)),
  smile: Array.from({ length: 25 }, (_, i) => (EYES.includes(i) || MOUTH.includes(i) ? 1 : 0)),
  "smile-mess": Array.from({ length: 25 }, (_, i) => (EYES.includes(i) || MOUTH.includes(i) || i === 2 || i === 12 || i === 4 ? 1 : 0)),
};
const BASE = new Array(25).fill(0);
const model = smileModel();

/**
 * SaliencyPainter — "why did the network say that?" on a 5×5 picture. Paint pixels (click or Enter/Space on a cell);
 * a tiny hand-wired network (25 → 3 → 1: an "eyes" unit, a "mouth" unit and a "mess" unit, sigmoid output) scores
 * how smiley it is. The right grid shows one attribution method: plain gradient (Simonyan et al. 2014), gradient ×
 * input, integrated gradients from a blank picture (Sundararajan et al. 2017) or exact Shapley values with blank
 * pixels as "absent" (SHAP's interventional game, Lundberg & Lee 2017; exact over the painted pixels, sampled
 * above 14). Orange = pushed the score up, blue = pushed it down. The check line tests completeness: do the
 * attributions add up to f(x) − f(blank)? For a full smile the sigmoid saturates and plain gradients go to ~0: the
 * break-it. "Wiring" outlines the pixels each hidden unit really reads. Links: "f" (5 accent, the score), "phi"
 * (1 blue, the attribution grid), "base" (2 green, the blank baseline / path), "x" (4 pink, the picture).
 */
export function SaliencyPainter({ image = "smile", method: m0 = "ig", methods = ["gradient", "gradxinput", "ig", "shapley"], steps: s0 = 64, truth = true, title = "Which pixels made it smile?", task }: SaliencyPainterProps) {
  const announce = useAnnounce();
  const [x, setX] = useState<number[]>(() => (Array.isArray(image) ? image.slice(0, 25) : PRESET[image].slice()));
  const [method, setMethod] = useState<Method>(m0);
  const [steps, setSteps] = useState(s0);
  const [wiring, setWiring] = useState(false);
  const lF = useLink("f");
  const lPhi = useLink("phi");
  const lBase = useLink("base");
  const lX = useLink("x");

  const f = model.f(x);
  const f0 = model.f(BASE);
  const res = useMemo(() => {
    if (method === "gradient") return { phi: saliency(model, x), note: "" };
    if (method === "gradxinput") return { phi: gradTimesInput(model, x), note: "" };
    if (method === "ig") return { phi: integratedGradients(model, x, BASE, steps), note: `${steps} steps` };
    const sh = shapleyPixels(model, x, BASE, undefined, 300, 1);
    return { phi: sh.phi, note: sh.exact ? `exact: ${sh.calls} coalitions` : `estimate from 300 random orders` };
  }, [method, x, steps]);
  const path = useMemo(() => pathValues(model, x, BASE, 41), [x]);
  const sum = res.phi.reduce((a, b) => a + b, 0);
  const gap = Math.abs(sum - (f - f0));
  const maxAbs = Math.max(1e-9, ...res.phi.map(Math.abs));
  const painted = x.filter((v) => v > 0).length;
  const value = task?.on === "sum" ? sum : task?.on === "gap" ? gap : task?.on === "painted" ? painted : task?.on === "max" ? maxAbs : f;
  const done = useTask(task, value);
  const flip = (i: number) => {
    const nx = x.slice();
    nx[i] = nx[i] > 0 ? 0 : 1;
    setX(nx);
    announce(`Pixel row ${Math.floor(i / 5) + 1} column ${(i % 5) + 1} ${nx[i] ? "on" : "off"}. Smile score ${Math.round(model.f(nx) * 100)}%.`);
  };
  const wireColor = (i: number) => (EYES.includes(i) ? "var(--link-2)" : MOUTH.includes(i) ? "var(--link-3)" : "var(--link-4)");
  const cellCls = "relative flex aspect-square items-center justify-center rounded-md border text-[10px] font-mono tabular-nums sm:text-xs";

  return (
    <Frame
      title={title}
      desc={`${painted} pixels painted. Smile score ${Math.round(f * 100)}%. ${METHODS.find((q) => q.v === method)!.label}: attributions add up to ${fmt(sum, 3)}; the score rose by ${fmt(f - f0, 3)} from a blank picture.`}
      controls={
        <>
          <div className="flex flex-wrap gap-2">
            <Button onClick={() => setX(PRESET.smile.slice())}>Smile</Button>
            <Button onClick={() => setX(PRESET["smile-mess"].slice())}>Smile + mess</Button>
            <Button onClick={() => setX(PRESET.eyes.slice())}>Just eyes</Button>
            <Button onClick={() => setX(PRESET.blank.slice())}>Clear</Button>
            {truth && <Button pressed={wiring} onClick={() => setWiring(!wiring)}>Wiring</Button>}
          </div>
          {methods.length > 1 && <Pills label="Explain with" value={method} options={METHODS.filter((q) => methods.includes(q.v))} onChange={(v) => { setMethod(v); announce(METHODS.find((q) => q.v === v)!.label); }} />}
          {method === "ig" && <Slider label="IG steps" value={steps} min={1} max={128} onChange={setSteps} color="var(--link-2)" />}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="grid grid-cols-2 gap-3 sm:gap-6 md:grid-cols-[1fr_1fr_14rem]">
        <div {...lX.props}>
          <p className="mb-1 truncate text-xs text-muted">Your picture (tap)</p>
          <div className="grid grid-cols-5 gap-1" role="group" aria-label="5 by 5 picture">
            {x.map((v, i) => (
              <button
                key={i}
                type="button"
                aria-pressed={v > 0}
                aria-label={`row ${Math.floor(i / 5) + 1}, column ${(i % 5) + 1}`}
                onClick={() => flip(i)}
                className={cellCls}
                style={{ background: v > 0 ? "var(--ink)" : "transparent", borderColor: wiring ? wireColor(i) : lX.on ? "var(--link-4)" : "var(--line)", borderWidth: wiring ? 2 : 1 }}
              />
            ))}
          </div>
        </div>
        <div {...lPhi.props}>
          <p className="mb-1 truncate text-xs text-muted">Credit per pixel</p>
          <div className="grid grid-cols-5 gap-1" aria-hidden>
            {res.phi.map((p, i) => {
              const t = Math.min(1, Math.abs(p) / Math.max(0.2, maxAbs));
              return (
                <div key={i} className={cellCls} style={{ borderColor: wiring ? wireColor(i) : "var(--line)", borderWidth: wiring ? 2 : 1, background: `color-mix(in srgb, ${p >= 0 ? "var(--accent)" : "var(--link-1)"} ${Math.round(t * 55)}%, transparent)`, color: "var(--ink)" }}>
                  {Math.abs(p) >= 0.005 ? fmt(p, 2) : ""}
                </div>
              );
            })}
          </div>
          <p className="mt-1 text-xs text-muted">
            {METHODS.find((q) => q.v === method)!.label}
            {res.note ? ` · ${res.note}` : ""}
          </p>
        </div>
        <div className="col-span-2 flex flex-col gap-2 md:col-span-1">
          <div {...lF.props}>
            <div className="flex items-baseline justify-between text-sm">
              <span style={{ color: "var(--accent)" }}>smile score f</span>
              <span className="font-mono text-2xl tabular-nums" style={{ color: "var(--accent)" }}>{Math.round(f * 100)}%</span>
            </div>
            <div className="mt-1 h-3 rounded" style={{ background: "color-mix(in srgb, var(--ink) 14%, transparent)" }}>
              <div className="h-3 rounded" style={{ width: `${f * 100}%`, background: "var(--accent)", outline: lF.on ? "2px solid var(--ink)" : undefined }} />
            </div>
          </div>
          <p className="font-mono text-xs tabular-nums" aria-live="polite">
            sum of attributions <b>{fmt(sum, 3)}</b>
            <br />
            f(x) − f(blank) = {fmt(f - f0, 3)} {gap < 0.005 ? <span style={{ color: "var(--ok)" }}>✓ adds up</span> : <span style={{ color: "var(--bad)" }}>✗ off by {fmt(gap, 3)}</span>}
          </p>
          <div {...lBase.props}>
            <LineChart
              label="Smile score along the straight path from the blank picture (left) to your picture (right). A flat end means plain gradients at your picture see nothing."
              series={[{ label: "f along the path", pts: path, color: "var(--link-2)" }]}
              xMax={40}
              yMin={0}
              yMax={1}
              xLabel="blank → your picture"
              yLabel=""
              height={120}
              legend={false}
            />
          </div>
        </div>
      </div>
      {wiring && (
        <ul className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs">
          <li style={{ color: "var(--link-2)" }}>▢ eyes unit (+3)</li>
          <li style={{ color: "var(--link-3)" }}>▢ mouth unit (+2.5)</li>
          <li style={{ color: "var(--link-4)" }}>▢ mess unit (−1.2)</li>
        </ul>
      )}
    </Frame>
  );
}

export const demo: SaliencyPainterProps = {};
