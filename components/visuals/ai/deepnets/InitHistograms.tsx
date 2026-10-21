"use client";
// @visual view
// @height 700
import { useMemo, useState } from "react";
import { Button, Frame, Slider, fmt } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import type { ActName } from "@/lib/ml/nn";
import { chainStats, histogram, initStd, meanFieldStd, type InitKind } from "@/lib/ml/deepnets";
import { Pills } from "../aiKit";
import { LineChart } from "../training/parts";
import { PixelTile, fmtPow } from "./parts";

export type InitHistogramsProps = {
  /** Starting initialisation: "small" (σ = 0.01), "large" (σ = 1), "xavier", "he", "zeros", "custom" (σ = gain/√n). Default "small". */
  init?: InitKind;
  /** Which initialisations the picker offers (default small, large, xavier, he, zeros). */
  inits?: InitKind[];
  /** Activation: "tanh" (default), "relu" or "sigmoid". */
  act?: ActName;
  /** Show the activation picker (default true). */
  actPicker?: boolean;
  /** Layers shown (4–10, default 8). Width is fixed at n = 64. */
  depth?: number;
  /** Starting gain for "custom" init; a gain slider appears when the picker offers "custom". */
  gain?: number;
  title?: string;
  /**
   * on: "std" = std of the last layer's activations; "ratio" = (last-layer pre-activation std) / (first-layer one);
   * "gain" = current gain σ√n; "stuck" = fraction of last-layer units saturated (tanh/sigmoid) or zero (ReLU);
   * "back" = log₁₀(backward signal at layer 1 / at the top layer).
   */
  task?: TaskSpec & { on?: "std" | "ratio" | "gain" | "stuck" | "back" };
};

const N = 64;
const INIT_LABEL: Record<InitKind, string> = { small: "tiny σ = 0.01", large: "big σ = 1", xavier: "Xavier", he: "He", zeros: "all zeros", custom: "custom" };
const ACT_LABEL: Record<string, string> = { tanh: "tanh", relu: "ReLU", sigmoid: "sigmoid" };
const RANGE: Record<string, [number, number]> = { tanh: [-1, 1], sigmoid: [0, 1], relu: [0, 3] };
const BINS = 24;

/** Map an activation value to a 0–1 grey level for the "photocopy" tiles. */
const shade = (act: ActName, v: number) => (act === "tanh" ? (v + 1) / 2 : act === "sigmoid" ? v : v / 2);

/**
 * InitHistograms — what a deep network's layers "see" right after initialisation. A real batch of 200 random inputs
 * goes through 8 layers of 64 neurons (a_l = act(a_{l−1}W_l), W_l ~ N(0, σ²)); each card shows the histogram of one
 * layer's activations plus a "photocopy" tile (one input's 64 activations as an 8×8 picture). Too-small weights fade
 * every copy to grey (everything collapses to 0); too-big ones burn it to black and white (saturation, or explosion
 * for ReLU); Xavier (tanh) and He (ReLU) keep the picture alive all the way down. The chart compares the measured
 * pre-activation spread per layer with the mean-field prediction (dashed) and plots the backward signal (pink).
 * Links: "acts" (5 accent, histograms), "sigma" (2 green, weight σ readout), "n" (3 yellow, fan-in n = 64),
 * "var" (1 blue, the spread line), "grad" (4 pink, backward-signal line).
 */
export function InitHistograms({ init: i0 = "small", inits = ["small", "large", "xavier", "he", "zeros"], act: a0 = "tanh", actPicker = true, depth: d0 = 8, gain: g0 = 1, title = "Photocopy of a photocopy", task }: InitHistogramsProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const depth = Math.max(4, Math.min(10, d0));
  const [init, setInit] = useState<InitKind>(i0);
  const [act, setAct] = useState<ActName>(a0);
  const [gain, setGain] = useState(g0);
  const [seed, setSeed] = useState(1);
  const st = useMemo(() => chainStats({ depth, width: N, act, init, gain, samples: 200, seed }), [depth, act, init, gain, seed]);
  const sigma = initStd(init, N, N, gain);
  const theory = useMemo(() => (sigma > 0 ? meanFieldStd(act, sigma, N, depth) : []), [act, sigma, depth]);
  const [lo, hi] = RANGE[act] ?? [-1, 1];
  const hists = useMemo(
    () =>
      st.acts.map((a) => {
        if (act !== "relu") return histogram(a, lo, hi, BINS);
        const pos = a.filter((v) => v > 0);
        return histogram(pos, lo, hi, BINS).map((f) => (f * pos.length) / Math.max(1, a.length));
      }),
    [st, act, lo, hi],
  );
  const lA = useLink("acts");
  const lS = useLink("sigma");
  const lN = useLink("n");
  const lV = useLink("var");
  const lG = useLink("grad");

  const last = depth - 1;
  const ratio = st.zStd[last] / Math.max(1e-30, st.zStd[0]);
  const back = Math.log10(Math.max(1e-30, st.back[0]) / Math.max(1e-30, st.back[last]));
  const value =
    task?.on === "ratio" ? ratio : task?.on === "gain" ? sigma * Math.sqrt(N) : task?.on === "stuck" ? st.stuck[last] : task?.on === "back" ? back : st.std[last];
  const done = useTask(task, value);

  const verdict = (() => {
    if (init === "zeros") return "Every neuron in a layer computes the same thing: the copies are identical, so they also learn identically. Symmetry is never broken.";
    if (st.zStd[last] < 0.05 * st.zStd[0] || st.std[last] < 1e-3) return "The signal shrinks every layer: the last copies are flat grey. Gradients shrink the same way on the way back.";
    if (act === "relu" && ratio > 5) return "The signal grows every layer: ReLU activations explode off the chart.";
    if (st.stuck[last] > 0.5 && act !== "relu") return back > 1
      ? "Most neurons are pinned at the ends of the activation: the copy is burnt to black and white. The weights are so big that the backward signal still grows layer after layer: chaos."
      : "Most neurons are pinned at the ends of the activation: the copy is burnt to black and white, and saturated neurons pass back very little gradient.";
    return "The spread stays about the same from layer to layer: every copy is as lively as the first.";
  })();

  const pick = (k: InitKind) => {
    setInit(k);
    announce(`${INIT_LABEL[k]} initialisation.`);
  };

  return (
    <Frame
      title={title}
      desc={`${ACT_LABEL[act]} network, ${depth} layers of ${N}, ${INIT_LABEL[init]} (σ = ${fmt(sigma, 4)}). Activation std per layer: ${st.std.map((v) => fmt(v, 3)).join(", ")}. ${verdict}`}
      controls={
        <>
          <Pills label="weights" value={init} options={inits.map((k) => ({ v: k, label: INIT_LABEL[k] }))} onChange={pick} />
          {actPicker && <Pills label="activation" value={act} options={(["tanh", "relu", "sigmoid"] as ActName[]).map((a) => ({ v: a, label: ACT_LABEL[a] }))} onChange={(a) => setAct(a)} />}
          {inits.includes("custom") && (
            <Slider
              label="gain g (σ = g/√n)"
              value={gain}
              min={0.1}
              max={3}
              step={0.05}
              onChange={(v) => {
                setGain(v);
                setInit("custom");
              }}
              format={(v) => fmt(v, 2)}
              color="var(--link-2)"
            />
          )}
          <Button onClick={() => setSeed((s) => s + 1)}>New random data</Button>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <p className="mb-2 font-mono text-sm tabular-nums">
        <span {...lS.props} style={{ color: "var(--link-2)", fontWeight: lS.on ? 700 : undefined }}>
          weight σ = {sigma === 0 ? "0" : fmt(sigma, 4)}
        </span>
        {" · "}
        <span {...lN.props} style={{ color: "var(--link-3)", fontWeight: lN.on ? 700 : undefined }}>
          n = {N} inputs per neuron
        </span>
        {" · "}σ√n = {fmt(sigma * Math.sqrt(N), 2)}
      </p>
      <div className="grid grid-cols-4 gap-2 sm:grid-cols-8" {...lA.props}>
        {hists.map((h, l) => {
          const m = Math.max(1e-9, ...h);
          const tile = st.acts[l].slice(0, N).map((v) => shade(act, v));
          return (
            <div key={l} className={`rounded-lg border p-1 ${lA.on ? "border-accent" : "border-line"}`}>
              <div className="flex items-center justify-between text-[11px] text-muted">
                <span>layer {l + 1}</span>
              </div>
              <svg viewBox="0 0 96 64" className="w-full" aria-hidden>
                <line x1={0} x2={96} y1={63.5} y2={63.5} stroke="var(--line)" />
                {act === "tanh" && <line x1={48} x2={48} y1={0} y2={64} stroke="var(--line)" strokeDasharray="2 2" />}
                {h.map((f, k) => (
                  <rect
                    key={k}
                    x={(k * 96) / BINS + 0.5}
                    y={0}
                    width={96 / BINS - 1}
                    height={63}
                    fill="var(--accent)"
                    style={{ transform: `scaleY(${f / m})`, transformOrigin: "bottom", transformBox: "fill-box", transition: reduced ? undefined : "transform 0.45s ease" }}
                  />
                ))}
              </svg>
              <div className="mt-1 flex items-center gap-1">
                <PixelTile img={Float32Array.from(tile)} size={8} className="h-9 w-9 rounded-sm border border-line" />
                <span className="font-mono text-[11px] leading-tight tabular-nums">
                  std
                  <br />
                  {st.std[l] < 1e-3 && st.std[l] > 0 ? fmtPow(st.std[l]) : fmt(st.std[l], 2)}
                </span>
              </div>
            </div>
          );
        })}
      </div>
      <p className="mt-1 text-xs text-muted">
        Histogram of each layer&apos;s outputs from {lo} to {hi}
        {act === "relu" ? " (the spike of exact zeros is left out)" : ""}. Tile = one input&apos;s 64 activations as a picture.
      </p>
      <p className="my-2 text-sm">{verdict}</p>
      <div className="grid gap-3 sm:grid-cols-2">
        <div {...lV.props}>
          <LineChart
            label="Pre-activation spread per layer, measured and predicted"
            series={[
              { label: "measured spread of z", pts: st.zStd.map((v) => Math.max(v, 1e-12)), color: "var(--link-1)", width: lV.on ? 3.5 : 2 },
              ...(theory.length ? [{ label: "mean-field prediction", pts: theory.map((v) => Math.max(v, 1e-12)), color: "var(--muted)", dash: "4 3" }] : []),
            ]}
            xMax={depth - 1}
            log
            yMin={Math.max(1e-12, Math.min(...st.zStd, ...theory) / 4)}
            yMax={Math.max(1e-11, ...st.zStd, ...theory) * 4}
            xLabel="layer"
            yLabel="std (log)"
            height={150}
          />
        </div>
        <div {...lG.props}>
          <LineChart
            label="Backward signal per layer"
            series={[{ label: "backward signal ∂L/∂a", pts: st.back.map((v) => Math.max(v, 1e-12)), color: "var(--link-4)", width: lG.on ? 3.5 : 2 }]}
            xMax={depth - 1}
            log
            yMin={Math.max(1e-12, Math.min(...st.back) / 4)}
            yMax={Math.max(1e-11, ...st.back) * 4}
            xLabel="layer"
            yLabel="size (log)"
            height={150}
          />
        </div>
      </div>
    </Frame>
  );
}

export const demo: InitHistogramsProps = { init: "small", act: "tanh" };
