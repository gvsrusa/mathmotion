// Browser loader for the offline fine-tuning results (scripts/ml/tune-gpt.mjs):
// public/ml/tinygpt-tuning.json (report, arena candidates, ΔW spectra) and tinygpt-sft.bin (the
// instruction-tuning LoRA adapter at several checkpoints, float16). Cached promise, lazy.

import { decodeHalf, type GPT } from "./gpt";
import { loadTinyGPT, ML_URL, type TinyGPTMeta } from "./loadGpt";
import { adapterFromFlat, mergeAdapter, type Adapter, type AdapterHeader } from "./tuning";

export type TaskScore = { accuracy: number; byTask: Record<string, { n: number; ok: number }> };
export type ArenaCandidate = { text: string; hack: boolean; logRef: number };
export type TuningReport = {
  adapter: AdapterHeader;
  perCheckpoint: number;
  checkpoints: number[];
  sft: { steps: number; batch: number; lr: number; examples: number; trainable: number; loss: [number, number][]; storyLoss: { base: number; sft: number } };
  heldOut: { n: number; base: TaskScore; sft: TaskScore };
  showcase: { prompt: string; base: string; checkpoints: string[] }[];
  arena: { prompt: string; candidates: ArenaCandidate[] };
  /** One real dense update ΔW (rows = output units), for the LowRankDelta picture. */
  delta?: { layer: number; mat: string; rows: number[][] };
  spectra: { layer: number; mat: string; shape: [number, number]; S: number[]; rank90: number }[];
  dpo: { beta: number; steps: number; rank: number; lr: number; kindBefore: { train: number; test: number }; kindAfter: { train: number; test: number }; log: { step: number; loss: number; chosen: number; rejected: number }[] };
};

export type TuningBundle = {
  base: GPT;
  meta: TinyGPTMeta;
  report: TuningReport;
  adapters: Adapter[];
  /** Base model with the SFT adapter of checkpoint k merged in (k = 0 is the untouched base). */
  sft: (k: number) => GPT;
};

let reportP: Promise<TuningReport> | null = null;
let bundleP: Promise<TuningBundle> | null = null;

/** Just the JSON report (≈ 10 KB): enough for first paint. */
export function loadTuningReport(): Promise<TuningReport> {
  reportP ??= fetch(`${ML_URL}/tinygpt-tuning.json`)
    .then((r) => {
      if (!r.ok) throw new Error(`tinygpt-tuning.json: HTTP ${r.status}`);
      return r.json() as Promise<TuningReport>;
    })
    .catch((e) => {
      reportP = null;
      throw e;
    });
  return reportP;
}

export function loadTuning(): Promise<TuningBundle> {
  bundleP ??= Promise.all([loadTinyGPT(), loadTuningReport(), fetch(`${ML_URL}/tinygpt-sft.bin`).then((r) => {
    if (!r.ok) throw new Error(`tinygpt-sft.bin: HTTP ${r.status}`);
    return r.arrayBuffer();
  })])
    .then(([{ model, meta }, report, buf]) => {
      const flat = decodeHalf(buf);
      const per = report.perCheckpoint;
      if (flat.length !== per * report.checkpoints.length) throw new Error("tinygpt-sft.bin: unexpected size");
      const adapters = report.checkpoints.map((_, k) => adapterFromFlat(model.config, report.adapter, flat.subarray(k * per, (k + 1) * per)));
      const cache = new Map<number, GPT>();
      const sft = (k: number) => {
        const i = Math.max(0, Math.min(adapters.length - 1, k));
        let m = cache.get(i);
        if (!m) cache.set(i, (m = i === 0 ? model : mergeAdapter(model, adapters[i])));
        return m;
      };
      return { base: model, meta, report, adapters, sft };
    })
    .catch((e) => {
      bundleP = null;
      throw e;
    });
  return bundleP;
}
