// Browser loader for the trained TinyGPT (public/ml/, written by scripts/ml/train-gpt.mjs).
// - loadTinyGPT(): fetches tinygpt.json + tinygpt.bin once (module-level promise cache), decodes
//   float16 → Float32 and returns a ready GPT plus the training report (head labels, samples).
// - loadGptExamples(): the small canned-forward-pass file, for an instant first paint before
//   (or instead of) the model.
// Both are lazy: nothing is fetched until a visual asks. The service worker does not precache
// public/ml/ (scripts/build-sw.mjs skips it); its fetch handler caches the files on first use.

import { decodeHalf, fromFlat, paramCount, type GPT, type GPTConfig } from "./gpt";

export type HeadInfo = { layer: number; head: number; prevToken: number; induction: number; label: "induction" | "previous-token" | "mixed" };

export type TinyGPTMeta = {
  format: string;
  config: GPTConfig;
  params: number;
  training: { steps: number; valLoss: number; log: { step: number; train: number; val: number }[] };
  heads: HeadInfo[];
  /** Next-char accuracy when repeating a freshly invented code (needs in-context copying). */
  copying: { task: string; accuracy: number };
  samples: { prompt: string; temperature: number; seed: number; text: string }[];
};

export type GptExample = {
  prompt: string;
  tokens: number[];
  /** attention[layer][head][query] = weights over keys 0…query (causal). */
  attention: number[][][][];
  /** Top-10 next tokens after the whole prompt. */
  top: { id: number; token: string; p: number }[];
  /** Top-3 [id, p] predictions at every position. */
  topPerPos: [number, number][][];
};
export type GptExamples = { vocab: string[]; heads: HeadInfo[]; examples: GptExample[] };

/** TinyGPT's character vocabulary (id = index), known before the model loads; tests check it
 * against public/ml/tinygpt.json. */
export const TINY_VOCAB = [..."\n !\",.:?abcdefghijklmnoprstuvwxyz"];

/** Static-export base path (empty unless the site is served from a sub-path). */
const BASE = process.env.NEXT_PUBLIC_BASE_PATH ?? "";
export const ML_URL = `${BASE}/ml`;

let modelP: Promise<{ model: GPT; meta: TinyGPTMeta }> | null = null;
let examplesP: Promise<GptExamples> | null = null;

async function get(url: string, kind: "json" | "bin") {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  return kind === "json" ? res.json() : res.arrayBuffer();
}

export function loadTinyGPT(): Promise<{ model: GPT; meta: TinyGPTMeta }> {
  modelP ??= Promise.all([get(`${ML_URL}/tinygpt.json`, "json"), get(`${ML_URL}/tinygpt.bin`, "bin")])
    .then(([meta, buf]) => {
      const m = meta as TinyGPTMeta;
      const flat = decodeHalf(buf as ArrayBuffer);
      if (flat.length !== paramCount(m.config)) throw new Error(`tinygpt.bin: ${flat.length} weights, expected ${paramCount(m.config)}`);
      return { model: fromFlat(m.config, flat), meta: m };
    })
    .catch((e) => {
      modelP = null; // allow a retry
      throw e;
    });
  return modelP;
}

export function loadGptExamples(): Promise<GptExamples> {
  examplesP ??= (get(`${ML_URL}/tinygpt-examples.json`, "json") as Promise<GptExamples>).catch((e) => {
    examplesP = null;
    throw e;
  });
  return examplesP;
}
