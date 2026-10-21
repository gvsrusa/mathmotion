// A live fine-tuning session on TinyGPT for the L14 lessons, run by
// components/visuals/ai/tuning/tuner.worker.ts (or on the main thread as a fallback).
//   mode "sft": LoRA-teach the base model Dot's style (lib/ml/tuneData.ts dotStyle), tracking the
//               new-habit loss, the loss on old-style stories (forgetting) and probe completions.
//   mode "dpo": Direct Preference Optimization from the instruction-tuned model on kind-vs-grumpy
//               pairs, tracking chosen/rejected log-ratios and the kind-answer rate on held-out asks.
// Pure (no DOM); every random choice is seeded so a run replays identically.

import { decodeTokens, encodeChars, generate, mulberry32, type GPT } from "./gpt";
import { LORA_MATS, Tuner, flattenGPT, seqLogProb, type LoraMat, type LoraTarget, type TuneExample } from "./tuning";
import { DOT_PROBES, GENERAL_PROBE, REPLAY, chat, dotStyle, isKind, preferencePairs } from "./tuneData";

export type Where = "attn" | "mlp" | "both";
export const WHERE_MATS: Record<Where, LoraMat[]> = { attn: ["wq", "wv"], mlp: ["w1", "w2"], both: ["wq", "wv", "w1", "w2"] };

export type SessionConfig = {
  mode: "sft" | "dpo";
  rank: number;
  where: Where;
  /** Which blocks get adapters (default: sft [1] = the last layer, dpo [0, 1]). */
  layers?: number[];
  lr: number;
  /** DPO temperature β (default 1). */
  beta?: number;
  /** SFT: mix old-style stories into every batch (rehearsal against forgetting). */
  replay?: boolean;
  seed?: number;
  maxSteps?: number;
};

export type SessionSnap = {
  mode: "sft" | "dpo";
  step: number;
  maxSteps: number;
  trainable: number;
  total: number;
  /** Training loss per step. */
  loss: number[];
  /** SFT: [step, new-habit loss, old-story loss] (nats per character), every few steps. */
  evals: [number, number, number][];
  /** Probe completions at the current weights and at the start. */
  samples: { prompt: string; before: string; after: string }[];
  /** DPO: per-step mean log π/π_ref of the chosen and rejected answers. */
  chosen: number[];
  rejected: number[];
  /** DPO: [step, share of kind answers, share of nonsense answers] on held-out asks. */
  kind: [number, number, number][];
  diverged: boolean;
  done: boolean;
};

export const targetsFor = (where: Where, layers: number[]): LoraTarget[] => layers.flatMap((layer) => WHERE_MATS[where].map((mat) => ({ layer, mat })));
export const allTargets = (nLayer: number): LoraTarget[] => Array.from({ length: nLayer }, (_, layer) => LORA_MATS.map((mat) => ({ layer, mat }))).flat();

const DPO_TEST = preferencePairs("test").map((p) => p.prompt);

export class TuneSession {
  cfg: SessionConfig;
  base: GPT;
  tuner: Tuner;
  snap: SessionSnap;
  private data: TuneExample[] = [];
  private replay: TuneExample[] = [];
  private evalNew: TuneExample[] = [];
  private evalOld: TuneExample[] = [];
  private pairs: { chosen: TuneExample; rejected: TuneExample; refChosen: number; refRejected: number }[] = [];
  private rng: () => number;

  constructor(base: GPT, cfg: SessionConfig) {
    this.base = base;
    this.cfg = cfg;
    const v = base.config.vocab, enc = (s: string) => encodeChars(v, s);
    const layers = cfg.layers ?? (cfg.mode === "sft" ? [base.config.nLayer - 1] : Array.from({ length: base.config.nLayer }, (_, i) => i));
    const targets = targetsFor(cfg.where, layers);
    this.tuner = new Tuner(base, { rank: cfg.rank, targets, lr: cfg.lr, seed: cfg.seed ?? 1 });
    this.rng = mulberry32((cfg.seed ?? 1) + 77);
    const total = flattenGPT(base).length;
    if (cfg.mode === "sft") {
      this.data = dotStyle(40).map((s) => ({ tokens: enc(s), from: 1 }));
      this.replay = REPLAY.map((s) => ({ tokens: enc(s), from: 1 }));
      this.evalNew = dotStyle(8, 99).map((s) => ({ tokens: enc(s), from: 1 }));
      this.evalOld = GENERAL_PROBE.map((s) => ({ tokens: enc(s), from: 1 }));
    } else {
      const ex = (p: string, r: string) => {
        const pre = enc(chat(p));
        return { tokens: [...pre, ...enc(r + "\n")], from: pre.length };
      };
      this.pairs = preferencePairs("train").map((p) => {
        const chosen = ex(p.prompt, p.chosen), rejected = ex(p.prompt, p.rejected);
        return { chosen, rejected, refChosen: seqLogProb(base, chosen), refRejected: seqLogProb(base, rejected) };
      });
    }
    this.snap = {
      mode: cfg.mode, step: 0, maxSteps: cfg.maxSteps ?? (cfg.mode === "sft" ? 150 : 60),
      trainable: this.tuner.trainable(), total,
      loss: [], evals: [], samples: [], chosen: [], rejected: [], kind: [], diverged: false, done: false,
    };
    const before = this.probe(base);
    this.snap.samples = before.map((s) => ({ prompt: s.prompt, before: s.text, after: s.text }));
    this.evaluate(base);
  }

  private probe(model: GPT) {
    const v = model.config.vocab, nl = v.indexOf("\n");
    const prompts = this.cfg.mode === "sft" ? DOT_PROBES : [...DPO_TEST, preferencePairs("train")[2].prompt];
    return prompts.map((p, i) => {
      const ids = encodeChars(v, this.cfg.mode === "sft" ? p : chat(p));
      const out = generate(model, ids, this.cfg.mode === "sft" ? 56 : 36, { temperature: this.cfg.mode === "sft" ? 0.5 : 0.7, seed: 11 + i, stop: nl }).tokens;
      return { prompt: p, text: decodeTokens(v, out).replace(/\n+$/, "") };
    });
  }

  private evaluate(model: GPT) {
    const s = this.snap;
    if (this.cfg.mode === "sft") {
      const nll = (set: TuneExample[]) => -set.reduce((a, e) => a + seqLogProb(model, e), 0) / set.reduce((a, e) => a + e.tokens.length - 1, 0);
      s.evals.push([s.step, nll(this.evalNew), nll(this.evalOld)]);
    } else {
      const v = model.config.vocab, nl = v.indexOf("\n");
      let k = 0, odd = 0, n = 0;
      DPO_TEST.forEach((p, i) => {
        for (let j = 0; j < 6; j++) {
          const t = decodeTokens(v, generate(model, encodeChars(v, chat(p)), 30, { temperature: 1, seed: 500 + 10 * i + j, stop: nl }).tokens);
          const q = isKind(t);
          k += q ? 1 : 0;
          odd += q === null ? 1 : 0;
          n++;
        }
      });
      s.kind.push([s.step, k / n, odd / n]);
    }
  }

  /** Train one step; every few steps refresh evaluations and probe completions. */
  step() {
    const s = this.snap;
    if (s.done || s.diverged) return;
    const r = this.rng;
    if (this.cfg.mode === "sft") {
      const batch = Array.from({ length: 4 }, () => this.data[Math.floor(r() * this.data.length)]);
      if (this.cfg.replay) batch.push(this.replay[Math.floor(r() * this.replay.length)], this.replay[Math.floor(r() * this.replay.length)]);
      s.loss.push(this.tuner.stepSFT(batch));
    } else {
      const k = s.step % 2;
      const batch = this.pairs.filter((_, i) => i % 2 === k);
      const st = this.tuner.stepDPO(batch, this.cfg.beta ?? 1);
      s.loss.push(st.loss);
      s.chosen.push(st.chosen);
      s.rejected.push(st.rejected);
    }
    s.step++;
    const last = s.loss[s.loss.length - 1];
    if (!Number.isFinite(last) || last > 50) s.diverged = true;
    if (s.step >= s.maxSteps) s.done = true;
    if (s.step % 10 === 0 || s.done || s.diverged) this.refresh();
  }

  /** Re-evaluate and re-sample at the current weights. */
  refresh() {
    const m = this.tuner.merged();
    this.evaluate(m);
    const now = this.probe(m);
    this.snap.samples = this.snap.samples.map((x, i) => ({ ...x, after: now[i].text }));
  }

  /** Train for up to `ms` milliseconds (at least one step). */
  trainFor(ms: number) {
    const t0 = Date.now();
    do this.step();
    while (Date.now() - t0 < ms && !this.snap.done && !this.snap.diverged);
  }
}
