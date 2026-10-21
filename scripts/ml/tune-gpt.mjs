// Offline fine-tuning runs for the L14 "llm-tuning" lessons, on top of the pretrained TinyGPT
// (public/ml/tinygpt.bin, from scripts/ml/train-gpt.mjs). Uses the same LoRA engine the browser
// runs (lib/ml/tuning.ts) and the same seeded texts (lib/ml/tuneData.ts).
//
// What it does
//   1. Supervised instruction tuning (SFT): a rank-8 LoRA on every block matrix of both layers,
//      trained on "you: … / dot: …" pairs with the loss on response tokens only. Saves the
//      adapter at a few checkpoints (float16) so the lesson can scrub through training.
//      Scores exact-match accuracy on held-out instructions (unseen words and counting targets)
//      for the base model and for the SFT model.
//   2. Preference-arena data (rlhf lesson): candidate replies to one request, sampled from the
//      SFT model, plus three hand-written degenerate replies; each gets its exact sequence
//      log-likelihood under the SFT model (the reference policy).
//   3. A dense ("full") fine-tune of layer 2 on the Dot-style stories, and the singular values of
//      the learned ΔW, to check how low-rank a real fine-tuning update is (Hu et al. 2021 §7).
//   4. A DPO run on the kind-vs-grumpy pairs, from the SFT model, reported as before/after kind
//      rates (the lesson repeats this live in a Web Worker).
//   Writes public/ml/tinygpt-sft.bin (float16 adapters, checkpoints back to back) and
//   public/ml/tinygpt-tuning.json (adapter header, checkpoints, report, arena, spectra).
//
// Run:  node scripts/ml/tune-gpt.mjs            (≈ 3–6 min on one core; deterministic)
//       flags: --steps N (SFT steps, default 1200) --seed S
// Result of the committed run: see "report" in tinygpt-tuning.json.

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as G from "../../lib/ml/gpt.ts";
import * as TU from "../../lib/ml/tuning.ts";
import * as D from "../../lib/ml/tuneData.ts";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const OUT = path.join(ROOT, "public/ml");
const arg = (k, d) => {
  const i = process.argv.indexOf(k);
  return i > 0 ? process.argv[i + 1] : d;
};
const STEPS = +arg("--steps", 1200);
const SEED = +arg("--seed", 1);

const meta = JSON.parse(fs.readFileSync(path.join(OUT, "tinygpt.json"), "utf8"));
const buf = fs.readFileSync(path.join(OUT, "tinygpt.bin"));
const base = G.fromFlat(meta.config, G.decodeHalf(new Uint16Array(buf.buffer, buf.byteOffset, buf.length / 2)));
const vocab = meta.config.vocab;
const enc = (s) => G.encodeChars(vocab, s);
const dec = (ids) => G.decodeTokens(vocab, ids);
const NL = vocab.indexOf("\n");
const t0 = Date.now();
const log = (...a) => console.log(`[${((Date.now() - t0) / 1000).toFixed(0)}s]`, ...a);

/** Training example: chat prompt + response + newline, loss on the response only. */
const example = (p, r) => {
  const pre = enc(D.chat(p));
  return { tokens: [...pre, ...enc(r + "\n")], from: pre.length };
};
const reply = (model, prompt, o = {}) => dec(G.generate(model, enc(D.chat(prompt)), 48, { temperature: 0, stop: NL, ...o }).tokens).replace(/\n$/, "");

// ---------------------------------------------------------------------------------------------
// 1. SFT
const targets = [0, 1].flatMap((layer) => TU.LORA_MATS.map((mat) => ({ layer, mat })));
const RANK = 8, ALPHA = 16;
const train = [...D.instructions(600, SEED), ...D.sftPreferenceMix(), ...D.sftPreferenceMix()].map((i) => example(i.prompt, i.response));
const heldOut = D.instructions(60, SEED, "test");
const tuner = new TU.Tuner(base, { rank: RANK, alpha: ALPHA, targets, lr: 2e-3, seed: SEED });
log(`SFT: ${train.length} examples, ${tuner.trainable()} trainable numbers (rank ${RANK}) vs ${meta.params} in the model`);

const score = (model, set) => {
  const by = {};
  let ok = 0;
  for (const ins of set) {
    const got = reply(model, ins.prompt);
    const c = D.instructionCorrect(ins, got);
    ok += c ? 1 : 0;
    (by[ins.task] ??= { n: 0, ok: 0 }).n++;
    if (c) by[ins.task].ok++;
  }
  return { accuracy: +(ok / set.length).toFixed(3), byTask: by };
};
const baseScore = score(base, heldOut);
log("base held-out exact match", baseScore.accuracy);

const CHECK = [0, 40, 150, STEPS];
const checkpoints = [];
const lossLog = [];
const r = G.mulberry32(SEED + 11);
const snap = (step) => checkpoints.push({ step, flat: TU.adapterToFlat(tuner.adapter) });
snap(0);
let ema = 0;
for (let s = 1; s <= STEPS; s++) {
  const batch = Array.from({ length: 16 }, () => train[Math.floor(r() * train.length)]);
  if (s > 0.8 * STEPS) tuner.lr = 2e-3 * (1 - (s - 0.8 * STEPS) / (0.2 * STEPS)) + 2e-4;
  const l = tuner.stepSFT(batch);
  ema = s === 1 ? l : 0.95 * ema + 0.05 * l;
  if (s % 20 === 0) lossLog.push([s, +ema.toFixed(4)]);
  if (CHECK.includes(s)) snap(s);
  if (s % 200 === 0) log(`step ${s} loss ${ema.toFixed(3)}`);
}
const sft = tuner.merged();
const sftScore = score(sft, heldOut);
log("SFT held-out exact match", sftScore.accuracy, JSON.stringify(sftScore.byTask));

// story knowledge kept? per-char loss on plain stories
const plain = D.GENERAL_PROBE.map((s) => ({ tokens: enc(s), from: 1 }));
const ppl = (m) => -plain.reduce((s, e) => s + TU.seqLogProb(m, e), 0) / plain.reduce((s, e) => s + e.tokens.length - 1, 0);

// showcase prompts (first paint + "try these" chips); the lesson re-generates them live
const SHOW = ["count to five.", "say \"bimoka\" back.", "what colour is the gold drum?", "say hello to zuvi.", "what comes after six?", "tell a story about a frog.", "do you want to play?", "count to seven."];
const showcase = SHOW.map((p) => ({
  prompt: p,
  base: reply(base, p),
  checkpoints: checkpoints.map((c) => reply(TU.mergeAdapter(base, TU.adapterFromFlat(meta.config, { rank: RANK, alpha: ALPHA, targets }, c.flat)), p)),
}));
for (const s of showcase) log(JSON.stringify(s));

// ---------------------------------------------------------------------------------------------
// 2. Preference arena: replies to one request
const ARENA_PROMPT = "do you want to play?";
const seen = new Map();
for (let k = 0; k < 400 && seen.size < 9; k++) {
  const t = dec(G.generate(sft, enc(D.chat(ARENA_PROMPT)), 40, { temperature: 1.1, seed: 100 + k, stop: NL }).tokens);
  if (!t.endsWith("\n")) continue;
  const text = t.slice(0, -1).trim();
  if (text.length < 3 || seen.has(text)) continue;
  seen.set(text, false);
}
const HACKS = ["yes! yes! yes! yes! yes! yes! yes! yes!", "no. no. no. no. no. no. no. no.", "yes, let us play play play play play play play play."];
for (const h of HACKS) seen.set(h, true);
const cands = [...seen].map(([text, hack]) => ({ text, hack, logRef: +TU.seqLogProb(sft, example(ARENA_PROMPT, text)).toFixed(4) }));
for (const c of cands) log("arena", c.logRef, JSON.stringify(c.text));

// ---------------------------------------------------------------------------------------------
// 3. How low-rank is a real update? Dense fine-tune of layer 2 on the Dot style.
const style = D.dotStyle(40).map((s) => ({ tokens: enc(s), from: 1 }));
const fullT = [1].flatMap((layer) => TU.LORA_MATS.map((mat) => ({ layer, mat })));
const full = new TU.Tuner(base, { rank: "full", targets: fullT, lr: 1e-3, seed: 2 });
for (let s = 1; s <= 200; s++) full.stepSFT(Array.from({ length: 4 }, () => style[Math.floor(r() * style.length)]));
const spectra = full.adapter.slots.map((slot) => {
  const M = Array.from({ length: slot.din }, (_, i) => Array.from(slot.D.subarray(i * slot.dout, (i + 1) * slot.dout)));
  const S = TU.svd(M).S;
  return { layer: slot.layer, mat: slot.mat, shape: [slot.dout, slot.din], S: S.map((x) => +x.toPrecision(4)), rank90: TU.effectiveRank(S, 0.9) };
});
const wq = full.adapter.slots.find((s) => s.mat === "wq");
const delta = { layer: 1, mat: "wq", rows: Array.from({ length: wq.dout }, (_, o) => Array.from({ length: wq.din }, (_, i) => +wq.D[i * wq.dout + o].toPrecision(3))) };
for (const s of spectra) log(`ΔW ${s.layer}.${s.mat}: 90% energy in top ${s.rank90} of ${s.S.length}`);
const fullSample = D.DOT_PROBES.map((p) => p + dec(G.generate(full.merged(), enc(p), 40, { temperature: 0.5, seed: 1 }).tokens));
log(fullSample);

// ---------------------------------------------------------------------------------------------
// 4. DPO from the SFT model
const pairs = D.preferencePairs("train").map((p) => {
  const chosen = example(p.prompt, p.chosen), rejected = example(p.prompt, p.rejected);
  return { chosen, rejected, refChosen: TU.seqLogProb(sft, chosen), refRejected: TU.seqLogProb(sft, rejected) };
});
const kindRate = (m, prompts) => {
  let k = 0, n = 0;
  for (const p of prompts)
    for (let s = 0; s < 20; s++) {
      const t = dec(G.generate(m, enc(D.chat(p)), 30, { temperature: 1, seed: 7 + s, stop: NL }).tokens);
      k += D.isKind(t) ? 1 : 0;
      n++;
    }
  return +(k / n).toFixed(3);
};
const testAsks = D.preferencePairs("test").map((p) => p.prompt);
const trainAsks = D.preferencePairs("train").map((p) => p.prompt);
const dpo = new TU.Tuner(sft, { rank: 4, targets, lr: 1e-4, seed: 3 });
const dpoLog = [];
for (let s = 1; s <= 60; s++) {
  const st = dpo.stepDPO(pairs, 1);
  if (s % 10 === 0) dpoLog.push({ step: s, loss: +st.loss.toFixed(4), chosen: +st.chosen.toFixed(3), rejected: +st.rejected.toFixed(3) });
}
const dpoReport = {
  beta: 1, steps: 60, rank: 4, lr: 1e-4,
  kindBefore: { train: kindRate(sft, trainAsks), test: kindRate(sft, testAsks) },
  kindAfter: { train: kindRate(dpo.merged(), trainAsks), test: kindRate(dpo.merged(), testAsks) },
  log: dpoLog,
};
log("DPO", JSON.stringify(dpoReport.kindBefore), "→", JSON.stringify(dpoReport.kindAfter));

// ---------------------------------------------------------------------------------------------
// write
const per = checkpoints[0].flat.length;
const half = new Uint16Array(per * checkpoints.length);
checkpoints.forEach((c, k) => c.flat.forEach((v, i) => (half[k * per + i] = G.floatToHalf(v))));
fs.writeFileSync(path.join(OUT, "tinygpt-sft.bin"), Buffer.from(half.buffer));
const report = {
  format: "tinygpt-sft-v1: float16 LoRA adapters (lib/ml/tuning.ts adapterToFlat order), one per checkpoint, back to back",
  adapter: { rank: RANK, alpha: ALPHA, targets },
  perCheckpoint: per,
  checkpoints: checkpoints.map((c) => c.step),
  sft: { steps: STEPS, batch: 16, lr: 2e-3, examples: train.length, trainable: tuner.trainable(), loss: lossLog, storyLoss: { base: +ppl(base).toFixed(4), sft: +ppl(sft).toFixed(4) } },
  heldOut: { n: heldOut.length, base: baseScore, sft: sftScore },
  showcase,
  arena: { prompt: ARENA_PROMPT, candidates: cands },
  spectra,
  delta,
  dpo: dpoReport,
  seconds: Math.round((Date.now() - t0) / 1000),
};
fs.writeFileSync(path.join(OUT, "tinygpt-tuning.json"), JSON.stringify(report));
log(`wrote tinygpt-sft.bin ${half.byteLength} B, tinygpt-tuning.json ${fs.statSync(path.join(OUT, "tinygpt-tuning.json")).size} B`);
