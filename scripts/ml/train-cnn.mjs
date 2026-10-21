#!/usr/bin/env node
// Offline trainer for the DrawToCNN model (L13 vision lessons): a TinyVGG-style CNN that recognises ten doodle
// classes, trained on procedurally generated drawings (lib/ml/sketches.ts; no external datasets or images).
// Uses lib/ml/cnn.ts directly (Node ≥ 22.18 strips the TypeScript types) and worker_threads for data-parallel
// gradients. Writes float16 weights to public/ml/sketch-cnn.bin.
//
//   node scripts/ml/train-cnn.mjs [--epochs 10] [--train 30000] [--test 5000] [--filters 10] [--workers 10]
//
// Architecture after CNN Explainer's TinyVGG (Wang et al. 2020, MIT licence), at 28×28×1 input.
import { Worker, isMainThread, parentPort } from "node:worker_threads";
import { cpus } from "node:os";
import { writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { buildModel, tinyVGG, trainExample, zeroGrads, setParams, flatParams, makeAdam, adamStep, forward, argmax, encodeModel, decodeModel, paramCount } from "../../lib/ml/cnn.ts";
import { SKETCH_CLASSES, sketchExample } from "../../lib/ml/sketches.ts";

const arg = (k, d) => {
  const i = process.argv.indexOf(`--${k}`);
  return i > 0 ? Number(process.argv[i + 1]) : d;
};
const FILTERS = arg("filters", 10);
const INPUT = [1, 28, 28];
const specs = tinyVGG(FILTERS, SKETCH_CLASSES.length);
const flatGrads = (g, n) => {
  const out = new Float32Array(n);
  let o = 0;
  g.W.forEach((w, i) => {
    for (const a of [w, g.b[i]]) if (a) { out.set(a, o); o += a.length; }
  });
  return out;
};

if (!isMainThread) {
  const model = buildModel(INPUT, specs);
  const n = paramCount(model);
  parentPort.on("message", ({ params, seed, start, count }) => {
    setParams(model, params);
    const g = zeroGrads(model);
    let loss = 0;
    let correct = 0;
    for (let i = start; i < start + count; i++) {
      const { x, y } = sketchExample(i, seed);
      const r = trainExample(model, x, y, g);
      loss += r.loss;
      correct += r.correct ? 1 : 0;
    }
    const flat = flatGrads(g, n);
    parentPort.postMessage({ flat, loss, correct }, [flat.buffer]);
  });
} else {
  const EPOCHS = arg("epochs", 10);
  const NTRAIN = arg("train", 30000);
  const NTEST = arg("test", 5000);
  const NW = arg("workers", Math.max(1, Math.min(12, cpus().length - 2)));
  const BATCH = 64;
  const model = buildModel(INPUT, specs, 1);
  const n = paramCount(model);
  console.log(`TinyVGG ${FILTERS} filters, ${n} parameters, ${NW} workers, ${EPOCHS} epochs × ${NTRAIN} fresh drawings`);
  const self = fileURLToPath(import.meta.url);
  const workers = Array.from({ length: NW }, () => new Worker(self));
  const run = (w, msg) => new Promise((res) => { w.once("message", res); w.postMessage(msg); });

  const evaluate = (m, seed, N) => {
    let ok = 0;
    const per = new Array(SKETCH_CLASSES.length).fill(0);
    const conf = SKETCH_CLASSES.map(() => new Array(SKETCH_CLASSES.length).fill(0));
    for (let i = 0; i < N; i++) {
      const { x, y } = sketchExample(i, seed);
      const p = argmax(forward(m, x).acts[m.layers.length]);
      conf[y][p]++;
      if (p === y) { ok++; per[y]++; }
    }
    return { acc: ok / N, per: per.map((v) => v / (N / SKETCH_CLASSES.length)), conf };
  };

  const opt = makeAdam(model, 2e-3);
  const steps = EPOCHS * Math.ceil(NTRAIN / BATCH);
  let step = 0;
  const t0 = Date.now();
  for (let ep = 0; ep < EPOCHS; ep++) {
    const seed = 100 + ep; // fresh drawings every epoch; the test seed (999) is never used for training
    let L = 0;
    let C = 0;
    for (let b0 = 0; b0 < NTRAIN; b0 += BATCH) {
      const bs = Math.min(BATCH, NTRAIN - b0);
      const params = flatParams(model);
      const per = Math.ceil(bs / NW);
      const jobs = workers.map((w, k) => {
        const start = b0 + k * per;
        const count = Math.max(0, Math.min(per, b0 + bs - start));
        return count ? run(w, { params, seed, start, count }) : null;
      }).filter(Boolean);
      const res = await Promise.all(jobs);
      const g = zeroGrads(model);
      const sum = new Float32Array(n);
      for (const r of res) { for (let j = 0; j < n; j++) sum[j] += r.flat[j]; L += r.loss; C += r.correct; }
      // unflatten into g
      let o = 0;
      g.W.forEach((w, i) => { for (const a of [w, g.b[i]]) if (a) { a.set(sum.subarray(o, o + a.length)); o += a.length; } });
      opt.lr = 1e-4 + 0.5 * (2e-3 - 1e-4) * (1 + Math.cos((Math.PI * step) / steps)); // cosine decay
      adamStep(model, g, opt, bs);
      step++;
    }
    const te = evaluate(model, 999, Math.min(NTEST, 2000));
    console.log(`epoch ${ep + 1}: train loss ${(L / NTRAIN).toFixed(4)} acc ${(C / NTRAIN * 100).toFixed(2)}%  test acc ${(te.acc * 100).toFixed(2)}%  (${((Date.now() - t0) / 1000).toFixed(0)} s)`);
  }
  for (const w of workers) await w.terminate();

  // quantize to float16, reload and evaluate the shipped model
  const meta = { classes: [...SKETCH_CLASSES], trainedOn: `${EPOCHS} epochs × ${NTRAIN} procedurally generated doodles`, params: n };
  let bytes = encodeModel(model, meta);
  const { model: q } = decodeModel(bytes);
  const te = evaluate(q, 999, NTEST);
  const out = encodeModel(q, { ...meta, testAccuracy: Number(te.acc.toFixed(4)), testN: NTEST, perClass: te.per.map((v) => Number(v.toFixed(3))) });
  bytes = out;
  const file = path.resolve(path.dirname(self), "../../public/ml/sketch-cnn.bin");
  writeFileSync(file, bytes);
  console.log(`float16 test accuracy ${(te.acc * 100).toFixed(2)}% on ${NTEST} held-out drawings`);
  console.log("per class:", SKETCH_CLASSES.map((c, i) => `${c} ${(te.per[i] * 100).toFixed(1)}%`).join(", "));
  console.log("confusion (rows = truth):");
  te.conf.forEach((r, i) => console.log(SKETCH_CLASSES[i].padEnd(10), r.map((v) => String(v).padStart(4)).join("")));
  console.log(`wrote ${file} (${bytes.length} bytes)`);
}
