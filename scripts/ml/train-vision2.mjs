// Offline training for the k-vis2 vision lessons. Writes float16 weights to public/ml/vision2-*.bin.
// Usage: node scripts/ml/train-vision2.mjs [cls|robust|unet|noskip|mae ...]   (default: all)
// Deterministic (seeded); data is procedurally generated fresh at every step, so there is no fixed training set.
import fs from "node:fs";
import * as V from "../../lib/ml/vision2.ts";

const want = new Set(process.argv.slice(2).length ? process.argv.slice(2) : ["cls", "robust", "unet", "noskip", "mae"]);
const save = (name, p) => {
  fs.writeFileSync(`public/ml/${name}.bin`, V.encodeHalf(p.flat));
  console.log(`  wrote public/ml/${name}.bin (${(p.flat.length * 2 / 1024).toFixed(1)} KB)`);
};
const t0 = Date.now();
const secs = () => ((Date.now() - t0) / 1000).toFixed(0) + "s";

function trainCls(seed, steps, batch, adv) {
  const p = V.initClassifier(seed);
  const opt = V.makeAdam(p.flat.length, 2e-3);
  const r = V.rng32(seed * 101);
  const test = V.makeSet(600, 999);
  for (let s = 1; s <= steps; s++) {
    opt.lr = 2e-3 * (s < steps * 0.7 ? 1 : 0.25);
    const g = V.viewParams(V.CLS_LAYOUT);
    for (let b = 0; b < batch; b++) {
      const y = Math.floor(r() * V.N_CLASSES);
      let x = V.makeSample(r, y);
      if (adv && r() < 0.6) x = V.pgd(p, x, y, adv * (0.5 + 0.5 * r()), 3, adv / 2, -1, 1, r);
      V.clsLossGrad(p, x, y, g);
    }
    for (let i = 0; i < g.flat.length; i++) g.flat[i] /= batch;
    V.adamStep(p.flat, g.flat, opt);
    if (s % 500 === 0) console.log(`  step ${s} acc ${V.clsAccuracy(p, test.X, test.Y).toFixed(3)} ${secs()}`);
  }
  return p;
}

if (want.has("cls")) { console.log("cls"); save("vision2-cls", trainCls(1, 4000, 32, 0)); }
if (want.has("robust")) { console.log("robust"); save("vision2-cls-robust", trainCls(2, 4000, 32, 0.14)); }

function trainUNet(skips, steps) {
  const p = V.initUNet(skips, 7);
  const opt = V.makeAdam(p.flat.length, 3e-3);
  for (let s = 1; s <= steps; s++) {
    opt.lr = 3e-3 * (s < steps * 0.7 ? 1 : 0.3);
    const g = V.viewParams(V.unetLayout(skips));
    let L = 0;
    const B = 8;
    for (let b = 0; b < B; b++) { const sc = V.segScene(100000 + s * B + b); L += V.unetLossGrad(p, sc.img, sc.labels, g); }
    for (let i = 0; i < g.flat.length; i++) g.flat[i] /= B;
    V.adamStep(p.flat, g.flat, opt);
    if (s % 250 === 0) {
      let m = 0;
      for (let k = 0; k < 30; k++) { const sc = V.segScene(5000 + k); m += V.segScores(V.segLabels(V.unetForward(p, sc.img, skips).logits).lab, sc.labels).mIoU; }
      console.log(`  step ${s} loss ${(L / B).toFixed(3)} mIoU ${(m / 30).toFixed(3)} ${secs()}`);
    }
  }
  return p;
}
if (want.has("unet")) { console.log("unet"); save("vision2-unet", trainUNet(true, 3000)); }
if (want.has("noskip")) { console.log("noskip"); save("vision2-unet-noskip", trainUNet(false, 3000)); }

if (want.has("mae")) {
  console.log("mae");
  const p = V.initMAE(3);
  const opt = V.makeAdam(p.flat.length, 1e-3);
  const r = V.rng32(77);
  const steps = 6000, B = 32;
  for (let s = 1; s <= steps; s++) {
    opt.lr = 1e-3 * (s < steps * 0.7 ? 1 : 0.3);
    const g = V.viewParams(V.MAE_LAYOUT);
    let L = 0;
    for (let b = 0; b < B; b++) {
      const x = V.makeSample(r, Math.floor(r() * 4), 0.03);
      L += V.maeLossGrad(p, x, V.randomMask(r, 0.3 + 0.6 * r()), g);
    }
    for (let i = 0; i < g.flat.length; i++) g.flat[i] /= B;
    V.adamStep(p.flat, g.flat, opt);
    if (s % 500 === 0) console.log(`  step ${s} masked mse ${(L / B).toFixed(4)} ${secs()}`);
  }
  save("vision2-mae", p);
}
console.log("done", secs());
