// Offline trainer for TinyGPT, the char-level transformer the AI lessons run in the browser.
//
// What it does
//   1. Builds the corpus with ./make-corpus.mjs (seeded, original mini-stories; nothing copied).
//   2. Trains a 2-layer, 4-head, d=64, ctx=64 decoder-only transformer with hand-derived
//      backprop (no autodiff library, no npm deps) and AdamW, data-parallel over worker threads.
//   3. Checks its own forward pass against lib/ml/gpt.ts (the code the browser runs), measures
//      every head's previous-token and induction scores, and writes
//        public/ml/tinygpt.bin            float16 weights, little-endian, in paramSpec() order
//        public/ml/tinygpt.json           config + vocab + training report + head labels
//        public/ml/tinygpt-examples.json  canned forward passes (attention, top-k) for first paint
//
// Retraining
//   node scripts/ml/train-gpt.mjs                   # full run (14000 steps ≈ 22 min on 12 cores)
//   node scripts/ml/train-gpt.mjs --steps 300       # quick smoke run
//   node scripts/ml/train-gpt.mjs --gradcheck       # finite-difference check of the backward pass
//   flags: --steps N --batch B --lr X --workers W --seed S --out DIR
//   Retraining is deterministic for a given seed and worker count. Commit the three output files.
//
// Result of the committed run (14000 steps, val loss 0.64 nats/char, 106,304 weights, 212 KB):
//   layer 1 head 2 (shown as L2·H3) = induction head (score 0.37: in "bilo … bilo" the second
//   b→i, i→l, l→o each attend 29 back to what followed the first copy);
//   layer 0 head 3 (L1·H4) = previous-token head (0.38 on t−1). Copying a never-seen two-word
//   code: 88% next-char accuracy. Samples: see "samples" in tinygpt.json.
//
// The forward pass here mirrors lib/ml/gpt.ts exactly (pre-LN GPT-2 block, tanh-GELU, tied
// unembedding, learned positions) but works on whole [T, d] matrices and keeps the activations
// the backward pass needs. Ideas for what to export follow Poloclub's Transformer Explainer (MIT)
// and Karpathy's nanoGPT/llm.c (MIT); the code is written from scratch.

import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { makeCorpus } from "./make-corpus.mjs";
import * as G from "../../lib/ml/gpt.ts";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, "../..");

// ---------------------------------------------------------------------------------------------
// Model maths on flat row-major matrices

/** C[n,m] (+)= A[n,k] · B[k,m] */
function mm(A, B, n, k, m, C = new Float32Array(n * m)) {
  for (let i = 0; i < n; i++) {
    const ci = i * m, ai = i * k;
    for (let p = 0; p < k; p++) {
      const a = A[ai + p];
      if (a === 0) continue;
      const bp = p * m;
      for (let j = 0; j < m; j++) C[ci + j] += a * B[bp + j];
    }
  }
  return C;
}
/** C[n,k] (+)= A[n,m] · B[k,m]ᵀ */
function mmT(A, B, n, m, k, C = new Float32Array(n * k)) {
  for (let i = 0; i < n; i++) {
    const ai = i * m;
    for (let p = 0; p < k; p++) {
      const bp = p * m;
      let s = 0;
      for (let j = 0; j < m; j++) s += A[ai + j] * B[bp + j];
      C[i * k + p] += s;
    }
  }
  return C;
}
/** C[k,m] += A[n,k]ᵀ · B[n,m]  (weight gradients) */
function tmm(A, B, n, k, m, C) {
  for (let i = 0; i < n; i++) {
    const ai = i * k, bi = i * m;
    for (let p = 0; p < k; p++) {
      const a = A[ai + p];
      if (a === 0) continue;
      const cp = p * m;
      for (let j = 0; j < m; j++) C[cp + j] += a * B[bi + j];
    }
  }
}
function addBias(X, b, n, m) {
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) X[i * m + j] += b[j];
}
function sumRows(dX, n, m, db) {
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) db[j] += dX[i * m + j];
}
function lnForward(X, g, b, n, d) {
  const Y = new Float32Array(n * d), xhat = new Float32Array(n * d), rstd = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let mean = 0;
    for (let j = 0; j < d; j++) mean += X[i * d + j];
    mean /= d;
    let v = 0;
    for (let j = 0; j < d; j++) v += (X[i * d + j] - mean) ** 2;
    const r = 1 / Math.sqrt(v / d + 1e-5);
    rstd[i] = r;
    for (let j = 0; j < d; j++) {
      const h = (X[i * d + j] - mean) * r;
      xhat[i * d + j] = h;
      Y[i * d + j] = h * g[j] + b[j];
    }
  }
  return { Y, xhat, rstd };
}
/** Adds the input gradient into dX; accumulates dg, db. */
function lnBackward(dY, c, g, n, d, dX, dg, db) {
  for (let i = 0; i < n; i++) {
    let m1 = 0, m2 = 0;
    for (let j = 0; j < d; j++) {
      const dy = dY[i * d + j], h = c.xhat[i * d + j];
      dg[j] += dy * h;
      db[j] += dy;
      const dh = dy * g[j];
      m1 += dh;
      m2 += dh * h;
    }
    m1 /= d;
    m2 /= d;
    for (let j = 0; j < d; j++) {
      const dh = dY[i * d + j] * g[j];
      dX[i * d + j] += c.rstd[i] * (dh - m1 - c.xhat[i * d + j] * m2);
    }
  }
}
const GC = 0.7978845608028654;
const gelu = (x) => 0.5 * x * (1 + Math.tanh(GC * (x + 0.044715 * x * x * x)));
function geluGrad(x) {
  const t = Math.tanh(GC * (x + 0.044715 * x * x * x));
  return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * GC * (1 + 3 * 0.044715 * x * x);
}

/** Parameter views (by name) into one flat array laid out in G.paramSpec order. */
function views(cfg, flat) {
  const out = {};
  let off = 0;
  for (const p of G.paramSpec(cfg)) {
    const n = p.shape.reduce((a, b) => a * b, 1);
    out[p.name] = flat.subarray(off, off + n);
    off += n;
  }
  return out;
}

/**
 * Forward + backward for one sequence. tokens has T+1 ids (inputs = 0…T−1, targets = 1…T).
 * Accumulates gradients (already divided by `norm`) into grad views; returns the summed loss.
 */
function seqGrad(cfg, P, Gd, tokens, norm) {
  const T = tokens.length - 1, d = cfg.dModel, H = cfg.nHead, dh = d / H, f = cfg.dFF, V = cfg.vocab.length;
  const scale = 1 / Math.sqrt(dh);
  let x = new Float32Array(T * d);
  for (let t = 0; t < T; t++)
    for (let j = 0; j < d; j++) x[t * d + j] = P.wte[tokens[t] * d + j] + P.wpe[t * d + j];
  const caches = [];
  for (let l = 0; l < cfg.nLayer; l++) {
    const p = (s) => P[`layers.${l}.${s}`];
    const ln1 = lnForward(x, p("ln1g"), p("ln1b"), T, d);
    const q = mm(ln1.Y, p("wq"), T, d, d), k = mm(ln1.Y, p("wk"), T, d, d), v = mm(ln1.Y, p("wv"), T, d, d);
    addBias(q, p("bq"), T, d); addBias(k, p("bk"), T, d); addBias(v, p("bv"), T, d);
    const att = new Float32Array(H * T * T); // att[h][i][j]
    const o = new Float32Array(T * d);
    for (let h = 0; h < H; h++) {
      const ho = h * dh;
      for (let i = 0; i < T; i++) {
        const row = h * T * T + i * T;
        let mx = -Infinity;
        for (let j = 0; j <= i; j++) {
          let s = 0;
          for (let e = 0; e < dh; e++) s += q[i * d + ho + e] * k[j * d + ho + e];
          s *= scale;
          att[row + j] = s;
          if (s > mx) mx = s;
        }
        let z = 0;
        for (let j = 0; j <= i; j++) {
          const ev = Math.exp(att[row + j] - mx);
          att[row + j] = ev;
          z += ev;
        }
        for (let j = 0; j <= i; j++) {
          const w = (att[row + j] /= z);
          for (let e = 0; e < dh; e++) o[i * d + ho + e] += w * v[j * d + ho + e];
        }
      }
    }
    const a = mm(o, p("wo"), T, d, d);
    addBias(a, p("bo"), T, d);
    const x2 = new Float32Array(T * d);
    for (let i = 0; i < T * d; i++) x2[i] = x[i] + a[i];
    const ln2 = lnForward(x2, p("ln2g"), p("ln2b"), T, d);
    const hpre = mm(ln2.Y, p("w1"), T, d, f);
    addBias(hpre, p("b1"), T, f);
    const hact = hpre.map(gelu);
    const m = mm(hact, p("w2"), T, f, d);
    addBias(m, p("b2"), T, d);
    const x3 = new Float32Array(T * d);
    for (let i = 0; i < T * d; i++) x3[i] = x2[i] + m[i];
    caches.push({ ln1, q, k, v, att, o, ln2, hpre, hact });
    x = x3;
  }
  const lnf = lnForward(x, P.lnfg, P.lnfb, T, d);
  const logits = mmT(lnf.Y, P.wte, T, d, V);
  // cross-entropy and its gradient
  let loss = 0;
  const dlogits = new Float32Array(T * V);
  for (let t = 0; t < T; t++) {
    let mx = -Infinity;
    for (let c = 0; c < V; c++) mx = Math.max(mx, logits[t * V + c]);
    let z = 0;
    for (let c = 0; c < V; c++) z += Math.exp(logits[t * V + c] - mx);
    const y = tokens[t + 1];
    loss += Math.log(z) + mx - logits[t * V + y];
    for (let c = 0; c < V; c++) dlogits[t * V + c] = Math.exp(logits[t * V + c] - mx) / z / norm;
    dlogits[t * V + y] -= 1 / norm;
  }
  if (!Gd) return { loss, logits };
  // backward
  const dlnf = mm(dlogits, P.wte, T, V, d);
  tmm(dlogits, lnf.Y, T, V, d, Gd.wte);
  let dx = new Float32Array(T * d);
  lnBackward(dlnf, lnf, P.lnfg, T, d, dx, Gd.lnfg, Gd.lnfb);
  for (let l = cfg.nLayer - 1; l >= 0; l--) {
    const p = (s) => P[`layers.${l}.${s}`], g = (s) => Gd[`layers.${l}.${s}`];
    const c = caches[l];
    // MLP branch
    const dhact = mmT(dx, p("w2"), T, d, f);
    tmm(c.hact, dx, T, f, d, g("w2"));
    sumRows(dx, T, d, g("b2"));
    for (let i = 0; i < T * f; i++) dhact[i] *= geluGrad(c.hpre[i]);
    const dln2 = mmT(dhact, p("w1"), T, f, d);
    tmm(c.ln2.Y, dhact, T, d, f, g("w1"));
    sumRows(dhact, T, f, g("b1"));
    const dx2 = dx.slice();
    lnBackward(dln2, c.ln2, p("ln2g"), T, d, dx2, g("ln2g"), g("ln2b"));
    // attention branch
    const dO = mmT(dx2, p("wo"), T, d, d);
    tmm(c.o, dx2, T, d, d, g("wo"));
    sumRows(dx2, T, d, g("bo"));
    const dq = new Float32Array(T * d), dk = new Float32Array(T * d), dv = new Float32Array(T * d);
    const dP = new Float32Array(T);
    for (let h = 0; h < H; h++) {
      const ho = h * dh;
      for (let i = 0; i < T; i++) {
        const row = h * T * T + i * T;
        let dot = 0;
        for (let j = 0; j <= i; j++) {
          let s = 0;
          for (let e = 0; e < dh; e++) s += dO[i * d + ho + e] * c.v[j * d + ho + e];
          dP[j] = s;
          dot += s * c.att[row + j];
          const w = c.att[row + j];
          for (let e = 0; e < dh; e++) dv[j * d + ho + e] += w * dO[i * d + ho + e];
        }
        for (let j = 0; j <= i; j++) {
          const ds = c.att[row + j] * (dP[j] - dot) * scale;
          if (ds === 0) continue;
          for (let e = 0; e < dh; e++) {
            dq[i * d + ho + e] += ds * c.k[j * d + ho + e];
            dk[j * d + ho + e] += ds * c.q[i * d + ho + e];
          }
        }
      }
    }
    const dln1 = mmT(dq, p("wq"), T, d, d);
    mmT(dk, p("wk"), T, d, d, dln1);
    mmT(dv, p("wv"), T, d, d, dln1);
    tmm(c.ln1.Y, dq, T, d, d, g("wq")); sumRows(dq, T, d, g("bq"));
    tmm(c.ln1.Y, dk, T, d, d, g("wk")); sumRows(dk, T, d, g("bk"));
    tmm(c.ln1.Y, dv, T, d, d, g("wv")); sumRows(dv, T, d, g("bv"));
    const dxin = dx2.slice();
    lnBackward(dln1, c.ln1, p("ln1g"), T, d, dxin, g("ln1g"), g("ln1b"));
    dx = dxin;
  }
  for (let t = 0; t < T; t++)
    for (let j = 0; j < d; j++) {
      Gd.wte[tokens[t] * d + j] += dx[t * d + j];
      Gd.wpe[t * d + j] += dx[t * d + j];
    }
  return { loss, logits };
}

// ---------------------------------------------------------------------------------------------
// Worker: computes gradients for its share of each batch

if (!isMainThread) {
  const { cfg, paramBuf, gradBuf } = workerData;
  const P = views(cfg, new Float32Array(paramBuf));
  const gradFlat = new Float32Array(gradBuf);
  const Gd = views(cfg, gradFlat);
  parentPort.on("message", ({ seqs, norm }) => {
    gradFlat.fill(0);
    let loss = 0;
    for (const s of seqs) loss += seqGrad(cfg, P, Gd, s, norm).loss;
    parentPort.postMessage({ loss });
  });
}

// ---------------------------------------------------------------------------------------------
// Main

function arg(k, d) {
  const i = process.argv.indexOf(k);
  return i > 0 ? process.argv[i + 1] : d;
}

function gradCheck() {
  const cfg = { vocab: ["a", "b", "c", "d", "e"], nLayer: 2, nHead: 2, dModel: 8, dFF: 16, ctx: 6, pos: "learned" };
  const m = G.randomGPT(cfg, 3);
  const flat = new Float32Array(G.paramCount(cfg));
  let off = 0;
  for (const p of G.paramSpec(cfg)) {
    const src = p.name.startsWith("layers.") ? m.weights.layers[+p.name.split(".")[1]][p.name.split(".")[2]] : m.weights[p.name];
    flat.set(src, off);
    off += src.length;
  }
  for (let i = 0; i < flat.length; i++) flat[i] += 0.3 * G.gaussian(G.mulberry32(i + 9)); // break symmetry
  const toks = [0, 3, 1, 4, 2, 2, 1];
  const grad = new Float32Array(flat.length);
  seqGrad(cfg, views(cfg, flat), views(cfg, grad), toks, 1);
  const f64 = Float64Array.from(flat);
  let worst = 0;
  for (let i = 0; i < flat.length; i += 7) {
    const e = 1e-2, x0 = f64[i];
    flat[i] = x0 + e;
    const lp = seqGrad(cfg, views(cfg, flat), null, toks, 1).loss;
    flat[i] = x0 - e;
    const lm = seqGrad(cfg, views(cfg, flat), null, toks, 1).loss;
    flat[i] = x0;
    const num = (lp - lm) / (2 * e);
    // float32 activations → finite differences carry ~1e-4 absolute noise
    const rel = Math.abs(num - grad[i]) / (5e-3 + Math.abs(num) + Math.abs(grad[i]));
    worst = Math.max(worst, rel);
  }
  console.log(`gradcheck: worst relative error ${worst.toExponential(2)} ${worst < 2e-2 ? "OK" : "FAIL"}`);
  process.exit(worst < 2e-2 ? 0 : 1);
}

async function main() {
  if (process.argv.includes("--gradcheck")) return gradCheck();
  const seed = +arg("--seed", 1);
  const steps = +arg("--steps", 14000);
  const batch = +arg("--batch", 48);
  const lrMax = +arg("--lr", 3e-3);
  const nWorkers = +arg("--workers", Math.max(1, Math.min(12, os.cpus().length - 2)));
  const outDir = path.resolve(ROOT, arg("--out", "public/ml"));

  const text = makeCorpus({ seed: 7, kb: 420 });
  const vocab = [...new Set(text)].sort();
  const cfg = { vocab, nLayer: 2, nHead: 4, dModel: 64, dFF: 256, ctx: 64, pos: "learned" };
  const idOf = new Map(vocab.map((c, i) => [c, i]));
  const data = Uint8Array.from(text, (c) => idOf.get(c));
  const split = Math.floor(data.length * 0.95);
  const nParams = G.paramCount(cfg);
  console.log(`corpus ${(text.length / 1024).toFixed(0)} KB, vocab ${vocab.length}, params ${nParams}, ${nWorkers} workers, batch ${batch}, ${steps} steps`);

  const paramBuf = new SharedArrayBuffer(nParams * 4);
  const params = new Float32Array(paramBuf);
  {
    const init = G.randomGPT(cfg, seed);
    let off = 0;
    for (const p of G.paramSpec(cfg)) {
      const src = p.name.startsWith("layers.") ? init.weights.layers[+p.name.split(".")[1]][p.name.split(".")[2]] : init.weights[p.name];
      params.set(src, off);
      off += src.length;
    }
  }
  // GPT-2 style: scale residual-output projections by 1/√(2·layers)
  const PV = views(cfg, params);
  for (let l = 0; l < cfg.nLayer; l++) for (const s of ["wo", "w2"]) PV[`layers.${l}.${s}`].forEach((v, i, a) => (a[i] = v / Math.sqrt(2 * cfg.nLayer)));

  const workers = [], grads = [];
  for (let w = 0; w < nWorkers; w++) {
    const gradBuf = new SharedArrayBuffer(nParams * 4);
    grads.push(new Float32Array(gradBuf));
    workers.push(new Worker(fileURLToPath(import.meta.url), { workerData: { cfg, paramBuf, gradBuf } }));
  }
  const run = (w, seqs, norm) => new Promise((res) => {
    workers[w].once("message", (m) => res(m.loss));
    workers[w].postMessage({ seqs, norm });
  });

  // AdamW state; no weight decay on biases, gains and embeddings' position rows
  const mA = new Float32Array(nParams), vA = new Float32Array(nParams), decay = new Uint8Array(nParams);
  {
    let off = 0;
    for (const p of G.paramSpec(cfg)) {
      const n = p.shape.reduce((a, b) => a * b, 1);
      if (p.shape.length === 2) decay.fill(1, off, off + n);
      off += n;
    }
  }
  const rng = G.mulberry32(seed + 100);
  const T = cfg.ctx;
  const sampleSeq = (lo, hi) => {
    const s = lo + Math.floor(rng() * (hi - lo - T - 1));
    return Array.from(data.subarray(s, s + T + 1));
  };
  const valSeqs = Array.from({ length: 48 }, () => sampleSeq(split, data.length));
  const evalVal = async () => {
    const per = Math.ceil(valSeqs.length / nWorkers);
    const losses = await Promise.all(workers.map((_, w) => run(w, valSeqs.slice(w * per, (w + 1) * per), 1)));
    return losses.reduce((a, b) => a + b, 0) / (valSeqs.length * T);
  };
  const warm = 200, lrMin = lrMax / 10, b1 = 0.9, b2 = 0.99, wd = 0.05;
  const t0 = Date.now();
  const log = [];
  let ema = 0;
  for (let it = 1; it <= steps; it++) {
    const seqs = Array.from({ length: batch }, () => sampleSeq(0, split));
    const norm = batch * T, per = Math.ceil(batch / nWorkers);
    const losses = await Promise.all(workers.map((_, w) => run(w, seqs.slice(w * per, (w + 1) * per), norm)));
    const loss = losses.reduce((a, b) => a + b, 0) / norm;
    ema = it === 1 ? loss : 0.98 * ema + 0.02 * loss;
    const g = grads[0];
    for (let w = 1; w < nWorkers; w++) {
      const gw = grads[w];
      for (let i = 0; i < nParams; i++) g[i] += gw[i];
    }
    let gn = 0;
    for (let i = 0; i < nParams; i++) gn += g[i] * g[i];
    gn = Math.sqrt(gn);
    const clip = gn > 1 ? 1 / gn : 1;
    const lr = it < warm ? (lrMax * it) / warm : lrMin + 0.5 * (lrMax - lrMin) * (1 + Math.cos((Math.PI * (it - warm)) / Math.max(1, steps - warm)));
    const bc1 = 1 - b1 ** it, bc2 = 1 - b2 ** it;
    for (let i = 0; i < nParams; i++) {
      const gi = g[i] * clip;
      mA[i] = b1 * mA[i] + (1 - b1) * gi;
      vA[i] = b2 * vA[i] + (1 - b2) * gi * gi;
      if (decay[i]) params[i] -= lr * wd * params[i];
      params[i] -= (lr * (mA[i] / bc1)) / (Math.sqrt(vA[i] / bc2) + 1e-8);
    }
    if (it % 250 === 0 || it === steps || it === 1) {
      const val = await evalVal();
      const sec = (Date.now() - t0) / 1000;
      log.push({ step: it, train: +ema.toFixed(4), val: +val.toFixed(4) });
      console.log(`step ${it}  train ${ema.toFixed(3)}  val ${val.toFixed(3)}  lr ${lr.toExponential(1)}  |g| ${gn.toFixed(2)}  ${sec.toFixed(0)}s`);
    }
  }
  const valLoss = await evalVal();
  for (const w of workers) w.terminate();

  // ---- check against the browser implementation
  const flat32 = params.slice();
  const model = G.fromFlat(cfg, flat32);
  const probe = valSeqs[0];
  const ours = seqGrad(cfg, views(cfg, flat32), null, probe, 1).logits;
  const theirs = G.forward(model, probe.slice(0, T)).logits;
  let maxDiff = 0;
  for (let t = 0; t < T; t++) for (let c = 0; c < vocab.length; c++) maxDiff = Math.max(maxDiff, Math.abs(ours[t * vocab.length + c] - theirs[t][c]));
  console.log(`trainer vs lib/ml/gpt.ts forward: max |Δlogit| = ${maxDiff.toExponential(2)}`);
  if (maxDiff > 1e-3) throw new Error("trainer and gpt.ts disagree");

  // ---- float16 export (and evaluate the rounded model, which is what ships)
  const half = new Uint16Array(nParams);
  for (let i = 0; i < nParams; i++) half[i] = G.floatToHalf(params[i]);
  const shipped = G.fromFlat(cfg, G.decodeHalf(half));

  // ---- head analysis on the shipped model, on fresh in-distribution text: "secret code" games
  // with newly invented words (never in the corpus), so predicting the repeat requires copying.
  //   previous-token score = mean attention from t to t−1 (lib/ml/gpt.ts prevTokenScore)
  //   induction score      = mean attention from t to j+1, over positions t whose bigram
  //                          (x[t−1], x[t]) already appeared at (j−1, j): "look where this came
  //                          before and copy what followed" (Olsson et al. 2022)
  const hr = G.mulberry32(5);
  const CONS = "bdfgklmnprstvzj", VOW = "aeiou";
  const word = () => Array.from({ length: 2 + Math.floor(hr() * 2) }, () => CONS[Math.floor(hr() * CONS.length)] + VOW[Math.floor(hr() * 5)]).join("");
  const trials = 60;
  const acc = Array.from({ length: cfg.nLayer * cfg.nHead }, () => ({ prev: 0, ind: 0, n: 0 }));
  let copyHit = 0, copyN = 0;
  for (let r = 0; r < trials; r++) {
    const code = `${word()} ${word()}`;
    const text = `${word()} made up a secret code: "${code}." ${word()} said it back: "${code}."`;
    const ids = G.encodeChars(vocab, text).slice(-T);
    const tr = G.forward(shipped, ids);
    const second = ids.length - code.length - 2; // first char of the repeated code
    for (let t = second; t < ids.length - 2; t++) {
      copyN++;
      if (G.argmax(tr.probs[t]) === ids[t + 1]) copyHit++;
    }
    for (let l = 0; l < cfg.nLayer; l++)
      for (let h = 0; h < cfg.nHead; h++) {
        const W = tr.layers[l].heads[h].weights, a = acc[l * cfg.nHead + h];
        a.prev += G.prevTokenScore(W) / trials;
        for (let t = second + 1; t < ids.length; t++) {
          let j = -1;
          for (let k = t - 1; k >= 1 && j < 0; k--) if (ids[k] === ids[t] && ids[k - 1] === ids[t - 1] && k + 1 < t) j = k;
          if (j < 0) continue;
          a.ind += W[t][j + 1];
          a.n++;
        }
      }
  }
  const heads = [];
  for (let l = 0; l < cfg.nLayer; l++)
    for (let h = 0; h < cfg.nHead; h++) {
      const a = acc[l * cfg.nHead + h], ind = a.n ? a.ind / a.n : 0;
      const label = ind > 0.3 ? "induction" : a.prev > 0.35 ? "previous-token" : "mixed";
      heads.push({ layer: l, head: h, prevToken: +a.prev.toFixed(3), induction: +ind.toFixed(3), label });
      console.log(`head ${l}.${h}: previous-token ${a.prev.toFixed(3)}  induction ${ind.toFixed(3)}  → ${label}`);
    }
  const copyAcc = +(copyHit / copyN).toFixed(3);
  console.log(`copying a freshly invented code: next-char accuracy ${(100 * copyAcc).toFixed(1)}%`);

  const enc = (s) => G.encodeChars(vocab, s);
  const samples = [
    { prompt: "once there was a ", temperature: 0.8, seed: 1 },
    { prompt: "\"hello, ", temperature: 0.8, seed: 2 },
    { prompt: "zuko the fox went to the park. at the park, zu", temperature: 0.7, seed: 3 },
    { prompt: "pim counted them: one, two, ", temperature: 0.5, seed: 4 },
    { prompt: "tavi made up a secret code: \"zemo kipu.\" nell said it back: \"", temperature: 0.5, seed: 5 },
  ].map((s) => ({ ...s, text: G.decodeTokens(vocab, G.generate(shipped, enc(s.prompt), 120, { temperature: s.temperature, seed: s.seed }).tokens) }));
  for (const s of samples) console.log(`> ${JSON.stringify(s.prompt)} → ${JSON.stringify(s.text)}`);

  fs.mkdirSync(outDir, { recursive: true });
  fs.writeFileSync(path.join(outDir, "tinygpt.bin"), Buffer.from(half.buffer));
  const meta = {
    format: "tinygpt-v1: float16 little-endian, tensors in paramSpec(config) order",
    config: cfg,
    params: nParams,
    corpus: { generator: "scripts/ml/make-corpus.mjs", seed: 7, kb: 420 },
    training: { steps, batch, lr: lrMax, seed, workers: nWorkers, valLoss: +valLoss.toFixed(4), seconds: Math.round((Date.now() - t0) / 1000), log },
    heads,
    copying: { task: "repeat a freshly invented two-word code", accuracy: copyAcc },
    samples,
  };
  fs.writeFileSync(path.join(outDir, "tinygpt.json"), JSON.stringify(meta, null, 1));

  // ---- canned examples for instant first paint
  const prompts = [
    "bilo the fox found a red hat. bilo",
    "\"hello, zola,\" said pim. \"hello, pim,\" said zo",
    "one, two, three, four, five, six",
    "kemo said, \"tavu.\" suki said it back: \"ta",
  ];
  const r3 = (x) => Math.round(x * 1000) / 1000;
  const examples = prompts.map((prompt) => {
    const ids = enc(prompt);
    const tr = G.forward(shipped, ids);
    const last = tr.probs[ids.length - 1];
    return {
      prompt,
      tokens: ids,
      attention: tr.layers.map((L) => L.heads.map((h) => h.weights.map((row, q) => Array.from(row.subarray(0, q + 1), r3)))),
      top: G.rank(last).slice(0, 10).map((i) => ({ id: i, token: vocab[i], p: r3(last[i]) })),
      topPerPos: tr.probs.map((p) => G.rank(p).slice(0, 3).map((i) => [i, r3(p[i])])),
    };
  });
  fs.writeFileSync(path.join(outDir, "tinygpt-examples.json"), JSON.stringify({ vocab, heads, examples }));
  const sz = (f) => fs.statSync(path.join(outDir, f)).size;
  console.log(`wrote tinygpt.bin ${sz("tinygpt.bin")} B, tinygpt.json ${sz("tinygpt.json")} B, tinygpt-examples.json ${sz("tinygpt-examples.json")} B`);
}

if (isMainThread) main().catch((e) => {
  console.error(e);
  process.exit(1);
});
