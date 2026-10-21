// (Imports use the @/ alias, not ./, because the bundler also copies this file as a static asset into out/ and tsc must still resolve it.)
// Web Worker for the k-repr visuals (BottleneckSqueeze, VAELatentPlay): owns an AEEngine or VAEEngine from
// lib/ml/repr.ts, trains while "playing" and posts a snapshot about every 33 ms, spending at most ~10 ms per tick.
import { AEEngine, VAEEngine, type AEConfig, type VAEConfig } from "@/lib/ml/repr";

export type ReprMsg =
  | { cmd: "init"; kind: "ae" | "vae"; config: Partial<AEConfig & VAEConfig>; X: number[][] }
  | { cmd: "config"; config: Partial<AEConfig & VAEConfig> }
  | { cmd: "step"; epochs: number }
  | { cmd: "reset"; seed?: number }
  | { cmd: "play" }
  | { cmd: "pause" };

let engine: AEEngine | VAEEngine | null = null;
let playing = false;
let timer: ReturnType<typeof setTimeout> | null = null;
let seq = 0;
const MAX_EPOCHS = 4000;

function post() {
  if (!engine) return;
  const s = engine.snapshot();
  (self as unknown as Worker).postMessage({ seq: ++seq, snap: s, playing });
}

function tick() {
  timer = null;
  if (!playing || !engine) return;
  const t0 = performance.now();
  // the linear autoencoder converges in ~100 epochs: one epoch per tick keeps the descent watchable
  const slow = engine instanceof AEEngine && engine.cfg.mode === "linear";
  do engine.train(1);
  while (!slow && performance.now() - t0 < 8 && !engine.diverged);
  if (engine.diverged || engine.epoch >= MAX_EPOCHS) playing = false;
  post();
  if (playing) timer = setTimeout(tick, Math.max(0, 33 - (performance.now() - t0)));
}

self.onmessage = (e: MessageEvent<ReprMsg>) => {
  const m = e.data;
  switch (m.cmd) {
    case "init": {
      playing = false;
      const X = m.X.map((x) => Float32Array.from(x));
      engine = m.kind === "ae" ? new AEEngine(m.config, X) : new VAEEngine(m.config, X);
      break;
    }
    case "config":
      engine?.setConfig(m.config);
      break;
    case "step":
      engine?.train(m.epochs);
      break;
    case "reset":
      playing = false;
      if (engine) {
        if (m.seed !== undefined) engine.cfg.seed = m.seed;
        engine.rebuild();
      }
      break;
    case "play":
      playing = true;
      if (!timer) tick();
      return;
    case "pause":
      playing = false;
      break;
  }
  post();
};
