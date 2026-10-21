// (Imports use the @/ alias: the bundler also copies this file as a static asset and tsc must still resolve it.)
// Web Worker for useGan: owns a GanEngine (lib/ml/adversarial.ts), trains while playing and posts a GanSnap about
// every 33 ms. Each tick trains `speed` rounds but never more than ~8 ms of work, so the frame rate holds.
import { GanEngine, ganSnapBuffers, type GanMsg } from "@/lib/ml/adversarial";

export type GanWorkerMsg = GanMsg | { cmd: "play" } | { cmd: "pause" };

const engine = new GanEngine();
let playing = false;
let timer: ReturnType<typeof setTimeout> | null = null;
let seq = 0;
const post = (s = engine.snapshot()) => (self as unknown as Worker).postMessage({ seq: ++seq, snap: s, playing }, ganSnapBuffers(s));

function tick() {
  timer = null;
  if (!playing) return;
  const t0 = performance.now();
  for (let r = 0; r < Math.max(1, engine.cfg.speed) && performance.now() - t0 < 8; r++) engine.train(1);
  if (engine.diverged || engine.round >= engine.cfg.maxRounds) playing = false;
  post();
  if (playing) timer = setTimeout(tick, Math.max(0, 33 - (performance.now() - t0)));
}

self.onmessage = (e: MessageEvent<GanWorkerMsg>) => {
  const m = e.data;
  if (m.cmd === "play") {
    playing = true;
    if (!timer) tick();
    return;
  }
  if (m.cmd === "pause") {
    playing = false;
    post();
    return;
  }
  if (m.cmd === "reset" || m.cmd === "init") playing = false;
  post(engine.handle(m));
};
