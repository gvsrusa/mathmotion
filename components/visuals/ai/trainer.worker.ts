// (Imports use the @/ alias, not ./, because the bundler also copies this file as a static asset into out/ and tsc must still resolve it.)
// Web Worker for useTrainer: owns a TrainerEngine, trains while "playing" and posts a Snapshot about
// every 33 ms (~30 Hz). Each tick trains `speed` epochs but never more than ~10 ms of work, so the
// snapshot rate holds even for big nets.
import { TrainerEngine, snapshotBuffers, type TrainerMsg } from "@/lib/ml/trainer";

export type WorkerMsg = TrainerMsg | { cmd: "play" } | { cmd: "pause" };

const engine = new TrainerEngine();
let playing = false;
let timer: ReturnType<typeof setTimeout> | null = null;
const post = (seq: number, s = engine.snapshot()) => (self as unknown as Worker).postMessage({ seq, snap: s, playing }, snapshotBuffers(s));
let seq = 0;

function tick() {
  timer = null;
  if (!playing) return;
  const t0 = performance.now();
  const want = Math.max(1, engine.cfg.speed);
  for (let e = 0; e < want && performance.now() - t0 < 10; e++) engine.train(1);
  if (engine.diverged || engine.epoch >= engine.cfg.maxEpochs) playing = false;
  post(++seq);
  if (playing) timer = setTimeout(tick, Math.max(0, 33 - (performance.now() - t0)));
}

self.onmessage = (e: MessageEvent<WorkerMsg>) => {
  const m = e.data;
  if (m.cmd === "play") {
    playing = true;
    if (!timer) tick();
    return;
  }
  if (m.cmd === "pause") {
    playing = false;
    post(++seq);
    return;
  }
  if (m.cmd === "reset" || m.cmd === "init") playing = false;
  post(++seq, engine.handle(m));
};
