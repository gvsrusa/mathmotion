// (Imports use the @/ alias, not ./, because the bundler also copies this file as a static asset into out/ and tsc must still resolve it.)
// Web Worker for useTuneSession: owns a TuneSession (LoRA fine-tuning / DPO on TinyGPT), trains
// while "playing" in ~40 ms slices and posts a snapshot after each slice.
import { fromFlat, type GPTConfig } from "@/lib/ml/gpt";
import { TuneSession, type SessionConfig } from "@/lib/ml/tuneSession";

export type TunerMsg =
  | { cmd: "init"; config: GPTConfig; flat: Float32Array; session: SessionConfig }
  | { cmd: "play" }
  | { cmd: "pause" }
  | { cmd: "step"; steps: number }
  | { cmd: "run" };

let session: TuneSession | null = null;
let init: { config: GPTConfig; flat: Float32Array; session: SessionConfig } | null = null;
let playing = false;
let timer: ReturnType<typeof setTimeout> | null = null;
let seq = 0;
const post = () => session && (self as unknown as Worker).postMessage({ seq: ++seq, snap: session.snap, playing });

function tick() {
  timer = null;
  if (!playing || !session) return;
  session.trainFor(40);
  if (session.snap.done || session.snap.diverged) playing = false;
  post();
  if (playing) timer = setTimeout(tick, 8);
}

self.onmessage = (e: MessageEvent<TunerMsg>) => {
  const m = e.data;
  if (m.cmd === "init") {
    playing = false;
    init = { config: m.config, flat: m.flat, session: m.session };
    session = new TuneSession(fromFlat(m.config, m.flat.slice()), m.session);
    return post();
  }
  if (!session || !init) return;
  if (m.cmd === "play") {
    if (session.snap.done || session.snap.diverged) session = new TuneSession(fromFlat(init.config, init.flat.slice()), init.session);
    playing = true;
    if (!timer) tick();
  } else if (m.cmd === "pause") {
    playing = false;
    post();
  } else if (m.cmd === "step") {
    for (let i = 0; i < m.steps && !session.snap.done && !session.snap.diverged; i++) session.step();
    session.refresh();
    post();
  } else if (m.cmd === "run") {
    // reduced motion: jump to the end of training in one go
    while (!session.snap.done && !session.snap.diverged) session.step();
    post();
  }
};
