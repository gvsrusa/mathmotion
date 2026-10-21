"use client";
// useTrainer — train a lib/ml/nn.ts network in a Web Worker (trainer.worker.ts) and receive ~30 Hz
// snapshots (weights, loss history, a 50×50 output grid, optional per-neuron maps). Falls back to the
// main thread when Workers are unavailable. Not a visual itself (no registration header).
//
//   const tr = useTrainer({ hidden: [4, 2], activation: "tanh", lr: 0.03 }, { train, test });
//   tr.snap?.grid, tr.snap?.history, tr.playing, tr.toggle(), tr.step(), tr.reset()
//
// Reduced motion: autoplay is off and `play()` jumps ahead (`reducedEpochs`, default 100 epochs) to a
// meaningful key frame instead of animating; `step()` always trains exactly one batch of epochs.
/* eslint-disable react-hooks/set-state-in-effect -- the effects talk to an external system (the worker or the
   main-thread fallback engine), which answers with snapshots that are stored in state */
import { useCallback, useEffect, useRef, useState } from "react";
import { useReducedMotion } from "@/components/ui/Providers";
import { TrainerEngine, type Snapshot, type TrainerConfig, type TrainerData } from "@/lib/ml/trainer";
import type { WorkerMsg } from "./trainer.worker";

export type Trainer = {
  snap: Snapshot | null;
  playing: boolean;
  /** true when training runs in a Web Worker */
  threaded: boolean;
  play: () => void;
  pause: () => void;
  toggle: () => void;
  /** train n epochs (default 1) and show the result */
  step: (epochs?: number) => void;
  /** re-initialise the weights (optionally with a new seed) */
  reset: (seed?: number) => void;
};

type Reply = { seq: number; snap: Snapshot; playing: boolean };

export function useTrainer(config: Partial<TrainerConfig>, data: TrainerData, opts: { autoplay?: boolean; reducedEpochs?: number } = {}): Trainer {
  const reduced = useReducedMotion();
  const [snap, setSnap] = useState<Snapshot | null>(null);
  const [playing, setPlaying] = useState(false);
  const [threaded, setThreaded] = useState(false);
  const cfgKey = JSON.stringify(config);
  const dataKey = JSON.stringify(data);
  const st = useRef<{ w: Worker | null; local: TrainerEngine | null; raf: number; cfg: string; data: string; playing: boolean }>({ w: null, local: null, raf: 0, cfg: cfgKey, data: dataKey, playing: false });

  const send = useCallback((m: WorkerMsg) => {
    const s = st.current;
    if (s.w) return s.w.postMessage(m);
    // main-thread fallback
    const e = (s.local ??= new TrainerEngine(JSON.parse(s.cfg), JSON.parse(s.data)));
    if (m.cmd === "play") {
      s.playing = true;
      setPlaying(true);
      const loop = () => {
        if (!s.playing) return;
        const t0 = performance.now();
        for (let i = 0; i < Math.max(1, e.cfg.speed) && performance.now() - t0 < 8; i++) e.train(1);
        if (e.diverged || e.epoch >= e.cfg.maxEpochs) {
          s.playing = false;
          setPlaying(false);
        }
        setSnap(e.snapshot());
        s.raf = requestAnimationFrame(loop);
      };
      s.raf = requestAnimationFrame(loop);
      return;
    }
    if (m.cmd === "pause" || m.cmd === "reset" || m.cmd === "init") {
      s.playing = false;
      cancelAnimationFrame(s.raf);
      setPlaying(false);
      if (m.cmd === "pause") return;
    }
    setSnap(e.handle(m));
  }, []);

  // create the worker once; init it with the first config + data
  useEffect(() => {
    const s = st.current;
    let w: Worker | null = null;
    try {
      w = new Worker(new URL("./trainer.worker.ts", import.meta.url));
      let last = 0;
      w.onmessage = (ev: MessageEvent<Reply>) => {
        if (ev.data.seq < last) return;
        last = ev.data.seq;
        setSnap(ev.data.snap);
        setPlaying(ev.data.playing);
      };
      w.onerror = () => {
        w?.terminate();
        s.w = null;
        setThreaded(false);
        send({ cmd: "init", config: JSON.parse(s.cfg), data: JSON.parse(s.data) });
      };
      s.w = w;
      setThreaded(true);
    } catch {
      s.w = null;
    }
    send({ cmd: "init", config: JSON.parse(s.cfg), data: JSON.parse(s.data) });
    return () => {
      w?.terminate();
      s.w = null;
      s.playing = false;
      cancelAnimationFrame(s.raf);
    };
  }, [send]);

  // forward prop changes (structural changes rebuild the net inside the engine)
  useEffect(() => {
    const s = st.current;
    if (s.cfg === cfgKey) return;
    s.cfg = cfgKey;
    send({ cmd: "config", config: JSON.parse(cfgKey) });
  }, [cfgKey, send]);
  useEffect(() => {
    const s = st.current;
    if (s.data === dataKey) return;
    s.data = dataKey;
    send({ cmd: "data", data: JSON.parse(dataKey) });
  }, [dataKey, send]);

  const reducedEpochs = opts.reducedEpochs ?? 100;
  const play = useCallback(() => {
    if (reduced) send({ cmd: "step", epochs: reducedEpochs });
    else send({ cmd: "play" });
  }, [reduced, reducedEpochs, send]);
  const pause = useCallback(() => send({ cmd: "pause" }), [send]);
  const step = useCallback((epochs = 1) => send({ cmd: "step", epochs }), [send]);
  const reset = useCallback((seed?: number) => send({ cmd: "reset", seed }), [send]);

  const autoplay = opts.autoplay && !reduced;
  useEffect(() => {
    if (autoplay) send({ cmd: "play" });
  }, [autoplay, send]);

  return { snap, playing, threaded, play, pause, toggle: playing ? pause : play, step, reset };
}
