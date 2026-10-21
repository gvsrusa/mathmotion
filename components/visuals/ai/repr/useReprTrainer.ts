"use client";
// useReprTrainer — train an autoencoder or VAE from lib/ml/repr.ts in a Web Worker (reprTrainer.worker.ts) and
// receive ~30 Hz snapshots. Falls back to the main thread (requestAnimationFrame, ≤ 8 ms per frame) without
// Workers. Reduced motion: autoplay is off and play() jumps `reducedEpochs` epochs ahead to a key frame.
// Not a visual itself (no registration header).
/* eslint-disable react-hooks/set-state-in-effect -- the effects talk to an external system (the worker) */
import { useCallback, useEffect, useRef, useState } from "react";
import { useReducedMotion } from "@/components/ui/Providers";
import { AEEngine, VAEEngine, type AEConfig, type AESnap, type VAEConfig, type VAESnap } from "@/lib/ml/repr";
import type { ReprMsg } from "./reprTrainer.worker";

type Snap<K> = K extends "ae" ? AESnap : VAESnap;

export function useReprTrainer<K extends "ae" | "vae">(kind: K, config: Partial<AEConfig & VAEConfig>, X: number[][], opts: { autoplay?: boolean; reducedEpochs?: number } = {}) {
  const reduced = useReducedMotion();
  const [snap, setSnap] = useState<Snap<K> | null>(null);
  const [playing, setPlaying] = useState(false);
  const cfgKey = JSON.stringify(config);
  const st = useRef<{ w: Worker | null; local: AEEngine | VAEEngine | null; raf: number; cfg: string; playing: boolean; X: number[][] }>({ w: null, local: null, raf: 0, cfg: cfgKey, playing: false, X });

  const send = useCallback((m: ReprMsg) => {
    const s = st.current;
    if (s.w) return s.w.postMessage(m);
    if (m.cmd === "init") {
      const Xf = m.X.map((x) => Float32Array.from(x));
      s.local = m.kind === "ae" ? new AEEngine(m.config, Xf) : new VAEEngine(m.config, Xf);
    }
    const e = s.local;
    if (!e) return;
    const show = () => setSnap(e.snapshot() as Snap<K>);
    if (m.cmd === "play") {
      s.playing = true;
      setPlaying(true);
      const loop = () => {
        if (!s.playing) return;
        const t0 = performance.now();
        const slow = e instanceof AEEngine && e.cfg.mode === "linear";
        do e.train(1);
        while (!slow && performance.now() - t0 < 6 && !e.diverged);
        if (e.diverged || e.epoch >= 4000) {
          s.playing = false;
          setPlaying(false);
        }
        show();
        s.raf = requestAnimationFrame(loop);
      };
      s.raf = requestAnimationFrame(loop);
      return;
    }
    if (m.cmd === "pause" || m.cmd === "reset" || m.cmd === "init") {
      s.playing = false;
      cancelAnimationFrame(s.raf);
      setPlaying(false);
    }
    if (m.cmd === "config") e.setConfig(m.config);
    if (m.cmd === "step") e.train(m.epochs);
    if (m.cmd === "reset") {
      if (m.seed !== undefined) e.cfg.seed = m.seed;
      e.rebuild();
    }
    show();
  }, []);

  useEffect(() => {
    const s = st.current;
    let w: Worker | null = null;
    const init = () => send({ cmd: "init", kind, config: JSON.parse(s.cfg), X: s.X });
    try {
      w = new Worker(new URL("./reprTrainer.worker.ts", import.meta.url));
      let last = 0;
      w.onmessage = (ev: MessageEvent<{ seq: number; snap: Snap<K>; playing: boolean }>) => {
        if (ev.data.seq < last) return;
        last = ev.data.seq;
        setSnap(ev.data.snap);
        setPlaying(ev.data.playing);
      };
      w.onerror = () => {
        w?.terminate();
        s.w = null;
        init();
      };
      s.w = w;
    } catch {
      s.w = null;
    }
    init();
    return () => {
      w?.terminate();
      s.w = null;
      s.playing = false;
      cancelAnimationFrame(s.raf);
    };
  }, [send, kind]);

  useEffect(() => {
    const s = st.current;
    if (s.cfg === cfgKey) return;
    s.cfg = cfgKey;
    send({ cmd: "config", config: JSON.parse(cfgKey) });
  }, [cfgKey, send]);

  const reducedEpochs = opts.reducedEpochs ?? 150;
  const play = useCallback(() => (reduced ? send({ cmd: "step", epochs: reducedEpochs }) : send({ cmd: "play" })), [reduced, reducedEpochs, send]);
  const pause = useCallback(() => send({ cmd: "pause" }), [send]);
  const step = useCallback((epochs = 10) => send({ cmd: "step", epochs }), [send]);
  const reset = useCallback((seed?: number) => send({ cmd: "reset", seed }), [send]);
  const autoplay = opts.autoplay && !reduced;
  useEffect(() => {
    if (autoplay) send({ cmd: "play" });
  }, [autoplay, send]);
  return { snap, playing, play, pause, toggle: playing ? pause : play, step, reset };
}
