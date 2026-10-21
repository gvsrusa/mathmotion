"use client";
// useGan — train a lib/ml/adversarial.ts GanEngine in a Web Worker (gan.worker.ts), receiving ~30 Hz snapshots
// (discriminator map, fakes, gradient arrows, generator mesh, history). Falls back to the main thread when
// Workers are unavailable. Reduced motion: no autoplay, and play() jumps `reducedRounds` rounds to a key frame.
/* eslint-disable react-hooks/set-state-in-effect -- the effects talk to the worker, which answers with snapshots */
import { useCallback, useEffect, useRef, useState } from "react";
import { useReducedMotion } from "@/components/ui/Providers";
import { GanEngine, type GanConfig, type GanSnap } from "@/lib/ml/adversarial";
import type { GanWorkerMsg } from "./gan.worker";

export type Gan = { snap: GanSnap | null; playing: boolean; play: () => void; pause: () => void; toggle: () => void; step: (rounds?: number) => void; reset: (seed?: number) => void };

export function useGan(config: Partial<GanConfig>, opts: { autoplay?: boolean; reducedRounds?: number } = {}): Gan {
  const reduced = useReducedMotion();
  const [snap, setSnap] = useState<GanSnap | null>(null);
  const [playing, setPlaying] = useState(false);
  const key = JSON.stringify(config);
  const st = useRef<{ w: Worker | null; local: GanEngine | null; raf: number; cfg: string; playing: boolean }>({ w: null, local: null, raf: 0, cfg: key, playing: false });

  const send = useCallback((m: GanWorkerMsg) => {
    const s = st.current;
    if (s.w) return s.w.postMessage(m);
    const e = (s.local ??= new GanEngine(JSON.parse(s.cfg)));
    if (m.cmd === "play") {
      s.playing = true;
      setPlaying(true);
      const loop = () => {
        if (!s.playing) return;
        const t0 = performance.now();
        for (let i = 0; i < Math.max(1, e.cfg.speed) && performance.now() - t0 < 6; i++) e.train(1);
        if (e.diverged || e.round >= e.cfg.maxRounds) {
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

  useEffect(() => {
    const s = st.current;
    let w: Worker | null = null;
    try {
      w = new Worker(new URL("./gan.worker.ts", import.meta.url));
      let last = 0;
      w.onmessage = (ev: MessageEvent<{ seq: number; snap: GanSnap; playing: boolean }>) => {
        if (ev.data.seq < last) return;
        last = ev.data.seq;
        setSnap(ev.data.snap);
        setPlaying(ev.data.playing);
      };
      w.onerror = () => {
        w?.terminate();
        s.w = null;
        send({ cmd: "init", config: JSON.parse(s.cfg) });
      };
      s.w = w;
    } catch {
      s.w = null;
    }
    send({ cmd: "init", config: JSON.parse(s.cfg) });
    return () => {
      w?.terminate();
      s.w = null;
      s.playing = false;
      cancelAnimationFrame(s.raf);
    };
  }, [send]);

  useEffect(() => {
    const s = st.current;
    if (s.cfg === key) return;
    s.cfg = key;
    send({ cmd: "config", config: JSON.parse(key) });
  }, [key, send]);

  const rr = opts.reducedRounds ?? 400;
  const play = useCallback(() => (reduced ? send({ cmd: "step", rounds: rr }) : send({ cmd: "play" })), [reduced, rr, send]);
  const pause = useCallback(() => send({ cmd: "pause" }), [send]);
  const step = useCallback((rounds = 1) => send({ cmd: "step", rounds }), [send]);
  const reset = useCallback((seed?: number) => send({ cmd: "reset", seed }), [send]);
  const autoplay = opts.autoplay && !reduced;
  useEffect(() => {
    if (autoplay) send({ cmd: "play" });
  }, [autoplay, send]);
  return { snap, playing, play, pause, toggle: playing ? pause : play, step, reset };
}
