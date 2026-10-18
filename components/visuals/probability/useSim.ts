"use client";
// ProbabilitySim engine: a seeded, frame-batched trial runner shared by every probability visual.
// Not a visual itself (no registration header) — import it from a visual.
import { useEffect, useRef, useState } from "react";
import { makeRng, type Rng } from "@/lib/math/probability";
import { useReducedMotion } from "@/components/ui/Providers";

export type SimOptions<S> = {
  /** PRNG seed: the same seed and the same clicks give the same run. */
  seed: number;
  /** fresh state (called on mount and on reset) */
  init: () => S;
  /** run ONE trial, mutating state */
  step: (s: S, rng: Rng) => void;
  /** max milliseconds of trials per animation frame (keeps 60 fps; default 6) */
  budgetMs?: number;
};

type Store<S> = { s: S; rng: Rng; count: number; target: number; rate?: number; carry: number };

export type Sim<S> = {
  /** current state (mutated in place by trials; a fresh snapshot is published every frame) */
  state: S;
  /** trials run since the last reset */
  count: number;
  running: boolean;
  /** queue n more trials. `rate` = trials per second (slow, watchable); omit for "as fast as the frame budget allows". */
  run: (n: number, rate?: number) => void;
  stop: () => void;
  /** clear the state; optional new seed (otherwise the same seed → identical replay) */
  reset: (seed?: number) => void;
  seed: number;
};

/**
 * Runs Monte-Carlo trials in batches inside requestAnimationFrame so 10k+ trials never jank:
 * each frame runs as many trials as fit in `budgetMs`, then re-renders once.
 * With reduced motion the queued trials run synchronously and the final state is shown.
 */
export function useSim<S>({ seed: seed0, init, step, budgetMs = 6 }: SimOptions<S>): Sim<S> {
  const reduced = useReducedMotion();
  const stepRef = useRef(step);
  const initRef = useRef(init);
  useEffect(() => {
    stepRef.current = step;
    initRef.current = init;
  });
  const [seed, setSeed] = useState(seed0);
  const [snap, setSnap] = useState<{ s: S; count: number }>(() => ({ s: init(), count: 0 }));
  const [running, setRunning] = useState(false);
  // mutable trial store, mutated only from events and the frame loop
  const box = useRef<Store<S> | null>(null);
  const store = () => (box.current ??= { s: snap.s, rng: makeRng(seed0), count: 0, target: 0, carry: 0 });

  useEffect(() => {
    if (!running) return;
    let raf = 0;
    let last = performance.now();
    const loop = (now: number) => {
      const b = box.current;
      if (!b) return;
      const t0 = performance.now();
      let allowed = Infinity;
      if (b.rate) {
        b.carry += Math.min(0.1, (now - last) / 1000) * b.rate;
        allowed = Math.floor(b.carry);
        b.carry -= allowed;
      }
      last = now;
      let done = 0;
      while (b.count < b.target && done < allowed) {
        stepRef.current(b.s, b.rng);
        b.count++;
        done++;
        if ((done & 63) === 0 && performance.now() - t0 > budgetMs) break;
      }
      setSnap({ s: b.s, count: b.count });
      if (b.count >= b.target) setRunning(false);
      else raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [running, budgetMs]);

  const run = (n: number, rate?: number) => {
    const b = store();
    b.target = Math.max(b.target, b.count) + n;
    b.rate = rate;
    b.carry = rate ? 1 : 0;
    if (reduced) {
      while (b.count < b.target) {
        stepRef.current(b.s, b.rng);
        b.count++;
      }
      setSnap({ s: b.s, count: b.count });
      return;
    }
    setRunning(true);
  };

  const stop = () => {
    const b = store();
    b.target = b.count;
    setRunning(false);
  };

  const reset = (newSeed?: number) => {
    if (newSeed !== undefined) setSeed(newSeed);
    const b: Store<S> = { s: initRef.current(), rng: makeRng(newSeed ?? seed), count: 0, target: 0, carry: 0 };
    box.current = b;
    setRunning(false);
    setSnap({ s: b.s, count: 0 });
  };

  return { state: snap.s, count: snap.count, running, run, stop, reset, seed };
}
