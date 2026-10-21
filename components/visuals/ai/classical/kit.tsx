"use client";
// Shared bits for the classical-AI visuals (not a visual itself: no @visual marker).
import { useCallback, useEffect, useRef, useState } from "react";
import { useRaf } from "../../shared";
import { useReducedMotion } from "@/components/ui/Providers";

export type DotPose = "idle" | "cheer" | "think" | "oops" | "point" | "carry";

/** Dot the mascot as a few SVG strokes, for drawing inside a visual's own <svg>. `s` = scale (1 ≈ 40 px tall). */
export function DotFigure({
  x,
  y,
  s = 1,
  pose = "idle",
}: {
  x: number;
  y: number;
  s?: number;
  pose?: DotPose;
}) {
  const arms: Record<DotPose, string> = {
    idle: "M0,-14 L-7,-4 M0,-14 L7,-4",
    cheer: "M0,-14 L-9,-26 M0,-14 L9,-26",
    think: "M0,-14 L-7,-4 M0,-14 L4,-20 L2,-24",
    oops: "M0,-14 L-11,-20 M0,-14 L11,-20",
    point: "M0,-14 L-7,-4 M0,-14 L13,-16",
    carry: "M0,-14 L-6,-27 M0,-14 L6,-27",
  };
  return (
    <g
      transform={`translate(${x} ${y}) scale(${s})`}
      stroke="var(--accent)"
      strokeWidth={2.6}
      strokeLinecap="round"
      strokeLinejoin="round"
      fill="none"
      aria-hidden
    >
      <circle cx={0} cy={-22} r={5.5} fill="var(--accent)" stroke="none" />
      <path d={`M0,-16 L0,0 M0,0 L-6,12 M0,0 L6,12 ${arms[pose]}`} />
      {pose === "oops" && (
        <path d="M-3,-34 l2,-4 M3,-34 l-2,-4" strokeWidth={1.6} />
      )}
    </g>
  );
}

/**
 * Plays frames 0…count−1: `fps` frames per second while playing (paused under reduced motion,
 * where the learner steps with the buttons instead).
 */
export function useStepper(count: number, fps: number) {
  const [i, setI] = useState(0);
  const [playing, setPlaying] = useState(false);
  const acc = useRef(0);
  const reduced = useReducedMotion();
  useRaf(playing && count > 0, (dt) => {
    acc.current += dt * fps;
    if (acc.current < 1) return;
    const k = Math.floor(acc.current);
    acc.current -= k;
    setI((x) => {
      const nx = Math.min(count - 1, x + k);
      if (nx >= count - 1) setPlaying(false);
      return nx;
    });
  });
  const step = useCallback(
    (d = 1) => setI((x) => Math.max(0, Math.min(count - 1, x + d))),
    [count],
  );
  const reset = useCallback(() => {
    setI(0);
    setPlaying(false);
  }, []);
  const toEnd = useCallback(() => {
    setI(Math.max(0, count - 1));
    setPlaying(false);
  }, [count]);
  return {
    i: Math.min(i, Math.max(0, count - 1)),
    setI,
    playing: playing && !reduced,
    setPlaying,
    step,
    reset,
    toEnd,
    reduced,
  };
}

/** Small labelled number readout. */
export function Stat({
  label,
  value,
  color,
}: {
  label: string;
  value: React.ReactNode;
  color?: string;
}) {
  return (
    <span className="inline-flex items-baseline gap-1.5 rounded-lg border border-line px-2.5 py-1 text-xs">
      <span className="text-muted">{label}</span>
      <span className="font-mono text-sm tabular-nums" style={{ color }}>
        {value}
      </span>
    </span>
  );
}

/**
 * CSS width of a container (default `fallback` before it is measured). Lets a visual lay its SVG
 * out at 1:1 scale, so labels keep their real size on a phone instead of shrinking with a viewBox.
 */
export function useWidth<T extends HTMLElement>(fallback = 640) {
  const ref = useRef<T>(null);
  const [w, setW] = useState(fallback);
  useEffect(() => {
    const el = ref.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(([e]) => {
      const cw = Math.round(e.contentRect.width);
      if (cw > 0) setW(cw);
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, w] as const;
}
