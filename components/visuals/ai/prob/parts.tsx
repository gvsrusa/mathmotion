"use client";
// Shared pieces for the probabilistic-model visuals (not a visual itself: no registration header).
import { usePrefs } from "@/components/ui/Providers";
import { useMemo } from "react";

/** Read theme colours for canvas drawing; recomputed when the theme flips. */
export function useCanvasColors() {
  const { theme } = usePrefs();
  return useMemo(() => {
    const css = typeof window === "undefined" ? null : getComputedStyle(document.documentElement);
    const get = (n: string, fb: string) => css?.getPropertyValue(n).trim() || fb;
    return {
      theme,
      ink: get("--ink", "#fff"),
      muted: get("--muted", "#999"),
      line: get("--line", "#333"),
      surface: get("--surface", "#0b0b0b"),
      accent: get("--accent", "#ff7a00"),
      l1: get("--link-1", "#56b4e9"),
      l2: get("--link-2", "#009e73"),
      l3: get("--link-3", "#f0e442"),
      l4: get("--link-4", "#cc79a7"),
    };
  }, [theme]);
}

/** "#rrggbb" → [r, g, b] (falls back to orange). */
export function hexRGB(c: string): [number, number, number] {
  const m = c.match(/^#([0-9a-f]{6})$/i);
  if (!m) return [255, 122, 0];
  const v = parseInt(m[1], 16);
  return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
}

/** Dot, the orange mascot, as a tiny SVG sprite centred on (x, y). `mood` tilts the eyes. */
export function DotSprite({ x, y, r = 9, mood = "happy" }: { x: number; y: number; r?: number; mood?: "happy" | "oops" }) {
  return (
    <g transform={`translate(${x} ${y})`} aria-hidden>
      <line x1={0} y1={r} x2={0} y2={r * 2.1} stroke="var(--accent)" strokeWidth={2} strokeLinecap="round" />
      <line x1={0} y1={r * 2.1} x2={-r * 0.6} y2={r * 2.9} stroke="var(--accent)" strokeWidth={2} strokeLinecap="round" />
      <line x1={0} y1={r * 2.1} x2={r * 0.6} y2={r * 2.9} stroke="var(--accent)" strokeWidth={2} strokeLinecap="round" />
      <line x1={-r * 0.8} y1={r * 1.4} x2={r * 0.8} y2={r * 1.4} stroke="var(--accent)" strokeWidth={2} strokeLinecap="round" />
      <circle r={r} fill="var(--accent)" />
      <circle cx={-r * 0.35} cy={-r * 0.15} r={r * 0.16} fill="var(--accent-ink)" />
      <circle cx={r * 0.35} cy={-r * 0.15} r={r * 0.16} fill="var(--accent-ink)" />
      {mood === "happy" ? (
        <path d={`M${-r * 0.35},${r * 0.3} Q0,${r * 0.6} ${r * 0.35},${r * 0.3}`} stroke="var(--accent-ink)" strokeWidth={1.4} fill="none" />
      ) : (
        <circle cy={r * 0.42} r={r * 0.16} fill="var(--accent-ink)" />
      )}
    </g>
  );
}

/** Little line icons for Bayes-net nodes, drawn in currentColor, about 24 px across, centred on (0, 0). */
export function NodeIcon({ name }: { name: string }) {
  const p = { fill: "none", stroke: "currentColor", strokeWidth: 1.8, strokeLinecap: "round" as const, strokeLinejoin: "round" as const };
  switch (name) {
    case "rain":
      return (
        <g {...p}>
          <path d="M-9,1 a5,5 0 0 1 2,-9 a6,6 0 0 1 11,-1 a4.5,4.5 0 0 1 4,10 z" />
          <path d="M-6,5 l-2,5 M0,5 l-2,5 M6,5 l-2,5" />
        </g>
      );
    case "sleep":
      return (
        <g {...p}>
          <path d="M-2,-10 a9,9 0 1 0 10,12 a7,7 0 0 1 -10,-12 z" />
          <path d="M5,-11 h5 l-5,5 h5" strokeWidth={1.4} />
        </g>
      );
    case "bus":
      return (
        <g {...p}>
          <rect x={-11} y={-9} width={22} height={15} rx={3} />
          <path d="M-8,-5 h6 v4 h-6 z M1,-5 h7 v4 h-7 z" strokeWidth={1.3} />
          <circle cx={-6} cy={8} r={2.3} />
          <circle cx={6} cy={8} r={2.3} />
        </g>
      );
    case "shoe":
      return (
        <g {...p}>
          <path d="M-11,6 v-9 h7 l3,4 l7,2 a4,4 0 0 1 4,3 z" />
          <path d="M5,-8 q2,3 0,5 q-2,-2 0,-5 z" strokeWidth={1.3} />
        </g>
      );
    case "clock":
      return (
        <g {...p}>
          <circle r={9.5} />
          <path d="M0,-6 v6 l4,3" />
          <path d="M-9,-11 l-3,3 M9,-11 l3,3" strokeWidth={1.4} />
        </g>
      );
    case "frown":
      return (
        <g {...p}>
          <circle r={10} />
          <path d="M-6,-5 l3,1.5 M6,-5 l-3,1.5" strokeWidth={1.5} />
          <path d="M-5,6 q5,-5 10,0" />
        </g>
      );
    case "snow":
      return (
        <g {...p}>
          <path d="M0,-10 v20 M-8.7,-5 l17.4,10 M-8.7,5 l17.4,-10" />
          <path d="M-3,-8 l3,2 l3,-2 M-3,8 l3,-2 l3,2" strokeWidth={1.3} />
        </g>
      );
    case "phone":
      return (
        <g {...p}>
          <rect x={-6.5} y={-10.5} width={13} height={21} rx={2.5} />
          <path d="M-2,7.5 h4" />
          <path d="M-3,-4 h6 M-3,0 h4" strokeWidth={1.3} />
        </g>
      );
    case "bowl":
      return (
        <g {...p}>
          <path d="M-11,-1 h22 a11,9 0 0 1 -22,0 z" />
          <path d="M-5,-5 q2,-3 4,0 M2,-6 q2,-3 4,0" strokeWidth={1.4} />
        </g>
      );
    case "yarn":
      return (
        <g {...p}>
          <circle r={9.5} />
          <path d="M-8,-5 q8,4 14,-3 M-9,2 q9,4 17,-4 M-5,8 q7,0 12,-6" strokeWidth={1.3} />
          <path d="M8,6 q5,4 3,8" strokeWidth={1.3} />
        </g>
      );
    case "zz":
      return (
        <g {...p} strokeWidth={1.7}>
          <path d="M-10,-2 h7 l-7,8 h7" />
          <path d="M1,-10 h8 l-8,9 h8" />
        </g>
      );
    case "bubble":
      return (
        <g {...p}>
          <path d="M-10,-8 h20 a2,2 0 0 1 2,2 v10 a2,2 0 0 1 -2,2 h-11 l-6,5 v-5 h-3 a2,2 0 0 1 -2,-2 v-10 a2,2 0 0 1 2,-2 z" />
          <path d="M-5,-1 h0.1 M0,-1 h0.1 M5,-1 h0.1" strokeWidth={3} />
        </g>
      );
    case "bolt":
      return (
        <g {...p}>
          <path d="M3,-11 l-10,13 h7 l-3,10 l10,-13 h-7 z" />
        </g>
      );
    default:
      return <circle r={8} {...p} />;
  }
}

/** Percent with sensible decimals. */
export const pc = (v: number, d = 0) => (Number.isFinite(v) ? `${(v * 100).toFixed(d)}%` : "—");
