"use client";
// Shared plumbing for the transformer kits (TokenStrip, AttentionMatrix, NextTokenBars,
// TinyGPTPlayground). Not a visual itself: no `// @visual` line.
//
// - useTinyGPT(): the trained char-level model from public/ml/, fetched lazily after first paint.
// - useGptExamples(): canned forward passes (attention + top-k) so kits paint before the model.
// - Colour helpers: fixed slots shared by every kit — Q = link-1 (blue), K = link-2 (green),
//   V = link-3 (yellow), attention / output = accent (slot 5). Token chips are tinted by id.
// - useTokenHover(): cross-view token highlighting through the lesson link context
//   (active id "tok:<position>"), so hovering a chip in one kit lights it in the others.
import { useEffect, useRef, useState } from "react";
import type { GPT } from "@/lib/ml/gpt";
import { TINY_VOCAB, loadGptExamples, loadTinyGPT, type GptExamples, type TinyGPTMeta } from "@/lib/ml/loadGpt";
import { useLesson } from "@/components/lesson/LessonContext";

export { TINY_VOCAB };
/** TinyGPT id of a character (lower-cased), or −1 when it is not in the vocabulary. */
export const tinyId = (ch: string) => TINY_VOCAB.indexOf(ch.toLowerCase());

export const SLOT = { q: "var(--link-1)", k: "var(--link-2)", v: "var(--link-3)", attn: "var(--accent)", pos: "var(--link-4)" } as const;

/** Visible label for a character token: space → ␣, newline → ↵. */
export const tokLabel = (s: string) => s.replace(/ /g, "␣").replace(/\n/g, "↵");
/** Screen-reader name for a token. */
export const tokName = (s: string) => (s === " " ? "space" : s === "\n" ? "newline" : s === '"' ? "quote" : s);

const TINTS = ["var(--link-1)", "var(--link-2)", "var(--link-3)", "var(--link-4)", "var(--accent)"];
/** Background tint for token id (same colour for the same token everywhere). */
export const tokTint = (id: number, pct = 22) => `color-mix(in srgb, ${TINTS[((id % 5) + 5) % 5]} ${pct}%, var(--surface))`;

/** Diverging fill for an activation: positive → accent, negative → blue; |v| / scale sets strength. */
export function divFill(v: number, scale: number) {
  const t = Math.min(1, Math.abs(v) / (scale || 1));
  const pct = Math.round(8 + 82 * Math.sqrt(t));
  return `color-mix(in srgb, ${v >= 0 ? "var(--accent)" : "var(--link-1)"} ${pct}%, var(--surface))`;
}
export const maxAbs = (a: ArrayLike<number>) => {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i]));
  return m || 1;
};

/** True once the browser is idle after first paint (used to defer the model download). */
export function useIdle(delay = 200) {
  const [idle, setIdle] = useState(false);
  useEffect(() => {
    const ric = (window as Window & { requestIdleCallback?: (cb: () => void, o?: { timeout: number }) => number }).requestIdleCallback;
    const id = setTimeout(() => (ric ? ric(() => setIdle(true), { timeout: 1500 }) : setIdle(true)), delay);
    return () => clearTimeout(id);
  }, [delay]);
  return idle;
}

export type GptState = { model?: GPT; meta?: TinyGPTMeta; error?: string };

/** The trained TinyGPT; fetched once `enabled` (≈ 210 KB of float16 weights, cached). */
export function useTinyGPT(enabled: boolean): GptState {
  const [s, setS] = useState<GptState>({});
  useEffect(() => {
    if (!enabled) return;
    let live = true;
    loadTinyGPT().then(
      (r) => live && setS(r),
      (e: Error) => live && setS({ error: e.message }),
    );
    return () => {
      live = false;
    };
  }, [enabled]);
  return s;
}

export function useGptExamples(): GptExamples | null {
  const [ex, setEx] = useState<GptExamples | null>(null);
  useEffect(() => {
    let live = true;
    loadGptExamples().then(
      (r) => live && setEx(r),
      () => {},
    );
    return () => {
      live = false;
    };
  }, []);
  return ex;
}

/** Cross-view hover: which token position is highlighted (via the lesson's link context). */
export function useTokenHover() {
  const { active, setActive } = useLesson();
  const [local, setLocal] = useState<number | null>(null);
  const m = active?.match(/^tok:(\d+)$/);
  const hovered = m ? +m[1] : local;
  const set = (i: number | null) => {
    setLocal(i);
    setActive(i === null ? null : `tok:${i}`);
  };
  return { hovered, set };
}

/** Width of an element, tracked with ResizeObserver (0 before mount). */
export function useWidth<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  const [w, setW] = useState(0);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setW(Math.round(e.contentRect.width)));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, w] as const;
}

/** Row of cells for a vector, inside an SVG. */
export function VecCells({ v, x, y, cell, cols, scale, gap = 1, label }: { v: ArrayLike<number>; x: number; y: number; cell: number; cols?: number; scale?: number; gap?: number; label?: string }) {
  const c = cols ?? v.length;
  const s = scale ?? maxAbs(v);
  const cells = [];
  for (let i = 0; i < v.length; i++)
    cells.push(<rect key={i} x={x + (i % c) * (cell + gap)} y={y + Math.floor(i / c) * (cell + gap)} width={cell} height={cell} rx={cell > 6 ? 1.5 : 0.5} fill={divFill(v[i], s)} />);
  return <g aria-label={label}>{cells}</g>;
}

/** Status line for the lazily loaded model. */
export function ModelStatus({ state, canned }: { state: GptState; canned?: boolean }) {
  return (
    <span className="font-mono text-xs text-muted" aria-live="polite">
      {state.error ? `model failed to load (${state.error})` : state.model ? `live TinyGPT · ${(state.meta?.params ?? 0).toLocaleString("en")} weights` : canned ? "precomputed · loading live model…" : "loading TinyGPT…"}
    </span>
  );
}

export const headTag = (label?: string) => (label === "induction" ? "copy" : label === "previous-token" ? "prev" : "");
