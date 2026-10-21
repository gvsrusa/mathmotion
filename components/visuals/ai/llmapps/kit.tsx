"use client";
// Shared helpers for the L14 llm-apps visuals (FewShotShift, ThinkStepByStep, RAGPipeline,
// HNSWHops, AgentLoop). Not a visual itself: no `// @visual` line.
import { useEffect, useState } from "react";
import type { ModelId } from "@/lib/llm/shared";
import type { Int8Vec } from "@/lib/ml/llmapps";
import type { CotModelId } from "@/lib/ml/cotPuzzles";

/** Static-export base path (empty unless the site is served from a sub-path). */
const BASE = process.env.NEXT_PUBLIC_BASE_PATH ?? "";

// ---- recorded fixtures (public/ml/fixtures/*.json, written by scripts/ml/record-fixtures.mjs) ----

export type RagFixture = {
  recordedAt: string;
  model: string;
  chunks: Record<string, { h: string; v: Int8Vec }>;
  questions: Record<string, { h: string; v: Int8Vec }>;
  /** key `${model}|${question}|${setting}` */
  answers: Record<string, { h: string; notes: number[]; text: string }>;
};
export type CotSample = { a: number | null; n: number; t?: string };
export type CotFixture = {
  recordedAt: string;
  temperature: number;
  samples: number;
  runs: Record<CotModelId, Record<string, { h: string; d0: CotSample; c0: CotSample; d: CotSample[]; c: CotSample[] }>>;
};
export type AgentFixture = { recordedAt: string; model: string; traces: Record<string, { h: string; steps: { text: string; obs?: string }[] }> };

type Names = { rag: RagFixture; cot: CotFixture; agent: AgentFixture };
const cache = new Map<string, Promise<unknown>>();

/** Fetches a fixture once per page (memoised). Resolves null when it can't be loaded. */
export function loadAppFixture<K extends keyof Names>(name: K): Promise<Names[K] | null> {
  if (!cache.has(name))
    cache.set(
      name,
      fetch(`${BASE}/ml/fixtures/${name}.json`)
        .then((r) => (r.ok ? r.json() : null))
        .catch(() => {
          cache.delete(name);
          return null;
        }),
    );
  return cache.get(name) as Promise<Names[K] | null>;
}

/** React hook form of loadAppFixture: undefined while loading, null on failure. */
export function useAppFixture<K extends keyof Names>(name: K): Names[K] | null | undefined {
  const [v, setV] = useState<Names[K] | null | undefined>(undefined);
  useEffect(() => {
    let off = false;
    loadAppFixture(name).then((x) => !off && setV(x));
    return () => {
      off = true;
    };
  }, [name]);
  return v;
}

// ---- small display helpers ----

/** Shows a token's leading space as "␣" so " Tokyo" and "Tokyo" can be told apart. */
export const showTok = (t: string) => (t === "\n" ? "↵" : t.replace(/^ /, "␣").replace(/\n/g, "↵"));

export const pctText = (p: number) => (p >= 0.995 ? "≈100%" : p < 0.001 ? "<0.1%" : `${(p * 100).toFixed(p < 0.1 ? 1 : 0)}%`);

export const MODEL_SHORT: Record<ModelId, string> = { gemma: "Gemma 4", nemotron: "Nemotron 3", "groq-oss": "gpt-oss" };

/** "✓" / "✗" stamp. */
export function Stamp({ ok, label }: { ok: boolean; label?: string }) {
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 font-mono text-xs ${ok ? "border-ok text-ok" : "border-bad text-bad"}`}
      aria-label={label ?? (ok ? "correct" : "wrong")}
    >
      <span aria-hidden>{ok ? "✓" : "✗"}</span>
      {label && <span>{label}</span>}
    </span>
  );
}

/** Horizontal probability bar row. */
export function ProbRow({ label, p, color, strong, title }: { label: string; p: number; color: string; strong?: boolean; title?: string }) {
  return (
    <li className="flex items-center gap-2 text-sm">
      <span className={`w-24 shrink-0 truncate text-right font-mono ${strong ? "text-accent" : ""}`} title={title ?? label}>
        {label}
      </span>
      <span className="relative h-5 min-w-0 flex-1 overflow-hidden rounded bg-line/40">
        <span className="absolute inset-y-0 left-0 rounded transition-[width] duration-500 ease-out motion-reduce:transition-none" style={{ width: `${Math.max(0.5, p * 100)}%`, background: color }} />
      </span>
      <span className="w-14 shrink-0 text-right font-mono tabular-nums">{pctText(p)}</span>
    </li>
  );
}
