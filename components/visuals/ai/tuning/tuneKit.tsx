"use client";
// Shared plumbing for the fine-tuning visuals (TuneTinyGPT, SFTBeforeAfter, PreferenceArena,
// DPOLogitGap, LowRankDelta). Not a visual itself: no `// @visual` line.
// - useTuning(): pretrained TinyGPT + the offline instruction-tuning adapters (lib/ml/loadTuning).
// - useTuningReport(): only the small JSON report, for first paint.
// - useTuneSession(): a live LoRA / DPO run in a Web Worker (tuner.worker.ts), main-thread fallback.
// - LineChart: a small labelled multi-series chart (SVG).
/* eslint-disable react-hooks/set-state-in-effect -- effects talk to the worker / loaders and store their answers */
import { useCallback, useEffect, useRef, useState } from "react";
import type { GPT } from "@/lib/ml/gpt";
import { loadTuning, loadTuningReport, type TuningBundle, type TuningReport } from "@/lib/ml/loadTuning";
import { flattenGPT } from "@/lib/ml/tuning";
import { TuneSession, type SessionConfig, type SessionSnap } from "@/lib/ml/tuneSession";
import { useReducedMotion } from "@/components/ui/Providers";
import type { TunerMsg } from "./tuner.worker";

export function useTuning(enabled = true): { bundle?: TuningBundle; error?: string } {
  const [s, setS] = useState<{ bundle?: TuningBundle; error?: string }>({});
  useEffect(() => {
    if (!enabled) return;
    let live = true;
    loadTuning().then(
      (bundle) => live && setS({ bundle }),
      (e: Error) => live && setS({ error: e.message }),
    );
    return () => {
      live = false;
    };
  }, [enabled]);
  return s;
}

export function useTuningReport(): TuningReport | null {
  const [r, setR] = useState<TuningReport | null>(null);
  useEffect(() => {
    let live = true;
    loadTuningReport().then(
      (x) => live && setR(x),
      () => {},
    );
    return () => {
      live = false;
    };
  }, []);
  return r;
}

export type TuneControl = {
  snap: SessionSnap | null;
  playing: boolean;
  threaded: boolean;
  toggle: () => void;
  step: (n?: number) => void;
  reset: () => void;
};

/** Live fine-tuning of `model` with `cfg` (re-initialised whenever either changes). */
export function useTuneSession(model: GPT | undefined, cfg: SessionConfig): TuneControl {
  const reduced = useReducedMotion();
  const [snap, setSnap] = useState<SessionSnap | null>(null);
  const [playing, setPlaying] = useState(false);
  const [threaded, setThreaded] = useState(false);
  const cfgKey = JSON.stringify(cfg);
  const st = useRef<{ w: Worker | null; local: TuneSession | null; timer: ReturnType<typeof setTimeout> | null; playing: boolean }>({ w: null, local: null, timer: null, playing: false });

  const stopLocal = () => {
    const s = st.current;
    s.playing = false;
    if (s.timer) clearTimeout(s.timer);
    s.timer = null;
  };

  const send = useCallback(
    (m: TunerMsg) => {
      const s = st.current;
      if (s.w) return s.w.postMessage(m);
      // main-thread fallback: same session, trained in small slices between frames
      if (m.cmd === "init") {
        stopLocal();
        s.local = new TuneSession(model as GPT, m.session);
        setSnap({ ...s.local.snap });
        setPlaying(false);
        return;
      }
      const e = s.local;
      if (!e) return;
      if (m.cmd === "play") {
        s.playing = true;
        setPlaying(true);
        const loop = () => {
          if (!s.playing) return;
          e.trainFor(12);
          setSnap({ ...e.snap });
          if (e.snap.done || e.snap.diverged) {
            stopLocal();
            setPlaying(false);
            return;
          }
          s.timer = setTimeout(loop, 16);
        };
        loop();
      } else if (m.cmd === "pause") {
        stopLocal();
        setPlaying(false);
      } else if (m.cmd === "step") {
        for (let i = 0; i < m.steps; i++) e.step();
        e.refresh();
        setSnap({ ...e.snap });
      } else if (m.cmd === "run") {
        while (!e.snap.done && !e.snap.diverged) e.step();
        setSnap({ ...e.snap });
      }
    },
    [model],
  );

  // one worker per visual
  useEffect(() => {
    const s = st.current;
    let w: Worker | null = null;
    try {
      w = new Worker(new URL("./tuner.worker.ts", import.meta.url));
      let last = 0;
      w.onmessage = (ev: MessageEvent<{ seq: number; snap: SessionSnap; playing: boolean }>) => {
        if (ev.data.seq < last) return;
        last = ev.data.seq;
        setSnap(ev.data.snap);
        setPlaying(ev.data.playing);
      };
      w.onerror = () => {
        w?.terminate();
        s.w = null;
        setThreaded(false);
      };
      s.w = w;
      setThreaded(true);
    } catch {
      s.w = null;
    }
    return () => {
      w?.terminate();
      s.w = null;
      stopLocal();
    };
  }, []);

  // (re)initialise on model / config change
  useEffect(() => {
    if (!model) return;
    stopLocal();
    setPlaying(false);
    send({ cmd: "init", config: model.config, flat: st.current.w ? flattenGPT(model) : new Float32Array(0), session: JSON.parse(cfgKey) });
  }, [model, cfgKey, send, threaded]);

  const toggle = useCallback(() => {
    if (playing) return send({ cmd: "pause" });
    send(reduced ? { cmd: "run" } : { cmd: "play" });
  }, [playing, reduced, send]);
  const step = useCallback((n = 10) => send({ cmd: "step", steps: n }), [send]);
  const reset = useCallback(() => {
    if (model) send({ cmd: "init", config: model.config, flat: st.current.w ? flattenGPT(model) : new Float32Array(0), session: JSON.parse(cfgKey) });
  }, [model, cfgKey, send]);
  return { snap, playing, threaded, toggle, step, reset };
}

export type Series = { values: [number, number][]; color: string; label: string; dashed?: boolean };

/**
 * Small line chart: x = training step, several series with a legend. `zero` draws a y = 0 line.
 * Pure SVG, scales with its container.
 */
export function LineChart({ series, xMax, yLabel, h = 120, zero, label, yMin, yMax }: { series: Series[]; xMax: number; yLabel: string; h?: number; zero?: boolean; label: string; yMin?: number; yMax?: number }) {
  const W = 320, H = h, L = 34, B = 18, T = 8;
  const ys = series.flatMap((s) => s.values.map((v) => v[1])).filter(Number.isFinite);
  let lo = yMin ?? Math.min(0, ...ys), hi = yMax ?? Math.max(1e-3, ...ys);
  if (hi - lo < 1e-6) hi = lo + 1;
  if (yMin === undefined && yMax === undefined) {
    const pad = (hi - lo) * 0.08;
    lo -= ys.some((v) => v < 0) ? pad : 0;
    hi += pad;
  }
  const X = (x: number) => L + (x / Math.max(1, xMax)) * (W - L - 6);
  const Y = (y: number) => T + (1 - (Math.min(hi, Math.max(lo, y)) - lo) / (hi - lo)) * (H - T - B);
  const fmtTick = (v: number) => (Math.abs(v) >= 10 ? v.toFixed(0) : v.toFixed(1)).replace("-", "−");
  return (
    <div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={label}>
        <path d={`M${L},${T}V${H - B}H${W - 6}`} fill="none" stroke="var(--line)" />
        {zero && lo < 0 && hi > 0 && <path d={`M${L},${Y(0)}H${W - 6}`} stroke="var(--muted)" strokeDasharray="2 3" />}
        <text x={L - 4} y={T + 8} textAnchor="end" fontSize={9} fill="var(--muted)">{fmtTick(hi)}</text>
        <text x={L - 4} y={H - B} textAnchor="end" fontSize={9} fill="var(--muted)">{fmtTick(lo)}</text>
        <text x={W - 6} y={H - 4} textAnchor="end" fontSize={9} fill="var(--muted)">step {xMax}</text>
        <text x={L} y={H - 4} fontSize={9} fill="var(--muted)">{yLabel}</text>
        {series.map((s) =>
          s.values.length ? (
            <path key={s.label} d={s.values.map(([x, y], i) => `${i ? "L" : "M"}${X(x).toFixed(1)},${Y(y).toFixed(1)}`).join("")} fill="none" stroke={s.color} strokeWidth={2} strokeDasharray={s.dashed ? "4 3" : undefined} strokeLinejoin="round" />
          ) : null,
        )}
      </svg>
      <div className="mt-1 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted">
        {series.map((s) => (
          <span key={s.label} className="inline-flex items-center gap-1.5">
            <svg width="16" height="6" aria-hidden="true">
              <path d="M0,3H16" stroke={s.color} strokeWidth={2} strokeDasharray={s.dashed ? "4 3" : undefined} />
            </svg>
            {s.label}
          </span>
        ))}
      </div>
    </div>
  );
}

/** Highlight occurrences of a word (e.g. "dot") inside a completion. */
export function Highlight({ text, word, color = "var(--accent)" }: { text: string; word?: string; color?: string }) {
  if (!word) return <>{text}</>;
  const parts = text.split(new RegExp(`(${word.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")})`, "g"));
  return (
    <>
      {parts.map((p, i) =>
        p === word ? (
          <mark key={i} className="rounded px-0.5 font-semibold" style={{ background: `color-mix(in srgb, ${color} 25%, transparent)`, color: "var(--ink)" }}>
            {p}
          </mark>
        ) : (
          <span key={i}>{p}</span>
        ),
      )}
    </>
  );
}

/** Number tile: big value, small label. */
export function Stat({ label, value, color }: { label: string; value: string; color?: string }) {
  return (
    <div className="min-w-0 rounded-lg border border-line bg-surface-2 px-3 py-2">
      <div className="font-mono text-lg tabular-nums" style={{ color }}>
        {value}
      </div>
      <div className="text-xs text-muted">{label}</div>
    </div>
  );
}
