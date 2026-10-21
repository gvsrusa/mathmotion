"use client";
// Shared helpers for the L14 llm-core visuals (LLMJourney, PerplexityStream, BeamSearchTree,
// ChinchillaFrontier, PrefillDecodeTimeline, MoERouter). Not a visual: no `// @visual` line.
import { useEffect, useRef } from "react";
import { useThemeRGB, type RGB } from "../../chaos/fractalCanvas";

/** 1234567 → "1.23 M"; SI-style with a space. */
export function fmtSI(v: number, digits = 3): string {
  if (!Number.isFinite(v)) return "∞";
  const a = Math.abs(v);
  const units: [number, string][] = [[1e24, "Y"], [1e21, "Z"], [1e18, "E"], [1e15, "P"], [1e12, "T"], [1e9, "B"], [1e6, "M"], [1e3, "k"]];
  for (const [u, s] of units) if (a >= u) return `${Number((v / u).toPrecision(digits))} ${s}`;
  return String(Number(v.toPrecision(digits)));
}

/** Bytes → "512 KiB", "2 GiB". */
export function fmtBytes(b: number): string {
  const u = ["B", "KiB", "MiB", "GiB", "TiB"];
  let i = 0;
  while (b >= 1024 && i < u.length - 1) {
    b /= 1024;
    i++;
  }
  return `${b >= 100 || i === 0 ? Math.round(b) : b.toPrecision(3).replace(/\.?0+$/, "")} ${u[i]}`;
}

/** Seconds → "12 ms", "1.4 s". */
export function fmtTime(s: number): string {
  if (s < 1e-3) return `${(s * 1e6).toPrecision(3).replace(/\.?0+$/, "")} µs`;
  if (s < 1) return `${(s * 1e3).toPrecision(3).replace(/\.?0+$/, "")} ms`;
  return `${s.toPrecision(3).replace(/\.?0+$/, "")} s`;
}

/** 1e23 → "10²³" (for log axes). */
export function pow10(e: number): string {
  const sup = "⁰¹²³⁴⁵⁶⁷⁸⁹";
  const s = String(Math.round(e));
  return "10" + [...s].map((c) => (c === "-" ? "⁻" : sup[+c])).join("");
}

const mix = (a: RGB, b: RGB, t: number) => a.map((x, i) => Math.round(x + (b[i] - x) * t));

/**
 * A matrix painted on a canvas (one cell per entry), diverging colours like gptKit's divFill:
 * positive → accent, negative → link-1. Optional highlighted row/column outline. Canvas keeps the
 * SVG node budget low for big tables (33 × 64 embedding table, 64 × 64 position table …).
 */
export function HeatCanvas({
  rows,
  scale,
  cell = 4,
  highlightRow,
  highlightCol,
  label,
  positive,
  className,
}: {
  rows: ArrayLike<number>[];
  scale?: number;
  cell?: number;
  highlightRow?: number;
  highlightCol?: number;
  label: string;
  /** Use a one-sided accent ramp (values ≥ 0, e.g. probabilities). */
  positive?: boolean;
  className?: string;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const th = useThemeRGB();
  const R = rows.length, C = rows[0]?.length ?? 0;
  useEffect(() => {
    const c = ref.current;
    if (!c || !R || !C) return;
    c.width = C * cell;
    c.height = R * cell;
    const g = c.getContext("2d");
    if (!g) return;
    let s = scale ?? 0;
    if (!s) for (const r of rows) for (let j = 0; j < C; j++) s = Math.max(s, Math.abs(r[j]));
    s ||= 1;
    const img = g.createImageData(C * cell, R * cell);
    const sur = th["--surface"], acc = th["--accent"], neg = th["--link-1"];
    for (let i = 0; i < R; i++)
      for (let j = 0; j < C; j++) {
        const v = rows[i][j];
        const t = Math.min(1, Math.abs(v) / s);
        const col = mix(sur, v >= 0 || positive ? acc : neg, positive ? t : 0.08 + 0.82 * Math.sqrt(t));
        for (let y = 0; y < cell; y++)
          for (let x = 0; x < cell; x++) {
            const o = ((i * cell + y) * C * cell + j * cell + x) * 4;
            img.data[o] = col[0];
            img.data[o + 1] = col[1];
            img.data[o + 2] = col[2];
            img.data[o + 3] = 255;
          }
      }
    g.putImageData(img, 0, 0);
    g.lineWidth = Math.max(1, cell / 3);
    g.strokeStyle = `rgb(${th["--ink"].join(",")})`;
    if (highlightRow !== undefined && highlightRow >= 0) g.strokeRect(0.5, highlightRow * cell + 0.5, C * cell - 1, cell - 1);
    if (highlightCol !== undefined && highlightCol >= 0) g.strokeRect(highlightCol * cell + 0.5, 0.5, cell - 1, R * cell - 1);
  }, [rows, R, C, cell, scale, highlightRow, highlightCol, th, positive]);
  return <canvas ref={ref} role="img" aria-label={label} className={className ?? "max-w-full rounded border border-line"} style={{ imageRendering: "pixelated", width: "100%", height: "auto" }} />;
}

/** Horizontal meter with a log scale between lo and hi; marks are labelled ticks. */
export function LogMeter({ value, lo, hi, marks = [], color = "var(--accent)", label, format }: { value: number; lo: number; hi: number; marks?: { v: number; label: string }[]; color?: string; label: string; format: (v: number) => string }) {
  const t = (v: number) => Math.max(0, Math.min(1, Math.log(v / lo) / Math.log(hi / lo)));
  return (
    <div className="w-full" role="meter" aria-label={label} aria-valuenow={Number(value.toPrecision(4))} aria-valuemin={lo} aria-valuemax={hi} aria-valuetext={format(value)}>
      <div className="relative h-4 rounded-full bg-surface-2">
        <div className="absolute inset-y-0 left-0 rounded-full transition-[width] duration-200 motion-reduce:transition-none" style={{ width: `${t(value) * 100}%`, background: color }} />
        {marks.map((m) => (
          <div key={m.label} className="absolute -top-1 h-6 w-px bg-ink" style={{ left: `${t(m.v) * 100}%` }} aria-hidden />
        ))}
      </div>
      <div className="relative mt-1 h-4 text-[10px] text-muted" aria-hidden>
        {marks.map((m) => (
          <span key={m.label} className="absolute -translate-x-1/2 whitespace-nowrap" style={{ left: `${Math.min(92, Math.max(8, t(m.v) * 100))}%` }}>
            {m.label}
          </span>
        ))}
      </div>
    </div>
  );
}

/** Short note marking where a live comparison with a full-size model will appear later. */
export function BigModelNote({ children }: { children: React.ReactNode }) {
  return (
    <p className="mt-3 rounded-lg border border-dashed border-line px-3 py-2 text-xs text-muted">
      <span className="mr-1 font-mono text-accent">later ·</span>
      {children}
    </p>
  );
}
