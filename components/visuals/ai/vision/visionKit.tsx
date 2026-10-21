"use client";
// Shared pieces for the L13 vision visuals (not a visual: no `// @visual` line).
// - MapCanvas: one activation map / grey image painted on a tiny canvas, CSS-upscaled with crisp pixels
// - DrawPad: a touch/mouse drawing surface that reports strokes (normalised 0–1 coordinates, y down)
import { useEffect, useRef } from "react";
import { useThemeRGB, type RGB, type ThemeRGB } from "@/components/visuals/chaos/fractalCanvas";
import type { Stroke } from "@/lib/ml/sketches";

const mixc = (a: RGB, b: RGB, t: number): RGB => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

export type MapMode = "ink" | "signed";
/**
 * Paint values into RGBA. "ink": 0 = surface, 1 = ink (pictures). "signed": positive → accent orange, negative → blue
 * (link-1), scaled by `scale` (|v| ≥ scale is full colour).
 */
export function paintMap(px: Uint8ClampedArray, v: ArrayLike<number>, mode: MapMode, rgb: ThemeRGB, scale = 1) {
  const bg = rgb["--surface"];
  for (let k = 0; k < v.length; k++) {
    const t = Number.isFinite(v[k]) ? v[k] / (scale || 1) : 0;
    const c = mode === "ink" ? mixc(bg, rgb["--ink"], Math.max(0, Math.min(1, t))) : t >= 0 ? mixc(bg, rgb["--accent"], Math.min(1, t)) : mixc(bg, rgb["--link-1"], Math.min(1, -t));
    px[4 * k] = c[0];
    px[4 * k + 1] = c[1];
    px[4 * k + 2] = c[2];
    px[4 * k + 3] = 255;
  }
}

/** An n×m (default square) value grid on a canvas. Decorative: give the surrounding control its accessible name. */
export function MapCanvas({ v, n, m = n, mode = "signed", scale = 1, className, style }: { v: ArrayLike<number> | null; n: number; m?: number; mode?: MapMode; scale?: number; className?: string; style?: React.CSSProperties }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const rgb = useThemeRGB();
  useEffect(() => {
    const cv = ref.current;
    const ctx = cv?.getContext("2d");
    if (!cv || !ctx) return;
    const img = ctx.createImageData(n, m);
    paintMap(img.data, v ?? new Float32Array(n * m), mode, rgb, scale);
    ctx.putImageData(img, 0, 0);
  }, [v, n, m, mode, scale, rgb]);
  return <canvas ref={ref} width={n} height={m} aria-hidden className={className} style={{ imageRendering: "pixelated", ...style }} />;
}

/**
 * Square drawing surface. Pointer (mouse, pen, touch) draws strokes; `onChange` gets all strokes after every point.
 * Coordinates are 0–1 (y down). Keyboard users get preset buttons from the parent instead.
 */
export function DrawPad({ strokes, onChange, label, className }: { strokes: Stroke[]; onChange: (s: Stroke[], done: boolean) => void; label: string; className?: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const live = useRef<Stroke[] | null>(null);
  const rgb = useThemeRGB();
  useEffect(() => {
    const cv = ref.current;
    const ctx = cv?.getContext("2d");
    if (!cv || !ctx) return;
    const S = cv.width;
    ctx.fillStyle = `rgb(${rgb["--surface"].join(",")})`;
    ctx.fillRect(0, 0, S, S);
    ctx.strokeStyle = `rgba(${rgb["--muted"].join(",")},0.25)`;
    ctx.lineWidth = 1;
    for (let i = 1; i < 4; i++) {
      ctx.beginPath();
      ctx.moveTo((i * S) / 4, 0);
      ctx.lineTo((i * S) / 4, S);
      ctx.moveTo(0, (i * S) / 4);
      ctx.lineTo(S, (i * S) / 4);
      ctx.stroke();
    }
    ctx.strokeStyle = `rgb(${rgb["--ink"].join(",")})`;
    ctx.fillStyle = ctx.strokeStyle;
    ctx.lineWidth = S * 0.035;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    for (const s of strokes) {
      if (!s.length) continue;
      ctx.beginPath();
      ctx.moveTo(s[0][0] * S, s[0][1] * S);
      if (s.length === 1) ctx.lineTo(s[0][0] * S + 0.1, s[0][1] * S);
      for (const p of s.slice(1)) ctx.lineTo(p[0] * S, p[1] * S);
      ctx.stroke();
    }
  }, [strokes, rgb]);
  const at = (e: React.PointerEvent<HTMLCanvasElement>): [number, number] => {
    const r = e.currentTarget.getBoundingClientRect();
    return [Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)), Math.max(0, Math.min(1, (e.clientY - r.top) / r.height))];
  };
  return (
    <canvas
      ref={ref}
      width={360}
      height={360}
      role="img"
      aria-label={label}
      className={`aspect-square w-full cursor-crosshair touch-none rounded-xl border border-line ${className ?? ""}`}
      onPointerDown={(e) => {
        e.preventDefault();
        e.currentTarget.setPointerCapture(e.pointerId);
        live.current = [...strokes, [at(e)]];
        onChange(live.current, false);
      }}
      onPointerMove={(e) => {
        if (!live.current) return;
        const s = live.current;
        const last = s[s.length - 1];
        const p = at(e);
        const q = last[last.length - 1];
        if (Math.hypot(p[0] - q[0], p[1] - q[1]) < 0.006) return;
        live.current = [...s.slice(0, -1), [...last, p]];
        onChange(live.current, false);
      }}
      onPointerUp={() => {
        if (live.current) onChange(live.current, true);
        live.current = null;
      }}
      onPointerCancel={() => {
        if (live.current) onChange(live.current, true);
        live.current = null;
      }}
    />
  );
}

/** Fit code-made strokes (any coordinates) into the 0–1 pad with a margin, keeping the aspect ratio. */
export function fitStrokes(strokes: Stroke[], margin = 0.15): Stroke[] {
  const xs = strokes.flat().map((p) => p[0]);
  const ys = strokes.flat().map((p) => p[1]);
  const x0 = Math.min(...xs);
  const y0 = Math.min(...ys);
  const span = Math.max(Math.max(...xs) - x0, Math.max(...ys) - y0) || 1;
  const sc = (1 - 2 * margin) / span;
  const ox = 0.5 - ((x0 + Math.max(...xs)) / 2 - x0) * sc;
  const oy = 0.5 - ((y0 + Math.max(...ys)) / 2 - y0) * sc;
  return strokes.map((s) => s.map(([x, y]) => [ox + (x - x0) * sc, oy + (y - y0) * sc] as [number, number]));
}
