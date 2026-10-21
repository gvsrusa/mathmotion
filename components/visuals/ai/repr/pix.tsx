"use client";
// Shared pieces for the k-repr visuals (not a visual: no `// @visual` line).
// - PixelSheet: many small grayscale images (values in [0, 1]) painted into ONE canvas, scaled crisply by CSS.
// - toneRGB: map a value to the theme (surface → colour) for canvas pixels.
import { useEffect, useRef } from "react";
import { useThemeRGB, type RGB, type ThemeRGB } from "../aiKit";

export type ToneVar = "--ink" | "--accent" | "--link-1" | "--link-2" | "--link-3" | "--link-4";

export const toneRGB = (rgb: ThemeRGB, tone: ToneVar, v: number): RGB => {
  const bg = rgb["--surface"];
  const c = rgb[tone];
  const t = Math.max(0, Math.min(1, v));
  return [bg[0] + (c[0] - bg[0]) * t, bg[1] + (c[1] - bg[1]) * t, bg[2] + (c[2] - bg[2]) * t];
};

/** Diverging tone for signed values (eigen-images): negative blue, positive orange. */
const signedRGB = (rgb: ThemeRGB, v: number): RGB => (v >= 0 ? toneRGB(rgb, "--accent", v) : toneRGB(rgb, "--link-1", -v));

/**
 * `count` images of n×n pixels laid out in `cols` columns with `gap` pixels between them (one canvas).
 * data: concatenated images (row-major, top row first). signed: values in [−1, 1] on a diverging scale.
 * tones: optional per-image colour; highlight: index drawn with an accent frame.
 */
export function PixelSheet({
  data, n, count, cols, gap = 1, tone = "--ink", tones, signed = false, highlight = -1, className, label,
}: {
  data: ArrayLike<number> | null;
  n: number;
  count: number;
  cols: number;
  gap?: number;
  tone?: ToneVar;
  tones?: ToneVar[];
  signed?: boolean;
  highlight?: number;
  className?: string;
  label?: string;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const rgb = useThemeRGB();
  const rows = Math.max(1, Math.ceil(count / cols));
  const W = cols * n + (cols + 1) * gap;
  const H = rows * n + (rows + 1) * gap;
  useEffect(() => {
    const cv = ref.current;
    const ctx = cv?.getContext("2d");
    if (!cv || !ctx) return;
    const img = ctx.createImageData(W, H);
    const line = rgb["--muted"];
    const acc = rgb["--accent"];
    for (let k = 0; k < W * H; k++) {
      img.data[4 * k] = line[0] * 0.35 + rgb["--surface"][0] * 0.65;
      img.data[4 * k + 1] = line[1] * 0.35 + rgb["--surface"][1] * 0.65;
      img.data[4 * k + 2] = line[2] * 0.35 + rgb["--surface"][2] * 0.65;
      img.data[4 * k + 3] = 255;
    }
    for (let q = 0; q < count; q++) {
      const ox = gap + (q % cols) * (n + gap);
      const oy = gap + Math.floor(q / cols) * (n + gap);
      if (q === highlight)
        for (let t = -1; t <= n; t++)
          for (const [x, y] of [[ox + t, oy - 1], [ox + t, oy + n], [ox - 1, oy + t], [ox + n, oy + t]]) {
            if (x < 0 || y < 0 || x >= W || y >= H) continue;
            const k = y * W + x;
            img.data[4 * k] = acc[0]; img.data[4 * k + 1] = acc[1]; img.data[4 * k + 2] = acc[2];
          }
      for (let j = 0; j < n; j++)
        for (let i = 0; i < n; i++) {
          const v = data ? data[q * n * n + j * n + i] ?? 0 : 0;
          const c = signed ? signedRGB(rgb, v) : toneRGB(rgb, tones?.[q] ?? tone, v);
          const k = (oy + j) * W + ox + i;
          img.data[4 * k] = c[0]; img.data[4 * k + 1] = c[1]; img.data[4 * k + 2] = c[2];
        }
    }
    ctx.putImageData(img, 0, 0);
  }, [data, n, count, cols, gap, tone, tones, signed, highlight, rgb, W, H]);
  return (
    <canvas
      ref={ref}
      width={W}
      height={H}
      role={label ? "img" : undefined}
      aria-label={label}
      aria-hidden={label ? undefined : true}
      className={className}
      style={{ imageRendering: "pixelated", aspectRatio: `${W} / ${H}` }}
    />
  );
}

/** A small labelled readout tile. */
export function Stat({ label, value, color, ...rest }: { label: string; value: string; color?: string } & React.HTMLAttributes<HTMLDivElement>) {
  return (
    <div className="rounded-lg border border-line px-2 py-1" {...rest}>
      <div className="text-[11px] leading-tight text-muted">{label}</div>
      <div className="font-mono text-sm tabular-nums" style={{ color }}>{value}</div>
    </div>
  );
}
