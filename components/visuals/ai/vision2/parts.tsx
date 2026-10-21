"use client";
// Shared pieces for the k-vis2 vision visuals (not a visual itself: no `// @visual` line).
// - useModel: fetch + decode a float16 weight file from public/ml (cached per page, works offline via the SW precache)
// - PixelImage: a Float32Array image painted on a tiny canvas and upscaled crisply (gray, diverging or label colours)
// - ProbBars: class-probability bars; SHAPE_VARS / shapeColor: one colour per shape class
import { useEffect, useRef, useState } from "react";
import { decodeHalf, viewParams, CLASSES, type Layout, type Params } from "@/lib/ml/vision2";
import { useThemeRGB, type RGB } from "../aiKit";
import { fmt } from "../../shared";

/** ring blue, square orange, triangle green, plus pink, nothing grey (link slots 1, 5, 2, 4, –). */
export const SHAPE_VARS = ["--link-1", "--accent", "--link-2", "--link-4", "--muted"] as const;
export const shapeColor = (k: number) => `var(${SHAPE_VARS[Math.max(0, Math.min(4, k))]})`;
export const SHAPE_ICON = ["◯", "□", "△", "+", "·"];
export const className = (k: number) => CLASSES[k] ?? "?";

const cache = new Map<string, Promise<Params>>();
export function loadModel(name: string, layout: Layout): Promise<Params> {
  let p = cache.get(name);
  if (!p) {
    p = fetch(`/ml/${name}.bin`)
      .then((r) => {
        if (!r.ok) throw new Error(`could not load ${name}`);
        return r.arrayBuffer();
      })
      .then((b) => viewParams(layout, decodeHalf(new Uint8Array(b))));
    p.catch(() => cache.delete(name));
    cache.set(name, p);
  }
  return p;
}
/** The decoded model, or null while loading. */
export function useModel(name: string, layout: Layout): Params | null {
  const [m, setM] = useState<{ name: string; p: Params } | null>(null);
  useEffect(() => {
    let live = true;
    loadModel(name, layout).then((p) => live && setM({ name, p }), () => {});
    return () => {
      live = false;
    };
  }, [name, layout]);
  return m && m.name === name ? m.p : null;
}

export type PixelMode = "gray" | "diverge";
/**
 * PixelImage: paints `img` (W×H, row-major). gray: 0 = surface, 1 = ink. diverge: negative → blue (link-1), positive →
 * accent orange, scaled by `scale`. labels (optional): colour each labelled pixel by its class (label k → shape k−1),
 * blended with alpha `labelAlpha`. `tint` (optional, per pixel 0–1) mixes the accent colour in (masked patches).
 */
export function PixelImage({
  img, W, H, mode = "gray", scale = 1, labels, labelAlpha = 0.85, tint, label, className = "", style,
}: {
  img: ArrayLike<number> | null; W: number; H: number; mode?: PixelMode; scale?: number; labels?: ArrayLike<number> | null; labelAlpha?: number;
  tint?: ArrayLike<number> | null; label: string; className?: string; style?: React.CSSProperties;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const rgb = useThemeRGB();
  useEffect(() => {
    const c = ref.current;
    const ctx = c?.getContext("2d");
    if (!c || !ctx) return;
    const data = ctx.createImageData(W, H);
    const bg = rgb["--surface"], ink = rgb["--ink"], neg = rgb["--link-1"], pos = rgb["--accent"];
    const lab: RGB[] = SHAPE_VARS.map((v) => rgb[v]);
    for (let i = 0; i < W * H; i++) {
      const v = img ? img[i] : 0;
      let col: RGB;
      if (mode === "diverge") {
        const t = Math.max(-1, Math.min(1, v / (scale || 1)));
        const a = t < 0 ? neg : pos, s = Math.abs(t);
        col = [bg[0] + (a[0] - bg[0]) * s, bg[1] + (a[1] - bg[1]) * s, bg[2] + (a[2] - bg[2]) * s];
      } else {
        const s = Math.max(0, Math.min(1, v));
        col = [bg[0] + (ink[0] - bg[0]) * s, bg[1] + (ink[1] - bg[1]) * s, bg[2] + (ink[2] - bg[2]) * s];
      }
      if (tint && tint[i] > 0) {
        const s = tint[i] * 0.45;
        col = [col[0] + (pos[0] - col[0]) * s, col[1] + (pos[1] - col[1]) * s, col[2] + (pos[2] - col[2]) * s];
      }
      if (labels && labels[i] > 0) {
        const a = lab[Math.min(4, labels[i] - 1)];
        col = [col[0] + (a[0] - col[0]) * labelAlpha, col[1] + (a[1] - col[1]) * labelAlpha, col[2] + (a[2] - col[2]) * labelAlpha];
      }
      data.data[4 * i] = col[0];
      data.data[4 * i + 1] = col[1];
      data.data[4 * i + 2] = col[2];
      data.data[4 * i + 3] = 255;
    }
    ctx.putImageData(data, 0, 0);
  }, [img, W, H, mode, scale, labels, labelAlpha, tint, rgb]);
  return (
    <canvas
      ref={ref}
      width={W}
      height={H}
      role="img"
      aria-label={label}
      className={`block w-full rounded-md border border-line ${className}`}
      style={{ imageRendering: "pixelated", aspectRatio: `${W} / ${H}`, ...style }}
    />
  );
}

/** Horizontal probability bars for the 5 classes; `highlight` outlines one class. */
export function ProbBars({ probs, highlight = -1, compact = false }: { probs: ArrayLike<number> | null; highlight?: number; compact?: boolean }) {
  const n = 5;
  return (
    <ul className="m-0 grid list-none gap-1 p-0 font-mono text-xs tabular-nums" aria-label="Model's guess">
      {Array.from({ length: n }, (_, k) => {
        const p = probs ? probs[k] : 0;
        return (
          <li key={k} className="flex items-center gap-2">
            <span className={`w-20 shrink-0 whitespace-nowrap ${k === highlight ? "font-bold text-ink" : "text-muted"}`}>
              <span aria-hidden style={{ color: shapeColor(k) }}>{SHAPE_ICON[k]}</span> {className(k)}
            </span>
            <span className={`relative ${compact ? "h-2.5" : "h-3.5"} flex-1 overflow-hidden rounded-sm bg-line/40`}>
              <span className="absolute inset-y-0 left-0 rounded-sm" style={{ width: `${(p * 100).toFixed(1)}%`, background: shapeColor(k) }} />
            </span>
            <span className="w-10 shrink-0 text-right">{probs ? `${fmt(p * 100, 0)}%` : "—"}</span>
          </li>
        );
      })}
    </ul>
  );
}

export function Loading({ what = "the model" }: { what?: string }) {
  return <p className="py-8 text-center text-sm text-muted">Loading {what}…</p>;
}
