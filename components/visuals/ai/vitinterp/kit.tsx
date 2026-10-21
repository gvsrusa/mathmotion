"use client";
// Shared pieces for the vision-transformer / CLIP / multimodal / interpretability visuals
// (not a visual itself: no @visual line). Pixel pictures come from lib/ml/interp.ts.
import { useEffect, useRef, useState } from "react";
import { useRaf } from "../../shared";

/** Theme colour from a CSS variable (canvas cannot use var()). */
export function cssVar(el: Element | null, name: string, fallback: string) {
  if (!el) return fallback;
  return getComputedStyle(el).getPropertyValue(name).trim() || fallback;
}

/**
 * A size×size RGB picture drawn as crisp pixel art. Optional patch grid, per-patch glow
 * (attention weights 0…1: unattended patches dim, attended ones get an accent frame) and a
 * selected patch. Pointer painting via onPaint(px, py) in image pixels.
 */
export function PixelCanvas({
  img, size = 24, width, grid, glow, sel, onPaint, onPick, label, className,
}: {
  img: ArrayLike<number>;
  size?: number;
  width: number;
  grid?: number;
  glow?: ArrayLike<number> | null;
  sel?: number | null;
  onPaint?: (x: number, y: number) => void;
  onPick?: (patch: number) => void;
  label: string;
  className?: string;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const down = useRef(false);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const dpr = typeof window !== "undefined" ? Math.min(2, window.devicePixelRatio || 1) : 1;
    c.width = Math.round(width * dpr);
    c.height = Math.round(width * dpr);
    const g = c.getContext("2d");
    if (!g) return;
    const off = document.createElement("canvas");
    off.width = size; off.height = size;
    const og = off.getContext("2d")!;
    const id = og.createImageData(size, size);
    for (let i = 0; i < size * size; i++) {
      id.data[4 * i] = Math.round(img[3 * i] * 255);
      id.data[4 * i + 1] = Math.round(img[3 * i + 1] * 255);
      id.data[4 * i + 2] = Math.round(img[3 * i + 2] * 255);
      id.data[4 * i + 3] = 255;
    }
    og.putImageData(id, 0, 0);
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.imageSmoothingEnabled = false;
    g.drawImage(off, 0, 0, width, width);
    if (grid && grid < size) {
      const n = size / grid, cell = width / n;
      if (glow) {
        let mx = 0;
        for (let i = 0; i < glow.length; i++) mx = Math.max(mx, glow[i]);
        for (let i = 0; i < n * n; i++) {
          const w = mx > 0 ? glow[i] / mx : 0;
          g.fillStyle = `rgba(0,0,0,${(0.72 * (1 - w)).toFixed(3)})`;
          g.fillRect((i % n) * cell, Math.floor(i / n) * cell, cell, cell);
        }
        const acc = cssVar(c, "--accent", "#ff7a00");
        for (let i = 0; i < n * n; i++) {
          const w = mx > 0 ? glow[i] / mx : 0;
          if (w < 0.35) continue;
          g.strokeStyle = acc;
          g.globalAlpha = Math.min(1, w);
          g.lineWidth = 2;
          g.strokeRect((i % n) * cell + 1.5, Math.floor(i / n) * cell + 1.5, cell - 3, cell - 3);
          g.globalAlpha = 1;
        }
      }
      g.strokeStyle = "rgba(255,255,255,0.28)";
      g.lineWidth = 1;
      for (let k = 1; k < n; k++) {
        g.beginPath();
        g.moveTo(Math.round(k * cell) + 0.5, 0); g.lineTo(Math.round(k * cell) + 0.5, width);
        g.moveTo(0, Math.round(k * cell) + 0.5); g.lineTo(width, Math.round(k * cell) + 0.5);
        g.stroke();
      }
      if (sel != null && sel >= 0) {
        g.strokeStyle = cssVar(c, "--link-1", "#56b4e9");
        g.lineWidth = 3;
        g.strokeRect((sel % n) * cell + 1.5, Math.floor(sel / n) * cell + 1.5, cell - 3, cell - 3);
      }
    }
  }, [img, size, width, grid, glow, sel]);

  const at = (e: React.PointerEvent) => {
    const r = ref.current!.getBoundingClientRect();
    const x = Math.floor(((e.clientX - r.left) / r.width) * size), y = Math.floor(((e.clientY - r.top) / r.height) * size);
    return [Math.max(0, Math.min(size - 1, x)), Math.max(0, Math.min(size - 1, y))] as const;
  };
  const handle = (e: React.PointerEvent) => {
    const [x, y] = at(e);
    if (onPaint) onPaint(x, y);
    else if (onPick && grid) onPick(Math.floor(y / grid) * (size / grid) + Math.floor(x / grid));
  };
  return (
    <canvas
      ref={ref}
      role="img"
      aria-label={label}
      className={`block rounded-lg ${onPaint ? "cursor-crosshair touch-none" : onPick ? "cursor-pointer" : ""} ${className ?? ""}`}
      style={{ width, height: width }}
      onPointerDown={(e) => {
        if (!onPaint && !onPick) return;
        down.current = true;
        (e.target as HTMLCanvasElement).setPointerCapture?.(e.pointerId);
        handle(e);
      }}
      onPointerMove={(e) => down.current && onPaint && handle(e)}
      onPointerUp={() => (down.current = false)}
      onPointerCancel={() => (down.current = false)}
    />
  );
}

/** Tiny picture of one patch (p×p RGB values). */
export function PatchThumb({ v, p, px = 22, label }: { v: ArrayLike<number>; p: number; px?: number; label?: string }) {
  return <PixelCanvas img={v} size={p} width={px} label={label ?? "patch"} className="rounded-sm" />;
}

/** Horizontal probability bars. */
export function ProbBars({ items, max = 1, highlight, color = "var(--accent)" }: { items: { label: string; p: number; ok?: boolean }[]; max?: number; highlight?: number; color?: string }) {
  return (
    <ul className="flex flex-col gap-1">
      {items.map((it, i) => (
        <li key={it.label} className="flex items-center gap-2 text-xs">
          <span className={`w-14 shrink-0 truncate text-right ${i === highlight ? "text-ink" : "text-muted"}`}>{it.label}</span>
          <span className="relative h-3 flex-1 overflow-hidden rounded-sm border border-line">
            <span className="absolute inset-y-0 left-0" style={{ width: `${Math.max(0, Math.min(1, it.p / max)) * 100}%`, background: it.ok === false ? "var(--bad)" : color, opacity: i === highlight ? 1 : 0.6 }} />
          </span>
          <span className="w-9 shrink-0 text-right font-mono tabular-nums">{Math.round(it.p * 100)}%</span>
        </li>
      ))}
    </ul>
  );
}

/**
 * Run `step` repeatedly inside each animation frame for about `budget` ms while `running`;
 * calls `paint` once per frame afterwards. Stops by itself under reduced motion (useRaf).
 */
export function useBudgetLoop(running: boolean, step: () => boolean | void, paint: () => void, budget = 7) {
  useRaf(running, () => {
    const t0 = performance.now();
    do {
      if (step() === false) break;
    } while (performance.now() - t0 < budget);
    paint();
  });
}

/** Small labelled number. */
export function Stat({ label, value, color }: { label: string; value: string; color?: string }) {
  return (
    <div className="flex min-w-0 flex-col rounded-lg border border-line px-2 py-1">
      <span className="text-[11px] leading-tight text-muted">{label}</span>
      <span className="font-mono text-sm tabular-nums" style={{ color }}>{value}</span>
    </div>
  );
}

/** Row of cells for a vector (diverging: + accent, − blue), as divs. */
export function VecStrip({ v, cell = 7, max, label, tint }: { v: ArrayLike<number>; cell?: number; max?: number; label: string; tint?: string }) {
  let m = max ?? 0;
  if (!max) for (let i = 0; i < v.length; i++) m = Math.max(m, Math.abs(v[i]));
  m = m || 1;
  const cells = [];
  for (let i = 0; i < v.length; i++) {
    const t = Math.min(1, Math.abs(v[i]) / m);
    const pct = Math.round(10 + 80 * Math.sqrt(t));
    cells.push(<span key={i} style={{ width: cell, height: cell, background: `color-mix(in srgb, ${tint ?? (v[i] >= 0 ? "var(--accent)" : "var(--link-1)")} ${pct}%, var(--surface))` }} />);
  }
  return (
    <span role="img" aria-label={label} className="inline-flex flex-wrap gap-px">
      {cells}
    </span>
  );
}

/** True while the element is on (or near) the screen; used to pause training off screen. */
export function useInView<T extends Element>() {
  const ref = useRef<T>(null);
  const [inView, setInView] = useState(true);
  useEffect(() => {
    const el = ref.current;
    if (!el || typeof IntersectionObserver === "undefined") return;
    const io = new IntersectionObserver((es) => setInView(es.some((e) => e.isIntersecting)), { rootMargin: "200px" });
    io.observe(el);
    return () => io.disconnect();
  }, []);
  return [ref, inView] as const;
}
