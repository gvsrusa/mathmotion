"use client";
// Shared pieces for the adversarial visuals (not a visual itself): the discriminator heatmap canvas and SVG
// helpers for fakes, gradient arrows and the generator's "rubber sheet".
import { useEffect, useRef } from "react";
import { PX, PY, useThemeRGB, type RGB } from "../aiKit";

const mix = (a: RGB, b: RGB, t: number): RGB => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

/** n×n map in [0, 1] (top row first): above ½ tints green ("looks real"), below ½ tints pink ("looks fake"). */
export function DMap({ grid, n, strength = 0.55 }: { grid: Float32Array | null; n: number; strength?: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const rgb = useThemeRGB();
  useEffect(() => {
    const ctx = ref.current?.getContext("2d");
    if (!ctx) return;
    const img = ctx.createImageData(n, n);
    const bg = rgb["--surface"];
    for (let k = 0; k < n * n; k++) {
      const v = grid ? grid[k] : 0.5;
      const c = mix(bg, v >= 0.5 ? rgb["--link-2"] : rgb["--link-4"], Math.min(1, Math.abs(v - 0.5) * 2) * strength);
      img.data.set([c[0], c[1], c[2], 255], 4 * k);
    }
    ctx.putImageData(img, 0, 0);
  }, [grid, n, rgb, strength]);
  return <canvas ref={ref} width={n} height={n} aria-hidden className="absolute inset-0 h-full w-full rounded-lg" />;
}

/** The generator's image of a z-grid: `lines` polylines of `pts` points each. */
export function MeshPaths({ mesh, lines, pts, on }: { mesh: Float32Array; lines: number; pts: number; on?: boolean }) {
  const d: string[] = [];
  for (let l = 0; l < lines; l++) {
    let s = "";
    for (let p = 0; p < pts; p++) {
      const q = 2 * (l * pts + p);
      s += `${p ? "L" : "M"}${PX(mesh[q]).toFixed(1)} ${PY(mesh[q + 1]).toFixed(1)}`;
    }
    d.push(s);
  }
  return (
    <g aria-hidden fill="none" stroke="var(--accent)" strokeOpacity={on ? 0.75 : 0.35} strokeWidth={on ? 1.6 : 1}>
      {d.map((s, i) => (
        <path key={i} d={s} />
      ))}
    </g>
  );
}

/** Fake samples as orange dots, optionally with the generator's push arrows (every `every`-th sample). */
export function Fakes({ fake, arrows, showArrows, every = 2, r = 3.2, scale = 26, hot }: { fake: Float32Array; arrows?: Float32Array; showArrows?: boolean; every?: number; r?: number; scale?: number; hot?: boolean }) {
  const lines: string[] = [];
  if (showArrows && arrows)
    for (let i = 0; i < fake.length; i += 2 * every) {
      const gx = arrows[i];
      const gy = arrows[i + 1];
      const m = Math.hypot(gx, gy);
      if (m < 1e-9) continue;
      const len = scale * Math.tanh(m / 1.5) + 0.5;
      const x0 = PX(fake[i]);
      const y0 = PY(fake[i + 1]);
      const x1 = x0 + (gx / m) * len;
      const y1 = y0 - (gy / m) * len;
      const hx = (gx / m) * 4;
      const hy = (-gy / m) * 4;
      lines.push(`M${x0.toFixed(1)} ${y0.toFixed(1)}L${x1.toFixed(1)} ${y1.toFixed(1)}M${(x1 - hx - hy).toFixed(1)} ${(y1 - hy + hx).toFixed(1)}L${x1.toFixed(1)} ${y1.toFixed(1)}L${(x1 - hx + hy).toFixed(1)} ${(y1 - hy - hx).toFixed(1)}`);
    }
  const dots: React.ReactNode[] = [];
  for (let i = 0; i < fake.length; i += 2) dots.push(<circle key={i} cx={PX(fake[i])} cy={PY(fake[i + 1])} r={r} />);
  return (
    <g aria-hidden>
      {lines.length > 0 && <path d={lines.join("")} fill="none" stroke="var(--ink)" strokeOpacity={hot ? 0.95 : 0.6} strokeWidth={hot ? 1.8 : 1.1} strokeLinecap="round" />}
      <g fill="var(--accent)" stroke="var(--surface)" strokeWidth={0.8}>
        {dots}
      </g>
    </g>
  );
}

/** Real samples as small green dots. */
export function Reals({ real, r = 2.4, opacity = 0.9 }: { real: Float32Array; r?: number; opacity?: number }) {
  const dots: React.ReactNode[] = [];
  for (let i = 0; i < real.length; i += 2) dots.push(<circle key={i} cx={PX(real[i])} cy={PY(real[i + 1])} r={r} />);
  return (
    <g aria-hidden fill="var(--link-2)" fillOpacity={opacity}>
      {dots}
    </g>
  );
}

/** Small labelled meter bar (value in [0, 1]). */
export function Meter({ label, value, color, text }: { label: string; value: number; color: string; text: string }) {
  return (
    <div className="text-xs">
      <div className="flex justify-between gap-2">
        <span style={{ color }}>{label}</span>
        <span className="font-mono tabular-nums">{text}</span>
      </div>
      <div className="mt-1 h-2 rounded" style={{ background: "color-mix(in srgb, var(--ink) 14%, transparent)" }}>
        <div className="h-2 rounded" style={{ width: `${Math.max(0, Math.min(1, value)) * 100}%`, background: color }} />
      </div>
    </div>
  );
}
