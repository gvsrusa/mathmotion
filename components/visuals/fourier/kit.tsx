"use client";
// Small helpers shared by the Fourier & PDE visuals (not a visual itself: no @visual line).
import { useEffect, useState } from "react";

/** SVG path "M x,y L ..." from points already in pixel units. */
export function polyD(pts: ArrayLike<readonly [number, number]> | readonly (readonly [number, number])[], close = false) {
  let d = "";
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i];
    if (!Number.isFinite(p[0]) || !Number.isFinite(p[1])) continue;
    d += `${d ? "L" : "M"}${p[0].toFixed(1)},${p[1].toFixed(1)}`;
  }
  return close && d ? d + "Z" : d;
}

/** Pointer position inside an SVG in viewBox units. */
export function svgXY(svg: SVGSVGElement, e: { clientX: number; clientY: number }): [number, number] {
  const r = svg.getBoundingClientRect();
  const vb = svg.viewBox.baseVal;
  return [((e.clientX - r.left) / r.width) * vb.width + vb.x, ((e.clientY - r.top) / r.height) * vb.height + vb.y];
}

/**
 * viewBox units per CSS pixel for a rendered SVG (1 until measured), so labels can keep a minimum
 * on-screen size: fontSize={Math.max(base, 12 * k)}.
 */
export function useSvgUnits(ref: React.RefObject<SVGSVGElement | null>) {
  const [k, setK] = useState(1);
  useEffect(() => {
    const el = ref.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const measure = () => {
      const m = el.getScreenCTM();
      if (m && m.a > 0) setK(1 / m.a);
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, [ref]);
  return k;
}

/** Toggle-button group (radio-like) built from plain buttons with aria-pressed. */
export function Choice<T extends string>({ label, value, options, onChange }: { label: string; value: T; options: { id: T; label: string }[]; onChange: (v: T) => void }) {
  return (
    <div role="group" aria-label={label} className="flex flex-wrap items-center gap-1.5">
      <span className="mr-1 text-xs uppercase tracking-wider text-muted">{label}</span>
      {options.map((o) => (
        <button
          key={o.id}
          type="button"
          aria-pressed={value === o.id}
          onClick={() => onChange(o.id)}
          className="min-h-11 rounded-lg border border-line px-2.5 py-1 text-sm hover:border-accent aria-pressed:border-accent aria-pressed:text-accent"
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

/** Diverging temperature colour for t ∈ [−1, 1]: blue (cold) → near-black → orange/white (hot). Returns [r, g, b] 0–255. */
export function tempRGB(t: number): [number, number, number] {
  const v = Math.max(-1, Math.min(1, Number.isFinite(t) ? t : 0));
  if (v >= 0) {
    // 0 → #16181d, 0.6 → #ff7a00, 1 → #ffe2b8
    if (v < 0.6) {
      const f = v / 0.6;
      return [22 + (255 - 22) * f, 24 + (122 - 24) * f, 29 + (0 - 29) * f];
    }
    const f = (v - 0.6) / 0.4;
    return [255, 122 + (226 - 122) * f, 0 + 184 * f];
  }
  const u = -v;
  if (u < 0.6) {
    const f = u / 0.6;
    return [22 + (40 - 22) * f, 24 + (120 - 24) * f, 29 + (220 - 29) * f];
  }
  const f = (u - 0.6) / 0.4;
  return [40 + (190 - 40) * f, 120 + (230 - 120) * f, 220 + (255 - 220) * f];
}
