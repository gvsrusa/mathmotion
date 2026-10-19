"use client";
// Helper for the qcomp visuals (not a visual itself). An SVG drawn in a fixed viewBox shrinks on phones,
// so 12-unit labels end up ~7 px. `useSvgScale(viewBoxWidth)` returns a ref for the <svg> and a factor
// k ≥ 1 (= viewBox units per CSS pixel, capped) to multiply font sizes by, keeping labels ≥ their
// nominal pixel size on narrow screens and unchanged on desktop.
import { useEffect, useRef, useState } from "react";

export function useSvgScale(viewBoxWidth: number, max = 1.8) {
  const ref = useRef<SVGSVGElement>(null);
  const [k, setK] = useState(1);
  useEffect(() => {
    const el = ref.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(([e]) => {
      const w = e.contentRect.width;
      if (w > 0) setK(Math.round(Math.min(max, Math.max(1, viewBoxWidth / w)) * 20) / 20);
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [viewBoxWidth, max]);
  return [ref, k] as const;
}
