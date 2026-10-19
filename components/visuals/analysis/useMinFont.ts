"use client";
// Not a visual (no @visual marker): a hook shared by the analysis / complex visuals.
import { useEffect, useRef, useState } from "react";

/**
 * Font size (in viewBox units) for SVG labels that keeps them at least `minPx` CSS pixels tall on
 * narrow screens. On desktop the SVG is wide enough and `base` is returned unchanged; on a phone
 * a 600-unit-wide figure shrinks to ~320 px, so labels grow to stay readable.
 * Attach the returned ref to the <svg> whose viewBox is `vbW` units wide.
 */
export function useMinFont(vbW: number, base: number, minPx = 11.5) {
  const ref = useRef<SVGSVGElement>(null);
  const [fs, setFs] = useState(base);
  useEffect(() => {
    const el = ref.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(([e]) => {
      const w = e.contentRect.width;
      if (w > 0) setFs(Math.max(base, Math.round(((minPx * vbW) / w) * 10) / 10));
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [vbW, base, minPx]);
  return [ref, fs] as const;
}
