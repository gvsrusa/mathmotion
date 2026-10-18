"use client";
import { useEffect, useRef, useState } from "react";
import { Coordinates, Mafs } from "mafs";

export type View = { x: [number, number]; y: [number, number] };

const fmt = (n: number) => String(Math.round(n * 1000) / 1000).replace("-", "−");

/** Width of a wrapper element (for axis-label density); 640 until measured. */
export function useWidth() {
  const ref = useRef<HTMLDivElement>(null);
  const [w, setW] = useState(640);
  useEffect(() => {
    const ro = new ResizeObserver(([e]) => setW(e.contentRect.width));
    ro.observe(ref.current!);
    return () => ro.disconnect();
  }, []);
  return [ref, w] as const;
}

/**
 * Axis label function: labels every k-th grid line so labels sit ≥ 30 px apart at `px` wide,
 * and drops the two edge labels on the x axis (they would be cut in half).
 */
export function axisLabels(span: [number, number], step: number, px: number, edges = false) {
  const k = Math.max(1, Math.ceil(30 / (px / ((span[1] - span[0]) / step))));
  return (n: number) => {
    if (Math.round(n / step) % k) return "";
    if (!edges && (n <= span[0] + step * 0.25 || n >= span[1] - step * 0.25)) return "";
    return fmt(n);
  };
}

/** Themed Mafs canvas used by every 2D plot. */
/** `square` keeps 1 unit = 1 unit on both axes (circles stay round). */
export function Plane({ view, height = 340, square = false, children }: { view: View; height?: number; square?: boolean; children: React.ReactNode }) {
  const [ref, w] = useWidth();
  return (
    <div ref={ref}>
      <Mafs viewBox={{ x: view.x, y: view.y, padding: 0 }} height={height} preserveAspectRatio={square ? "contain" : false} zoom={false} pan={false}>
        <Coordinates.Cartesian subdivisions={false} xAxis={{ lines: 1, labels: axisLabels(view.x, 1, w) }} yAxis={{ lines: 1, labels: axisLabels(view.y, 1, height, true) }} />
        {children}
      </Mafs>
    </div>
  );
}
