"use client";
import { Coordinates, Mafs } from "mafs";
import { axisLabels, useWidth, type View } from "../Plane";

/** A "nice" grid step giving roughly `target` lines across `span`. */
export function niceStep(span: number, target = 6) {
  const raw = span / target;
  const p = 10 ** Math.floor(Math.log10(raw));
  const m = raw / p;
  return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p;
}

/** Themed Mafs canvas (like Plane) whose grid/labels adapt to the view, so big ranges stay readable. */
export function CalcPlane({
  view,
  height = 340,
  square = false,
  children,
}: {
  view: View;
  height?: number;
  square?: boolean;
  children: React.ReactNode;
}) {
  const xs = niceStep(view.x[1] - view.x[0], 7);
  const ys = square ? xs : niceStep(view.y[1] - view.y[0], 5);
  const [ref, w] = useWidth();
  return (
    <div ref={ref}>
      <Mafs
        viewBox={{ x: view.x, y: view.y, padding: 0 }}
        height={height}
        preserveAspectRatio={square ? "contain" : false}
        zoom={false}
        pan={false}
      >
        <Coordinates.Cartesian
          subdivisions={false}
          xAxis={{ lines: xs, labels: axisLabels(view.x, xs, w) }}
          yAxis={{ lines: ys, labels: axisLabels(view.y, ys, height, true) }}
        />
        {children}
      </Mafs>
    </div>
  );
}
