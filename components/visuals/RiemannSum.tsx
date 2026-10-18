"use client";
// @visual view
import { useMemo, useState } from "react";
import { Plot, Polygon } from "mafs";
import { Button, Frame, Slider, fmt } from "./shared";
import { Plane, type View } from "./Plane";
import { useExprFn } from "@/lib/math/useExpr";
import { riemannRects, riemannSum, type RiemannMode } from "@/lib/math/calculus";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

const ZERO = () => 0;

export type RiemannSumProps = {
  expr?: string;
  a?: number;
  b?: number;
  n?: number;
  mode?: RiemannMode;
  view?: View;
  title?: string;
  task?: TaskSpec & { on: "n" | "sum" | "error" };
};

/** Rectangles under a curve; more rectangles → the exact area. Links: "area", "dx", "curve". */
export function RiemannSum({
  expr = "x^2",
  a = 0,
  b = 2,
  n: n0 = 4,
  mode: mode0 = "left",
  view = { x: [-0.5, 2.5], y: [-0.5, 4.5] },
  title = "Riemann sum",
  task,
}: RiemannSumProps) {
  const [n, setN] = useState(n0);
  const [mode, setMode] = useState<RiemannMode>(mode0);
  const f = useExprFn(expr, {}, ZERO)!;
  const rects = useMemo(() => riemannRects(f, a, b, n, mode), [f, a, b, n, mode]);
  const sum = rects.reduce((s, r) => s + r.width * r.height, 0);
  const exact = useMemo(() => riemannSum(f, a, b, 20000, "mid"), [f, a, b]);
  const err = Math.abs(sum - exact);
  const done = useTask(task, task?.on === "n" ? n : task?.on === "sum" ? sum : err);
  const announce = useAnnounce();
  const area = useLink("area");
  const curve = useLink("curve");
  const dx = useLink("dx");

  return (
    <Frame
      title={title}
      desc={`${n} rectangles under y = ${expr} from ${a} to ${b}. Their total area is ${fmt(sum, 4)}; the exact area is ${fmt(exact, 4)}.`}
      controls={
        <>
          <Slider
            label="n"
            value={n}
            min={1}
            max={100}
            onChange={(v) => {
              setN(v);
              announce(`${v} rectangles, total ${fmt(riemannSum(f, a, b, v, mode), 4)}`);
            }}
          />
          <div className="flex gap-2" role="group" aria-label="Sample point">
            {(["left", "mid", "right"] as const).map((m) => (
              <Button key={m} pressed={mode === m} onClick={() => setMode(m)}>
                {m}
              </Button>
            ))}
          </div>
          <p className="font-mono text-sm tabular-nums">
            <span style={{ color: "var(--link-1)" }}>Σ f(x)Δx = {fmt(sum, 4)}</span>
            <span className="text-muted"> · exact ≈ {fmt(exact, 4)} · error {fmt(err, 4)}</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <Plane view={view}>
        {rects.map((r, i) => (
          <Polygon
            key={i}
            points={[
              [r.x, 0],
              [r.x + r.width, 0],
              [r.x + r.width, r.height],
              [r.x, r.height],
            ]}
            color={i === 0 && dx.on ? "var(--link-3)" : "var(--link-1)"}
            fillOpacity={area.on ? 0.55 : 0.3}
            weight={n > 40 ? 0.5 : 1.5}
            svgPolygonProps={(i === 0 ? dx.props : area.props) as React.SVGProps<SVGPolygonElement>}
          />
        ))}
        <Plot.OfX y={f} color="var(--accent)" weight={curve.on ? 5 : 3} svgPathProps={curve.props as React.SVGProps<SVGPathElement>} />
      </Plane>
    </Frame>
  );
}

export const demo: RiemannSumProps = {};
