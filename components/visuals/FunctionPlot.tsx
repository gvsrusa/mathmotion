"use client";
// @visual view
import { useMemo, useState } from "react";
import { Plot } from "mafs";
import { Frame, Slider, fmt } from "./shared";
import { Plane, type View } from "./Plane";
import { useExprModule } from "@/lib/math/useExpr";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";

export type Param = { name: string; min: number; max: number; step?: number; value: number };

export type FunctionPlotProps = {
  /** One or more expressions in x (mathjs or simple LaTeX), e.g. "a*sin(b*x)". */
  exprs: string[];
  params?: Param[];
  view?: View;
  title?: string;
  height?: number;
  /** Link ids per expr (for LinkedFormula highlighting), colour slot = index + 1. */
  links?: string[];
  task?: TaskSpec & { on: string };
};

export function FunctionPlot({
  exprs,
  params = [],
  view = { x: [-6, 6], y: [-4, 4] },
  title = "Function plot",
  height,
  links = [],
  task,
}: FunctionPlotProps) {
  const [scope, setScope] = useState<Record<string, number>>(() => Object.fromEntries(params.map((p) => [p.name, p.value])));
  const ex = useExprModule();
  const fns = useMemo(() => exprs.map((e) => (ex ? ex.toFn(e, scope) : () => NaN)), [ex, exprs, scope]);
  const done = useTask(task, task ? scope[task.on] : 0);

  return (
    <Frame
      title={title}
      desc={`Graph of ${exprs.join(" and ")}${params.length ? ` with ${params.map((p) => `${p.name} = ${scope[p.name]}`).join(", ")}` : ""}.`}
      controls={params.map((p) => (
        <Slider
          key={p.name}
          label={p.name}
          value={scope[p.name]}
          min={p.min}
          max={p.max}
          step={p.step ?? 0.1}
          format={(v) => fmt(v)}
          onChange={(v) => setScope((s) => ({ ...s, [p.name]: v }))}
        />
      ))}
    >
      <TaskBanner task={task} done={done} />
      <Plane view={view} height={height}>
        {fns.map((f, i) => (f ? <Curve key={i} f={f} slot={i + 1} link={links[i]} /> : null))}
      </Plane>
      {fns.some((f) => !f) && <p className="mt-2 text-sm text-bad">Could not read: {exprs.filter((_, i) => !fns[i]).join(", ")}</p>}
    </Frame>
  );
}

function Curve({ f, slot, link }: { f: (x: number) => number; slot: number; link?: string }) {
  const l = useLink(link);
  return <Plot.OfX y={f} color={`var(--link-${slot})`} weight={l.on ? 5 : 3} svgPathProps={l.props as React.SVGProps<SVGPathElement>} />;
}

export const demo: FunctionPlotProps = { exprs: ["a*sin(x)", "x/2"], params: [{ name: "a", min: -3, max: 3, value: 1 }] };
