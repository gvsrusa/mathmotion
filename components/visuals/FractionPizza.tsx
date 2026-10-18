"use client";
// @visual ssr
import { useMemo, useState } from "react";
import { animate } from "motion";
import { interpolate } from "flubber";
import { Button, Frame, Slider, fmt } from "./shared";
import { simplify } from "@/lib/math/numbers";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type FractionPizzaProps = {
  numerator?: number;
  denominator?: number;
  title?: string;
  task?: TaskSpec;
};

const CX = 200;
const CY = 110;
const R = 90;
function slicePath(i: number, d: number) {
  if (d === 1) return `M${CX - R},${CY} A${R},${R} 0 1 1 ${CX + R},${CY} A${R},${R} 0 1 1 ${CX - R},${CY} Z`;
  const a0 = (i / d) * Math.PI * 2 - Math.PI / 2;
  const a1 = ((i + 1) / d) * Math.PI * 2 - Math.PI / 2;
  const p = (a: number) => `${(CX + R * Math.cos(a)).toFixed(2)},${(CY + R * Math.sin(a)).toFixed(2)}`;
  return `M${CX},${CY} L${p(a0)} A${R},${R} 0 ${a1 - a0 > Math.PI ? 1 : 0} 1 ${p(a1)} Z`;
}
function barPath(i: number, d: number) {
  const w = 360 / d;
  const x = 20 + i * w;
  return `M${x},80 L${x + w},80 L${x + w},140 L${x},140 Z`;
}

/** Tap slices to shade them; morph the pizza into a bar model (flubber path interpolation). Links: "num", "den". */
export function FractionPizza({ numerator = 3, denominator = 8, title = "Fractions: pizza ↔ bar", task }: FractionPizzaProps) {
  const [d, setD] = useState(denominator);
  const [on, setOn] = useState<boolean[]>(() => Array.from({ length: denominator }, (_, i) => i < numerator));
  const [t, setT] = useState(0); // 0 = pizza, 1 = bar
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const n = on.filter(Boolean).length;
  const done = useTask(task, n / d);
  const num = useLink("num");
  const den = useLink("den");
  const interps = useMemo(
    () => Array.from({ length: d }, (_, i) => interpolate(slicePath(i, d), barPath(i, d), { maxSegmentLength: 6 })),
    [d],
  );
  const [sn, sd] = simplify(n, d);

  const setDen = (k: number) => {
    setD(k);
    setOn(Array.from({ length: k }, (_, i) => i < Math.round((n / d) * k)));
  };
  const morph = () => {
    const to = t < 0.5 ? 1 : 0;
    if (reduced) return setT(to);
    animate(t, to, { duration: 0.9, ease: "easeInOut", onUpdate: setT });
  };
  const toggle = (i: number) => {
    const next = on.map((v, j) => (j === i ? !v : v));
    setOn(next);
    const k = next.filter(Boolean).length;
    announce(`${k} out of ${d} shaded, ${fmt((100 * k) / d, 1)} percent.`);
  };

  return (
    <Frame
      title={title}
      desc={`${n} of ${d} equal parts shaded: ${n}/${d} = ${fmt(n / d, 3)} = ${fmt((100 * n) / d, 1)}%.`}
      controls={
        <>
          <Slider label="parts" value={d} min={1} max={12} onChange={setDen} color="var(--link-1)" />
          <Button onClick={morph}>{t < 0.5 ? "Pizza → bar" : "Bar → pizza"}</Button>
          <p className="font-mono text-lg tabular-nums">
            <span style={{ color: "var(--link-2)" }} className={num.on ? "underline" : ""}>{n}</span>/
            <span style={{ color: "var(--link-1)" }} className={den.on ? "underline" : ""}>{d}</span>
            {sd !== d && <span className="text-muted"> = {sn}/{sd}</span>}
            <span className="text-muted"> = {fmt(n / d, 3)} = {fmt((100 * n) / d, 1)}%</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox="0 0 400 220" className="w-full max-w-xl">
        <g>
          {interps.map((f, i) => (
            <path
              key={`${d}-${i}`}
              d={f(t)}
              role="checkbox"
              aria-checked={on[i]}
              aria-label={`Part ${i + 1} of ${d}`}
              tabIndex={0}
              onClick={() => toggle(i)}
              onKeyDown={(e) => {
                if (e.key === " " || e.key === "Enter") {
                  e.preventDefault();
                  toggle(i);
                }
              }}
              fill={on[i] ? "var(--link-2)" : "transparent"}
              fillOpacity={on[i] ? (num.on ? 0.95 : 0.75) : 1}
              stroke={den.on ? "var(--link-1)" : "var(--ink)"}
              strokeWidth={den.on ? 3 : 1.5}
              className="cursor-pointer"
              {...(on[i] ? num.props : den.props)}
            />
          ))}
        </g>
      </svg>
    </Frame>
  );
}

export const demo: FractionPizzaProps = { numerator: 3, denominator: 8 };
