"use client";
// @visual ssr
// @height 440
import { useRef, useState } from "react";
import { Frame, Slider } from "../shared";
import { BigButton, Readout } from "./kit";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type HundredGridProps = {
  /** Shaded small squares (hundredths). */
  value?: number;
  /** How many 10×10 wholes to show (1–3). */
  wholes?: number;
  /** Label style: decimal + percent (default) or money (1 whole = $1.00). */
  money?: boolean;
  title?: string;
  /** on: "value" (decimal, e.g. 0.37 — default), "percent" (37), "hundredths" (37). */
  task?: TaskSpec & { on?: "value" | "percent" | "hundredths" };
};

const S = 26;
const G = 10 * S;

/**
 * A 10×10 grid = one whole. Each small square is one hundredth (1%); each full column is one tenth.
 * Tap or drag across squares to shade (they fill column by column); arrow keys change by a hundredth,
 * ↑/↓ by a tenth. Readout shows fraction = decimal = percent (or money).
 * Links: "tenths" (slot 1, full columns), "hundredths" (slot 2, extra squares), "percent" (slot 5, the whole).
 */
export function HundredGrid({ value = 37, wholes: w0 = 1, money = false, title = "One whole = 100 little squares", task }: HundredGridProps) {
  const wholes = Math.max(1, Math.min(3, w0));
  const max = 100 * wholes;
  const [v, setV] = useState(Math.max(0, Math.min(max, value)));
  const svg = useRef<SVGSVGElement>(null);
  const announce = useAnnounce();
  const tenths = useLink("tenths");
  const hund = useLink("hundredths");
  const pct = useLink("percent");
  const on = task?.on ?? "value";
  const done = useTask(task, on === "percent" || on === "hundredths" ? v : v / 100);

  const W = wholes * G + (wholes - 1) * 20 + 20;
  const set = (nv: number) => {
    const c = Math.max(0, Math.min(max, Math.round(nv)));
    if (c === v) return;
    setV(c);
    announce(money ? `${c} cents` : `${c} hundredths: ${(c / 100).toFixed(2)}, ${c} percent.`);
  };
  const fromPointer = (e: React.PointerEvent, first: boolean) => {
    const r = svg.current!.getBoundingClientRect();
    const x = ((e.clientX - r.left) / r.width) * W - 10;
    const y = ((e.clientY - r.top) / r.height) * (G + 20) - 10;
    const g = Math.floor(x / (G + 20));
    const cx = x - g * (G + 20);
    if (g < 0 || g >= wholes || cx < 0 || cx > G || y < 0 || y > G) return;
    const idx = g * 100 + Math.min(9, Math.floor(cx / S)) * 10 + Math.min(9, Math.floor(y / S));
    // tapping the last shaded square un-shades it
    set(first && idx === v - 1 ? idx : idx + 1);
  };

  const fullCols = Math.floor(v / 10);
  const cells = [];
  for (let i = 0; i < max; i++) {
    const g = Math.floor(i / 100);
    const col = Math.floor((i % 100) / 10);
    const row = i % 10;
    const shaded = i < v;
    const inFull = Math.floor(i / 10) < fullCols;
    const link = inFull ? tenths : hund;
    cells.push(
      <rect
        key={i}
        x={10 + g * (G + 20) + col * S + 1}
        y={10 + row * S + 1}
        width={S - 2}
        height={S - 2}
        rx={3}
        fill={shaded ? (inFull ? "var(--link-1)" : "var(--link-2)") : "transparent"}
        fillOpacity={shaded ? (link.on || pct.on ? 0.95 : 0.7) : 1}
        stroke="var(--line)"
        {...(shaded ? link.props : {})}
      />,
    );
  }

  const whole = Math.floor(v / 100);
  const t = Math.floor((v % 100) / 10);
  const h = v % 10;
  const dollars = `$${whole}.${t}${h}`;

  return (
    <Frame
      title={title}
      desc={`${v} of ${max} small squares shaded: ${v}/100 = ${(v / 100).toFixed(2)} = ${v}%.`}
      controls={
        <>
          <Slider label="squares" value={v} min={0} max={max} onChange={set} />
          <div className="flex flex-wrap gap-2">
            <BigButton onClick={() => set(v - 10)}>− tenth</BigButton>
            <BigButton onClick={() => set(v + 10)}>+ tenth</BigButton>
          </div>
          <Readout>
            {money ? (
              <>
                {v}¢ = <span className="text-accent">{dollars}</span>
              </>
            ) : (
              <>
                {v}/100 = {whole}.<span style={{ color: "var(--link-1)" }}>{t}</span>
                <span style={{ color: "var(--link-2)" }}>{h}</span> ={" "}
                <span className="text-accent" {...pct.props}>
                  {v}%
                </span>
              </>
            )}
            <span className="block text-sm text-muted">
              {whole > 0 && `${whole} whole + `}
              <span style={{ color: "var(--link-1)" }}>{t} tenths</span> + <span style={{ color: "var(--link-2)" }}>{h} hundredths</span>
            </span>
          </Readout>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg
        ref={svg}
        viewBox={`0 0 ${W} ${G + 20}`}
        className="mx-auto w-full max-w-xl touch-none select-none"
        role="slider"
        tabIndex={0}
        aria-label="Shaded hundredths"
        aria-valuemin={0}
        aria-valuemax={max}
        aria-valuenow={v}
        aria-valuetext={`${v} hundredths, ${v} percent`}
        onPointerDown={(e) => {
          (e.target as Element).setPointerCapture?.(e.pointerId);
          fromPointer(e, true);
        }}
        onPointerMove={(e) => e.buttons && fromPointer(e, false)}
        onKeyDown={(e) => {
          const k = e.key;
          if (k === "ArrowRight") set(v + 1);
          else if (k === "ArrowLeft") set(v - 1);
          else if (k === "ArrowUp") set(v + 10);
          else if (k === "ArrowDown") set(v - 10);
          else if (k === "Home") set(0);
          else if (k === "End") set(max);
          else return;
          e.preventDefault();
        }}
      >
        {Array.from({ length: wholes }, (_, g) => (
          <rect
            key={g}
            x={10 + g * (G + 20) - 2}
            y={8}
            width={G + 4}
            height={G + 4}
            rx={5}
            fill="none"
            stroke={pct.on ? "var(--accent)" : "var(--muted)"}
            strokeWidth={pct.on ? 3 : 1.5}
            {...pct.props}
          />
        ))}
        {cells}
      </svg>
    </Frame>
  );
}

export const demo: HundredGridProps = { value: 37 };
