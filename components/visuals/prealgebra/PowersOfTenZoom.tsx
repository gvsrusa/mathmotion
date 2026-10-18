"use client";
// @visual ssr
// @height 560
import { useId, useRef, useState } from "react";
import { Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { expandDecimal, toScientific } from "@/lib/math/prealgebra";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type PowersOfTenZoomProps = {
  /** Starting zoom: the frame is 10^exp metres wide. */
  exp?: number;
  min?: number;
  max?: number;
  title?: string;
  /** on "exp": the frame's power of ten (rounded to a whole number). */
  task?: TaskSpec & { on: "exp" };
};

// approximate sizes in metres (diameter / length)
const THINGS: { name: string; size: number; c: number }[] = [
  { name: "proton", size: 1.7e-15, c: 4 },
  { name: "atom", size: 1e-10, c: 1 },
  { name: "virus", size: 1e-7, c: 2 },
  { name: "bacterium", size: 2e-6, c: 3 },
  { name: "hair (width)", size: 7e-5, c: 4 },
  { name: "ant", size: 4e-3, c: 1 },
  { name: "person", size: 1.7, c: 2 },
  { name: "Eiffel Tower", size: 330, c: 3 },
  { name: "Mount Everest", size: 8.8e3, c: 4 },
  { name: "Earth", size: 1.27e7, c: 1 },
  { name: "Sun", size: 1.39e9, c: 2 },
  { name: "Earth's orbit", size: 3e11, c: 3 },
  { name: "Neptune's orbit", size: 9e12, c: 4 },
  { name: "light-year", size: 9.46e15, c: 1 },
  { name: "Milky Way", size: 1e21, c: 2 },
  { name: "observable universe", size: 8.8e26, c: 3 },
];

const S = 280; // px width of the "10^z metres" frame

/**
 * A powers-of-ten zoom from protons to the observable universe. The orange frame is always
 * 10^z metres wide; every step of the slider is a factor of 10, shown by nested squares.
 * Objects (approximate sizes) appear as circles when they fit the view, with their size in
 * scientific notation and written out in full. A ruler below places the frame on the whole
 * scale. Props: exp (start), min, max, task { on: "exp" }.
 * Links: "mantissa" (1, blue — the 1–10 part), "power" (2, green — the exponent), "frame" (5, accent).
 */
export function PowersOfTenZoom({ exp = 0, min = -15, max = 27, title = "Powers of ten", task }: PowersOfTenZoomProps) {
  const [z, setZ] = useState(exp);
  const [playing, setPlaying] = useState(false);
  const dir = useRef(1);
  const cid = `ptz${useId().replace(/[^a-zA-Z0-9]/g, "")}`;
  const announce = useAnnounce();
  const e = Math.round(z);
  const done = useTask(task, e);
  const lm = useLink("mantissa");
  const lp = useLink("power");
  const lf = useLink("frame");
  useRaf(playing, (dt) => {
    setZ((v) => {
      let nv = v + dir.current * dt * 1.2;
      if (nv > max) {
        nv = max;
        dir.current = -1;
      } else if (nv < min) {
        nv = min;
        dir.current = 1;
      }
      return nv;
    });
  });
  const set = (v: number) => {
    setZ(v);
    const r = Math.round(v);
    const near = THINGS.reduce((b, t) => (Math.abs(Math.log10(t.size) - v) < Math.abs(Math.log10(b.size) - v) ? t : b));
    announce(`Frame 10 to the ${r} metres. Nearby: ${near.name}.`);
  };

  const cx = 320;
  const cy = 200;
  const px = (size: number) => S * 10 ** (Math.log10(size) - z);
  const squares = [Math.floor(z) + 1, Math.floor(z), Math.floor(z) - 1, Math.floor(z) - 2].filter((k) => px(10 ** k) < 620 && px(10 ** k) > 6);
  const visible = THINGS.filter((t) => px(t.size) > 2 && px(t.size) < 700);
  const R0 = 20;
  const R1 = 600;
  const RX = (v: number) => R0 + ((v - min) / (max - min)) * (R1 - R0);
  const sci = (x: number) => toScientific(x, 3);

  return (
    <Frame
      title={title}
      desc={`The frame is 10 to the power ${e} metres wide. Visible: ${visible.map((t) => t.name).join(", ") || "nothing named"}.`}
      controls={
        <>
          <Slider label="zoom: 10^" value={Number(z.toFixed(1))} min={min} max={max} step={0.1} onChange={set} format={(v) => fmt(v, 1)} color="var(--link-2)" />
          <PlayButton playing={playing} onToggle={() => setPlaying((p) => !p)} />
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <p className="mb-1 text-center font-mono text-base sm:text-xl">
        frame ≈{" "}
        <span style={{ color: "var(--link-1)" }} className={lm.on ? "underline" : ""} {...lm.props}>
          1
        </span>{" "}
        × 10
        <sup style={{ color: "var(--link-2)" }} className={lp.on ? "underline" : ""} {...lp.props}>
          {String(e).replace("-", "−")}
        </sup>{" "}
        m
        <span className="block text-xs text-muted sm:text-sm">= {expandDecimal(1, e)} m</span>
      </p>
      <svg viewBox="0 0 640 450" className="w-full select-none" role="img" aria-label={`Zoom frame 10 to the ${e} metres`}>
        <defs>
          <clipPath id={cid}>
            <rect x={0} y={0} width={640} height={385} />
          </clipPath>
        </defs>
        <g clipPath={`url(#${cid})`}>
          {squares.map((k) => {
            const w = px(10 ** k);
            const main = k === Math.round(z);
            return (
              <g key={k} {...(main ? lf.props : {})}>
                <rect x={cx - w / 2} y={cy - w / 2} width={w} height={w} fill="none" stroke={main ? "var(--accent)" : "var(--line)"} strokeWidth={main ? (lf.on ? 4 : 2.5) : 1.5} />
                {w > 40 && (
                  <text x={cx - w / 2 + 4} y={cy - w / 2 - 8} fontSize={24} fill={main ? "var(--accent)" : "var(--muted)"} className="font-mono">
                    10
                    <tspan dy={-10} fontSize={17}>
                      {String(k).replace("-", "−")}
                    </tspan>
                    <tspan dy={10}> m</tspan>
                  </text>
                )}
              </g>
            );
          })}
          {visible.map((t, i) => {
            const r = px(t.size) / 2;
            const fade = r > 160 ? Math.max(0.15, 1 - (r - 160) / 200) : 1;
            const ang = -Math.PI / 4 + (i % 3) * 0.5;
            const lx = cx + Math.max(r, 6) * Math.cos(ang);
            const ly = cy + Math.max(r, 6) * Math.sin(ang);
            return (
              <g key={t.name} opacity={fade}>
                <circle cx={cx} cy={cy} r={Math.max(1.5, r)} fill={`var(--link-${t.c})`} fillOpacity={0.12} stroke={`var(--link-${t.c})`} strokeWidth={2} />
                <line x1={lx} y1={ly} x2={Math.min(600, lx + 24)} y2={ly - 18} stroke={`var(--link-${t.c})`} />
                <text x={Math.min(600, lx + 26)} y={ly - 20} fontSize={26} fill={`var(--link-${t.c})`} textAnchor={lx + 26 + t.name.length * 14 > 632 ? "end" : "start"}>
                  {t.name}
                </text>
              </g>
            );
          })}
        </g>
        {/* the whole ladder of scales */}
        <line x1={R0} x2={R1} y1={410} y2={410} stroke="var(--muted)" />
        {Array.from({ length: Math.floor((max - min) / 3) + 1 }, (_, i) => min + i * 3).map((v) => (
          <g key={v}>
            <line x1={RX(v)} x2={RX(v)} y1={404} y2={416} stroke="var(--muted)" />
            <text x={RX(v)} y={440} fontSize={20} textAnchor="middle" fill="var(--muted)" className="font-mono">
              {String(v).replace("-", "−")}
            </text>
          </g>
        ))}
        {THINGS.map((t) => (
          <circle key={t.name} cx={RX(Math.log10(t.size))} cy={410} r={3} fill={`var(--link-${t.c})`} />
        ))}
        <path d={`M${RX(z)},400 l-7,-12 h14 Z`} fill="var(--accent)" />
      </svg>
      <ul className="mt-1 grid gap-x-6 gap-y-0.5 text-sm sm:grid-cols-2">
        {visible.slice(0, 6).map((t) => {
          const s = sci(t.size);
          return (
            <li key={t.name} className="font-mono tabular-nums">
              <span style={{ color: `var(--link-${t.c})` }}>{t.name}</span>: {String(s.m)} × 10<sup>{String(s.e).replace("-", "−")}</sup> m
            </li>
          );
        })}
      </ul>
    </Frame>
  );
}

export const demo: PowersOfTenZoomProps = { exp: 0 };
