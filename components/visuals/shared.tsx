"use client";
import { useEffect, useId, useRef } from "react";
import { useReducedMotion } from "@/components/ui/Providers";
import { t } from "@/lib/i18n";

/** Common wrapper: titled figure, controls row, description for screen readers. */
export function Frame({
  title,
  desc,
  children,
  controls,
  className,
}: {
  title?: string;
  desc?: string;
  children: React.ReactNode;
  controls?: React.ReactNode;
  className?: string;
}) {
  const id = useId();
  return (
    <figure
      aria-labelledby={title ? `${id}-t` : undefined}
      aria-describedby={desc ? `${id}-d` : undefined}
      className={`not-prose my-6 rounded-2xl border border-line bg-surface p-3 sm:p-4 ${className ?? ""}`}
    >
      {title && (
        <figcaption id={`${id}-t`} className="mb-2 font-mono text-xs tracking-wider text-muted">
          {title}
        </figcaption>
      )}
      {children}
      {controls && <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-3">{controls}</div>}
      {desc && (
        <p id={`${id}-d`} className="sr-only">
          {desc}
        </p>
      )}
    </figure>
  );
}

export function Slider({
  label,
  value,
  min,
  max,
  step = 1,
  onChange,
  format = (v) => String(v),
  color,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (v: number) => void;
  format?: (v: number) => string;
  color?: string;
}) {
  const id = useId();
  return (
    <label htmlFor={id} className="flex min-w-0 flex-1 basis-48 items-center gap-2 text-sm">
      <span className="shrink-0" style={{ color }}>
        {label}
      </span>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        aria-valuetext={format(value)}
        onChange={(e) => onChange(Number(e.target.value))}
        className="min-h-11 min-w-0 flex-1"
      />
      <output className="w-16 shrink-0 text-right font-mono tabular-nums">{format(value)}</output>
    </label>
  );
}

export function Button({ children, onClick, pressed }: { children: React.ReactNode; onClick: () => void; pressed?: boolean }) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-pressed={pressed}
      className="min-h-11 rounded-lg border border-line px-3 py-1.5 text-sm hover:border-accent aria-pressed:border-accent aria-pressed:text-accent"
    >
      {children}
    </button>
  );
}

export function PlayButton({ playing, onToggle }: { playing: boolean; onToggle: () => void }) {
  return (
    <Button onClick={onToggle} pressed={playing}>
      {playing ? `❚❚ ${t("ui.pause")}` : `▶ ${t("ui.play")}`}
    </Button>
  );
}

/** requestAnimationFrame loop with dt in seconds; paused when !running or reduced motion. */
export function useRaf(running: boolean, cb: (dt: number) => void) {
  const reduced = useReducedMotion();
  const ref = useRef(cb);
  useEffect(() => {
    ref.current = cb;
  });
  useEffect(() => {
    if (!running || reduced) return;
    let last = performance.now();
    let raf = requestAnimationFrame(function loop(now) {
      // rAF's frame timestamp can precede the performance.now() taken when the effect ran (busy
      // main thread), so the first dt can be negative: clamp to [0, 0.05] s.
      ref.current(Math.max(0, Math.min(0.05, (now - last) / 1000)));
      last = now;
      raf = requestAnimationFrame(loop);
    });
    return () => cancelAnimationFrame(raf);
  }, [running, reduced]);
}

export const fmt = (v: number, d = 2) => {
  if (Math.abs(v) < 10 ** -d / 2) return "0";
  const s = v.toFixed(d);
  return (s.includes(".") ? s.replace(/\.?0+$/, "") : s).replace("-", "−");
};
export const fmtAngle = (rad: number, units: "rad" | "deg") =>
  units === "deg" ? `${Math.round((rad * 180) / Math.PI)}°` : `${fmt(rad / Math.PI, 2)}π`;
