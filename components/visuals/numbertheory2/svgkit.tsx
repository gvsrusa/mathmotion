"use client";
// Shared SVG bits for the number theory II / categories / foundations II visuals (not a visual: no marker).
import { useRef } from "react";

/** Client pointer → SVG viewBox coordinates. */
export function toSvg(svg: SVGSVGElement | null | undefined, e: { clientX: number; clientY: number }, VW: number, VH: number): [number, number] | null {
  if (!svg) return null;
  const r = svg.getBoundingClientRect();
  if (!r.width) return null;
  return [((e.clientX - r.left) / r.width) * VW, ((e.clientY - r.top) / r.height) * VH];
}

/**
 * Draggable, keyboard-operable point handle (role="slider"). `onDrag` gets viewBox coordinates;
 * `onKey` gets the arrow-key direction ([dx, dy] with dy = +1 for ArrowUp).
 */
export function Handle({
  x,
  y,
  r = 9,
  color,
  label,
  valueNow,
  valueText,
  VW,
  VH,
  onDrag,
  onKey,
  strong,
  linkProps,
}: {
  x: number;
  y: number;
  r?: number;
  color: string;
  label: string;
  valueNow: number;
  valueText: string;
  VW: number;
  VH: number;
  onDrag: (p: [number, number]) => void;
  onKey: (d: [number, number], big: boolean) => void;
  strong?: boolean;
  linkProps?: object;
}) {
  const ref = useRef<SVGCircleElement>(null);
  return (
    <g {...linkProps}>
      <circle cx={x} cy={y} r={r + 10} fill="transparent" pointerEvents="none" />
      <circle
        ref={ref}
        cx={x}
        cy={y}
        r={strong ? r + 2 : r}
        fill={color}
        fillOpacity={0.4}
        stroke={color}
        strokeWidth={2.5}
        role="slider"
        tabIndex={0}
        aria-label={label}
        aria-valuemin={-1e9}
        aria-valuemax={1e9}
        aria-valuenow={Number.isFinite(valueNow) ? Number(valueNow.toFixed(3)) : 0}
        aria-valuetext={valueText}
        className="cursor-grab touch-none outline-none focus-visible:stroke-[5]"
        onPointerDown={(e) => (e.target as Element).setPointerCapture?.(e.pointerId)}
        onPointerMove={(e) => {
          if (!e.buttons) return;
          const p = toSvg(ref.current?.ownerSVGElement, e, VW, VH);
          if (p) onDrag(p);
        }}
        onKeyDown={(e) => {
          const m: Record<string, [number, number]> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] };
          const d = m[e.key];
          if (!d) return;
          e.preventDefault();
          onKey(d, e.shiftKey);
        }}
      />
    </g>
  );
}

/** Arrow head marker defs keyed by id + colour. */
export function ArrowDefs({ id, colors }: { id: string; colors: string[] }) {
  return (
    <defs>
      {colors.map((c, i) => (
        <marker key={c} id={`${id}-${i}`} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M0,0 L10,5 L0,10 z" fill={c} />
        </marker>
      ))}
    </defs>
  );
}

/** Pill-shaped choice buttons in a labelled group (compact). */
export function Choice<T extends string | number>({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: T;
  options: { id: T; label: string }[];
  onChange: (v: T) => void;
}) {
  return (
    <div role="group" aria-label={label} className="flex flex-wrap items-center gap-1.5">
      <span className="mr-1 text-sm text-muted">{label}</span>
      {options.map((o) => (
        <button
          key={String(o.id)}
          type="button"
          aria-pressed={value === o.id}
          onClick={() => onChange(o.id)}
          className="min-h-11 rounded-lg border border-line px-2.5 py-1 font-mono text-sm hover:border-accent aria-pressed:border-accent aria-pressed:text-accent"
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}
