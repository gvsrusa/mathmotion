"use client";
// Shared bits for the abstract-algebra visuals (not a visual itself: no @visual marker).
import { memo, useEffect, useRef, useState } from "react";

export type CellStyle = { fill?: string; opacity?: number; ring?: string; text?: string; bold?: boolean; dim?: boolean };

/**
 * An operation table (Cayley / addition / multiplication table) as one SVG.
 * `values[i][j]` is the entry for row i, column j, or null when not yet discovered.
 */
export const OpTable = memo(function OpTable({
  op,
  rows,
  cols,
  values,
  label,
  style,
  rowStyle,
  colStyle,
  ariaLabel,
  maxWidth = 460,
}: {
  op: string;
  rows: string[];
  cols: string[];
  values: (number | null)[][];
  label: (v: number) => string;
  style?: (v: number | null, i: number, j: number) => CellStyle;
  rowStyle?: (i: number) => CellStyle;
  colStyle?: (j: number) => CellStyle;
  ariaLabel: string;
  maxWidth?: number;
}) {
  const n = rows.length;
  const m = cols.length;
  const longest = Math.max(1, ...values.flat().map((v) => (v === null ? 1 : label(v).length)), ...rows.map((r) => r.length), ...cols.map((c) => c.length));
  const C = Math.max(22, Math.min(40, 12 + longest * 6));
  const W = (m + 1) * C;
  const H = (n + 1) * C;
  const fs = Math.min(14, (C - 4) / Math.max(1.6, longest * 0.62));
  // never let entries shrink below ~11 px: big tables (GF(16), ℤ/16) scroll sideways on phones instead
  const minW = Math.round(((W + 2) * 11) / fs);
  const box = useRef<HTMLDivElement>(null);
  const [scrolls, setScrolls] = useState(false);
  useEffect(() => {
    const el = box.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => setScrolls(el.scrollWidth > el.clientWidth + 1));
    ro.observe(el);
    return () => ro.disconnect();
  }, [minW]);
  return (
    <div ref={box} className="overflow-x-auto" tabIndex={scrolls ? 0 : undefined} aria-label={scrolls ? `${ariaLabel} (scrolls sideways)` : undefined} role={scrolls ? "group" : undefined}>
    <svg viewBox={`-1 -1 ${W + 2} ${H + 2}`} className="mx-auto w-full select-none" style={{ maxWidth: Math.max(maxWidth, minW), minWidth: minW }} role="img" aria-label={ariaLabel}>
      <rect x={0} y={0} width={C} height={C} fill="var(--surface-2)" />
      <text x={C / 2} y={C / 2} dy="0.35em" textAnchor="middle" fontSize={fs + 2} fill="var(--accent)" fontWeight={700}>
        {op}
      </text>
      {cols.map((c, j) => {
        const st = colStyle?.(j) ?? {};
        return (
          <g key={`c${j}`}>
            <rect
              x={(j + 1) * C}
              y={0}
              width={C}
              height={C}
              fill={st.fill ?? "var(--surface-2)"}
              fillOpacity={st.opacity ?? 1}
              stroke={st.ring ?? "var(--line)"}
              strokeWidth={st.ring ? 2 : 0.5}
            />
            <text x={(j + 1.5) * C} y={C / 2} dy="0.35em" textAnchor="middle" fontSize={fs} fill={st.text ?? "var(--muted)"} fontWeight={600} fontFamily="var(--font-glyph)">
              {c}
            </text>
          </g>
        );
      })}
      {rows.map((r, i) => {
        const st = rowStyle?.(i) ?? {};
        return (
          <g key={`r${i}`}>
            <rect
              x={0}
              y={(i + 1) * C}
              width={C}
              height={C}
              fill={st.fill ?? "var(--surface-2)"}
              fillOpacity={st.opacity ?? 1}
              stroke={st.ring ?? "var(--line)"}
              strokeWidth={st.ring ? 2 : 0.5}
            />
            <text x={C / 2} y={(i + 1.5) * C} dy="0.35em" textAnchor="middle" fontSize={fs} fill={st.text ?? "var(--muted)"} fontWeight={600} fontFamily="var(--font-glyph)">
              {r}
            </text>
          </g>
        );
      })}
      {values.map((row, i) =>
        row.map((v, j) => {
          const st = style?.(v, i, j) ?? {};
          const x = (j + 1) * C;
          const y = (i + 1) * C;
          return (
            <g key={`${i}-${j}`} opacity={st.dim ? 0.35 : 1}>
              <rect
                x={x + 1}
                y={y + 1}
                width={C - 2}
                height={C - 2}
                rx={3}
                fill={st.fill ?? "var(--surface-2)"}
                fillOpacity={st.opacity ?? (v === null ? 1 : 0.35)}
                stroke={st.ring ?? "none"}
                strokeWidth={st.ring ? 2.5 : 0}
              />
              {v !== null && (
                <text
                  x={x + C / 2}
                  y={y + C / 2}
                  dy="0.35em"
                  textAnchor="middle"
                  fontSize={fs}
                  fill={st.text ?? "var(--ink)"}
                  fontWeight={st.bold ? 700 : 400}
                  fontFamily="var(--font-glyph)"
                >
                  {label(v)}
                </text>
              )}
            </g>
          );
        }),
      )}
    </svg>
    </div>
  );
});

/** Small labelled checklist line: ✓ / ✗ with text. */
export function Check({ ok, children }: { ok: boolean | null; children: React.ReactNode }) {
  return (
    <span className={ok === null ? "text-muted" : ok ? "text-ok" : "text-bad"}>
      {ok === null ? "…" : ok ? "✓" : "✗"} {children}
    </span>
  );
}

/** A row of toggle buttons (compact). */
export function Choice<T extends string | number>({ label, value, options, onChange }: { label: string; value: T; options: { id: T; label: string }[]; onChange: (v: T) => void }) {
  return (
    <div role="group" aria-label={label} className="flex flex-wrap items-center gap-1.5">
      <span className="mr-1 text-sm text-muted">{label}</span>
      {options.map((o) => (
        <button
          key={String(o.id)}
          type="button"
          aria-pressed={value === o.id}
          onClick={() => onChange(o.id)}
          className="min-h-11 min-w-11 rounded-lg border border-line px-2.5 py-1 font-mono text-sm hover:border-accent aria-pressed:border-accent aria-pressed:text-accent"
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}
