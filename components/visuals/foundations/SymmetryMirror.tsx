"use client";
// @visual ssr
// @height 520
import { useRef, useState } from "react";
import { Frame } from "../shared";
import { BigButton, ModeSwitch, Readout } from "./kit";
import { reflectCell, symmetryOrbit } from "@/lib/math/foundations";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

type Sym = "v" | "h" | "both" | "turn2" | "turn4";
export type SymmetryMirrorProps = {
  /** v = vertical mirror line, h = horizontal, both = two lines, turn2 / turn4 = half / quarter-turn symmetry. */
  mode?: Sym;
  /** Grid size (even, 6–12). */
  size?: number;
  /** Starting painted cells as [row, col]. */
  cells?: [number, number][];
  /** Show the mode switch. */
  switchable?: boolean;
  /**
   * Challenge: the `cells` are drawn on the left and the mirror is OFF — the learner paints the right half
   * by hand. Uses a vertical mirror line.
   */
  complete?: boolean;
  title?: string;
  /** on: "mismatch" (cells still wrong in the challenge; use atMost: 0 — default), "painted" (cells you painted). */
  task?: TaskSpec & { on?: "mismatch" | "painted" };
};

const key = (r: number, c: number) => `${r},${c}`;
const MODES: { id: Sym; label: string }[] = [
  { id: "v", label: "↔ Mirror" },
  { id: "h", label: "↕ Mirror" },
  { id: "both", label: "Two mirrors" },
  { id: "turn2", label: "½ turn" },
  { id: "turn4", label: "¼ turn" },
];

/**
 * A magic drawing grid. Paint squares (tap, drag, or arrow keys + Space) and the mirror line copies each one
 * to the other side; turn modes copy it around the centre instead (rotational symmetry).
 * In `complete` mode the mirror is switched off and you finish the other half yourself.
 * Links: "original" (slot 1, your squares), "reflection" (slot 2, the copies), "mirror" (slot 5, mirror lines / centre).
 */
export function SymmetryMirror({ mode: mode0 = "v", size = 10, cells = [], switchable = true, complete = false, title, task }: SymmetryMirrorProps) {
  const N = Math.max(6, Math.min(12, Math.round(size / 2) * 2));
  const [mode, setMode] = useState<Sym>(complete ? "v" : mode0);
  const [painted, setPainted] = useState<Set<string>>(() => new Set(cells.map(([r, c]) => key(r, c))));
  const [cursor, setCursor] = useState<[number, number]>([0, 0]);
  const paintVal = useRef(true);
  const svg = useRef<SVGSVGElement>(null);
  const announce = useAnnounce();
  const L = { original: useLink("original"), reflection: useLink("reflection"), mirror: useLink("mirror") };
  const S = 300 / N;

  // what is shown
  const own = painted;
  const shown = new Map<string, "own" | "copy">();
  for (const k of own) shown.set(k, "own");
  if (!complete)
    for (const k of own) {
      const [r, c] = k.split(",").map(Number) as [number, number];
      for (const [rr, cc] of symmetryOrbit([r, c], N, mode)) if (!shown.has(key(rr, cc))) shown.set(key(rr, cc), "copy");
    }

  // challenge: target = preset + its mirror image
  const target = new Set<string>();
  for (const [r, c] of cells) {
    target.add(key(r, c));
    const [rr, cc] = reflectCell([r, c], N, "v");
    target.add(key(rr, cc));
  }
  let mismatch = 0;
  if (complete) {
    for (const k of target) if (!own.has(k)) mismatch++;
    for (const k of own) if (!target.has(k)) mismatch++;
  }
  const done = useTask(task, task?.on === "painted" ? own.size : mismatch);

  const toggle = (r: number, c: number, val?: boolean) => {
    const k = key(r, c);
    const v = val ?? !painted.has(k);
    setPainted((prev) => {
      if (v === prev.has(k)) return prev;
      const next = new Set(prev);
      if (v) next.add(k);
      else next.delete(k);
      return next;
    });
    return v;
  };
  const cellAt = (e: React.PointerEvent): [number, number] | null => {
    const rect = svg.current!.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * 320 - 10;
    const y = ((e.clientY - rect.top) / rect.height) * 320 - 10;
    if (x < 0 || y < 0 || x >= 300 || y >= 300) return null;
    return [Math.floor(y / S), Math.floor(x / S)];
  };

  const lines =
    mode === "v" ? [[150, -4, 150, 304]] : mode === "h" ? [[-4, 150, 304, 150]] : mode === "both" ? [[150, -4, 150, 304], [-4, 150, 304, 150]] : [];

  return (
    <Frame
      title={title ?? (complete ? "Finish the other half" : "Magic mirror drawing")}
      desc={`${N} by ${N} grid, ${own.size} squares painted${complete ? `, ${mismatch} squares still wrong` : `, ${shown.size} shown with ${mode} symmetry`}.`}
      controls={
        <>
          {switchable && !complete && <ModeSwitch label="Symmetry" value={mode} onChange={setMode} options={MODES} />}
          <BigButton
            onClick={() => {
              setPainted(new Set(complete ? cells.map(([r, c]) => key(r, c)) : []));
              announce("Cleared.");
            }}
          >
            Clear
          </BigButton>
          <Readout>
            {complete ? (
              mismatch === 0 ? (
                <span className="text-accent">Perfect mirror image!</span>
              ) : (
                <span className="text-muted">{mismatch} square{mismatch === 1 ? "" : "s"} to fix</span>
              )
            ) : (
              <>
                <span style={{ color: "var(--link-1)" }}>{own.size} painted</span> →{" "}
                <span style={{ color: "var(--link-2)" }}>{shown.size - own.size} copies</span>
              </>
            )}
          </Readout>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg
        ref={svg}
        viewBox="-10 -10 320 320"
        className="group mx-auto w-full max-w-md touch-none select-none outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]"
        role="application"
        tabIndex={0}
        aria-label={`Drawing grid. Arrow keys move, Space paints. Row ${cursor[0] + 1}, column ${cursor[1] + 1}.`}
        onPointerDown={(e) => {
          (e.target as Element).setPointerCapture?.(e.pointerId);
          const p = cellAt(e);
          if (p) {
            paintVal.current = toggle(p[0], p[1]);
            setCursor(p);
          }
        }}
        onPointerMove={(e) => {
          if (!e.buttons) return;
          const p = cellAt(e);
          if (p) toggle(p[0], p[1], paintVal.current);
        }}
        onKeyDown={(e) => {
          const [r, c] = cursor;
          const mv: Record<string, [number, number]> = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] };
          if (mv[e.key]) {
            const p: [number, number] = [Math.max(0, Math.min(N - 1, r + mv[e.key][0])), Math.max(0, Math.min(N - 1, c + mv[e.key][1]))];
            setCursor(p);
            announce(`Row ${p[0] + 1}, column ${p[1] + 1}${painted.has(key(...p)) ? ", painted" : ""}.`);
          } else if (e.key === " " || e.key === "Enter") {
            const v = toggle(r, c);
            announce(v ? "Painted." : "Erased.");
          } else return;
          e.preventDefault();
        }}
      >
        {Array.from({ length: N * N }, (_, i) => {
          const r = Math.floor(i / N);
          const c = i % N;
          const st = shown.get(key(r, c));
          const link = st === "own" ? L.original : L.reflection;
          return (
            <rect
              key={i}
              x={c * S + 1}
              y={r * S + 1}
              width={S - 2}
              height={S - 2}
              rx={3}
              fill={st ? (st === "own" ? "var(--link-1)" : "var(--link-2)") : "var(--surface-2)"}
              fillOpacity={st ? (link.on ? 1 : 0.8) : 1}
              stroke={complete && c < N / 2 && st ? "var(--ink)" : "var(--line)"}
              {...(st ? link.props : {})}
            />
          );
        })}
        {lines.map(([x1, y1, x2, y2], i) => (
          <line key={i} x1={x1} y1={y1} x2={x2} y2={y2} stroke="var(--accent)" strokeWidth={L.mirror.on ? 6 : 3.5} strokeDasharray="10 6" {...L.mirror.props} />
        ))}
        {complete && <line x1={150} y1={-4} x2={150} y2={304} stroke="var(--accent)" strokeWidth={3.5} strokeDasharray="10 6" {...L.mirror.props} />}
        {(mode === "turn2" || mode === "turn4") && !complete && (
          <g {...L.mirror.props}>
            <circle cx={150} cy={150} r={L.mirror.on ? 9 : 6} fill="var(--accent)" />
            <path d="M150,118 A32,32 0 1 1 118,150" fill="none" stroke="var(--accent)" strokeWidth={2.5} />
            <path d="M118,150 l-6,-10 M118,150 l9,-7" stroke="var(--accent)" strokeWidth={2.5} />
          </g>
        )}
        <rect x={cursor[1] * S} y={cursor[0] * S} width={S} height={S} fill="none" stroke="var(--ink)" strokeWidth={2} strokeDasharray="3 3" pointerEvents="none" className="opacity-0 group-focus-visible:opacity-70" />
      </svg>
    </Frame>
  );
}

export const demo: SymmetryMirrorProps = { mode: "v", cells: [[2, 2], [3, 3], [4, 4], [5, 4], [6, 3], [7, 2], [2, 3]] };
