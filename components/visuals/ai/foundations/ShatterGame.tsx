"use client";
// @visual view
// @height 860
import { useEffect, useId, useMemo, useRef, useState } from "react";
import { Frame, Button, fmt } from "../../shared";
import { Mascot } from "../../Mascot";
import { useLink } from "@/components/lesson/LessonContext";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { shatter, type Box, type HalfPlane, type HypClass, type P2 } from "@/lib/ml/foundations";
import { clamp, svgPoint } from "./parts";

export type ShatterGameProps = {
  /** Starting points in the unit square (default: three points in a triangle). At most 6. */
  points?: [number, number][];
  /** Learner: "line" (half-planes; VC dimension 3) or "rect" (axis-aligned rectangles, positives inside; VC 4). */
  learner?: HypClass;
  /** Show the learner picker (default true). */
  picker?: boolean;
  title?: string;
  /**
   * on: "shattered" (number of points if the learner realises all 2ⁿ labellings, else 0), "realised" (how many
   * labellings it manages), "missing" (2ⁿ − realised), "n" (number of points).
   */
  task?: TaskSpec & { on?: "shattered" | "realised" | "missing" | "n" };
};

const MAX_PTS = 6;
const LEARNER: Record<HypClass, { label: string; vc: number }> = {
  line: { label: "Straight line", vc: 3 },
  rect: { label: "Rectangle", vc: 4 },
};

/**
 * ShatterGame — can the learner draw every possible answer? Place points on the board (click empty space to add,
 * drag or arrow-key to move, Delete to remove). The visual tries all 2ⁿ ways of colouring them +/− and, for each, an
 * exact check finds a separating line (or rectangle with the + points inside) or proves none exists. Thumbnails light
 * up one by one: green with the separator drawn, or red ✗. If every colouring works the points are SHATTERED; the
 * VC dimension is the largest number of points the learner can shatter (line 3, rectangle 4). Click a thumbnail to
 * show that colouring on the big board. Links: "pos" (5 accent, + points), "neg" (1 blue, − points), "sep" (2 green,
 * the separator), "fail" (4 pink, impossible colourings).
 */
export function ShatterGame({ points, learner: l0 = "line", picker = true, title = "Can the learner draw every answer?", task }: ShatterGameProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [P, setP] = useState<P2[]>(() => (points ?? [[0.2, 0.25], [0.8, 0.3], [0.45, 0.8]]).slice(0, MAX_PTS) as P2[]);
  const [cls, setCls] = useState<HypClass>(l0);
  const [sel, setSel] = useState<number | null>(null);
  const [shown, setShown] = useState({ key: "", n: 0 });
  const [focus, setFocus] = useState<number | null>(null);
  const res = useMemo(() => shatter(P, cls), [P, cls]);
  const total = 1 << P.length;
  const cid = useId().replace(/:/g, "");

  // reveal labellings one at a time whenever the set changes
  const key = `${cls}:${P.map((p) => p.join(",")).join(";")}`;
  useEffect(() => {
    if (reduced) return;
    let i = 0;
    const id = setInterval(() => {
      i++;
      setShown({ key, n: i });
      if (i >= total) clearInterval(id);
    }, Math.max(150, 2800 / total));
    return () => clearInterval(id);
  }, [key, total, reduced]);
  const revealed = reduced ? total : shown.key === key ? Math.min(shown.n, total) : 0;
  const finished = revealed >= total;
  const firstFail = res.rows.find((r) => !r.ok);
  useEffect(() => {
    if (finished) announce(res.shattered ? `Shattered! All ${total} colourings of ${P.length} points work.` : `${res.realised} of ${total} colourings work: not shattered.`);
  }, [finished, res, total, P.length, announce]);

  const value = task?.on === "realised" ? res.realised : task?.on === "missing" ? total - res.realised : task?.on === "n" ? P.length : res.shattered ? P.length : 0;
  const done = useTask(task, value);
  const lPos = useLink("pos");
  const lNeg = useLink("neg");
  const lSep = useLink("sep");
  const lFail = useLink("fail");

  const S = 300;
  const svg = useRef<SVGSVGElement>(null);
  const drag = useRef<number | null>(null);
  const moved = useRef(false);
  const toData = (e: React.PointerEvent): P2 => {
    const [x, y] = svgPoint(e, svg.current, S, S);
    return [clamp(x / S, 0.03, 0.97), clamp(1 - y / S, 0.03, 0.97)];
  };
  const autoMask = !finished ? Math.max(0, revealed - 1) : firstFail ? firstFail.mask : Math.min(total - 1, 5);
  const row = res.rows[Math.min(sel ?? autoMask, total - 1)];
  const isPos = (i: number) => !!((row.mask >> i) & 1);

  const verdict = !finished
    ? { pose: "think" as const, say: `Trying colouring ${revealed} of ${total}…` }
    : res.shattered
      ? { pose: "cheer" as const, say: `Shattered! The ${LEARNER[cls].label.toLowerCase()} can do all ${total} colourings of ${P.length} points.` }
      : { pose: "oops" as const, say: `Only ${res.realised} of ${total}. Click a red one to see the colouring it can't do.` };

  const desc = `${P.length} points, learner: ${LEARNER[cls].label}. ${res.realised} of ${total} colourings can be separated${res.shattered ? ": shattered" : ""}. Showing colouring ${row.mask}: ${row.ok ? "possible" : "impossible"}.`;

  const setPoint = (i: number, p: P2) => setP((ps) => ps.map((q, j) => (j === i ? p : q)));

  return (
    <Frame
      title={title}
      desc={desc}
      controls={
        <>
          {picker && (
            <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Learner">
              {(Object.keys(LEARNER) as HypClass[]).map((k) => (
                <Button key={k} pressed={cls === k} onClick={() => setCls(k)}>
                  {LEARNER[k].label}
                </Button>
              ))}
            </div>
          )}
          <Button
            onClick={() => {
              if (P.length >= MAX_PTS) return;
              setP((ps) => [...ps, [0.15 + 0.7 * (((ps.length * 0.618) % 1) as number), 0.5 + 0.3 * Math.sin(ps.length * 2.4)] as P2]);
              setSel(null);
            }}
          >
            + Add point
          </Button>
          <Button
            onClick={() => {
              if (P.length <= 1) return;
              setP((ps) => ps.slice(0, -1));
              setSel(null);
            }}
          >
            − Remove point
          </Button>
          {firstFail && finished && (
            <Button onClick={() => setSel(firstFail.mask)}>
              <span style={{ color: "var(--link-4)" }}>Show an impossible one</span>
            </Button>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <div>
          <svg
            ref={svg}
            viewBox={`0 0 ${S} ${S}`}
            className="w-full touch-none select-none rounded-lg border border-line"
            role="group"
            aria-label={`Board with ${P.length} points. Click empty space to add a point.`}
            onPointerDown={(e) => {
              if (drag.current !== null) return;
              if (P.length >= MAX_PTS) return;
              const p = toData(e);
              setP((ps) => [...ps, p]);
              setSel(null);
            }}
            onPointerMove={(e) => {
              if (drag.current === null) return;
              moved.current = true;
              setPoint(drag.current, toData(e));
            }}
            onPointerUp={() => {
              drag.current = null;
              if (moved.current) setSel(null);
              moved.current = false;
            }}
          >
            <defs>
              <clipPath id={`clip-${cid}`}>
                <rect width={S} height={S} />
              </clipPath>
            </defs>
            <Separator row={row} S={S} clip={`clip-${cid}`} on={lSep.on} big />
            {!row.ok && (
              <text x={S / 2} y={24} textAnchor="middle" fontSize={14} fill="var(--link-4)" {...lFail.props}>
                ✗ no {cls === "line" ? "line" : "rectangle"} can do this one
              </text>
            )}
            {P.map((p, i) => {
              const pos = isPos(i);
              const l = pos ? lPos : lNeg;
              return (
                <g
                  key={i}
                  role="slider"
                  tabIndex={0}
                  aria-label={`Point ${i + 1}, ${pos ? "plus" : "minus"}`}
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={Math.round(p[0] * 100)}
                  aria-valuetext={`x ${fmt(p[0])}, y ${fmt(p[1])}. Arrow keys move, Delete removes.`}
                  className="cursor-grab outline-none"
                  onFocus={() => setFocus(i)}
                  onBlur={() => setFocus(null)}
                  onPointerDown={(e) => {
                    e.stopPropagation();
                    drag.current = i;
                    (e.currentTarget.ownerSVGElement as Element | null)?.setPointerCapture?.(e.pointerId);
                  }}
                  onKeyDown={(e) => {
                    const d = 0.03;
                    const k = e.key;
                    if (k === "Delete" || k === "Backspace") {
                      if (P.length > 1) setP((ps) => ps.filter((_, j) => j !== i));
                      setSel(null);
                    } else if (k.startsWith("Arrow")) {
                      const [x, y] = p;
                      setPoint(i, [clamp(x + (k === "ArrowRight" ? d : k === "ArrowLeft" ? -d : 0), 0.03, 0.97), clamp(y + (k === "ArrowUp" ? d : k === "ArrowDown" ? -d : 0), 0.03, 0.97)]);
                      setSel(null);
                    } else return;
                    e.preventDefault();
                  }}
                  {...l.props}
                >
                  <circle cx={p[0] * S} cy={(1 - p[1]) * S} r={20} fill="transparent" />
                  {focus === i && <circle cx={p[0] * S} cy={(1 - p[1]) * S} r={17} fill="none" stroke="var(--ink)" strokeWidth={2} />}
                  <circle cx={p[0] * S} cy={(1 - p[1]) * S} r={l.on ? 14 : 12} fill={pos ? "var(--accent)" : "var(--surface)"} stroke={pos ? "var(--accent)" : "var(--link-1)"} strokeWidth={3} />
                  <text x={p[0] * S} y={(1 - p[1]) * S + 5} textAnchor="middle" fontSize={15} fontWeight={700} fill={pos ? "var(--accent-ink)" : "var(--link-1)"} pointerEvents="none">
                    {pos ? "+" : "−"}
                  </text>
                </g>
              );
            })}
          </svg>
          <div className="mt-2 flex items-center gap-3">
            <Mascot pose={verdict.pose} size={48} />
            <p className="rounded-xl border border-line px-3 py-1.5 text-sm text-ink">{verdict.say}</p>
          </div>
        </div>
        <div>
          <div className="mb-1 flex items-baseline justify-between gap-2 text-sm">
            <span className="text-muted">all {total} colourings</span>
            <span className="font-mono tabular-nums" style={{ color: res.shattered ? "var(--ok)" : "var(--link-4)" }}>
              {finished ? `${res.realised}/${total} ${res.shattered ? "shattered ✓" : "not shattered"}` : `${res.rows.slice(0, revealed).filter((r) => r.ok).length}/${revealed}`}
            </span>
          </div>
          <div className={`grid gap-1.5 ${total > 16 ? "grid-cols-8" : total > 4 ? "grid-cols-4" : "grid-cols-4"}`}>
            {res.rows.map((r, idx) => {
              const vis = idx < revealed;
              return (
                <button
                  key={r.mask}
                  type="button"
                  onClick={() => setSel(r.mask)}
                  aria-pressed={row.mask === r.mask}
                  aria-label={`Colouring ${idx + 1}: ${P.map((_, i) => ((r.mask >> i) & 1 ? "plus" : "minus")).join(", ")}${vis ? (r.ok ? ", possible" : ", impossible") : ", not tried yet"}`}
                  className="rounded-md border p-0.5 aria-pressed:outline aria-pressed:outline-2 aria-pressed:outline-[var(--ink)]"
                  style={{ borderColor: vis ? (r.ok ? "var(--ok)" : "var(--link-4)") : "var(--line)", opacity: vis ? 1 : 0.35 }}
                >
                  <svg viewBox={`0 0 ${S} ${S}`} className="block w-full" aria-hidden="true">
                    <defs>
                      <clipPath id={`c-${cid}-${r.mask}`}>
                        <rect width={S} height={S} />
                      </clipPath>
                    </defs>
                    {vis && <Separator row={r} S={S} clip={`c-${cid}-${r.mask}`} on={false} />}
                    {P.map((p, i) => ((r.mask >> i) & 1 ? <circle key={i} cx={p[0] * S} cy={(1 - p[1]) * S} r={26} fill="var(--accent)" /> : <circle key={i} cx={p[0] * S} cy={(1 - p[1]) * S} r={22} fill="none" stroke="var(--link-1)" strokeWidth={12} />))}
                    {vis && !r.ok && (
                      <text x={S / 2} y={S / 2 + 40} textAnchor="middle" fontSize={130} fontWeight={700} fill="var(--link-4)">
                        ✗
                      </text>
                    )}
                  </svg>
                </button>
              );
            })}
          </div>
          <p className="mt-2 text-xs text-muted">
            {LEARNER[cls].label}: VC dimension {LEARNER[cls].vc}. It can shatter some set of {LEARNER[cls].vc} points, but no set of {LEARNER[cls].vc + 1}.
          </p>
        </div>
      </div>
    </Frame>
  );
}

function Separator({ row, S, clip, on, big }: { row: { ok: boolean; line: HalfPlane | null; box: Box | null }; S: number; clip: string; on: boolean; big?: boolean }) {
  const sw = big ? (on ? 5 : 3) : 10;
  if (row.line) {
    const { u, c } = row.line;
    // points with u·x = c, in data units; draw the + half-plane as a big polygon
    const p0: P2 = [u[0] * c, u[1] * c];
    const d: P2 = [-u[1], u[0]];
    const far = 4;
    const A: P2 = [p0[0] - far * d[0], p0[1] - far * d[1]];
    const B: P2 = [p0[0] + far * d[0], p0[1] + far * d[1]];
    const toS = (q: P2) => `${q[0] * S},${(1 - q[1]) * S}`;
    const poly = [A, B, [B[0] + far * u[0], B[1] + far * u[1]] as P2, [A[0] + far * u[0], A[1] + far * u[1]] as P2].map(toS).join(" ");
    return (
      <g clipPath={`url(#${clip})`}>
        <polygon points={poly} fill="var(--accent)" opacity={0.14} />
        <line x1={A[0] * S} y1={(1 - A[1]) * S} x2={B[0] * S} y2={(1 - B[1]) * S} stroke="var(--link-2)" strokeWidth={sw} />
      </g>
    );
  }
  if (row.box && row.box !== "empty") {
    const pad = 0.025;
    const b = row.box;
    return <rect x={(b.x0 - pad) * S} y={(1 - b.y1 - pad) * S} width={(b.x1 - b.x0 + 2 * pad) * S} height={(b.y1 - b.y0 + 2 * pad) * S} rx={big ? 6 : 14} fill="var(--accent)" fillOpacity={0.14} stroke="var(--link-2)" strokeWidth={sw} />;
  }
  return null;
}

export const demo: ShatterGameProps = { learner: "line" };
