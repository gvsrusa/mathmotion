"use client";
// @visual view
// @height 560
import { useState } from "react";
import { Line, MovablePoint, Plot } from "mafs";
import { Button, Frame, Slider, fmt } from "../shared";
import { Plane } from "../Plane";
import { flip, holds, relText, type Rel } from "@/lib/math/prealgebra";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

type P = [number, number];
type Ineq = { rel: Rel; m: number; b: number };

export type InequalityRegionProps = {
  /** "line": x (rel) c on a number line; "plane": y (rel) m·x + b as a shaded half-plane. */
  mode?: "line" | "plane";
  /** Relation: "<", "<=", ">", ">=". */
  rel?: Rel;
  /** Number-line boundary c (line mode). */
  c?: number;
  /** Plane mode: slope and intercept of the boundary. */
  m?: number;
  b?: number;
  /** Plane mode: a second inequality [rel, m, b] — the overlap is the solution of the system. */
  second?: [Rel, number, number];
  /** Line mode: show the "× (−1)" button that mirrors the line and flips the sign. */
  allowNegate?: boolean;
  title?: string;
  /** on "c" | "m" | "b" (current boundary values); "test": 1 when the test point satisfies everything; "testX": the test point's x (line mode). */
  task?: TaskSpec & { on: "c" | "m" | "b" | "test" | "testX" };
};

const RELS: Rel[] = ["<", "<=", ">", ">="];
/** Snap to halves (as `constrain`, so Mafs's arrow keys step half a unit at a time). */
const half = (v: [number, number]): P => [Math.round(v[0] * 2) / 2, Math.round(v[1] * 2) / 2];

/**
 * An inequality is a region, not a point. Line mode: the solutions of x < c form a ray, with an
 * open circle (c not included) or a filled one (≤, ≥). "× (−1)" mirrors every point across 0:
 * order reverses, so the sign must flip. Plane mode: y < m·x + b shades everything below the
 * line (dashed boundary when strict); add a `second` inequality and the doubly shaded overlap
 * solves the system. Drag the pink test point to check any point.
 * Links: "boundary" (5, accent — c or the line), "region" (1, blue — solution set), "region2" (2, green), "test" (4, pink),
 * "flip" (4, pink — the relation sign, which flips under × (−1); line mode).
 * Line mode: press or drag anywhere on the number line to move the test value.
 */
export function InequalityRegion({ mode = "line", rel: r0 = "<", c: c0 = 3, m: m0 = 0.5, b: b0 = 1, second, allowNegate = false, title, task }: InequalityRegionProps) {
  const [rel, setRel] = useState<Rel>(r0);
  const [c, setC] = useState(c0);
  const [m, setM] = useState(m0);
  const [b, setB] = useState(b0);
  const [neg, setNeg] = useState(false);
  const [tx, setTx] = useState(0);
  const [tp, setTp] = useState<P>([0, 0]);
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const lb = useLink("boundary");
  const lr = useLink("region");
  const lr2 = useLink("region2");
  const lt = useLink("test");
  const lf = useLink("flip");
  const two: Ineq | null = second ? { rel: second[0], m: second[1], b: second[2] } : null;

  // line mode: after × (−1) the statement reads −x (flip rel) −c
  const shownRel = neg ? flip(rel) : rel;
  const shownC = neg ? -c : c;
  const lineOk = (x: number) => holds(x, rel, c);
  const planeOk = (p: P) => holds(p[1], rel, m * p[0] + b) && (!two || holds(p[1], two.rel, two.m * p[0] + two.b));
  const testOk = mode === "line" ? lineOk(tx) : planeOk(tp);
  const val = task?.on === "c" ? c : task?.on === "m" ? m : task?.on === "b" ? b : task?.on === "testX" ? tx : testOk ? 1 : 0;
  const done = useTask(task, val);

  const relButtons = (
    <span className="flex flex-wrap gap-1">
      {RELS.map((r) => (
        <Button key={r} pressed={rel === r} onClick={() => { setRel(r); announce(`Relation ${relText(r)}.`); }}>
          {relText(r)}
        </Button>
      ))}
    </span>
  );

  if (mode === "line") {
    const MIN = -10;
    const MAX = 10;
    const X = (v: number) => 30 + ((v - MIN) / (MAX - MIN)) * 580;
    // displayed position of a value (mirrored after × −1)
    const D = (v: number) => (neg ? -v : v);
    const bx = X(D(c));
    const goesRight = shownRel === ">" || shownRel === ">=";
    const closed = rel === "<=" || rel === ">=";
    const ticks = Array.from({ length: MAX - MIN + 1 }, (_, i) => MIN + i);
    const sample = [-8, -4, 0, 4, 8].filter((v) => v !== c);
    const pointTo = (e: React.PointerEvent<SVGSVGElement>) => {
      const r = e.currentTarget.getBoundingClientRect();
      const vx = ((e.clientX - r.left) / r.width) * 640;
      const shown = Math.round(MIN + ((vx - 30) / 580) * (MAX - MIN));
      const v = Math.max(MIN, Math.min(MAX, neg ? -shown : shown));
      if (v !== tx) {
        setTx(v);
        announce(`${v}: ${lineOk(v) ? "true" : "false"}`);
      }
    };
    return (
      <Frame
        title={title ?? "Inequality on a number line"}
        desc={`${neg ? "−x" : "x"} ${relText(shownRel)} ${fmt(shownC)}. Test value ${tx}: ${lineOk(tx) ? "true" : "false"}.`}
        controls={
          <>
            <Slider label="c" value={c} min={-8} max={8} onChange={(v) => { setC(v); announce(`x ${relText(rel)} ${v}`); }} color="var(--accent)" />
            {relButtons}
            {allowNegate && (
              <Button pressed={neg} onClick={() => { setNeg((n) => !n); announce(neg ? `Back to x ${relText(rel)} ${c}.` : `Multiplied by minus 1: minus x ${relText(flip(rel))} ${-c}. The picture mirrors, so the sign flips.`); }}>
                × (−1) both sides
              </Button>
            )}
          </>
        }
      >
        <TaskBanner task={task} done={done} />
        <p className="mb-1 text-center font-mono text-xl sm:text-2xl">
          {neg ? "−x" : "x"}{" "}
          <span style={{ color: lf.on ? "var(--link-4)" : "var(--accent)" }} {...lf.props} className={lf.on ? "underline" : ""}>
            {relText(shownRel)}
          </span>{" "}
          <span style={{ color: "var(--accent)" }} {...lb.props} className={lb.on ? "underline" : ""}>
            {fmt(shownC)}
          </span>
          {neg && <span className="ml-3 text-sm text-muted">(same as x {relText(rel)} {fmt(c)} — the sign flipped)</span>}
        </p>
        <svg
          viewBox="0 0 640 162"
          className="w-full touch-none select-none"
          role="group"
          aria-label="Number line"
          onPointerDown={(e) => {
            (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
            pointTo(e);
          }}
          onPointerMove={(e) => e.buttons && pointTo(e)}
        >
          <g {...lr.props}>
            <rect x={goesRight ? bx : 22} y={50} width={goesRight ? 618 - bx : bx - 22} height={20} rx={10} fill="var(--link-1)" fillOpacity={lr.on ? 0.7 : 0.45} />
            <path d={goesRight ? `M630,60 l-14,-12 v24 Z` : `M10,60 l14,-12 v24 Z`} fill="var(--link-1)" />
          </g>
          <line x1={20} x2={620} y1={60} y2={60} stroke="var(--muted)" strokeWidth={2} />
          {ticks.map((v) => (
            <g key={v}>
              <line x1={X(v)} x2={X(v)} y1={54} y2={66} stroke="var(--muted)" strokeWidth={v === 0 ? 2.5 : 1} />
              {v % 2 === 0 && (
                <text x={X(v)} y={98} textAnchor="middle" fontSize={22} fill="var(--muted)" className="font-mono">
                  {String(v).replace("-", "−")}
                </text>
              )}
            </g>
          ))}
          {neg && (
            <text x={320} y={150} textAnchor="middle" fontSize={18} fill="var(--muted)">
              axis now shows −x: every point jumped to its mirror image
            </text>
          )}
          <g {...lb.props}>
            <circle cx={bx} cy={60} r={lb.on ? 14 : 12} fill={closed ? "var(--accent)" : "var(--surface)"} stroke="var(--accent)" strokeWidth={3} />
          </g>
          {allowNegate &&
            sample.map((v) => (
              <circle key={v} cx={X(D(v))} cy={60} r={6} fill={lineOk(v) ? "var(--ok)" : "var(--bad)"} style={{ transition: reduced ? "none" : "cx 0.6s ease" }} />
            ))}
          {/* draggable test value */}
          <g
            role="slider"
            tabIndex={0}
            aria-label="Test value"
            aria-valuemin={MIN}
            aria-valuemax={MAX}
            aria-valuenow={tx}
            aria-valuetext={`${tx}: ${lineOk(tx) ? "true" : "false"}`}
            className="cursor-grab outline-none focus-visible:[&>circle]:stroke-[var(--ink)]"
            onKeyDown={(e) => {
              const step = (e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0) * (neg ? -1 : 1);
              if (!step) return;
              e.preventDefault();
              const v = Math.max(MIN, Math.min(MAX, tx + step));
              setTx(v);
              announce(`${v}: ${lineOk(v) ? "true" : "false"}`);
            }}
            {...lt.props}
          >
            <path d={`M${X(D(tx))},46 l-10,-16 h20 Z`} fill="var(--link-4)" stroke="var(--surface)" strokeWidth={2} />
            <circle cx={X(D(tx))} cy={20} r={0.1} />
            <text x={X(D(tx))} y={22} textAnchor="middle" fontSize={22} fill={lineOk(tx) ? "var(--ok)" : "var(--bad)"} className="font-mono font-bold">
              {String(neg ? -tx : tx).replace("-", "−")} {lineOk(tx) ? "✓" : "✗"}
            </text>
          </g>
        </svg>
      </Frame>
    );
  }

  const fill = (iq: Ineq, color: string, on: boolean) => {
    const f = (x: number) => iq.m * x + iq.b;
    return <Plot.Inequality y={{ [iq.rel]: f }} color={color} fillOpacity={on ? 0.35 : 0.18} weight={on ? 4 : 2.5} />;
  };
  const txt = (iq: Ineq) => `y ${relText(iq.rel)} ${iq.m === 0 ? "" : `${iq.m === 1 ? "" : iq.m === -1 ? "−" : fmt(iq.m)}x`}${iq.m === 0 ? fmt(iq.b) : iq.b === 0 ? "" : ` ${iq.b < 0 ? "−" : "+"} ${fmt(Math.abs(iq.b))}`}`;
  const one: Ineq = { rel, m, b };
  return (
    <Frame
      title={title ?? (two ? "A system of inequalities" : "An inequality is a region")}
      desc={`${txt(one)}${two ? ` and ${txt(two)}` : ""}. Test point (${tp[0]}, ${tp[1]}): ${testOk ? "inside" : "outside"}.`}
      controls={
        <>
          <Slider label="m" value={m} min={-3} max={3} step={0.5} onChange={(v) => { setM(v); announce(txt({ rel, m: v, b })); }} format={(v) => fmt(v)} color="var(--accent)" />
          <Slider label="b" value={b} min={-5} max={5} step={0.5} onChange={(v) => { setB(v); announce(txt({ rel, m, b: v })); }} format={(v) => fmt(v)} color="var(--accent)" />
          {relButtons}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mb-1 flex flex-wrap justify-center gap-x-6 font-mono text-base sm:text-lg">
        <span style={{ color: "var(--link-1)" }} {...lr.props} className={lr.on ? "underline" : ""}>
          {txt(one)}
        </span>
        {two && (
          <span style={{ color: "var(--link-2)" }} {...lr2.props} className={lr2.on ? "underline" : ""}>
            {txt(two)}
          </span>
        )}
      </div>
      <p className="mb-1 text-center font-mono text-sm" style={{ color: "var(--link-4)" }} {...lt.props}>
        test point ({fmt(tp[0])}, {fmt(tp[1])}): {fmt(tp[1])} {relText(rel)} {fmt(m)}·{fmt(tp[0])} + {fmt(b)} = {fmt(m * tp[0] + b)}?{" "}
        <b className={testOk ? "text-ok" : "text-bad"}>{testOk ? (two ? "✓ in both regions" : "✓ true") : "✗ false"}</b>
      </p>
      <Plane view={{ x: [-6, 6], y: [-6, 6] }} height={380}>
        {fill(one, "var(--link-1)", lr.on)}
        {two && fill(two, "var(--link-2)", lr2.on)}
        <g {...lb.props}>
          <Line.ThroughPoints point1={[0, b]} point2={[1, m + b]} color="var(--accent)" weight={lb.on ? 5 : 2} style={rel === "<" || rel === ">" ? "dashed" : "solid"} opacity={0.9} />
        </g>
        <MovablePoint
          point={tp}
          color="var(--link-4)"
          constrain={half}
          onMove={(v) => {
            const s = half(v);
            setTp(s);
            announce(`(${fmt(s[0])}, ${fmt(s[1])}) is ${planeOk(s) ? "a solution" : "not a solution"}.`);
          }}
        />
      </Plane>
    </Frame>
  );
}

export const demo: InequalityRegionProps = { mode: "line", rel: "<", c: 3, allowNegate: true };
