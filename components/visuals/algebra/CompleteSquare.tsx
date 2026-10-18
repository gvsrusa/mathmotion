"use client";
// @visual view
// @height 640
import { useState } from "react";
import { Line, MovablePoint, Plot, Point } from "mafs";
import { Button, Frame, Slider, fmt } from "../shared";
import { Plane } from "../Plane";
import { discriminant, fromVertex, quadRoots } from "@/lib/math/algebra";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type CompleteSquareProps = {
  /** Starting a (non-zero) and vertex (h, k) of y = a(x − h)² + k. Vertex snaps to halves. */
  a?: number;
  h?: number;
  k?: number;
  /** Show the tile picture "x² + Bx + (B/2)²" next to the graph. Default true. */
  square?: boolean;
  title?: string;
  /** on: "h" | "k" | "a" | "roots" (number of real roots 0/1/2) | "disc" (b² − 4ac) | "c" (y-intercept). */
  task?: TaskSpec & { on: "h" | "k" | "a" | "roots" | "disc" | "c" };
};

const snap = (v: number) => Math.round(v * 2) / 2;
const term = (v: number, s: string, first = false) => {
  if (Math.abs(v) < 1e-9) return "";
  const sgn = v < 0 ? (first ? "−" : "− ") : first ? "" : "+ ";
  const mag = Math.abs(v);
  return `${sgn}${mag === 1 && s ? "" : fmt(mag)}${s} `;
};

/**
 * Parabola y = a(x − h)² + k with a draggable vertex, plus the literal "complete the square"
 * picture: x² + Bx is an x-by-x square with two strips of B/2; the missing corner (B/2)² is
 * what you add to finish the square. Shows standard form, vertex form, discriminant and roots.
 * Links: "vertex" (slot 5), "h" (slot 1, axis of symmetry), "k" (slot 4), "roots" (slot 2),
 * "corner" (slot 3, the (B/2)² tile), "a" (slot 5).
 */
export function CompleteSquare({ a: a0 = 1, h: h0 = -1, k: k0 = -2, square = true, title = "Complete the square", task }: CompleteSquareProps) {
  const [a, setA] = useState(a0 || 1);
  const [V, setV] = useState<[number, number]>([snap(h0), snap(k0)]);
  const [filled, setFilled] = useState(true);
  const announce = useAnnounce();
  const [h, k] = V;
  const [b, c] = fromVertex(a, h, k);
  const D = discriminant(a, b, c);
  const roots = quadRoots(a, b, c);
  const value = { h, k, a, roots: roots.length, disc: D, c }[task?.on ?? "h"];
  const done = useTask(task, value);
  const lv = useLink("vertex");
  const lh = useLink("h");
  const lk = useLink("k");
  const lr = useLink("roots");
  const lc = useLink("corner");

  const say = (na: number, nh: number, nk: number) => {
    const [nb, nc] = fromVertex(na, nh, nk);
    const r = quadRoots(na, nb, nc);
    announce(`Vertex (${fmt(nh)}, ${fmt(nk)}). ${r.length === 0 ? "No real roots" : r.length === 1 ? `One root at ${fmt(r[0])}` : `Roots ${fmt(r[0])} and ${fmt(r[1])}`}.`);
  };

  // tile picture for x² + Bx with B = b / a = −2h
  const B = b / a;
  const half = Math.abs(B) / 2;
  const S = 110; // pixels for x
  const u = 18; // pixels per unit
  const hp = half * u;
  const pad = 30;
  const box = S + 5 * u + pad + 32;

  return (
    <Frame
      title={title}
      desc={`y = ${fmt(a)}(x − ${fmt(h)})² + ${fmt(k)} = ${fmt(a)}x² + ${fmt(b)}x + ${fmt(c)}. Vertex (${fmt(h)}, ${fmt(k)}). Discriminant ${fmt(D)}: ${roots.length} real root${roots.length === 1 ? "" : "s"}${roots.length ? ` at ${roots.map((r) => fmt(r)).join(" and ")}` : ""}.`}
      controls={
        <>
          <Slider label="a" value={a} min={-3} max={3} step={0.5} onChange={(v) => { const na = v === 0 ? 0.5 : v; setA(na); say(na, h, k); }} format={(v) => fmt(v === 0 ? 0.5 : v)} color="var(--link-5)" />
          {square && <Button onClick={() => setFilled((f) => !f)} pressed={filled}>{filled ? "Square completed" : "Add the corner"}</Button>}
          <div className="w-full space-y-1 font-mono text-sm tabular-nums sm:text-base">
            <p>
              y = {term(a, "x²", true)}
              {term(b, "x")}
              {term(c, "")}
            </p>
            <p>
              y = <span style={{ color: "var(--link-5)" }}>{fmt(a)}</span>(x <span style={{ color: "var(--link-1)" }}>{h < 0 ? "+ " + fmt(-h) : "− " + fmt(h)}</span>)² <span style={{ color: "var(--link-4)" }}>{k < 0 ? "− " + fmt(-k) : "+ " + fmt(k)}</span>
              <span className="text-muted"> · vertex ({fmt(h)}, {fmt(k)})</span>
            </p>
            <p className="text-muted">
              b² − 4ac = {fmt(D)} →{" "}
              <span style={{ color: "var(--link-2)" }}>
                {roots.length === 0 ? "no real roots" : roots.length === 1 ? `one root x = ${fmt(roots[0])}` : `roots x = ${fmt(roots[0])}, ${fmt(roots[1])}`}
              </span>
            </p>
          </div>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className={square ? "grid items-center gap-3 sm:grid-cols-[2fr_3fr]" : ""}>
        {square && (
          <svg viewBox={`0 0 ${box} ${box}`} className="mx-auto w-full max-w-[260px]" role="group" aria-label={`x squared plus ${fmt(B)} x, drawn as a square with two strips of ${fmt(half)}`}>
            <g className="font-mono" fontSize={13}>
              <rect x={pad} y={pad} width={S} height={S} fill="var(--link-1)" fillOpacity={0.6} stroke="var(--link-1)" rx={3} />
              <text x={pad + S / 2} y={pad + S / 2 + 6} textAnchor="middle" fontSize={20} fill="var(--surface)" fontWeight={700}>x²</text>
              {half > 0 && (
                <>
                  <rect x={pad + S + 1} y={pad} width={hp} height={S} fill="var(--link-2)" fillOpacity={0.6} stroke="var(--link-2)" rx={3} />
                  <rect x={pad} y={pad + S + 1} width={S} height={hp} fill="var(--link-2)" fillOpacity={0.6} stroke="var(--link-2)" rx={3} />
                  <g {...lc.props}>
                    <rect x={pad + S + 1} y={pad + S + 1} width={hp} height={hp} rx={3} fill={filled ? "var(--link-3)" : "transparent"} fillOpacity={0.8} stroke="var(--link-3)" strokeWidth={lc.on ? 3 : 1.5} strokeDasharray={filled ? undefined : "4 3"} />
                  </g>
                  <text x={pad + S + hp / 2} y={pad - 8} textAnchor="middle" fill="var(--link-2)">{fmt(B / 2)}</text>
                  <text x={pad - 6} y={pad + S + hp / 2 + 4} textAnchor="end" fill="var(--link-2)">{fmt(B / 2)}</text>
                </>
              )}
              <text x={pad + S / 2} y={pad - 8} textAnchor="middle" fill="var(--ink)">x</text>
              <text x={pad - 6} y={pad + S / 2 + 4} textAnchor="end" fill="var(--ink)">x</text>
              <text x={pad} y={box - 4} fill="var(--muted)" fontSize={12}>
                {half > 0 ? `(x ${B < 0 ? "−" : "+"} ${fmt(half)})² needs +${fmt(half * half)}` : "already a square: x²"}
              </text>
            </g>
          </svg>
        )}
        <Plane view={{ x: [-6, 6], y: [-6, 6] }} height={320}>
          <g {...lh.props}>
            <Line.ThroughPoints point1={[h, 0]} point2={[h, 1]} color="var(--link-1)" weight={lh.on ? 4 : 1.5} style="dashed" />
          </g>
          <g {...lk.props}>
            <Line.Segment point1={[0, k]} point2={[h, k]} color="var(--link-4)" weight={lk.on ? 4 : 2} style="dashed" />
          </g>
          <Plot.OfX y={(x) => a * (x - h) ** 2 + k} color="var(--ink)" weight={3} />
          <g {...lr.props}>
            {roots.map((r) => (
              <Point key={r} x={r} y={0} color="var(--link-2)" />
            ))}
          </g>
          <g {...lv.props}>
            <MovablePoint
              point={V}
              color="var(--link-5)"
              // snapping in constrain (not only onMove) lets the arrow keys step to the next half
              constrain={([x, y]) => [Math.max(-5, Math.min(5, snap(x))), Math.max(-5.5, Math.min(5.5, snap(y)))]}
              onMove={([x, y]) => {
                const nv: [number, number] = [Math.max(-5, Math.min(5, snap(x))), Math.max(-5.5, Math.min(5.5, snap(y)))];
                if (nv[0] !== h || nv[1] !== k) {
                  setV(nv);
                  say(a, nv[0], nv[1]);
                }
              }}
            />
          </g>
        </Plane>
      </div>
    </Frame>
  );
}

export const demo: CompleteSquareProps = { a: 1, h: 2, k: -3 };
