"use client";
// @visual ssr
// @height 440
import { useRef, useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { ssaSolutions, triangleFromPoints, type Pt } from "@/lib/math/trig";

const D = Math.PI / 180;
const C = (n: number) => `var(--link-${n})`;
const U = 30; // px per unit
const VW = 600, VH = 340;
const toPx = (p: Pt): Pt => [p[0] * U, VH - p[1] * U];
const deg = (r: number) => (Number.isFinite(r) ? r / D : NaN);

export type TriangleSolverProps = {
  /** "free": drag the three corners; law of sines + law of cosines update live.
   *  "ssa": given angle A, side b and side a, see 0, 1 or 2 triangles (the ambiguous case). */
  mode?: "free" | "ssa";
  /** free mode: corners in grid units (the view is 20 × 11 units) */
  A?: Pt;
  B?: Pt;
  C?: Pt;
  /** ssa mode: angle A in degrees, side lengths in units */
  angleA?: number;
  sideB?: number;
  sideA?: number;
  /** free mode: draw the circumscribed circle (radius R, a / sin A = 2R) */
  circle?: boolean;
  title?: string;
  /**
   * on (free): "C" (angle C in degrees), "c" (side c), "ratio" (a / sin A), "area".
   * on (ssa): "solutions" (number of triangles 0–2), "a" (side a).
   */
  task?: TaskSpec & { on?: "C" | "c" | "ratio" | "area" | "solutions" | "a" };
};

function Handle({ p, label, onMove, color = "var(--accent)" }: { p: Pt; label: string; onMove: (p: Pt) => void; color?: string }) {
  const [x, y] = toPx(p);
  const ref = useRef<SVGCircleElement>(null);
  const move = (e: React.PointerEvent) => {
    const svg = ref.current?.ownerSVGElement;
    if (!svg || !e.buttons) return;
    const r = svg.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * VW, py = ((e.clientY - r.top) / r.height) * VH;
    const snap = (v: number) => Math.round(v * 4) / 4;
    onMove([Math.max(0.5, Math.min(VW / U - 0.5, snap(px / U))), Math.max(0.5, Math.min(VH / U - 0.5, snap((VH - py) / U)))]);
  };
  return (
    <circle
      ref={ref}
      cx={x}
      cy={y}
      r={10}
      fill={color}
      stroke="var(--surface)"
      strokeWidth={3}
      role="slider"
      tabIndex={0}
      aria-label={`Corner ${label} (arrow keys move it)`}
      aria-valuenow={p[0]}
      aria-valuetext={`(${fmt(p[0])}, ${fmt(p[1])})`}
      className="cursor-grab touch-none"
      onPointerDown={(e) => (e.target as Element).setPointerCapture?.(e.pointerId)}
      onPointerMove={move}
      onKeyDown={(e) => {
        const d = e.shiftKey ? 1 : 0.25;
        const m: Record<string, Pt> = { ArrowLeft: [-d, 0], ArrowRight: [d, 0], ArrowUp: [0, d], ArrowDown: [0, -d] };
        const v = m[e.key];
        if (!v) return;
        e.preventDefault();
        onMove([Math.max(0.5, Math.min(VW / U - 0.5, p[0] + v[0])), Math.max(0.5, Math.min(VH / U - 0.5, p[1] + v[1]))]);
      }}
    />
  );
}

/** Arc marking the interior angle at `at` between rays to p and q. */
function angleArc(at: Pt, p: Pt, q: Pt, r: number) {
  const [ax, ay] = toPx(at), [px, py] = toPx(p), [qx, qy] = toPx(q);
  const a1 = Math.atan2(py - ay, px - ax), a2 = Math.atan2(qy - ay, qx - ax);
  let d = a2 - a1;
  while (d > Math.PI) d -= 2 * Math.PI;
  while (d < -Math.PI) d += 2 * Math.PI;
  const e = a1 + d;
  return `M${ax + r * Math.cos(a1)},${ay + r * Math.sin(a1)} A${r},${r} 0 0 ${d > 0 ? 1 : 0} ${ax + r * Math.cos(e)},${ay + r * Math.sin(e)}`;
}

function labelAt(at: Pt, o1: Pt, o2: Pt, dist: number): Pt {
  // push a label outwards from the opposite side's midpoint
  const [x, y] = toPx(at), m = toPx([(o1[0] + o2[0]) / 2, (o1[1] + o2[1]) / 2]);
  const dx = x - m[0], dy = y - m[1], l = Math.hypot(dx, dy) || 1;
  return [x + (dx / l) * dist, y + (dy / l) * dist];
}

/**
 * Flexible triangles for the laws of sines and cosines.
 * Free mode: drag corners A, B, C (keys move them too). Shows a, b, c, the angles, the common
 * ratio a/sinA = b/sinB = c/sinC = 2R (with the circumcircle) and c² = a² + b² − 2ab·cos C,
 * whose last term is the "correction" Pythagoras needs when C ≠ 90°.
 * SSA mode: fix angle A and side b, swing side a from C like a compass; it lands on the base
 * line 0, 1 or 2 times — the ambiguous case.
 * Links: a(1) b(2) c(3) R(4, circumcircle) C(5, angle C — in SSA mode angle A uses id "A", slot 5).
 */
export function TriangleSolver({
  mode = "free",
  A: A0 = [3, 2],
  B: B0 = [15, 2],
  C: C0 = [7, 9],
  angleA = 35,
  sideB = 10,
  sideA = 7,
  circle = false,
  title,
  task,
}: TriangleSolverProps) {
  const [pA, setA] = useState<Pt>(A0);
  const [pB, setB] = useState<Pt>(B0);
  const [pC, setC] = useState<Pt>(C0);
  const [showR, setShowR] = useState(circle);
  const [angA, setAngA] = useState(angleA);
  const [b, setb] = useState(sideB);
  const [a, seta] = useState(sideA);
  const announce = useAnnounce();
  const L = { a: useLink("a"), b: useLink("b"), c: useLink("c"), R: useLink("R"), C: useLink("C"), A: useLink("A") };
  const w = (on: boolean, base = 3) => (on ? base + 3 : base);

  const t = triangleFromPoints(pA, pB, pC);
  const sols = ssaSolutions(angA * D, b, a);
  const value = (() => {
    switch (task?.on) {
      case "c": return t.c;
      case "ratio": return t.a / Math.sin(t.A);
      case "area": return t.area;
      case "solutions": return sols.length;
      case "a": return a;
      default: return deg(t.C);
    }
  })();
  const done = useTask(task, value);

  if (mode === "ssa") {
    const US = 24; // smaller scale so both triangles fit
    const sp = (p: Pt): Pt => [p[0] * US, VH - p[1] * US];
    const A: Pt = [1.5, 1.5];
    const Cp: Pt = [A[0] + b * Math.cos(angA * D), A[1] + b * Math.sin(angA * D)];
    const Bs: Pt[] = sols.map((c) => [A[0] + c, A[1]]);
    const [ax, ay] = sp(A), [cx, cy] = sp(Cp);
    const h = b * Math.sin(angA * D);
    const say = (n: number) => (n === 0 ? "No triangle: side a is too short to reach the base." : n === 1 ? "Exactly one triangle." : "Two different triangles fit!");
    const upd = (f: () => void, na: number, nb: number, nA: number) => { f(); announce(say(ssaSolutions(nA * D, nb, na).length)); };
    return (
      <Frame
        title={title ?? "The ambiguous case (SSA)"}
        desc={`Angle A ${angA}°, side b ${fmt(b)}, side a ${fmt(a)}. Height from C is ${fmt(h)}. ${say(sols.length)}`}
        controls={
          <>
            <Slider label="A" value={angA} min={10} max={150} step={1} onChange={(v) => upd(() => setAngA(v), a, b, v)} format={(v) => `${v}°`} color={C(5)} />
            <Slider label="b" value={b} min={3} max={10} step={0.25} onChange={(v) => upd(() => setb(v), a, v, angA)} format={(v) => fmt(v)} color={C(2)} />
            <Slider label="a" value={a} min={1} max={10} step={0.25} onChange={(v) => upd(() => seta(v), v, b, angA)} format={(v) => fmt(v)} color={C(1)} />
            <p className="font-mono text-sm tabular-nums" aria-live="polite">
              {sols.length} triangle{sols.length === 1 ? "" : "s"} · height b·sinA = {fmt(h)}
              {sols.length > 0 && <> · c = {sols.map((c) => fmt(c)).join(" or ")}</>}
            </p>
          </>
        }
      >
        <TaskBanner task={task} done={done} />
        <svg viewBox={`0 0 ${VW} ${VH}`} className="w-full select-none">
          <line x1={0} x2={VW} y1={ay} y2={ay} stroke="var(--line)" strokeWidth={1.5} />
          {/* height */}
          <line x1={cx} x2={cx} y1={cy} y2={ay} stroke="var(--muted)" strokeDasharray="3 4" />
          <text x={cx + 5} y={(cy + ay) / 2} fontSize={19} fill="var(--muted)" className="font-mono">h</text>
          {/* the compass circle of radius a */}
          <circle cx={cx} cy={cy} r={a * US} fill="none" stroke={C(1)} strokeOpacity={0.35} strokeDasharray="6 5" />
          {/* side b */}
          <line x1={ax} y1={ay} x2={cx} y2={cy} stroke={C(2)} strokeWidth={w(L.b.on, 3.5)} {...L.b.props} />
          <text x={(ax + cx) / 2 - 12} y={(ay + cy) / 2 - 6} fontSize={19} fill={C(2)} textAnchor="end">b</text>
          {Bs.map((B, i) => {
            const [bx, by] = sp(B);
            const dash = i === 0 && Bs.length === 2 ? "7 5" : undefined;
            return (
              <g key={i}>
                <line x1={ax} y1={ay} x2={bx} y2={by} stroke={C(3)} strokeWidth={w(L.c.on, 3)} strokeDasharray={dash} {...L.c.props} />
                <line x1={cx} y1={cy} x2={bx} y2={by} stroke={C(1)} strokeWidth={w(L.a.on, 3.5)} strokeDasharray={dash} {...L.a.props} />
                <circle cx={bx} cy={by} r={6} fill={C(1)} />
                <text x={bx} y={by + 22} fontSize={19} textAnchor="middle" fill={C(1)} className="font-mono">B{Bs.length === 2 ? (i === 0 ? "₁" : "₂") : ""}</text>
              </g>
            );
          })}
          {Bs.length === 0 && (
            <line x1={cx} y1={cy} x2={cx + a * US * Math.cos(-Math.PI / 2 + 0.35)} y2={cy - a * US * Math.sin(-Math.PI / 2 + 0.35)} stroke={C(1)} strokeWidth={3} strokeDasharray="4 4" {...L.a.props} />
          )}
          <path d={`M${ax + 34},${ay} A34,34 0 0 0 ${ax + 34 * Math.cos(angA * D)},${ay - 34 * Math.sin(angA * D)}`} fill="none" stroke={C(5)} strokeWidth={w(L.A.on, 2.5)} {...L.A.props} />
          <text x={ax + 46 * Math.cos((angA / 2) * D)} y={ay - 46 * Math.sin((angA / 2) * D) + 4} fontSize={19} fill={C(5)}>{angA}°</text>
          <circle cx={ax} cy={ay} r={6} fill="var(--ink)" />
          <text x={ax - 10} y={ay + 20} fontSize={19} fill="var(--ink)">A</text>
          <circle cx={cx} cy={cy} r={6} fill="var(--accent)" />
          <text x={cx} y={cy - 12} fontSize={19} textAnchor="middle" fill="var(--accent)">C</text>
          <text x={cx + a * US * 0.72} y={cy - a * US * 0.72} fontSize={19} fill={C(1)} className="font-mono">a</text>
        </svg>
      </Frame>
    );
  }

  // ── free mode ──
  const [Ax, Ay] = toPx(pA), [Bx, By] = toPx(pB), [Cx, Cy] = toPx(pC);
  const ok = Number.isFinite(t.A) && t.area > 0.05;
  const ratio = t.a / Math.sin(t.A);
  // circumcentre
  const cc = (() => {
    const [ax, ay] = pA, [bx, by] = pB, [cx, cy] = pC;
    const d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by));
    if (Math.abs(d) < 1e-9) return null;
    const a2 = ax * ax + ay * ay, b2 = bx * bx + by * by, c2 = cx * cx + cy * cy;
    return [(a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d, (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d] as Pt;
  })();
  const move = (set: (p: Pt) => void, name: string) => (p: Pt) => {
    set(p);
    const n = triangleFromPoints(name === "A" ? p : pA, name === "B" ? p : pB, name === "C" ? p : pC);
    if (Number.isFinite(n.C)) announce(`Angle C ${Math.round(deg(n.C))} degrees, side c ${fmt(n.c, 1)}.`);
  };
  const lA = labelAt(pA, pB, pC, 52), lB = labelAt(pB, pA, pC, 52), lC = labelAt(pC, pA, pB, 30);
  const mid = (p: Pt, q: Pt, o: Pt, d = 28): Pt => labelAt([(p[0] + q[0]) / 2, (p[1] + q[1]) / 2], o, o, d);
  const ma = mid(pB, pC, pA), mb = mid(pA, pC, pB), mc = mid(pA, pB, pC);
  const corr = 2 * t.a * t.b * Math.cos(t.C);
  return (
    <Frame
      title={title ?? "Flex the triangle"}
      desc={ok ? `Sides a ${fmt(t.a)}, b ${fmt(t.b)}, c ${fmt(t.c)}. Angles A ${fmt(deg(t.A), 1)}°, B ${fmt(deg(t.B), 1)}°, C ${fmt(deg(t.C), 1)}°. a/sinA = b/sinB = c/sinC = ${fmt(ratio)}.` : "The corners are in a line: no triangle."}
      controls={
        <>
          <Button onClick={() => setShowR((v) => !v)} pressed={showR}>Circumcircle</Button>
          {ok ? (
            <p className="min-w-0 font-mono text-sm tabular-nums">
              <span style={{ color: C(1) }}>a/sinA</span> = <span style={{ color: C(2) }}>b/sinB</span> = <span style={{ color: C(3) }}>c/sinC</span> = <span style={{ color: C(4) }}>{fmt(ratio)}</span>
              {showR && <span className="text-muted"> = 2R <span style={{ color: C(4) }}>(R = {fmt(t.R)})</span></span>}
              <br />
              <span style={{ color: C(3) }}>c² {fmt(t.c * t.c, 1)}</span> = <span style={{ color: C(1) }}>a² {fmt(t.a * t.a, 1)}</span> + <span style={{ color: C(2) }}>b² {fmt(t.b * t.b, 1)}</span> − <span style={{ color: C(5) }}>2ab·cosC {fmt(corr, 1)}</span>
            </p>
          ) : (
            <p className="text-sm text-bad">Flat — no triangle.</p>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox={`0 0 ${VW} ${VH}`} className="w-full select-none">
        {/* faint grid */}
        {Array.from({ length: VW / U + 1 }, (_, i) => <line key={`x${i}`} x1={i * U} x2={i * U} y1={0} y2={VH} stroke="var(--line)" strokeOpacity={0.35} />)}
        {Array.from({ length: Math.floor(VH / U) + 1 }, (_, i) => <line key={`y${i}`} x1={0} x2={VW} y1={VH - i * U} y2={VH - i * U} stroke="var(--line)" strokeOpacity={0.35} />)}
        {showR && cc && ok && t.R < 40 && (
          <g {...L.R.props}>
            <circle cx={toPx(cc)[0]} cy={toPx(cc)[1]} r={t.R * U} fill="none" stroke={C(4)} strokeWidth={w(L.R.on, 1.5)} strokeDasharray="5 5" />
            <line x1={toPx(cc)[0]} y1={toPx(cc)[1]} x2={Cx} y2={Cy} stroke={C(4)} strokeWidth={1.5} />
            <circle cx={toPx(cc)[0]} cy={toPx(cc)[1]} r={3} fill={C(4)} />
            <text x={(toPx(cc)[0] + Cx) / 2 + 6} y={(toPx(cc)[1] + Cy) / 2} fontSize={19} fill={C(4)} className="font-mono">R</text>
          </g>
        )}
        <path d={`M${Ax},${Ay} L${Bx},${By} L${Cx},${Cy} Z`} fill="var(--accent)" fillOpacity={0.05} />
        <line x1={Bx} y1={By} x2={Cx} y2={Cy} stroke={C(1)} strokeWidth={w(L.a.on, 3.5)} {...L.a.props} />
        <line x1={Ax} y1={Ay} x2={Cx} y2={Cy} stroke={C(2)} strokeWidth={w(L.b.on, 3.5)} {...L.b.props} />
        <line x1={Ax} y1={Ay} x2={Bx} y2={By} stroke={C(3)} strokeWidth={w(L.c.on, 3.5)} {...L.c.props} />
        <text x={ma[0]} y={ma[1] + 4} fontSize={19} textAnchor="middle" fill={C(1)} className="font-mono">a={fmt(t.a, 1)}</text>
        <text x={mb[0]} y={mb[1] + 4} fontSize={19} textAnchor="middle" fill={C(2)} className="font-mono">b={fmt(t.b, 1)}</text>
        <text x={mc[0]} y={mc[1] + 4} fontSize={19} textAnchor="middle" fill={C(3)} className="font-mono">c={fmt(t.c, 1)}</text>
        {ok && (
          <>
            <path d={angleArc(pA, pB, pC, 26)} fill="none" stroke="var(--muted)" strokeWidth={1.5} />
            <path d={angleArc(pB, pA, pC, 26)} fill="none" stroke="var(--muted)" strokeWidth={1.5} />
            <path d={angleArc(pC, pA, pB, 26)} fill="none" stroke={C(5)} strokeWidth={w(L.C.on, 2.5)} {...L.C.props} />
          </>
        )}
        <text x={lA[0]} y={lA[1] + 4} fontSize={19} textAnchor="middle" fill="var(--ink)" className="font-mono">A {ok ? `${Math.round(deg(t.A))}°` : ""}</text>
        <text x={lB[0]} y={lB[1] + 4} fontSize={19} textAnchor="middle" fill="var(--ink)" className="font-mono">B {ok ? `${Math.round(deg(t.B))}°` : ""}</text>
        <text x={lC[0]} y={lC[1] + 4} fontSize={19} textAnchor="middle" fill={C(5)} className="font-mono">C {ok ? `${Math.round(deg(t.C))}°` : ""}</text>
        <Handle p={pA} label="A" onMove={move(setA, "A")} color="var(--ink)" />
        <Handle p={pB} label="B" onMove={move(setB, "B")} color="var(--ink)" />
        <Handle p={pC} label="C" onMove={move(setC, "C")} />
      </svg>
    </Frame>
  );
}

export const demo: TriangleSolverProps = { mode: "free", circle: true };
