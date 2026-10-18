"use client";
// @visual ssr
// @height 380
import { useState } from "react";
import { Frame, Slider, fmt } from "../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { angleSum } from "@/lib/math/trig";

const D = Math.PI / 180;
const C = (n: number) => `var(--link-${n})`;

export type IdentityTriangleProps = {
  /** "pythag": sin²θ + cos²θ = 1 from squares on a right triangle with hypotenuse 1.
   *  "sum": the rectangle proof of sin(α+β) and cos(α+β). */
  mode?: "pythag" | "sum";
  /** degrees (pythag mode) */
  theta?: number;
  /** degrees (sum mode); α + β is kept ≤ 85° so the picture stays a rectangle */
  alpha?: number;
  beta?: number;
  title?: string;
  /**
   * on: "theta" | "alpha" | "beta" (degrees), "sin2" (sin²θ), "cos2" (cos²θ),
   * "sinSum" (sin(α+β)), "cosSum" (cos(α+β))
   */
  task?: TaskSpec & { on?: "theta" | "alpha" | "beta" | "sin2" | "cos2" | "sinSum" | "cosSum" };
};

/**
 * Trig identities as pictures. Pythag mode: a right triangle with hypotenuse 1 has legs cos θ
 * and sin θ; the squares on the legs (areas cos²θ, sin²θ) always fill the square on the
 * hypotenuse (area 1), shown again as a bar that always reaches 1.
 * Links (pythag): cos(1) sin(2) theta(3) one(5).
 * Sum mode: a unit hypotenuse at angle α+β, broken into a β-triangle stacked on an α-triangle,
 * fits in a rectangle whose sides read sin(α+β) = sinα cosβ + cosα sinβ and
 * cos(α+β) = cosα cosβ − sinα sinβ.
 * Links (sum): sacb(1) casb(2) sasb(3) cacb(4) sum(5).
 */
export function IdentityTriangle({ mode = "pythag", theta: th0 = 35, alpha: a0 = 30, beta: b0 = 25, title, task }: IdentityTriangleProps) {
  const [theta, setTheta] = useState(th0);
  const [alpha, setAlpha] = useState(a0);
  const [beta, setBeta] = useState(Math.min(b0, 85 - a0));
  const announce = useAnnounce();
  const L = {
    sin: useLink("sin"), cos: useLink("cos"), theta: useLink("theta"), one: useLink("one"),
    sacb: useLink("sacb"), casb: useLink("casb"), sasb: useLink("sasb"), cacb: useLink("cacb"), sum: useLink("sum"),
  };
  const s = Math.sin(theta * D), c = Math.cos(theta * D);
  const id = angleSum(alpha * D, beta * D);
  const value = (() => {
    switch (task?.on) {
      case "alpha": return alpha;
      case "beta": return beta;
      case "sin2": return s * s;
      case "cos2": return c * c;
      case "sinSum": return id.sinSum;
      case "cosSum": return id.cosSum;
      default: return theta;
    }
  })();
  const done = useTask(task, value);
  const w = (on: boolean, base = 3) => (on ? base + 3 : base);

  if (mode === "sum") {
    const S = 240, ox = 70, oy = 290;
    const X = (x: number) => ox + S * x;
    const Y = (y: number) => oy - S * y;
    const ca = Math.cos(alpha * D), sa = Math.sin(alpha * D), cb = Math.cos(beta * D);
    const P: [number, number] = [ca * cb, sa * cb];
    const Q: [number, number] = [id.cosSum, id.sinSum];
    const p = id.parts;
    const setA = (v: number) => { const nb = Math.min(beta, 85 - v); setAlpha(v); setBeta(nb); announce(`α ${v}°, β ${nb}°. sin(α+β) = ${fmt(angleSum(v * D, nb * D).sinSum, 3)}`); };
    const setB = (v: number) => { const nv = Math.min(v, 85 - alpha); setBeta(nv); announce(`β ${nv}°. sin(α+β) = ${fmt(angleSum(alpha * D, nv * D).sinSum, 3)}`); };
    const arc = (r: number, from: number, to: number, cx: number, cy: number) =>
      `M${cx + r * Math.cos(from)},${cy - r * Math.sin(from)} A${r},${r} 0 0 0 ${cx + r * Math.cos(to)},${cy - r * Math.sin(to)}`;
    return (
      <Frame
        title={title ?? "sin(α+β) and cos(α+β) in a rectangle"}
        desc={`α = ${alpha}°, β = ${beta}°. Right side: sinα cosβ ${fmt(p.sa_cb, 3)} plus cosα sinβ ${fmt(p.ca_sb, 3)} equals sin(α+β) ${fmt(id.sinSum, 3)}. Top: cos(α+β) ${fmt(id.cosSum, 3)} plus sinα sinβ ${fmt(p.sa_sb, 3)} equals cosα cosβ ${fmt(p.ca_cb, 3)}.`}
        controls={
          <>
            <Slider label="α" value={alpha} min={5} max={75} step={1} onChange={setA} format={(v) => `${v}°`} color={C(1)} />
            <Slider label="β" value={beta} min={5} max={80} step={1} onChange={setB} format={(v) => `${v}°`} color={C(2)} />
            <p className="w-full font-mono text-sm tabular-nums">
              <span style={{ color: C(5) }}>sin(α+β) {fmt(id.sinSum, 3)}</span> = <span style={{ color: C(1) }}>{fmt(p.sa_cb, 3)}</span> + <span style={{ color: C(2) }}>{fmt(p.ca_sb, 3)}</span>
              <br />
              <span style={{ color: C(5) }}>cos(α+β) {fmt(id.cosSum, 3)}</span> = <span style={{ color: C(4) }}>{fmt(p.ca_cb, 3)}</span> − <span style={{ color: C(3) }}>{fmt(p.sa_sb, 3)}</span>
            </p>
          </>
        }
      >
        <TaskBanner task={task} done={done} />
        <svg viewBox="0 30 420 290" className="mx-auto w-full max-w-2xl select-none">
          {/* rectangle */}
          <rect x={X(0)} y={Y(id.sinSum)} width={S * P[0]} height={S * id.sinSum} fill="none" stroke="var(--line)" strokeWidth={1.5} />
          {/* α triangle: O, (P.x, 0), P */}
          <path d={`M${X(0)},${Y(0)} L${X(P[0])},${Y(0)} L${X(P[0])},${Y(P[1])} Z`} fill="var(--link-1)" fillOpacity={0.08} stroke="none" />
          {/* β triangle: O, P, Q */}
          <path d={`M${X(0)},${Y(0)} L${X(P[0])},${Y(P[1])} L${X(Q[0])},${Y(Q[1])} Z`} fill="var(--link-2)" fillOpacity={0.1} stroke="none" />
          {/* bottom: cosα cosβ */}
          <line x1={X(0)} y1={Y(0)} x2={X(P[0])} y2={Y(0)} stroke={C(4)} strokeWidth={w(L.cacb.on)} {...L.cacb.props} />
          <text x={X(P[0] / 2)} y={Y(0) + 18} textAnchor="middle" fontSize={15} fill={C(4)} className="font-mono">cosα·cosβ</text>
          {/* right side: sinα cosβ (lower) + cosα sinβ (upper) */}
          <line x1={X(P[0])} y1={Y(0)} x2={X(P[0])} y2={Y(P[1])} stroke={C(1)} strokeWidth={w(L.sacb.on)} {...L.sacb.props} />
          <line x1={X(P[0])} y1={Y(P[1])} x2={X(P[0])} y2={Y(Q[1])} stroke={C(2)} strokeWidth={w(L.casb.on)} {...L.casb.props} />
          <text x={X(P[0]) + 8} y={Y(P[1] / 2) + 4} fontSize={15} fill={C(1)} className="font-mono">sinα·cosβ</text>
          <text x={X(P[0]) + 8} y={Y((P[1] + Q[1]) / 2) + 4} fontSize={15} fill={C(2)} className="font-mono">cosα·sinβ</text>
          {/* top: cos(α+β) (left of Q) + sinα sinβ (right of Q) */}
          <line x1={X(0)} y1={Y(Q[1])} x2={X(Q[0])} y2={Y(Q[1])} stroke={C(5)} strokeWidth={w(L.sum.on, 2)} strokeDasharray="5 4" {...L.sum.props} />
          <line x1={X(Q[0])} y1={Y(Q[1])} x2={X(P[0])} y2={Y(Q[1])} stroke={C(3)} strokeWidth={w(L.sasb.on)} {...L.sasb.props} />
          <text x={X(Q[0] / 2)} y={Y(Q[1]) - 8} textAnchor="middle" fontSize={15} fill={C(5)} className="font-mono">cos(α+β)</text>
          <text x={X((Q[0] + P[0]) / 2)} y={Y(Q[1]) - 8} textAnchor="middle" fontSize={15} fill={C(3)} className="font-mono">sinα·sinβ</text>
          {/* left: sin(α+β) height */}
          <line x1={X(0)} y1={Y(0)} x2={X(0)} y2={Y(Q[1])} stroke={C(5)} strokeWidth={w(L.sum.on, 2)} strokeDasharray="5 4" {...L.sum.props} />
          <text x={X(0) - 8} y={Y(Q[1] / 2)} textAnchor="end" fontSize={15} fill={C(5)} className="font-mono">
            <tspan x={X(0) - 8}>sin</tspan>
            <tspan x={X(0) - 8} dy={14}>(α+β)</tspan>
          </text>
          {/* the three hypotenuses */}
          <line x1={X(0)} y1={Y(0)} x2={X(P[0])} y2={Y(P[1])} stroke="var(--ink)" strokeWidth={2} />
          <line x1={X(P[0])} y1={Y(P[1])} x2={X(Q[0])} y2={Y(Q[1])} stroke="var(--ink)" strokeWidth={2} />
          <line x1={X(0)} y1={Y(0)} x2={X(Q[0])} y2={Y(Q[1])} stroke={C(5)} strokeWidth={w(L.sum.on, 3)} {...L.sum.props} />
          <text x={X(Q[0] / 2) - 10} y={Y(Q[1] / 2) - 4} fontSize={16} fill={C(5)} textAnchor="end" className="font-mono">1</text>
          <text x={X(P[0] / 2) + 6} y={Y(P[1] / 2) + 16} fontSize={14} fill="var(--muted)" className="font-mono">cosβ</text>
          <text x={X((P[0] + Q[0]) / 2) - 6} y={Y((P[1] + Q[1]) / 2) + 2} fontSize={14} fill="var(--muted)" textAnchor="end" className="font-mono">sinβ</text>
          {/* angles at O */}
          <path d={arc(44, 0, alpha * D, X(0), Y(0))} fill="none" stroke={C(1)} strokeWidth={2} />
          <path d={arc(58, alpha * D, (alpha + beta) * D, X(0), Y(0))} fill="none" stroke={C(2)} strokeWidth={2} />
          <text x={X(0) + 52 * Math.cos((alpha / 2) * D)} y={Y(0) - 52 * Math.sin((alpha / 2) * D) + 4} fontSize={15} fill={C(1)}>α</text>
          <text x={X(0) + 68 * Math.cos((alpha + beta / 2) * D)} y={Y(0) - 68 * Math.sin((alpha + beta / 2) * D) + 4} fontSize={15} fill={C(2)}>β</text>
          {/* right angle at P */}
          {(() => {
            const u = [Math.cos(alpha * D), Math.sin(alpha * D)], n = [-u[1], u[0]], k = 9 / S;
            const a = [P[0] - u[0] * k, P[1] - u[1] * k], b = [a[0] + n[0] * k, a[1] + n[1] * k], d = [P[0] + n[0] * k, P[1] + n[1] * k];
            return <path d={`M${X(a[0])},${Y(a[1])} L${X(b[0])},${Y(b[1])} L${X(d[0])},${Y(d[1])}`} fill="none" stroke="var(--muted)" />;
          })()}
          <circle cx={X(P[0])} cy={Y(P[1])} r={3.5} fill="var(--ink)" />
          <circle cx={X(Q[0])} cy={Y(Q[1])} r={5} fill="var(--accent)" />
        </svg>
      </Frame>
    );
  }

  // ── pythag mode ──
  const S = 110, ox = 150, oy = 190;
  const X = (x: number) => ox + S * x;
  const Y = (y: number) => oy - S * y;
  const poly = (pts: number[][]) => "M" + pts.map(([x, y]) => `${X(x).toFixed(1)},${Y(y).toFixed(1)}`).join(" L") + " Z";
  const BX = 360, BW = 220, BY = 150;
  const set = (v: number) => {
    setTheta(v);
    const sv = Math.sin(v * D), cv = Math.cos(v * D);
    announce(`θ ${v}°. sin² ${fmt(sv * sv, 3)} plus cos² ${fmt(cv * cv, 3)} equals 1.`);
  };
  return (
    <Frame
      title={title ?? "sin²θ + cos²θ = 1"}
      desc={`θ = ${theta}°. Legs cos θ = ${fmt(c, 3)} and sin θ = ${fmt(s, 3)}; squares ${fmt(c * c, 3)} and ${fmt(s * s, 3)} add to 1.`}
      controls={
        <>
          <Slider label="θ" value={theta} min={1} max={89} step={1} onChange={set} format={(v) => `${v}°`} color={C(3)} />
          <p className="font-mono text-sm tabular-nums">
            <span style={{ color: C(2) }}>sin²θ {fmt(s * s, 3)}</span> + <span style={{ color: C(1) }}>cos²θ {fmt(c * c, 3)}</span> = <span style={{ color: C(5) }}>1</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="grid items-center gap-3 sm:grid-cols-[29fr_26fr]">
      <svg viewBox="30 25 290 285" className="mx-auto w-full max-w-md select-none">
        {/* square on the hypotenuse (area 1) */}
        <path d={poly([[0, 0], [c, s], [c - s, s + c], [-s, c]])} fill={C(5)} fillOpacity={0.1} stroke={C(5)} strokeWidth={w(L.one.on, 1.5)} {...L.one.props} />
        <text x={X((c - s) / 2)} y={Y((s + c) / 2) + 5} textAnchor="middle" fontSize={15} fill={C(5)} className="font-mono">1</text>
        {/* square on cos leg (below) */}
        <path d={poly([[0, 0], [c, 0], [c, -c], [0, -c]])} fill={C(1)} fillOpacity={0.15} stroke={C(1)} strokeWidth={w(L.cos.on, 1.5)} {...L.cos.props} />
        <text x={X(c / 2)} y={Y(-c / 2) + 5} textAnchor="middle" fontSize={13} fill={C(1)} className="font-mono">cos²θ</text>
        {/* square on sin leg (right) */}
        <path d={poly([[c, 0], [c + s, 0], [c + s, s], [c, s]])} fill={C(2)} fillOpacity={0.15} stroke={C(2)} strokeWidth={w(L.sin.on, 1.5)} {...L.sin.props} />
        {s > 0.3 && <text x={X(c + s / 2)} y={Y(s / 2) + 5} textAnchor="middle" fontSize={13} fill={C(2)} className="font-mono">sin²θ</text>}
        {/* triangle */}
        <line x1={X(0)} y1={Y(0)} x2={X(c)} y2={Y(0)} stroke={C(1)} strokeWidth={w(L.cos.on, 3.5)} {...L.cos.props} />
        <line x1={X(c)} y1={Y(0)} x2={X(c)} y2={Y(s)} stroke={C(2)} strokeWidth={w(L.sin.on, 3.5)} {...L.sin.props} />
        <line x1={X(0)} y1={Y(0)} x2={X(c)} y2={Y(s)} stroke={C(5)} strokeWidth={w(L.one.on, 3.5)} {...L.one.props} />
        <path d={`M${X(0.28)},${Y(0)} A${S * 0.28},${S * 0.28} 0 0 0 ${X(0.28 * c)},${Y(0.28 * s)}`} fill="none" stroke={C(3)} strokeWidth={w(L.theta.on, 2)} {...L.theta.props} />
        <text x={X(0.38 * Math.cos((theta * D) / 2))} y={Y(0.38 * Math.sin((theta * D) / 2)) + 4} fontSize={12} fill={C(3)} textAnchor="middle">θ</text>
        <circle cx={X(c)} cy={Y(s)} r={5} fill="var(--accent)" />
      </svg>
      <svg viewBox={`${BX - 10} ${BY - 60} ${BW + 20} 150`} className="mx-auto w-full max-w-sm select-none">
        {/* bar: the two areas always fill exactly 1 */}
        <text x={BX} y={BY - 40} fontSize={12} fill="var(--muted)" className="font-mono">areas, laid end to end</text>
        <rect x={BX} y={BY - 22} width={BW} height={20} fill="none" stroke={C(5)} strokeWidth={1.5} />
        <text x={BX + BW} y={BY - 28} textAnchor="end" fontSize={12} fill={C(5)} className="font-mono">1</text>
        <rect x={BX} y={BY + 8} width={BW * c * c} height={20} fill={C(1)} fillOpacity={0.7} {...L.cos.props} />
        <rect x={BX + BW * c * c} y={BY + 8} width={BW * s * s} height={20} fill={C(2)} fillOpacity={0.7} {...L.sin.props} />
        <text x={BX} y={BY + 46} fontSize={12} fill={C(1)} className="font-mono">cos² {fmt(c * c, 3)}</text>
        <text x={BX + BW} y={BY + 46} textAnchor="end" fontSize={12} fill={C(2)} className="font-mono">sin² {fmt(s * s, 3)}</text>
        <text x={BX} y={BY + 80} fontSize={11} fill="var(--muted)" className="font-mono">legs: cos θ = {fmt(c, 3)}, sin θ = {fmt(s, 3)}</text>
      </svg>
      </div>
    </Frame>
  );
}

export const demo: IdentityTriangleProps = { mode: "pythag" };
