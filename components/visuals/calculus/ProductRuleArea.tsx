"use client";
// @visual view
// @height 470
import { useMemo, useState } from "react";
import { Frame, Slider, fmt } from "../shared";
import { useExprFn } from "@/lib/math/useExpr";
import { derivative } from "@/lib/math/calculus";
import { chainFactors, productPieces } from "@/lib/math/calctech";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

const ZERO = () => 0;

export type ProductRuleAreaProps = {
  /** "product": a rectangle u(x)·v(x) that grows; "chain": two stretch machines x → u = g(x) → y = f(u). */
  mode?: "product" | "chain";
  /** product mode: the two side lengths, expressions in x (should be ≥ 0 and increasing on the range). */
  u?: string;
  v?: string;
  /** chain mode: inner g and outer f, both written as expressions in x. */
  inner?: string;
  outer?: string;
  x?: number;
  xMin?: number;
  xMax?: number;
  /** the nudge Δx */
  dx?: number;
  title?: string;
  /**
   * task on: "x"; "dx"; "corner" (Δu·Δv, product mode); "rate" (Δ(uv)/Δx or Δy/Δx);
   * "derivative" (exact (uv)′ or (f∘g)′ at x).
   */
  task?: TaskSpec & { on: "x" | "dx" | "corner" | "rate" | "derivative" };
};

/**
 * Derivative rules as pictures. Product mode: a rectangle with sides u and v; nudge x by Δx and
 * it gains a strip v·Δu (link "vdu", slot 1), a strip u·Δv (link "udv", slot 2) and a tiny corner
 * Δu·Δv (link "corner", slot 3) that vanishes as Δx → 0. Chain mode: three zoom windows of the
 * same scale on the x, u and y lines; the nudge Δx (link "dx", slot 3) is stretched by g′(x)
 * (link "gp", slot 1) and then by f′(u) (link "fp", slot 2) into Δy (link "dy", slot 5).
 */
export function ProductRuleArea({
  mode = "product",
  u: uExpr = "x",
  v: vExpr = "x^2/2",
  inner = "x^2",
  outer = "sin(x)",
  x: x0 = 1.5,
  xMin = 0.5,
  xMax = 2.5,
  dx: dx0 = 0.4,
  title,
  task,
}: ProductRuleAreaProps) {
  const [x, setX] = useState(x0);
  const [dx, setDx] = useState(dx0);
  const announce = useAnnounce();
  const fu = useExprFn(mode === "product" ? uExpr : inner, {}, ZERO) ?? ZERO;
  const fv = useExprFn(mode === "product" ? vExpr : outer, {}, ZERO) ?? ZERO;

  const prod = useMemo(() => {
    const u = fu(x);
    const v = fv(x);
    const p = productPieces(u, v, fu(x + dx) - u, fv(x + dx) - v);
    return { u, v, du: fu(x + dx) - u, dv: fv(x + dx) - v, ...p, exact: derivative(fu, x) * v + u * derivative(fv, x) };
  }, [fu, fv, x, dx]);
  const chain = useMemo(() => {
    const c = chainFactors(fv, fu, x);
    const du = fu(x + dx) - c.u;
    const dy = fv(fu(x + dx)) - c.y;
    return { ...c, du, dy };
  }, [fu, fv, x, dx]);

  const isProd = mode === "product";
  const rate = isProd ? prod.total / dx : chain.dy / dx;
  const exact = isProd ? prod.exact : chain.total;
  const value =
    task?.on === "x" ? x : task?.on === "dx" ? dx : task?.on === "corner" ? prod.corner : task?.on === "rate" ? rate : exact;
  const done = useTask(task, value);

  const L = {
    vdu: useLink("vdu"),
    udv: useLink("udv"),
    corner: useLink("corner"),
    dx: useLink("dx"),
    gp: useLink("gp"),
    fp: useLink("fp"),
    dy: useLink("dy"),
  };

  const desc = isProd
    ? `Rectangle ${fmt(prod.u)} by ${fmt(prod.v)}. Nudging x by ${fmt(dx)} adds strips ${fmt(prod.vdu, 3)} and ${fmt(prod.udv, 3)} and a corner ${fmt(prod.corner, 3)}.`
    : `x = ${fmt(x)}, u = ${fmt(chain.u)}, y = ${fmt(chain.y)}. The inner machine stretches by ${fmt(chain.gp)}, the outer by ${fmt(chain.fp)}; together ${fmt(chain.total)}.`;

  return (
    <Frame
      title={title ?? (isProd ? "The product rule: a growing rectangle" : "The chain rule: stretch machines")}
      desc={desc}
      controls={
        <>
          <Slider
            label="x"
            value={x}
            min={xMin}
            max={xMax}
            step={0.05}
            format={(t) => fmt(t)}
            onChange={(t) => {
              setX(t);
              announce(`x = ${fmt(t)}`);
            }}
          />
          <Slider
            label="Δx"
            color="var(--link-3)"
            value={dx}
            min={0.01}
            max={0.5}
            step={0.01}
            format={(t) => fmt(t)}
            onChange={(t) => {
              setDx(t);
              if (isProd) announce(`Δx = ${fmt(t)}. Corner piece ${fmt(productPieces(prod.u, prod.v, fu(x + t) - prod.u, fv(x + t) - prod.v).corner, 4)}`);
              else announce(`Δx = ${fmt(t)}`);
            }}
          />
          <p className="w-full font-mono text-sm tabular-nums">
            {isProd ? (
              <>
                Δ(uv) = <span style={{ color: "var(--link-1)" }}>v·Δu {fmt(prod.vdu, 3)}</span> +{" "}
                <span style={{ color: "var(--link-2)" }}>u·Δv {fmt(prod.udv, 3)}</span> +{" "}
                <span style={{ color: "var(--link-3)" }}>Δu·Δv {fmt(prod.corner, 4)}</span>
                <br />
                <span className="text-muted">
                  Δ(uv)/Δx = {fmt(rate, 3)} → (uv)′ = u′v + uv′ = {fmt(exact, 3)}
                </span>
              </>
            ) : (
              <>
                Δy/Δx = <span style={{ color: "var(--link-1)" }}>Δu/Δx {fmt(chain.du / dx, 3)}</span> ×{" "}
                <span style={{ color: "var(--link-2)" }}>Δy/Δu {fmt(chain.du ? chain.dy / chain.du : chain.fp, 3)}</span> ={" "}
                <span style={{ color: "var(--accent)" }}>{fmt(rate, 3)}</span>
                <br />
                <span className="text-muted">
                  exact: g′(x) {fmt(chain.gp, 3)} × f′(u) {fmt(chain.fp, 3)} = {fmt(exact, 3)}
                </span>
              </>
            )}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {isProd ? (
        <ProductPicture fu={fu} fv={fv} xMax={xMax} p={prod} dx={dx} L={L} />
      ) : (
        <ChainPicture x={x} dx={dx} c={chain} L={L} />
      )}
    </Frame>
  );
}

type Lk = ReturnType<typeof useLink>;
const W = 360;
const H = 300;

function ProductPicture({
  fu,
  fv,
  xMax,
  p,
  dx,
  L,
}: {
  fu: (x: number) => number;
  fv: (x: number) => number;
  xMax: number;
  p: { u: number; v: number; du: number; dv: number; vdu: number; udv: number; corner: number };
  dx: number;
  L: Record<string, Lk>;
}) {
  // fixed scale: the biggest rectangle on the range (+ largest nudge) fits
  const umax = Math.max(0.5, fu(xMax + 0.5), p.u + p.du);
  const vmax = Math.max(0.5, fv(xMax + 0.5), p.v + p.dv);
  const s = Math.min((W - 70) / umax, (H - 50) / vmax);
  const ox = 40;
  const oy = H - 30;
  const X = (a: number) => ox + a * s;
  const Y = (b: number) => oy - b * s;
  const du = Math.max(0, p.du);
  const dv = Math.max(0, p.dv);
  const glow = (l: Lk) => (l.on ? 3 : 1.2);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label="Rectangle with sides u and v and the strips added by a nudge">
      {/* original rectangle */}
      <rect x={X(0)} y={Y(p.v)} width={p.u * s} height={p.v * s} fill="var(--ink)" fillOpacity={0.08} stroke="var(--muted)" strokeWidth={1.5} />
      <text x={X(p.u / 2)} y={Y(p.v / 2) + 5} textAnchor="middle" fontSize={16} fill="var(--ink)" className="font-mono">
        u·v
      </text>
      {/* v·du strip (right) */}
      <rect
        x={X(p.u)}
        y={Y(p.v)}
        width={du * s}
        height={p.v * s}
        fill="var(--link-1)"
        fillOpacity={L.vdu.on ? 0.7 : 0.4}
        stroke="var(--link-1)"
        strokeWidth={glow(L.vdu)}
        {...(L.vdu.props as React.SVGProps<SVGRectElement>)}
      />
      {/* u·dv strip (top) */}
      <rect
        x={X(0)}
        y={Y(p.v + dv)}
        width={p.u * s}
        height={dv * s}
        fill="var(--link-2)"
        fillOpacity={L.udv.on ? 0.7 : 0.4}
        stroke="var(--link-2)"
        strokeWidth={glow(L.udv)}
        {...(L.udv.props as React.SVGProps<SVGRectElement>)}
      />
      {/* corner */}
      <rect
        x={X(p.u)}
        y={Y(p.v + dv)}
        width={du * s}
        height={dv * s}
        fill="var(--link-3)"
        fillOpacity={L.corner.on ? 0.9 : 0.6}
        stroke="var(--link-3)"
        strokeWidth={glow(L.corner)}
        {...(L.corner.props as React.SVGProps<SVGRectElement>)}
      />
      {/* side labels */}
      <text x={X(p.u / 2)} y={oy + 20} textAnchor="middle" fontSize={13} fill="var(--ink)" className="font-mono">
        u = {fmt(p.u)}
      </text>
      <text x={X(p.u + du / 2)} y={oy + 20} textAnchor="middle" fontSize={12} fill="var(--link-1)" className="font-mono">
        {du * s > 18 ? "Δu" : ""}
      </text>
      <text x={ox - 6} y={Y(p.v / 2) + 4} textAnchor="end" fontSize={13} fill="var(--ink)" className="font-mono">
        v
      </text>
      <text x={ox - 6} y={Y(p.v / 2) + 20} textAnchor="end" fontSize={11} fill="var(--muted)" className="font-mono">
        {fmt(p.v)}
      </text>
      {dv * s > 14 && (
        <text x={ox - 6} y={Y(p.v + dv / 2) + 4} textAnchor="end" fontSize={12} fill="var(--link-2)" className="font-mono">
          Δv
        </text>
      )}
      <text x={W - 6} y={16} textAnchor="end" fontSize={11} fill="var(--muted)" className="font-mono">
        Δx = {fmt(dx)}
      </text>
    </svg>
  );
}

function ChainPicture({
  x,
  dx,
  c,
  L,
}: {
  x: number;
  dx: number;
  c: { u: number; y: number; gp: number; fp: number; du: number; dy: number };
  L: Record<string, Lk>;
}) {
  // three zoom windows with the SAME scale, centred on the current value
  const span = 3; // units shown in each window
  const s = (W - 40) / span;
  const rows = [
    { name: "x", val: x, d: dx, color: "var(--link-3)", link: L.dx, y: 50 },
    { name: "u = g(x)", val: c.u, d: c.du, color: "var(--link-1)", link: L.gp, y: 150 },
    { name: "y = f(u)", val: c.y, d: c.dy, color: "var(--accent)", link: L.dy, y: 250 },
  ];
  const cx = 20 + (W - 40) * 0.35; // current value sits here; nudges extend right (or left if negative)
  const tickX = (val: number, k: number) => cx + (k - val) * s;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label="A nudge passing through two stretch machines">
      {rows.map((r, i) => {
        const first = Math.ceil((r.val - span) * 2) / 2;
        const ticks = Array.from({ length: span * 4 + 2 }, (_, k) => first + k / 2).filter((k) => {
          const px = tickX(r.val, k);
          return px >= 20 && px <= W - 20;
        });
        const x1 = cx;
        const x2 = Math.max(20, Math.min(W - 20, cx + r.d * s));
        return (
          <g key={i}>
            <line x1={20} x2={W - 20} y1={r.y} y2={r.y} stroke="var(--line)" strokeWidth={2} />
            {ticks.map((k) => (
              <g key={k}>
                <line x1={tickX(r.val, k)} x2={tickX(r.val, k)} y1={r.y - 4} y2={r.y + 4} stroke="var(--muted)" />
                {Number.isInteger(k) && (
                  <text x={tickX(r.val, k)} y={r.y + 18} textAnchor="middle" fontSize={12} fill="var(--muted)" className="font-mono">
                    {fmt(k)}
                  </text>
                )}
              </g>
            ))}
            <g {...(r.link.props as React.SVGProps<SVGGElement>)}>
              <line x1={x1} x2={x2} y1={r.y} y2={r.y} stroke={r.color} strokeWidth={r.link.on ? 9 : 6} strokeLinecap="round" />
              <circle cx={x1} cy={r.y} r={6} fill={r.color} stroke="var(--surface)" strokeWidth={2} />
            </g>
            <text x={20} y={r.y - 14} fontSize={12} fill="var(--ink)" className="font-mono">
              {r.name} = {fmt(r.val, 3)}
            </text>
            <text x={W - 20} y={r.y - 14} textAnchor="end" fontSize={12} fill={r.color} className="font-mono">
              Δ = {fmt(r.d, 3)}
            </text>
          </g>
        );
      })}
      {/* the two machines */}
      {[
        { y: 100, label: `g′(x) ≈ ×${fmt(c.gp, 2)}`, color: "var(--link-1)", link: L.gp },
        { y: 200, label: `f′(u) ≈ ×${fmt(c.fp, 2)}`, color: "var(--link-2)", link: L.fp },
      ].map((m, i) => (
        <g key={i} {...(m.link.props as React.SVGProps<SVGGElement>)}>
          <Gear cx={W / 2 - 78} cy={m.y} color={m.color} turn={i ? c.u : x} on={m.link.on} />
          <rect x={W / 2 - 58} y={m.y - 13} width={136} height={26} rx={8} fill="var(--surface)" stroke={m.color} strokeWidth={m.link.on ? 3 : 1.5} />
          <text x={W / 2 + 10} y={m.y + 5} textAnchor="middle" fontSize={13} fill={m.color} className="font-mono">
            {m.label}
          </text>
        </g>
      ))}
    </svg>
  );
}

function Gear({ cx, cy, color, turn, on }: { cx: number; cy: number; color: string; turn: number; on: boolean }) {
  const teeth = 8;
  const pts = Array.from({ length: teeth * 2 }, (_, k) => {
    const a = (k * Math.PI) / teeth + turn;
    const r = k % 2 ? 9 : 13;
    return `${cx + r * Math.cos(a)},${cy + r * Math.sin(a)}`;
  }).join(" ");
  return (
    <g aria-hidden>
      <polygon points={pts} fill="none" stroke={color} strokeWidth={on ? 3 : 1.8} strokeLinejoin="round" />
      <circle cx={cx} cy={cy} r={3} fill={color} />
    </g>
  );
}

export const demo: ProductRuleAreaProps = {};
