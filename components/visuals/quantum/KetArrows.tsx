"use client";
// @visual view
// @height 600
import { useRef, useState } from "react";
import { Frame, Slider, fmt } from "../shared";
import { Choice, svgXY } from "../fourier/kit";
import { globalPhase, inner, ket2 } from "@/lib/math/quantum-waves";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

/** [θ, φ₀, φ₁]: |amp₀| = cos θ, |amp₁| = sin θ (θ ∈ [0, π/2]), phases in radians. */
type KetSpec = [number, number, number];

export type KetArrowsProps = {
  title?: string;
  /** "ket" (one ket |ψ⟩ as two phase dials + Born bars) or "inner" (also |φ⟩, and ⟨φ|ψ⟩ built head-to-tail). Default "ket". */
  mode?: "ket" | "inner";
  /** |ψ⟩ = cos θ e^{iφ₀}|0⟩ + sin θ e^{iφ₁}|1⟩ as [θ, φ₀, φ₁] (default [π/4, 0, π/2]). */
  psi?: KetSpec;
  /** |φ⟩ in the same format (default [π/4, 0, 0] = (|0⟩ + |1⟩)/√2). Used in "inner" mode. */
  phi?: KetSpec;
  /** Show the global-phase slider γ that multiplies |ψ⟩ by e^{iγ} (default true). */
  globalDial?: boolean;
  /** on: "p0" (|α|², chance of 0), "relphase" (φ₁ − φ₀ of ψ in degrees, 0–360), "overlap" (|⟨φ|ψ⟩|²), "re" (Re⟨φ|ψ⟩), "global" (γ in degrees). */
  task?: TaskSpec & { on?: "p0" | "relphase" | "overlap" | "re" | "global" };
};

const TAU = 2 * Math.PI;
const wrap = (a: number) => ((a % TAU) + TAU) % TAU;
const deg = (a: number) => Math.round((wrap(a) * 180) / Math.PI) % 360;

function Arrow({ x1, y1, x2, y2, color, w = 3, dash, op = 1 }: { x1: number; y1: number; x2: number; y2: number; color: string; w?: number; dash?: string; op?: number }) {
  const L = Math.hypot(x2 - x1, y2 - y1);
  if (L < 1) return <circle cx={x1} cy={y1} r={3} fill={color} opacity={op} />;
  const ux = (x2 - x1) / L;
  const uy = (y2 - y1) / L;
  const h = Math.min(14, L * 0.45);
  const bx = x2 - ux * h;
  const by = y2 - uy * h;
  return (
    <g opacity={op}>
      <line x1={x1} y1={y1} x2={bx} y2={by} stroke={color} strokeWidth={w} strokeDasharray={dash} strokeLinecap="round" />
      <polygon points={`${x2},${y2} ${bx - uy * h * 0.45},${by + ux * h * 0.45} ${bx + uy * h * 0.45},${by - ux * h * 0.45}`} fill={color} />
    </g>
  );
}

/**
 * KetArrows — a two-level ket |ψ⟩ = α|0⟩ + β|1⟩ drawn as two phase dials: each complex amplitude
 * is an arrow whose length is its size and whose angle is its phase. The lengths are tied by
 * |α|² + |β|² = 1 (drag an arrow longer and the other shrinks); the bars show the Born
 * probabilities |α|², |β|². The global-phase dial γ turns both arrows together and changes no
 * probability; the relative phase φ₁ − φ₀ is what matters. In "inner" mode a second ket |φ⟩
 * (dashed blue) appears and the right panel adds the arrows φ̄₀α and φ̄₁β head-to-tail: their sum is
 * ⟨φ|ψ⟩, and |⟨φ|ψ⟩|² is the overlap. Drag arrow tips or use the sliders. Links: "a" (2 green, α),
 * "b" (4 pink, β), "psi" (both ψ arrows), "phi" (1 blue, |φ⟩), "inner" (5 accent, ⟨φ|ψ⟩), "gamma"
 * (3 yellow, global phase).
 */
export function KetArrows({ title = "A ket is a list of arrows", mode = "ket", psi = [Math.PI / 4, 0, Math.PI / 2], phi = [Math.PI / 4, 0, 0], globalDial = true, task }: KetArrowsProps) {
  const announce = useAnnounce();
  const [ps, setPs] = useState<KetSpec>(psi);
  const [ph, setPh] = useState<KetSpec>(phi);
  const [g, setG] = useState(0);
  const [edit, setEdit] = useState<"psi" | "phi">("psi");
  const svg = useRef<SVGSVGElement>(null);
  const drag = useRef<number | null>(null);
  const lA = useLink("a");
  const lB = useLink("b");
  const lPsi = useLink("psi");
  const lPhi = useLink("phi");
  const lIn = useLink("inner");
  const lG = useLink("gamma");

  const inn = mode === "inner";
  const kPsi = globalPhase(ket2(Math.cos(ps[0]), ps[1], Math.sin(ps[0]), ps[2]), g);
  const kPhi = ket2(Math.cos(ph[0]), ph[1], Math.sin(ph[0]), ph[2]);
  const ip = inner(kPhi, kPsi);
  const overlap = ip.re ** 2 + ip.im ** 2;
  const t0 = { re: kPhi[0].re * kPsi[0].re + kPhi[0].im * kPsi[0].im, im: kPhi[0].re * kPsi[0].im - kPhi[0].im * kPsi[0].re };
  const p0 = Math.cos(ps[0]) ** 2;

  const cur = inn && edit === "phi" ? ph : ps;
  const setCur = inn && edit === "phi" ? setPh : setPs;

  // geometry
  const W = 800;
  const H = inn ? 372 : 350;
  const R = 95;
  const cy = 170;
  const dials = inn ? [110, 330] : [230, 570];
  const IPX = 620;
  const IR = 120;

  const onPointer = (e: React.PointerEvent) => {
    const [x, y] = svgXY(svg.current!, e);
    let i = drag.current;
    if (i === null) {
      i = dials.findIndex((cx) => Math.hypot(x - cx, y - cy) < R + 25);
      if (i < 0) return;
      drag.current = i;
      (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
    }
    const dx = x - dials[i];
    const dy = cy - y;
    const r = Math.min(1, Math.hypot(dx, dy) / R);
    const a = wrap(Math.atan2(dy, dx) - (edit === "psi" || !inn ? g : 0));
    setCur((s) => (i === 0 ? [Math.acos(r), a, s[2]] : [Math.asin(r), s[1], a]));
  };
  const endDrag = () => {
    if (drag.current !== null) announce(`Chance of 0 is ${fmt(p0 * 100, 0)} percent; relative phase ${deg(ps[2] - ps[1])} degrees.`);
    drag.current = null;
  };

  const value = !task
    ? NaN
    : task.on === "relphase"
      ? deg(ps[2] - ps[1])
      : task.on === "overlap"
        ? overlap
        : task.on === "re"
          ? ip.re
          : task.on === "global"
            ? deg(g)
            : p0;
  const done = useTask(task, value);

  const status = `psi has chance ${fmt(p0 * 100, 0)}% of 0 and ${fmt((1 - p0) * 100, 0)}% of 1, relative phase ${deg(ps[2] - ps[1])} degrees, global phase ${deg(g)} degrees.${inn ? ` Inner product ⟨φ|ψ⟩ = ${fmt(ip.re)} + ${fmt(ip.im)}i, overlap ${fmt(overlap, 3)}.` : ""}`;

  const amp = (k: { re: number; im: number }, cx: number) => ({ x: cx + k.re * R, y: cy - k.im * R });
  const colA = "var(--link-2)";
  const colB = "var(--link-4)";
  const hiPsi = lPsi.on;

  return (
    <Frame
      title={title}
      desc={status}
      controls={
        <>
          {inn && (
            <Choice
              label="Edit"
              value={edit}
              options={[
                { id: "psi", label: "|ψ⟩" },
                { id: "phi", label: "|φ⟩" },
              ]}
              onChange={setEdit}
            />
          )}
          <Slider label={inn && edit === "phi" ? "φ: balance" : "balance θ"} value={cur[0]} min={0} max={Math.PI / 2} step={0.01} onChange={(v) => setCur((s) => [v, s[1], s[2]])} format={(v) => `${fmt(Math.cos(v) ** 2 * 100, 0)}:${fmt(Math.sin(v) ** 2 * 100, 0)}`} />
          <Slider label="phase of |0⟩" value={cur[1]} min={0} max={TAU} step={0.01} onChange={(v) => setCur((s) => [s[0], v, s[2]])} format={(v) => `${deg(v)}°`} color={colA} />
          <Slider label="phase of |1⟩" value={cur[2]} min={0} max={TAU} step={0.01} onChange={(v) => setCur((s) => [s[0], s[1], v])} format={(v) => `${deg(v)}°`} color={colB} />
          {globalDial && <Slider label="global phase γ" value={g} min={0} max={TAU} step={0.01} onChange={setG} format={(v) => `${deg(v)}°`} color="var(--link-3)" />}
          <p className="w-full font-mono text-sm tabular-nums">
            <span style={{ color: colA }}>|α|² = {fmt(p0, 3)}</span>
            {"  "}
            <span style={{ color: colB }}>|β|² = {fmt(1 - p0, 3)}</span>
            {"  "}
            <span className="text-muted">relative phase {deg(ps[2] - ps[1])}°</span>
            {inn && (
              <>
                <br />
                <span style={{ color: "var(--accent)" }}>
                  ⟨φ|ψ⟩ = {fmt(ip.re, 3)} {ip.im < 0 ? "−" : "+"} {fmt(Math.abs(ip.im), 3)}i
                </span>
                {"  "}|⟨φ|ψ⟩|² = {fmt(overlap, 3)}
              </>
            )}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg
        ref={svg}
        viewBox={`0 0 ${W} ${H}`}
        className="w-full touch-none select-none"
        role="img"
        aria-label={`Phase dials. ${status}`}
        onPointerDown={onPointer}
        onPointerMove={(e) => drag.current !== null && onPointer(e)}
        onPointerUp={endDrag}
        onPointerCancel={endDrag}
      >
        {dials.map((cx, i) => {
          const a = amp(kPsi[i], cx);
          const b = amp(kPhi[i], cx);
          const col = i === 0 ? colA : colB;
          const l = i === 0 ? lA : lB;
          const big = l.on || hiPsi;
          const mag = Math.hypot(kPsi[i].re, kPsi[i].im);
          const pa = Math.atan2(kPsi[i].im, kPsi[i].re);
          return (
            <g key={i}>
              <circle cx={cx} cy={cy} r={R} fill="none" stroke="var(--line)" />
              <line x1={cx - R - 8} x2={cx + R + 8} y1={cy} y2={cy} stroke="var(--line)" strokeDasharray="2 5" />
              <line x1={cx} x2={cx} y1={cy - R - 8} y2={cy + R + 8} stroke="var(--line)" strokeDasharray="2 5" />
              <text x={cx} y={cy - R - 16} fontSize={34} textAnchor="middle" fill={col}>
                {i === 0 ? "α (on |0⟩)" : "β (on |1⟩)"}
              </text>
              <text x={cx + R + 4} y={cy - 6} fontSize={26} fill="var(--muted)">
                Re
              </text>
              <text x={cx + 6} y={cy - R + 24} fontSize={26} fill="var(--muted)">
                Im
              </text>
              {mag > 0.05 && (
                <path
                  d={`M${cx + 28},${cy} A28,28 0 ${wrap(pa) > Math.PI ? 1 : 0} 0 ${cx + 28 * Math.cos(pa)},${cy - 28 * Math.sin(pa)}`}
                  fill="none"
                  stroke={col}
                  strokeWidth={1.5}
                  opacity={0.7}
                />
              )}
              {inn && (
                <g {...lPhi.props}>
                  <Arrow x1={cx} y1={cy} x2={b.x} y2={b.y} color="var(--link-1)" w={lPhi.on ? 4 : 2.5} dash="6 5" />
                </g>
              )}
              <g {...l.props}>
                <Arrow x1={cx} y1={cy} x2={a.x} y2={a.y} color={col} w={big ? 6 : 4} />
                <circle cx={a.x} cy={a.y} r={10} fill="transparent" />
              </g>
              {/* Born bar */}
              {!inn && (
                <g>
                  <rect x={cx - R} y={cy + R + 18} width={2 * R} height={14} rx={4} fill="var(--line)" opacity={0.4} />
                  <rect x={cx - R} y={cy + R + 18} width={2 * R * mag * mag} height={14} rx={4} fill={col} />
                  <text x={cx} y={cy + R + 62} fontSize={30} textAnchor="middle" fill="var(--muted)">
                    chance {fmt(mag * mag * 100, 0)}%
                  </text>
                </g>
              )}
            </g>
          );
        })}
        {globalDial && (
          <g {...lG.props}>
            <circle cx={dials[0] - R + 10} cy={cy + R - 4} r={lG.on ? 9 : 7} fill="none" stroke="var(--link-3)" strokeWidth={2} />
            <line x1={dials[0] - R + 10} y1={cy + R - 4} x2={dials[0] - R + 10 + 7 * Math.cos(g)} y2={cy + R - 4 - 7 * Math.sin(g)} stroke="var(--link-3)" strokeWidth={2} />
            <text x={dials[0] - R + 22} y={cy + R + 4} fontSize={26} fill="var(--link-3)">
              γ
            </text>
          </g>
        )}
        {inn && (
          <g>
            <circle cx={IPX} cy={cy} r={IR} fill="none" stroke="var(--line)" />
            <line x1={IPX - IR - 8} x2={IPX + IR + 8} y1={cy} y2={cy} stroke="var(--line)" strokeDasharray="2 5" />
            <line x1={IPX} x2={IPX} y1={cy - IR - 8} y2={cy + IR + 8} stroke="var(--line)" strokeDasharray="2 5" />
            <text x={IPX} y={cy - IR - 16} fontSize={32} textAnchor="middle" fill="var(--accent)">
              ⟨φ|ψ⟩ = φ̄₀α + φ̄₁β
            </text>
            <Arrow x1={IPX} y1={cy} x2={IPX + t0.re * IR} y2={cy - t0.im * IR} color={colA} w={3} op={0.8} />
            <Arrow x1={IPX + t0.re * IR} y1={cy - t0.im * IR} x2={IPX + ip.re * IR} y2={cy - ip.im * IR} color={colB} w={3} op={0.8} />
            <g {...lIn.props}>
              <Arrow x1={IPX} y1={cy} x2={IPX + ip.re * IR} y2={cy - ip.im * IR} color="var(--accent)" w={lIn.on ? 7 : 5} />
            </g>
            <rect x={IPX - IR} y={cy + IR + 22} width={2 * IR} height={14} rx={4} fill="var(--line)" opacity={0.4} />
            <rect x={IPX - IR} y={cy + IR + 22} width={2 * IR * overlap} height={14} rx={4} fill="var(--accent)" />
            <text x={IPX} y={cy + IR + 66} fontSize={30} textAnchor="middle" fill="var(--muted)">
              overlap |⟨φ|ψ⟩|² = {fmt(overlap * 100, 0)}%
            </text>
          </g>
        )}
      </svg>
    </Frame>
  );
}

export const demo: KetArrowsProps = { mode: "inner" };
