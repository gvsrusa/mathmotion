"use client";
// @visual view
// @height 560
import { useMemo, useState } from "react";
import { Line, Plot, Point } from "mafs";
import { Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { type View } from "../Plane";
import { CalcPlane as Plane } from "./CalcPlane";
import { useExprFn } from "@/lib/math/useExpr";
import { boxOptimum, boxVolume, boxVolumeDeriv, ladder, motion } from "@/lib/math/calctech";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

const ZERO = () => 0;

export type OptimizerProps = {
  /** "box": fold an open box and graph V and V′; "ladder": related rates; "motion": s, v, a of a moving dot. */
  mode?: "box" | "ladder" | "motion";
  /** box: sheet width and height */
  W?: number;
  H?: number;
  /** box: starting cut size */
  x?: number;
  /** ladder: length L and the speed the foot slides out (dx/dt) */
  L?: number;
  rate?: number;
  /** motion: position s(t) as an expression in t, and the time range [0, tMax] */
  s?: string;
  tMax?: number;
  /** motion: plot window for the s/v/a graphs */
  view?: View;
  title?: string;
  /**
   * task on — box: "x" (cut), "volume", "slope" (V′). ladder: "x" (foot), "y" (top), "dydt".
   * motion: "t", "s", "v", "a".
   */
  task?: TaskSpec & { on: "x" | "volume" | "slope" | "y" | "dydt" | "t" | "s" | "v" | "a" };
};

/**
 * Derivatives at work. Box mode: cut x×x squares from a W×H sheet, fold, and watch the volume
 * V(x) (link "V", slot 5) peak exactly where its slope V′(x) (link "dV", slot 2) crosses 0; the
 * cut is link "x" (slot 1). Ladder mode: a ladder of length L slides; foot speed dx/dt (link
 * "dxdt", slot 1) and top speed dy/dt (link "dydt", slot 2) obey x·dx/dt + y·dy/dt = 0. Motion
 * mode: a dot moves along a track with position s(t) (link "s", slot 5), velocity v = s′ (link
 * "v", slot 2) and acceleration a = v′ (link "a", slot 4); arrows and graphs share colours.
 */
export function Optimizer(props: OptimizerProps) {
  const mode = props.mode ?? "box";
  return mode === "box" ? <BoxMode {...props} /> : mode === "ladder" ? <LadderMode {...props} /> : <MotionMode {...props} />;
}

// ---------------- box ----------------
function BoxMode({ W = 12, H = 12, x: x0 = 1, title = "Fold a box: when is the volume biggest?", task }: OptimizerProps) {
  const xmax = Math.min(W, H) / 2;
  const [x, setX] = useState(x0);
  const announce = useAnnounce();
  const V = boxVolume(x, W, H);
  const dV = boxVolumeDeriv(x, W, H);
  const best = boxOptimum(W, H);
  const Vbest = boxVolume(best, W, H);
  const done = useTask(task, task?.on === "volume" ? V : task?.on === "slope" ? dV : x);
  const lV = useLink("V");
  const ldV = useLink("dV");
  const lx = useLink("x");
  const yTop = Math.max(Vbest, W * H) * 1.1;
  const view: View = { x: [-0.3, xmax + 0.2], y: [-yTop * 0.45, yTop] };

  // sheet + folded box drawing
  const S = 150 / Math.max(W, H);
  const sw = W * S;
  const sh = H * S;
  const c = x * S;
  // oblique projection for the folded box
  const S2 = 110 / (Math.max(W, H) * 1.25); // folded box gets its own scale so it fits beside the sheet
  const bw = (W - 2 * x) * S2;
  const bd = (H - 2 * x) * S2 * 0.5;
  const bh = x * S2;
  const bx = 185;
  const by = 165;

  return (
    <Frame
      title={title}
      desc={`Cut ${fmt(x)} from each corner of a ${W} by ${H} sheet. Volume ${fmt(V)}; its slope is ${fmt(dV)}.`}
      controls={
        <>
          <Slider
            label="cut x"
            color="var(--link-1)"
            value={x}
            min={0}
            max={xmax}
            step={0.05}
            format={(v) => fmt(v)}
            onChange={(v) => {
              setX(v);
              const d = boxVolumeDeriv(v, W, H);
              announce(`Cut ${fmt(v)}: volume ${fmt(boxVolume(v, W, H))}, ${Math.abs(d) < 3 ? "near the top" : d > 0 ? "still rising" : "falling"}`);
            }}
          />
          <p className="w-full font-mono text-sm tabular-nums">
            <span style={{ color: "var(--accent)" }}>V = {fmt(V)}</span>
            {"  "}
            <span style={{ color: "var(--link-2)" }}>V′ = {fmt(dV)}</span>
            <span className="text-muted"> · {Math.abs(dV) < 3 ? "flat top: V′ ≈ 0" : dV > 0 ? "uphill: V′ > 0" : "downhill: V′ < 0"}</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="grid gap-3 sm:grid-cols-2">
        <svg viewBox="0 0 330 200" className="w-full" role="img" aria-label="The sheet with corners cut, and the folded box">
          {/* sheet */}
          <g transform="translate(10,25)">
            <polygon
              points={`${c},0 ${sw - c},0 ${sw - c},${c} ${sw},${c} ${sw},${sh - c} ${sw - c},${sh - c} ${sw - c},${sh} ${c},${sh} ${c},${sh - c} 0,${sh - c} 0,${c} ${c},${c}`}
              fill="var(--ink)"
              fillOpacity={0.08}
              stroke="var(--ink)"
              strokeWidth={1.5}
            />
            <rect x={c} y={c} width={Math.max(0, sw - 2 * c)} height={Math.max(0, sh - 2 * c)} fill="none" stroke="var(--muted)" strokeDasharray="4 3" />
            {[
              [0, 0],
              [sw - c, 0],
              [0, sh - c],
              [sw - c, sh - c],
            ].map(([a, b], i) => (
              <rect
                key={i}
                x={a}
                y={b}
                width={c}
                height={c}
                fill="var(--link-1)"
                fillOpacity={lx.on ? 0.6 : 0.3}
                stroke="var(--link-1)"
                strokeDasharray="3 2"
                {...(lx.props as React.SVGProps<SVGRectElement>)}
              />
            ))}
            <text x={sw / 2} y={-8} textAnchor="middle" fontSize={11} fill="var(--muted)" className="font-mono">
              {W} × {H} sheet
            </text>
          </g>
          {/* folded box (oblique) */}
          {bw > 0 && bd > 0 && (
            <g stroke="var(--accent)" strokeWidth={lV.on ? 2.5 : 1.5} fill="var(--accent)" {...(lV.props as React.SVGProps<SVGGElement>)}>
              <polygon points={`${bx},${by} ${bx + bw},${by} ${bx + bw + bd},${by - bd} ${bx + bd},${by - bd}`} fillOpacity={0.12} />
              <polygon points={`${bx},${by} ${bx + bw},${by} ${bx + bw},${by - bh} ${bx},${by - bh}`} fillOpacity={0.25} />
              <polygon points={`${bx + bw},${by} ${bx + bw + bd},${by - bd} ${bx + bw + bd},${by - bd - bh} ${bx + bw},${by - bh}`} fillOpacity={0.18} />
              <polyline points={`${bx},${by - bh} ${bx + bd},${by - bd - bh} ${bx + bw + bd},${by - bd - bh}`} fill="none" />
              <line x1={bx + bd} y1={by - bd} x2={bx + bd} y2={by - bd - bh} strokeDasharray="3 3" fillOpacity={0} />
            </g>
          )}
          <text x={bx - 10} y={194} fontSize={11} fill="var(--accent)" className="font-mono">
            V = x(W−2x)(H−2x)
          </text>
        </svg>
        <Plane view={view} height={260}>
          <Plot.OfX y={(t) => boxVolume(t, W, H)} domain={[0, xmax]} color="var(--accent)" weight={lV.on ? 5 : 3} svgPathProps={lV.props as React.SVGProps<SVGPathElement>} />
          <Plot.OfX y={(t) => boxVolumeDeriv(t, W, H)} domain={[0, xmax]} color="var(--link-2)" weight={ldV.on ? 4 : 2} svgPathProps={ldV.props as React.SVGProps<SVGPathElement>} />
          <Line.Segment point1={[x - 0.6, V - 0.6 * dV]} point2={[x + 0.6, V + 0.6 * dV]} color="var(--link-2)" opacity={0.7} />
          <Line.Segment point1={[x, 0]} point2={[x, V]} color="var(--link-1)" style="dashed" />
          <Point x={x} y={V} color="var(--accent)" />
          <Point x={x} y={dV} color="var(--link-2)" />
        </Plane>
      </div>
    </Frame>
  );
}

// ---------------- ladder ----------------
function LadderMode({ L = 5, rate = 1, x: x0 = 1, title = "A sliding ladder: related rates", task }: OptimizerProps) {
  const [x, setX] = useState(x0);
  const [playing, setPlaying] = useState(false);
  const announce = useAnnounce();
  const xMax = L * 0.98;
  useRaf(playing, (dt) => setX((v) => (v + rate * dt * 0.5 >= xMax ? 0.3 : v + rate * dt * 0.5)));
  const { y, dydt } = ladder(L, x, rate);
  const done = useTask(task, task?.on === "y" ? y : task?.on === "dydt" ? dydt : x);
  const lfoot = useLink("dxdt");
  const ltop = useLink("dydt");
  const lL = useLink("L");

  const S = 240 / L;
  const ox = 74;
  const oy = 275;
  const fx = ox + x * S;
  const ty = oy - y * S;
  const arrow = (len: number) => Math.max(-90, Math.min(90, len * 40));

  return (
    <Frame
      title={title}
      desc={`Ladder ${L} long. Foot ${fmt(x)} from the wall moving out at ${rate}; top ${fmt(y)} high moving at ${fmt(dydt)}.`}
      controls={
        <>
          <PlayButton playing={playing} onToggle={() => setPlaying((p) => !p)} />
          <Slider
            label="foot x"
            color="var(--link-1)"
            value={Math.round(x * 100) / 100}
            min={0}
            max={Math.round(xMax * 100) / 100}
            step={0.05}
            format={(v) => fmt(v)}
            onChange={(v) => {
              setX(v);
              const l = ladder(L, v, rate);
              announce(`Foot at ${fmt(v)}: top at ${fmt(l.y)}, falling at ${fmt(-l.dydt)}`);
            }}
          />
          <p className="w-full font-mono text-sm tabular-nums">
            <span style={{ color: "var(--link-1)" }}>dx/dt = {fmt(rate)}</span>
            {"  "}
            <span style={{ color: "var(--link-2)" }}>dy/dt = {Number.isFinite(dydt) ? fmt(dydt, 3) : "−∞"}</span>
            <span className="text-muted">
              {"  "}x = {fmt(x)}, y = {fmt(y)}, x² + y² = {fmt(x * x + y * y)}
            </span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox="0 0 360 300" className="w-full max-h-[360px]" role="img" aria-label="Ladder leaning on a wall">
        <defs>
          <marker id="ladder-ah" viewBox="0 0 10 10" refX={8} refY={5} markerWidth={6} markerHeight={6} orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" fill="context-stroke" />
          </marker>
        </defs>
        <line x1={ox} y1={oy} x2={340} y2={oy} stroke="var(--muted)" strokeWidth={2} />
        <line x1={ox} y1={oy} x2={ox} y2={20} stroke="var(--muted)" strokeWidth={2} />
        <g {...(lL.props as React.SVGProps<SVGGElement>)}>
          <line x1={fx} y1={oy} x2={ox} y2={ty} stroke="var(--accent)" strokeWidth={lL.on ? 7 : 5} strokeLinecap="round" />
        </g>
        <text x={(fx + ox) / 2 + 8} y={(oy + ty) / 2 - 6} fontSize={13} fill="var(--accent)" className="font-mono">
          L = {L}
        </text>
        <g {...(lfoot.props as React.SVGProps<SVGGElement>)}>
          <line x1={fx} y1={oy - 12} x2={fx + arrow(rate)} y2={oy - 12} stroke="var(--link-1)" strokeWidth={lfoot.on ? 5 : 3} markerEnd="url(#ladder-ah)" />
        </g>
        <g {...(ltop.props as React.SVGProps<SVGGElement>)}>
          <line x1={ox + 12} y1={ty} x2={ox + 12} y2={ty - arrow(Number.isFinite(dydt) ? dydt : -10)} stroke="var(--link-2)" strokeWidth={ltop.on ? 5 : 3} markerEnd="url(#ladder-ah)" />
        </g>
        <text x={fx} y={oy + 18} textAnchor="middle" fontSize={12} fill="var(--link-1)" className="font-mono">
          x = {fmt(x)}
        </text>
        <text x={ox - 6} y={ty + 4} textAnchor="end" fontSize={12} fill="var(--link-2)" className="font-mono">
          y = {fmt(y)}
        </text>
        <circle cx={fx} cy={oy} r={5} fill="var(--link-1)" />
        <circle cx={ox} cy={ty} r={5} fill="var(--link-2)" />
      </svg>
    </Frame>
  );
}

// ---------------- motion ----------------
function MotionMode({ s = "t^3 - 6t^2 + 9t", tMax = 4, view, title = "Position, velocity, acceleration", task }: OptimizerProps) {
  const expr = useMemo(() => s.replace(/(?<![A-Za-z])t(?![A-Za-z])/g, "x"), [s]);
  const parsed = useExprFn(expr, {}, ZERO);
  const f = parsed ?? ZERO;
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(false);
  const announce = useAnnounce();
  useRaf(playing, (dt) => setT((v) => (v + dt * 0.5 > tMax ? 0 : v + dt * 0.5)));
  const m = motion(f, t);
  const done = useTask(task, task?.on === "s" ? m.s : task?.on === "v" ? m.v : task?.on === "a" ? m.a : t);
  const ls = useLink("s");
  const lv = useLink("v");
  const la = useLink("a");

  const range = useMemo(() => {
    let lo = Infinity;
    let hi = -Infinity;
    for (let i = 0; i <= 200; i++) {
      const v = f((tMax * i) / 200);
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    }
    if (!(hi > lo)) return { lo: -1, hi: 1 };
    return { lo, hi };
  }, [f, tMax]);
  const pad = (range.hi - range.lo) * 0.15 + 0.5;
  const plotView: View = view ?? { x: [-0.2, tMax + 0.2], y: [-10, 10] };
  const TX = (v: number) => 30 + ((v - range.lo + pad) / (range.hi - range.lo + 2 * pad)) * 300;
  const clampArrow = (v: number) => { const x0 = TX(m.s); return Math.max(22, Math.min(338, x0 + Math.max(-120, Math.min(120, v * 12)))) - x0; };

  return (
    <Frame
      title={title}
      desc={`At t = ${fmt(t)}: position ${fmt(m.s)}, velocity ${fmt(m.v)}, acceleration ${fmt(m.a)}.`}
      controls={
        <>
          <PlayButton playing={playing} onToggle={() => setPlaying((p) => !p)} />
          <Slider
            label="t"
            value={t}
            min={0}
            max={tMax}
            step={0.05}
            format={(v) => fmt(v)}
            onChange={(v) => {
              setT(v);
              const k = motion(f, v);
              announce(`t ${fmt(v)}: ${Math.abs(k.v) < 0.05 ? "stopped" : k.v > 0 ? "moving right" : "moving left"}`);
            }}
          />
          <p className="w-full font-mono text-sm tabular-nums">
            <span style={{ color: "var(--accent)" }}>s = {fmt(m.s)}</span>
            {"  "}
            <span style={{ color: "var(--link-2)" }}>v = s′ = {fmt(m.v)}</span>
            {"  "}
            <span style={{ color: "var(--link-4)" }}>a = v′ = {fmt(m.a)}</span>
            <span className="text-muted">
              {"  "}
              {Math.abs(m.v) < 0.05 ? "· turning point" : m.v * m.a > 0 ? "· speeding up" : "· slowing down"}
            </span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {!parsed && <p className="mb-2 text-sm text-bad">Could not read: {s}</p>}
      <svg viewBox="0 0 360 90" className="w-full" role="img" aria-label="A dot moving on a track with velocity and acceleration arrows">
        <defs>
          <marker id="motion-ah" viewBox="0 0 10 10" refX={8} refY={5} markerWidth={6} markerHeight={6} orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" fill="context-stroke" />
          </marker>
        </defs>
        <line x1={20} x2={340} y1={60} y2={60} stroke="var(--line)" strokeWidth={3} />
        {Array.from({ length: 41 }, (_, k) => Math.ceil(range.lo - pad) + k)
          .filter((k) => TX(k) >= 20 && TX(k) <= 340)
          .map((k) => (
            <g key={k}>
              <line x1={TX(k)} x2={TX(k)} y1={55} y2={65} stroke="var(--muted)" />
              <text x={TX(k)} y={80} textAnchor="middle" fontSize={10} fill="var(--muted)" className="font-mono">
                {k}
              </text>
            </g>
          ))}
        <g {...(lv.props as React.SVGProps<SVGGElement>)}>
          {Math.abs(m.v) > 0.02 && (
            <line x1={TX(m.s)} x2={TX(m.s) + clampArrow(m.v)} y1={34} y2={34} stroke="var(--link-2)" strokeWidth={lv.on ? 5 : 3} markerEnd="url(#motion-ah)" />
          )}
          <text x={TX(m.s) + clampArrow(m.v) / 2} y={26} textAnchor="middle" fontSize={11} fill="var(--link-2)" className="font-mono">
            v
          </text>
        </g>
        <g {...(la.props as React.SVGProps<SVGGElement>)}>
          {Math.abs(m.a) > 0.02 && (
            <line x1={TX(m.s)} x2={TX(m.s) + clampArrow(m.a)} y1={46} y2={46} stroke="var(--link-4)" strokeWidth={la.on ? 5 : 3} markerEnd="url(#motion-ah)" />
          )}
        </g>
        <g {...(ls.props as React.SVGProps<SVGGElement>)}>
          <circle cx={TX(m.s)} cy={60} r={ls.on ? 10 : 8} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} />
        </g>
      </svg>
      <Plane view={plotView} height={240}>
        <Plot.OfX y={f} domain={[0, tMax]} color="var(--accent)" weight={ls.on ? 5 : 3} svgPathProps={ls.props as React.SVGProps<SVGPathElement>} />
        <Plot.OfX y={(u) => motion(f, u).v} domain={[0, tMax]} color="var(--link-2)" weight={lv.on ? 4 : 2} svgPathProps={lv.props as React.SVGProps<SVGPathElement>} />
        <Plot.OfX y={(u) => motion(f, u).a} domain={[0, tMax]} color="var(--link-4)" weight={la.on ? 4 : 2} svgPathProps={la.props as React.SVGProps<SVGPathElement>} />
        <Line.Segment point1={[t, plotView.y[0]]} point2={[t, plotView.y[1]]} color="var(--muted)" style="dashed" />
        <Point x={t} y={m.s} color="var(--accent)" />
        <Point x={t} y={m.v} color="var(--link-2)" />
        <Point x={t} y={m.a} color="var(--link-4)" />
      </Plane>
    </Frame>
  );
}

export const demo: OptimizerProps = { mode: "box" };
