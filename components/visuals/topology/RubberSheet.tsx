"use client";
// @visual ssr
// @height 620
import { useMemo, useRef, useState } from "react";
import { Frame, Slider, fmt } from "../shared";
import { Choice } from "../algebra2/kit";
import { isOpenUnion, preimage, REAL_PRESETS, sheetMap, type P2, type SheetMap } from "@/lib/math/topology";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type RubberSheetProps = {
  /** "line": a map ℝ → ℝ and the preimage of an open interval; "sheet": a rubber square mapped into the plane. */
  mode?: "line" | "sheet";
  /** Show the line / sheet switch. */
  modeToggle?: boolean;
  /** line presets: "stretch" | "fold" | "tear"; sheet presets: "stretch" | "twist" | "tear". */
  preset?: string;
  /** Target interval centre c and radius r (line mode) or ball radius ε (sheet mode). */
  c?: number;
  r?: number;
  /** Sheet mode: starting point p in [−1, 1]² (snapped to steps of 0.05). */
  point?: [number, number];
  title?: string;
  /**
   * on: "open" (1 when the preimage is open), "pieces" (number of intervals in the preimage, line mode),
   * "c" (target centre), "fits" (sheet mode: 1 when a small disc round p fits inside the preimage),
   * "tornAt" (sheet mode: 1 when p sits on the tear and the preimage is not open).
   */
  task?: TaskSpec & { on?: "open" | "pieces" | "c" | "fits" | "tornAt" };
};

const XR: [number, number] = [-4, 4];
const YR: [number, number] = [-1.2, 3];

/**
 * RubberSheet — continuity as "no tearing", via open sets. **Line mode:** the graph of f : ℝ → ℝ (stretch,
 * fold, or a map that tears at 0). Drag the open target interval V = (c − r, c + r) on the vertical axis
 * (orange); its preimage f⁻¹(V) lights up on the horizontal axis (blue) with open ○ / closed ● endpoints.
 * Continuous maps always give open preimages; the tear gives the half-open [0, b).
 * **Sheet mode:** a square rubber sheet (left) is stretched, twisted or torn (right). Drag the point p;
 * the ε-ball round f(p) pulls back to the blue region on the sheet. If no little disc round p fits inside
 * it, f is not continuous at p. Links: "V" (slot 5, the open target), "pre" (slot 1, the preimage), "f" (slot 2, the map).
 */
export function RubberSheet({ mode: m0 = "line", modeToggle = true, preset, c: c0, r: r0, point = [0, 0], title = "Stretch, don't tear", task }: RubberSheetProps) {
  const [mode, setMode] = useState(m0);
  const [lp, setLp] = useState(m0 === "line" && preset ? preset : "fold");
  const [sp, setSp] = useState<SheetMap>(m0 === "sheet" && preset ? (preset as SheetMap) : "tear");
  const [c, setC] = useState(c0 ?? 1);
  const [r, setR] = useState(r0 ?? 0.3);
  const [eps, setEps] = useState(m0 === "sheet" && r0 ? r0 : 0.18);
  const [amt, setAmt] = useState(1);
  const [p, setP] = useState<P2>(point);
  const announce = useAnnounce();
  const L = { V: useLink("V"), pre: useLink("pre"), f: useLink("f") };

  // ---------- line mode ----------
  const F = REAL_PRESETS.find((x) => x.id === lp) ?? REAL_PRESETS[1];
  const ivs = useMemo(() => preimage(F.f, F.jumps, c, r, XR[0], XR[1]), [F, c, r]);
  const open = isOpenUnion(ivs);
  const W = 320;
  const H = 200;
  const sx = (x: number) => 30 + ((x - XR[0]) / (XR[1] - XR[0])) * (W - 40);
  const sy = (y: number) => H - 20 - ((y - YR[0]) / (YR[1] - YR[0])) * (H - 30);
  const graph = useMemo(() => {
    const segs: string[][] = [[]];
    const N = 400;
    for (let i = 0; i <= N; i++) {
      const x = XR[0] + ((XR[1] - XR[0]) * i) / N;
      const prev = XR[0] + ((XR[1] - XR[0]) * (i - 1)) / N;
      if (i > 0 && F.jumps.some((j) => prev < j && x >= j)) segs.push([]);
      const y = F.f(x);
      segs[segs.length - 1].push(`${sx(x).toFixed(1)},${sy(Math.max(YR[0] - 1, Math.min(YR[1] + 1, y))).toFixed(1)}`);
    }
    return segs;
  }, [F]);
  const ivText = ivs.length ? ivs.map((iv) => `${iv.aClosed ? "[" : "("}${fmt(iv.a)}, ${fmt(iv.b)}${iv.bClosed ? "]" : ")"}`).join(" ∪ ") : "∅";

  // ---------- sheet mode ----------
  const f2 = (q: P2) => sheetMap(sp, q, amt);
  const fp = f2(p);
  const inBall = (q: P2) => {
    const w = f2(q);
    return Math.hypot(w[0] - fp[0], w[1] - fp[1]) < eps;
  };
  const NC = 48;
  const cells = useMemo(() => {
    const out: P2[] = [];
    for (let i = 0; i < NC; i++)
      for (let j = 0; j < NC; j++) {
        const q: P2 = [-1 + (2 * (i + 0.5)) / NC, -1 + (2 * (j + 0.5)) / NC];
        const w = sheetMap(sp, q, amt);
        if (Math.hypot(w[0] - fp[0], w[1] - fp[1]) < eps) out.push(q);
      }
    return out;
  }, [sp, amt, fp, eps]);
  // does a small disc round p fit inside the preimage? (sample a ring of radius δ)
  const fits = useMemo(() => {
    for (const d of [0.12, 0.06, 0.03, 0.015, 0.006])
      if (
        Array.from({ length: 48 }, (_, k) => [p[0] + d * Math.cos((2 * Math.PI * k) / 48), p[1] + d * Math.sin((2 * Math.PI * k) / 48)] as P2).every(
          (q) => Math.abs(q[0]) > 1 || Math.abs(q[1]) > 1 || inBall(q),
        )
      )
        return d;
    return null;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [p, sp, amt, eps]);
  const torn = sp === "tear" && amt > 0 && Math.abs(p[0]) < 1e-9;

  const value =
    task?.on === "pieces"
      ? ivs.length
      : task?.on === "c"
        ? c
        : task?.on === "fits"
          ? fits
            ? 1
            : 0
          : task?.on === "tornAt"
            ? torn && !fits
              ? 1
              : 0
            : mode === "line"
              ? open
                ? 1
                : 0
              : fits
                ? 1
                : 0;
  const done = useTask(task, value);

  // sheet drawing helpers (two panels in one 340×180 viewBox)
  const PS = 70;
  const dom = (q: P2) => [85 + q[0] * PS, 95 - q[1] * PS] as const;
  const img = (w: P2) => [255 + w[0] * (PS * 0.78), 95 - w[1] * (PS * 0.78)] as const;
  const gridLines = useMemo(() => {
    const lines: P2[][] = [];
    const K = 8;
    for (let i = 0; i <= K; i++) {
      const a = -1 + (2 * i) / K;
      lines.push(Array.from({ length: 41 }, (_, t) => [a, -1 + (2 * t) / 40] as P2));
      // horizontal lines: split at the tear
      lines.push(Array.from({ length: 21 }, (_, t) => [-1 + t / 20 - 1e-6 * (t === 20 ? 1 : 0), a] as P2));
      lines.push(Array.from({ length: 21 }, (_, t) => [t / 20, a] as P2));
    }
    return lines;
  }, []);
  const svgRef = useRef<SVGSVGElement>(null);
  const lineRef = useRef<SVGSVGElement>(null);
  const dragV = (e: React.PointerEvent) => {
    const svg = lineRef.current;
    if (!svg) return;
    const pt = svg.createSVGPoint();
    pt.x = e.clientX;
    pt.y = e.clientY;
    const loc = pt.matrixTransform(svg.getScreenCTM()!.inverse());
    const y = YR[0] + ((H - 20 - loc.y) / (H - 30)) * (YR[1] - YR[0]);
    setC(Math.round(Math.max(-0.8, Math.min(2.8, y)) * 20) / 20);
  };
  const moveP = (q: P2) => {
    const snap = (v: number) => Math.round(Math.max(-1, Math.min(1, v)) * 20) / 20;
    const np: P2 = [snap(q[0]), snap(q[1])];
    setP(np);
    return np;
  };
  const dragTo = (e: React.PointerEvent) => {
    const svg = svgRef.current;
    if (!svg) return;
    const pt = svg.createSVGPoint();
    pt.x = e.clientX;
    pt.y = e.clientY;
    const loc = pt.matrixTransform(svg.getScreenCTM()!.inverse());
    if (loc.x > 170) return;
    moveP([(loc.x - 85) / PS, (95 - loc.y) / PS]);
  };

  // line-mode keyboard handle on V
  const vHandle = (
    <g
      role="slider"
      tabIndex={0}
      aria-label="Centre of the open target interval V"
      aria-valuemin={YR[0]}
      aria-valuemax={YR[1]}
      aria-valuenow={Number(c.toFixed(2))}
      aria-valuetext={`c = ${fmt(c)}`}
      onKeyDown={(e) => {
        const d = e.key === "ArrowUp" || e.key === "ArrowRight" ? 0.05 : e.key === "ArrowDown" || e.key === "ArrowLeft" ? -0.05 : 0;
        if (!d) return;
        e.preventDefault();
        const nc = Math.round(Math.max(YR[0] + 0.2, Math.min(YR[1] - 0.2, c + d)) * 100) / 100;
        setC(nc);
        announce(`c = ${fmt(nc)}.`);
      }}
      className="cursor-ns-resize focus-visible:outline-none focus-visible:[&>rect]:stroke-[var(--accent)]"
      {...L.V.props}
    >
      <rect
        x={sx(XR[0]) - 22}
        y={sy(c + r)}
        width={16}
        height={sy(c - r) - sy(c + r)}
        rx={4}
        fill="var(--accent)"
        fillOpacity={L.V.on ? 0.9 : 0.6}
        stroke="var(--ink)"
        strokeWidth={1}
      />
    </g>
  );

  return (
    <Frame
      title={title}
      desc={
        mode === "line"
          ? `Map ${F.label}. Open target V = (${fmt(c - r)}, ${fmt(c + r)}). Preimage ${ivText}: ${open ? "open" : "not open"}.`
          : `Sheet map ${sp}. Point p = (${fmt(p[0])}, ${fmt(p[1])}). ${fits ? "A small disc round p maps inside the ε-ball: continuous at p." : "No disc round p fits: the sheet is torn at p."}`
      }
      controls={
        <>
          {modeToggle && (
            <Choice
              label="View"
              value={mode}
              onChange={setMode}
              options={[
                { id: "line", label: "line" },
                { id: "sheet", label: "sheet" },
              ]}
            />
          )}
          {mode === "line" ? (
            <>
              <Choice label="Map" value={lp} onChange={setLp} options={REAL_PRESETS.map((x) => ({ id: x.id, label: x.label }))} />
              <Slider label="c" value={c} min={-0.8} max={2.8} step={0.05} onChange={setC} format={(v) => fmt(v)} color="var(--accent)" />
              <Slider label="r" value={r} min={0.05} max={1} step={0.05} onChange={setR} format={(v) => fmt(v)} color="var(--accent)" />
            </>
          ) : (
            <>
              <Choice
                label="Map"
                value={sp}
                onChange={setSp}
                options={[
                  { id: "stretch", label: "stretch" },
                  { id: "twist", label: "twist" },
                  { id: "tear", label: "tear" },
                ]}
              />
              <Slider label="amount" value={amt} min={0} max={1} step={0.05} onChange={setAmt} format={(v) => fmt(v)} color="var(--link-2)" />
              <Slider label="ε" value={eps} min={0.05} max={0.5} step={0.01} onChange={setEps} format={(v) => fmt(v)} color="var(--accent)" />
            </>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {mode === "line" ? (
        <>
          <svg viewBox={`0 0 ${W} ${H}`} className="mx-auto w-full max-w-xl select-none" role="group"
            aria-label={`Graph of ${F.label} with the open interval V and its preimage`}
            ref={lineRef}
            onPointerDown={(e) => {
              (e.target as Element).setPointerCapture?.(e.pointerId);
              dragV(e);
            }}
            onPointerMove={(e) => e.buttons && dragV(e)}
          >
            {/* band of V and of the preimage */}
            <rect x={sx(XR[0])} y={sy(c + r)} width={sx(XR[1]) - sx(XR[0])} height={sy(c - r) - sy(c + r)} fill="var(--accent)" fillOpacity={0.12} />
            {ivs.map((iv, i) => (
              <rect key={i} x={sx(iv.a)} y={sy(YR[1])} width={sx(iv.b) - sx(iv.a)} height={sy(YR[0]) - sy(YR[1])} fill="var(--link-1)" fillOpacity={0.12} />
            ))}
            <line x1={sx(XR[0])} x2={sx(XR[1])} y1={sy(0)} y2={sy(0)} stroke="var(--line)" />
            <line x1={sx(0)} x2={sx(0)} y1={sy(YR[0])} y2={sy(YR[1])} stroke="var(--line)" />
            <line x1={sx(XR[0]) - 14} x2={sx(XR[0]) - 14} y1={sy(YR[0])} y2={sy(YR[1])} stroke="var(--muted)" />
            {graph.map((g, i) => (
              <polyline key={i} points={g.join(" ")} fill="none" stroke="var(--link-2)" strokeWidth={L.f.on ? 4 : 2.5} {...L.f.props} />
            ))}
            {F.jumps.map((j) => (
              <g key={j}>
                <circle cx={sx(j)} cy={sy(F.f(j - 1e-9))} r={3.5} fill="var(--surface)" stroke="var(--link-2)" strokeWidth={2} />
                <circle cx={sx(j)} cy={sy(F.f(j))} r={3.5} fill="var(--link-2)" />
              </g>
            ))}
            {vHandle}
            {ivs.map((iv, i) => (
              <g key={i} {...L.pre.props}>
                <line x1={sx(iv.a)} x2={sx(iv.b)} y1={sy(YR[0]) + 6} y2={sy(YR[0]) + 6} stroke="var(--link-1)" strokeWidth={L.pre.on ? 7 : 5} />
                <circle cx={sx(iv.a)} cy={sy(YR[0]) + 6} r={4} fill={iv.aClosed ? "var(--link-1)" : "var(--surface)"} stroke="var(--link-1)" strokeWidth={2} />
                <circle cx={sx(iv.b)} cy={sy(YR[0]) + 6} r={4} fill={iv.bClosed ? "var(--link-1)" : "var(--surface)"} stroke="var(--link-1)" strokeWidth={2} />
              </g>
            ))}
            <text x={sx(XR[0]) - 14} y={12} textAnchor="middle" fontSize={11} fill="var(--accent)">
              V
            </text>
          </svg>
          <p className="mt-2 text-center font-mono text-sm" aria-live="polite">
            <span style={{ color: "var(--link-1)" }}>f⁻¹(V) = {ivText}</span> ·{" "}
            <span className={open ? "text-ok" : "text-bad"}>{open ? "open ✓" : "not open ✗ — a closed end means a tear"}</span>
          </p>
        </>
      ) : (
        <>
          <svg
            ref={svgRef}
            viewBox="0 0 340 190"
            className="mx-auto w-full max-w-xl touch-none select-none"
            role="group"
            aria-label="Rubber sheet (left) and its image (right)"
            onPointerDown={(e) => {
              (e.target as Element).setPointerCapture?.(e.pointerId);
              dragTo(e);
            }}
            onPointerMove={(e) => e.buttons && dragTo(e)}
          >
            <text x={85} y={12} textAnchor="middle" fontSize={11} fill="var(--muted)">
              sheet X
            </text>
            <text x={255} y={12} textAnchor="middle" fontSize={11} fill="var(--muted)">
              image f(X)
            </text>
            <rect x={85 - PS} y={95 - PS} width={2 * PS} height={2 * PS} fill="var(--surface-2)" stroke="var(--line)" />
            {gridLines.map((ln, i) => (
              <polyline key={`d${i}`} points={ln.map((q) => dom(q).join(",")).join(" ")} fill="none" stroke="var(--line)" strokeWidth={0.8} />
            ))}
            {cells.map((q, i) => {
              const [x, y] = dom(q);
              const s = (2 * PS) / NC;
              return <rect key={i} x={x - s / 2} y={y - s / 2} width={s + 0.3} height={s + 0.3} fill="var(--link-1)" fillOpacity={L.pre.on ? 0.85 : 0.6} {...L.pre.props} />;
            })}
            {sp === "tear" && amt > 0 && <line x1={85} x2={85} y1={95 - PS} y2={95 + PS} stroke="var(--bad)" strokeWidth={1.5} strokeDasharray="4 3" />}
            {fits && <circle cx={dom(p)[0]} cy={dom(p)[1]} r={fits * PS} fill="none" stroke="var(--ok)" strokeWidth={1.5} />}
            {gridLines.map((ln, i) => (
              <polyline
                key={`i${i}`}
                points={ln.map((q) => img(f2(q)).join(",")).join(" ")}
                fill="none"
                stroke="var(--link-2)"
                strokeWidth={L.f.on ? 1.6 : 1}
                opacity={0.8}
                {...L.f.props}
              />
            ))}
            <circle
              cx={img(fp)[0]}
              cy={img(fp)[1]}
              r={eps * PS * 0.78}
              fill="var(--accent)"
              fillOpacity={0.15}
              stroke="var(--accent)"
              strokeWidth={L.V.on ? 3 : 1.8}
              strokeDasharray="4 3"
              {...L.V.props}
            />
            <circle cx={img(fp)[0]} cy={img(fp)[1]} r={3} fill="var(--accent)" />
            <g
              role="slider"
              tabIndex={0}
              aria-label="Point p on the sheet (arrow keys move it)"
              aria-valuemin={-1}
              aria-valuemax={1}
              aria-valuenow={p[0]}
              aria-valuetext={`p = (${fmt(p[0])}, ${fmt(p[1])})`}
              onKeyDown={(e) => {
                const d: Record<string, P2> = { ArrowLeft: [-0.05, 0], ArrowRight: [0.05, 0], ArrowUp: [0, 0.05], ArrowDown: [0, -0.05] };
                if (!d[e.key]) return;
                e.preventDefault();
                const np = moveP([p[0] + d[e.key][0], p[1] + d[e.key][1]]);
                announce(`p = (${fmt(np[0])}, ${fmt(np[1])}).`);
              }}
              className="cursor-grab focus-visible:outline-none focus-visible:[&>circle]:stroke-[var(--accent)]"
            >
              <circle cx={dom(p)[0]} cy={dom(p)[1]} r={6} fill="var(--ink)" stroke="var(--bg)" strokeWidth={2} />
            </g>
            <text x={dom(p)[0] + 8} y={dom(p)[1] - 8} fontSize={11} fill="var(--ink)">
              p
            </text>
            <text x={img(fp)[0] + 8} y={img(fp)[1] - 8} fontSize={11} fill="var(--accent)">
              f(p)
            </text>
          </svg>
          <p className="mt-2 text-center text-sm" aria-live="polite">
            {fits ? (
              <span className="text-ok">✓ a disc of radius {fmt(fits, 3)} round p lands inside the ε-ball — continuous at p</span>
            ) : (
              <span className="text-bad">✗ no disc round p fits inside the blue preimage — the sheet tears at p</span>
            )}
          </p>
        </>
      )}
    </Frame>
  );
}

export const demo: RubberSheetProps = { mode: "line", preset: "tear" };
