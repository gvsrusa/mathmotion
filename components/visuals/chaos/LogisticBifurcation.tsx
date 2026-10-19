"use client";
// @visual view
// @height 720
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { svgPoint } from "../multivar/common";
import { useThemeRGB } from "./fractalCanvas";
import { DOUBLINGS, FEIGENBAUM, bifurcation, cobweb, feigenbaumRatios, logistic, logisticOrbit, logisticPeriod, lyapunov } from "@/lib/math/chaos";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

const S = 300; // cobweb box
const P = 24; // padding
const BW = 600; // bifurcation canvas
const BH = 400;
const RANGES: { label: string; r: [number, number] }[] = [
  { label: "Whole picture", r: [2.5, 4] },
  { label: "Doublings", r: [3.4, 3.6] },
  { label: "Period-3 window", r: [3.82, 3.86] },
];

export type LogisticBifurcationProps = {
  /** Growth rate r (0–4). */
  r?: number;
  /** Starting population x₀ (0–1). */
  x0?: number;
  /** Cobweb steps drawn (default 40). */
  steps?: number;
  /** Which panels: cobweb + bifurcation (default), or just one. */
  show?: "both" | "cobweb" | "bifurcation";
  /** r-window of the bifurcation diagram (default [2.5, 4]). */
  range?: [number, number];
  /** Show the Feigenbaum table (period-doubling r values and gap ratios). Default true when the diagram is shown. */
  feigenbaum?: boolean;
  /** Start the cobweb animation immediately. */
  autoplay?: boolean;
  title?: string;
  /** Visual exercise. `on`: "r", "period" (1, 2, 4, … or 0 for chaos), "x" (x after the drawn steps), "lyapunov" (λ). */
  task?: TaskSpec & { on?: "r" | "period" | "x" | "lyapunov" };
};

/**
 * LogisticBifurcation — the logistic map x ↦ r·x(1 − x). Cobweb diagram (parabola, diagonal y = x and the
 * orbit bouncing between them, with a time-series strip of xₙ) beside the bifurcation diagram (long-run x for
 * every r) with an r cursor: click/drag the diagram or use the r slider. Readouts: period of the cycle, Lyapunov
 * exponent, and the Feigenbaum table of doubling points whose gap ratios approach δ ≈ 4.669. Zoom presets for the
 * diagram. Links: "r" (5 accent, the r cursor), "f" (1 blue, the parabola), "orbit" (2 green, cobweb and
 * time series), "diag" (3 yellow, the line y = x).
 */
export function LogisticBifurcation({
  r: r0 = 2.8,
  x0: x00 = 0.2,
  steps = 40,
  show = "both",
  range: range0 = [2.5, 4],
  feigenbaum,
  autoplay = false,
  title = "The logistic map",
  task,
}: LogisticBifurcationProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const [r, setR] = useState(r0);
  const [x0, setX0] = useState(x00);
  const [range, setRange] = useState<[number, number]>(range0);
  const [k, setK] = useState(autoplay ? 0 : steps);
  const [playing, setPlaying] = useState(autoplay);
  const shown = reduced ? steps : Math.floor(k);

  useRaf(playing, (dt) => {
    const nk = Math.min(steps, k + dt * 6);
    setK(nk);
    if (nk >= steps) setPlaying(false);
  });

  const period = useMemo(() => logisticPeriod(r), [r]);
  const lam = useMemo(() => lyapunov(r), [r]);
  const orbitXs = useMemo(() => logisticOrbit(r, x0, steps), [r, x0, steps]);
  const web = useMemo(() => cobweb(r, x0, shown), [r, x0, shown]);
  const xEnd = orbitXs[shown];

  const on = task?.on ?? "r";
  const tv: Record<string, number> = { r, period, x: xEnd, lyapunov: lam };
  const done = useTask(task, tv[on] ?? NaN);

  const setRSay = (v: number) => {
    setR(v);
    const p = logisticPeriod(v);
    announce(`r = ${fmt(v, 3)}: ${p === 0 ? "chaos — no repeating cycle" : p === 1 ? "settles to one value" : `a cycle of period ${p}`}.`);
  };

  const periodText = period === 0 ? (lam > 0 ? "chaos (no cycle)" : "not settled") : period === 1 ? "settles to 1 value" : `period ${period} cycle`;
  const desc = `r = ${fmt(r, 3)}, x₀ = ${fmt(x0, 2)}: ${periodText}; Lyapunov exponent ${fmt(lam, 3)}. After ${shown} steps x = ${fmt(xEnd, 4)}.`;

  const controls = (
    <>
      <Slider label="r" value={r} min={0} max={4} step={0.001} onChange={setRSay} format={(v) => fmt(v, 3)} color="var(--link-5)" />
      <Slider label="x₀" value={x0} min={0} max={1} step={0.01} onChange={(v) => { setX0(v); setK(steps); }} format={(v) => fmt(v, 2)} color="var(--link-2)" />
      {show !== "bifurcation" && (
        <div className="flex flex-wrap gap-2" role="group" aria-label="Cobweb animation">
          <PlayButton playing={playing} onToggle={() => { if (reduced) return setK(steps); if (!playing && k >= steps) setK(0); setPlaying((p) => !p); }} />
          <Button onClick={() => { setPlaying(false); setK((v) => Math.min(steps, Math.floor(v) + 1)); }}>Step</Button>
          <Button onClick={() => { setPlaying(false); setK(0); }}>Reset</Button>
        </div>
      )}
      {show !== "cobweb" && (
        <div className="flex flex-wrap gap-2" role="group" aria-label="Diagram window">
          {RANGES.map((z) => (
            <Button key={z.label} pressed={range[0] === z.r[0] && range[1] === z.r[1]} onClick={() => { setRange(z.r); if (r < z.r[0] || r > z.r[1]) setR((z.r[0] + z.r[1]) / 2); }}>
              {z.label}
            </Button>
          ))}
        </div>
      )}
    </>
  );

  return (
    <Frame title={title} desc={desc} controls={controls}>
      <TaskBanner task={task} done={done} />
      <div className={`grid gap-3 ${show === "both" ? "sm:grid-cols-2" : ""}`}>
        {show !== "bifurcation" && (
          <div className={show === "cobweb" ? "mx-auto w-full max-w-md" : "min-w-0"}>
            <Cobweb r={r} web={web} xs={orbitXs.slice(0, shown + 1)} steps={steps} />
          </div>
        )}
        {show !== "cobweb" && (
          <div className="min-w-0">
            <Diagram r={r} range={range} onR={setR} onCommit={setRSay} />
            {(feigenbaum ?? true) && <FeigenbaumTable r={r} />}
          </div>
        )}
      </div>
      <p className="mt-2 text-sm">
        <span className="font-mono" style={{ color: "var(--link-5)" }}>r = {fmt(r, 3)}</span> · {periodText} · λ = <span className="font-mono">{fmt(lam, 3)}</span>{" "}
        <span className="text-muted">({lam < 0 ? "nearby starts converge" : "nearby starts fly apart"})</span>
      </p>
    </Frame>
  );
}

function Cobweb({ r, web, xs, steps }: { r: number; web: [number, number][]; xs: number[]; steps: number }) {
  const fL = useLink("f");
  const oL = useLink("orbit");
  const dL = useLink("diag");
  const X = (v: number) => P + v * (S - 2 * P);
  const Y = (v: number) => S - P - v * (S - 2 * P);
  const curve = useMemo(() => Array.from({ length: 101 }, (_, i) => `${X(i / 100)},${Y(Math.min(1.05, logistic(r, i / 100)))}`).join(" "), [r]);
  const TW = S;
  const TH = 90;
  const tx = (n: number) => P + (n / steps) * (TW - 2 * P);
  const ty = (v: number) => TH - 10 - v * (TH - 20);
  return (
    <div className="min-w-0">
      <svg viewBox={`0 0 ${S} ${S}`} className="w-full" role="img" aria-label="Cobweb diagram">
        <rect x={P} y={P} width={S - 2 * P} height={S - 2 * P} fill="none" stroke="var(--line)" />
        {[0.25, 0.5, 0.75].map((g) => (
          <g key={g} stroke="var(--line)" strokeDasharray="2 4">
            <line x1={X(g)} x2={X(g)} y1={Y(0)} y2={Y(1)} />
            <line x1={X(0)} x2={X(1)} y1={Y(g)} y2={Y(g)} />
          </g>
        ))}
        <line x1={X(0)} y1={Y(0)} x2={X(1)} y2={Y(1)} stroke="var(--link-3)" strokeWidth={dL.on ? 4 : 1.5} {...dL.props} />
        <polyline points={curve} fill="none" stroke="var(--link-1)" strokeWidth={fL.on ? 5 : 2.5} {...fL.props} />
        <polyline points={web.map(([a, b]) => `${X(a)},${Y(b)}`).join(" ")} fill="none" stroke="var(--link-2)" strokeWidth={oL.on ? 3 : 1.4} strokeLinejoin="round" {...oL.props} />
        {web.length > 0 && <circle cx={X(web[web.length - 1][0])} cy={Y(web[web.length - 1][1])} r={4.5} fill="var(--link-5)" />}
        <text x={X(0)} y={S - 5} fontSize={13} fill="var(--muted)">0</text>
        <text x={X(1) - 7} y={S - 5} fontSize={13} fill="var(--muted)">1</text>
        <text x={X(0.5)} y={S - 5} fontSize={14} textAnchor="middle" fill="var(--muted)">xₙ</text>
        <text x={P - 6} y={Y(0.5)} fontSize={14} textAnchor="middle" transform={`rotate(-90 ${P - 6} ${Y(0.5)})`} fill="var(--muted)">xₙ₊₁</text>
      </svg>
      <svg viewBox={`0 0 ${TW} ${TH}`} className="w-full" role="img" aria-label="Time series of x n">
        <line x1={P} x2={TW - P} y1={ty(0)} y2={ty(0)} stroke="var(--line)" />
        <polyline points={xs.map((v, n) => `${tx(n)},${ty(v)}`).join(" ")} fill="none" stroke="var(--link-2)" strokeWidth={1.5} {...oL.props} />
        {xs.map((v, n) => (
          <circle key={n} cx={tx(n)} cy={ty(v)} r={2} fill="var(--link-2)" />
        ))}
        <text x={TW - P} y={TH - 1} fontSize={12} textAnchor="end" fill="var(--muted)">year n →</text>
      </svg>
    </div>
  );
}

function Diagram({ r, range, onR, onCommit }: { r: number; range: [number, number]; onR: (r: number) => void; onCommit: (r: number) => void }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const theme = useThemeRGB();
  const rL = useLink("r");
  const data = useMemo(() => bifurcation(range[0], range[1], BW, 600, 200), [range]);
  useEffect(() => {
    const ctx = canvas.current?.getContext("2d");
    if (!ctx) return;
    const img = ctx.createImageData(BW, BH);
    const hits = new Uint16Array(BW * BH);
    const keep = data.length / BW;
    for (let i = 0; i < BW; i++)
      for (let k = 0; k < keep; k++) {
        const y = Math.round((1 - data[i * keep + k]) * (BH - 1));
        if (y >= 0 && y < BH) hits[y * BW + i]++;
      }
    const [ir, ig, ib] = theme["--ink"];
    const [sr, sg, sb] = theme["--surface"];
    for (let p = 0; p < hits.length; p++) {
      const a = hits[p] ? Math.min(1, 0.35 + hits[p] / 12) : 0;
      img.data[4 * p] = sr + (ir - sr) * a;
      img.data[4 * p + 1] = sg + (ig - sg) * a;
      img.data[4 * p + 2] = sb + (ib - sb) * a;
      img.data[4 * p + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, [data, theme]);

  const toR = (px: number) => Math.min(range[1], Math.max(range[0], range[0] + (px / BW) * (range[1] - range[0])));
  const cx = ((r - range[0]) / (range[1] - range[0])) * BW;
  const dragging = useRef(false);
  const ticks = useMemo(() => {
    const span = range[1] - range[0];
    const step = span > 1 ? 0.5 : span > 0.15 ? 0.05 : 0.01;
    const out: number[] = [];
    for (let v = Math.ceil(range[0] / step - 1e-9) * step; v <= range[1] + 1e-9; v += step) out.push(+v.toFixed(3));
    return out;
  }, [range]);
  return (
    <div className="min-w-0">
      <div className="relative w-full overflow-hidden rounded-xl border border-line" style={{ aspectRatio: `${BW} / ${BH}` }}>
        <canvas ref={canvas} width={BW} height={BH} className="absolute inset-0 h-full w-full" aria-hidden />
        <svg
          viewBox={`0 0 ${BW} ${BH}`}
          className="absolute inset-0 h-full w-full cursor-ew-resize touch-none"
          aria-hidden
          onPointerDown={(e) => {
            dragging.current = true;
            e.currentTarget.setPointerCapture(e.pointerId);
            onR(+toR(svgPoint(e.currentTarget, e)[0]).toFixed(4));
          }}
          onPointerMove={(e) => dragging.current && onR(+toR(svgPoint(e.currentTarget, e)[0]).toFixed(4))}
          onPointerUp={(e) => {
            dragging.current = false;
            onCommit(+toR(svgPoint(e.currentTarget, e)[0]).toFixed(4));
          }}
        >
          {DOUBLINGS.slice(0, 4).map((d) =>
            d > range[0] && d < range[1] ? <line key={d} x1={((d - range[0]) / (range[1] - range[0])) * BW} x2={((d - range[0]) / (range[1] - range[0])) * BW} y1={0} y2={BH} stroke="var(--link-4)" strokeDasharray="3 6" strokeOpacity={0.7} /> : null,
          )}
          {r >= range[0] && r <= range[1] && <line x1={cx} x2={cx} y1={0} y2={BH} stroke="var(--link-5)" strokeWidth={rL.on ? 6 : 3} {...rL.props} />}
          {ticks.map((t) => {
            const x = ((t - range[0]) / (range[1] - range[0])) * BW;
            return (
              <text key={t} x={Math.min(BW - 6, Math.max(6, x))} y={BH - 8} fontSize={20} textAnchor={x < 30 ? "start" : x > BW - 30 ? "end" : "middle"} fill="var(--muted)">
                {t}
              </text>
            );
          })}
        </svg>
      </div>
      <p className="mt-1 text-xs text-muted">Long-run x (up) for every r (across). Drag to set r. Pink dashes: period doublings.</p>
    </div>
  );
}

function FeigenbaumTable({ r }: { r: number }) {
  const ratios = feigenbaumRatios();
  const rows = DOUBLINGS.map((d, i) => ({ period: `${2 ** i} → ${2 ** (i + 1)}`, r: d, ratio: i >= 2 ? ratios[i - 2] : null }));
  const cur = DOUBLINGS.findIndex((d) => r < d);
  return (
    <div className="mt-2 overflow-x-auto" tabIndex={0} role="group" aria-label="Feigenbaum table">
      <table className="w-full min-w-[18rem] text-left font-mono text-xs">
        <caption className="mb-1 text-left font-sans text-sm text-muted">
          Gaps between doublings shrink by the same factor each time: Feigenbaum&apos;s δ ≈ {FEIGENBAUM.toFixed(4)}.
        </caption>
        <thead>
          <tr className="text-muted">
            <th scope="col" className="pr-3 font-normal">doubling</th>
            <th scope="col" className="pr-3 font-normal">at r</th>
            <th scope="col" className="font-normal">gap ratio</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i} style={{ color: cur === i ? "var(--link-5)" : undefined }}>
              <td className="pr-3">{row.period}</td>
              <td className="pr-3">{row.r.toFixed(6)}</td>
              <td>{row.ratio ? row.ratio.toFixed(4) : "—"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export const demo: LogisticBifurcationProps = { r: 3.2 };
