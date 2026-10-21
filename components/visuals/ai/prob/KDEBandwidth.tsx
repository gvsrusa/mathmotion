"use client";
// @visual view
// @height 780
import { useMemo, useRef, useState } from "react";
import { Button, Frame, Slider, fmt } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { POPULATIONS, makeRng, type PopulationId } from "@/lib/math/probability";
import { kdeAt, kernel, looLogLik, silverman, type KernelName } from "@/lib/ml/prob";

const MYSTERIES: PopulationId[] = ["bimodal", "exponential", "skewed", "uniform"];
const KERNELS: { k: KernelName; label: string }[] = [
  { k: "gauss", label: "bell" },
  { k: "epan", label: "dome" },
  { k: "box", label: "box" },
];
const HGRID = Array.from({ length: 40 }, (_, i) => 0.05 * Math.pow(3 / 0.05, i / 39));

export type KDEBandwidthProps = {
  /** Starting points (x in [0, 10]); default: 12 draws from the hidden "two humps" population. */
  points?: number[];
  /** Hidden population the "draw" buttons sample from: "bimodal", "exponential", "skewed", "uniform". */
  mystery?: PopulationId;
  /** Starting bandwidth h (default 0.3). */
  h?: number;
  /** Kernel: "gauss" (bell), "epan" (dome) or "box". */
  kernel?: KernelName;
  /** Show the leave-one-out score panel (default true). */
  loo?: boolean;
  seed?: number;
  title?: string;
  /** on: "h" = bandwidth; "n" = number of points; "loo" = leave-one-out log-likelihood per point; "silverman" =
   *  |h − Silverman's h| (0 when matched). */
  task?: TaskSpec & { on?: "h" | "n" | "loo" | "silverman" };
};

const X0 = 0;
const X1 = 10;
const L = 14;
const R = 466;
const Y0 = 24;
const Y1 = 236;

/**
 * KDEBandwidth — density estimation as sand piles. Tap the strip to drop data points (or draw them from a hidden
 * "mystery" population); each point becomes a small pile of sand (a kernel, thin blue), and the piles add up to the
 * dune (the estimate, orange). The bandwidth slider spreads every pile: too narrow gives a comb of spikes, too wide
 * melts everything into one lump. "Rule of thumb" sets Silverman's h; "best by leave-one-out" picks the h that best
 * predicts each point from the others, shown on the score curve below. Reveal the truth (green dashed) to judge.
 * Links: "kernel" (1 blue, single piles), "kde" (5 accent, the estimate), "h" (4 pink, bandwidth), "truth" (2 green).
 */
export function KDEBandwidth({ points, mystery: my0 = "bimodal", h: h0 = 0.3, kernel: k0 = "gauss", loo = true, seed = 5, title = "Turn dots into a smooth shape", task }: KDEBandwidthProps) {
  const announce = useAnnounce();
  const rng = useRef(makeRng(seed));
  const [mys, setMys] = useState<PopulationId>(my0);
  const [xs, setXs] = useState<number[]>(() => {
    if (points) return points;
    const r = makeRng(seed + 1);
    return Array.from({ length: 12 }, () => clamp(POPULATIONS[my0].draw(r)));
  });
  const [h, setH] = useState(h0);
  const [k, setK] = useState<KernelName>(k0);
  const [truth, setTruth] = useState(false);
  const [hist, setHist] = useState(false);
  const lKer = useLink("kernel");
  const lKde = useLink("kde");
  const lH = useLink("h");
  const lTruth = useLink("truth");

  const grid = useMemo(() => Array.from({ length: 221 }, (_, i) => X0 + (i * (X1 - X0)) / 220), []);
  const f = useMemo(() => grid.map((x) => kdeAt(xs, h, k, x)), [grid, xs, h, k]);
  const looCurve = useMemo(() => (xs.length >= 3 ? HGRID.map((hh) => looLogLik(xs, hh, k)) : []), [xs, k]);
  const looNow = xs.length >= 3 ? looLogLik(xs, h, k) : NaN;
  const hs = xs.length >= 2 ? silverman(xs) : NaN;
  const pop = POPULATIONS[mys];
  const tmax = useMemo(() => Math.max(...grid.map((x) => pop.pdf(x))), [grid, pop]);
  const ymax = Math.max(0.3, Math.min(1.6, Math.max(...f) * 1.15), truth ? Math.min(1.2, tmax * 1.1) : 0);
  const sx = (x: number) => L + ((x - X0) / (X1 - X0)) * (R - L);
  const sy = (y: number) => Y1 - (Math.min(y, ymax) / ymax) * (Y1 - Y0);
  const value = task?.on === "h" ? h : task?.on === "n" ? xs.length : task?.on === "loo" ? looNow : task?.on === "silverman" ? Math.abs(h - hs) : NaN;
  const done = useTask(task, value);

  const add = (x: number) => {
    const next = [...xs, x];
    setXs(next);
    announce(`Point at ${fmt(x, 1)}. ${next.length} points.`);
  };
  const draw = (n: number) => {
    const next = [...xs];
    for (let i = 0; i < n; i++) next.push(clamp(pop.draw(rng.current)));
    setXs(next);
    announce(`${next.length} points from the mystery shape.`);
  };
  const tap = (e: React.MouseEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const vx = ((e.clientX - r.left) / r.width) * 480;
    const vy = ((e.clientY - r.top) / r.height) * 372;
    if (vy > Y1 + 40 || vx < L || vx > R) return;
    add(clamp(X0 + ((vx - L) / (R - L)) * (X1 - X0)));
  };

  const curve = (ys: number[]) => ys.map((y, i) => `${i ? "L" : "M"}${sx(grid[i]).toFixed(1)},${sy(y).toFixed(1)}`).join(" ");
  const bumps = xs.slice(-60).map((xi) => grid.map((x) => kernel(k, (x - xi) / h) / (xs.length * h)));
  // histogram with bins of width 2h (the box kernel's cousin)
  const bw = Math.max(0.1, 2 * h);
  const nb = Math.min(200, Math.ceil((X1 - X0) / bw));
  const counts = new Array<number>(nb).fill(0);
  xs.forEach((x) => counts[Math.min(nb - 1, Math.floor((x - X0) / bw))]++);
  // LOO panel
  const LY0 = 300;
  const LY1 = 356;
  const finite = looCurve.filter(Number.isFinite);
  const lmin = Math.max(-6, Math.min(...finite));
  const lmax = Math.max(...finite);
  const lx = (hh: number) => L + 40 + (Math.log(hh / 0.05) / Math.log(3 / 0.05)) * (R - L - 40);
  const ly = (v: number) => LY1 - ((Math.max(v, lmin) - lmin) / (lmax - lmin || 1)) * (LY1 - LY0);
  const best = looCurve.length ? HGRID[looCurve.indexOf(Math.max(...finite))] : NaN;

  return (
    <Frame
      title={title}
      desc={`${xs.length} points. Bandwidth ${fmt(h)} with a ${k} kernel. ${Number.isFinite(looNow) ? `Leave-one-out score ${fmt(looNow, 2)} per point.` : ""} Silverman's rule suggests ${fmt(hs)}.`}
      controls={
        <>
          <Slider label="spread h" value={h} min={0.05} max={3} step={0.01} format={(v) => fmt(v)} color="var(--link-4)" onChange={setH} />
          <Button onClick={() => { if (!Number.isFinite(hs)) return announce("Add at least two points first."); setH(Math.min(3, Math.max(0.05, Number(hs.toFixed(2))))); announce(`Rule of thumb: h = ${fmt(hs)}.`); }}>rule of thumb</Button>
          {loo && <Button onClick={() => { if (!Number.isFinite(best)) return announce("Add at least three points first."); setH(Number(best.toFixed(2))); announce(`Best by leave-one-out: h = ${fmt(best)}.`); }}>best by leave-one-out</Button>}
          <div className="flex flex-wrap gap-2" role="group" aria-label="Kernel shape">
            {KERNELS.map((q) => (
              <Button key={q.k} pressed={k === q.k} onClick={() => setK(q.k)}>{q.label}</Button>
            ))}
          </div>
          <Button onClick={() => draw(20)}>+20 from mystery</Button>
          <Button onClick={() => { setXs([]); announce("All points cleared. Tap the picture to add some."); }}>clear</Button>
          <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Mystery shape">
            <span className="text-sm text-muted">mystery:</span>
            {MYSTERIES.map((m) => (
              <Button key={m} pressed={mys === m} onClick={() => { setMys(m); setXs([]); announce(`New mystery shape. Draw points to discover it.`); }}>{POPULATIONS[m].label}</Button>
            ))}
          </div>
          <Button pressed={truth} onClick={() => setTruth(!truth)}>{truth ? "✓ truth shown" : "reveal the truth"}</Button>
          <Button pressed={hist} onClick={() => setHist(!hist)}>{hist ? "✓ histogram" : "compare a histogram"}</Button>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox="0 0 480 372" className="w-full max-w-2xl cursor-crosshair select-none" role="group" aria-label="Tap above the axis to drop a point" onClick={tap}>
        <line x1={L} x2={R} y1={Y1} y2={Y1} stroke="var(--line)" />
        {[0, 2, 4, 6, 8, 10].map((t) => (
          <text key={t} x={sx(t)} y={Y1 + 17} fontSize={15} textAnchor="middle" fill="var(--muted)">{t}</text>
        ))}
        {hist && counts.map((c, i) => {
          const y = c / (xs.length * bw || 1);
          return <rect key={i} x={sx(X0 + i * bw)} y={sy(y)} width={sx(X0 + (i + 1) * bw) - sx(X0 + i * bw)} height={Y1 - sy(y)} fill="var(--muted)" fillOpacity={0.25} stroke="var(--muted)" strokeOpacity={0.6} />;
        })}
        <g {...lKer.props}>
          {bumps.map((b, i) => (
            <path key={i} d={curve(b)} fill="none" stroke="var(--link-1)" strokeWidth={lKer.on ? 2.2 : 1.2} strokeOpacity={0.7} />
          ))}
        </g>
        {truth && (
          <g {...lTruth.props}>
            <path d={curve(grid.map((x) => pop.pdf(x)))} fill="none" stroke="var(--link-2)" strokeWidth={lTruth.on ? 4 : 2.5} strokeDasharray="7 5" />
          </g>
        )}
        <g {...lKde.props}>
          <path d={`${curve(f)} L${sx(X1)},${sy(0)} L${sx(X0)},${sy(0)} Z`} fill="var(--accent)" fillOpacity={0.14} stroke="none" />
          <path d={curve(f)} fill="none" stroke="var(--accent)" strokeWidth={lKde.on ? 5 : 3.2} />
        </g>
        {xs.length === 0 && (
          <text x={(L + R) / 2} y={(Y0 + Y1) / 2} textAnchor="middle" fontSize={20} fill="var(--muted)">tap anywhere here to drop a dot</text>
        )}
        {/* the sand grains */}
        {xs.map((x, i) => (
          <circle key={i} cx={sx(x)} cy={Y1 + 24 + (i % 3) * 4} r={4} fill="var(--ink)" fillOpacity={0.85} />
        ))}
        <g {...lH.props}>
          <line x1={sx(5 - h)} x2={sx(5 + h)} y1={Y0 - 8} y2={Y0 - 8} stroke="var(--link-4)" strokeWidth={lH.on ? 5 : 3} />
          <text x={sx(5 + h) + 6} y={Y0 - 3} fontSize={16} fill="var(--link-4)">±h</text>
        </g>
        {loo && looCurve.length > 0 && (
          <g>
            <text x={L} y={LY0 - 8} fontSize={15} fill="var(--link-2)">leave-one-out score vs spread h →</text>
            <path d={looCurve.map((v, i) => `${i ? "L" : "M"}${lx(HGRID[i]).toFixed(1)},${ly(v).toFixed(1)}`).join(" ")} fill="none" stroke="var(--link-2)" strokeWidth={2} />
            <g {...lH.props}>
              <line x1={lx(h)} x2={lx(h)} y1={LY0 - 4} y2={LY1 + 2} stroke="var(--link-4)" strokeWidth={2.5} />
            </g>
            <circle cx={lx(best)} cy={ly(Math.max(...finite))} r={4} fill="var(--link-2)" />
          </g>
        )}
      </svg>
      <p className="font-mono text-sm tabular-nums text-muted" aria-live="off">
        {xs.length} points · h = {fmt(h)} · rule of thumb {Number.isFinite(hs) ? fmt(hs) : "—"} · leave-one-out best {Number.isFinite(best) ? fmt(best) : "—"}
      </p>
    </Frame>
  );
}

function clamp(x: number) {
  return Math.max(0.02, Math.min(9.98, x));
}

export const demo: KDEBandwidthProps = { mystery: "bimodal" };
