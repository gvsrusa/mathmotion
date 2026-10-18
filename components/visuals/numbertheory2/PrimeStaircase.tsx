"use client";
// @visual view
// @height 640
import { useMemo, useState } from "react";
import { Frame, Slider, Button, PlayButton, useRaf, fmt } from "../shared";
import { Choice } from "./svgkit";
import { explicitWaves, Li, primePiTable, riemannR, ZETA_ZEROS } from "@/lib/math/numbertheory2";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type PrimeStaircaseProps = {
  /** Right end of the x-axis: 30, 100, 1000 or 10000. */
  xmax?: number;
  /** Show the explicit-formula curve (π rebuilt from zeta-zero waves); only for xmax ≤ 1000. */
  explicit?: boolean;
  /** Starting number of zero pairs ρ, ρ̄ in the explicit formula (0–50). */
  zeros?: number;
  /** Which smooth curves to show at the start (any of "li", "xlog", "R"). */
  curves?: ("li" | "xlog" | "R")[];
  /** Probe position x. */
  x?: number;
  title?: string;
  /** on: "zeros" number of zeros used | "x" probe | "pi" π(probe) | "err" |explicit − π| at the probe (mid-step). */
  task?: TaskSpec & { on?: "zeros" | "x" | "pi" | "err" };
};

const VW = 400;
const VH = 280;
const PAD = 34;
const TABLE = primePiTable(10000);
const piAt = (x: number) => TABLE[Math.max(0, Math.min(10000, Math.floor(x)))];

/**
 * The prime-counting staircase π(x) (steps up by 1 at each prime) against the smooth guesses
 * Li(x) = ∫₂ˣ dt/ln t, x / ln x and Riemann's R(x). Explicit-formula mode rebuilds π(x) as R-like
 * main term minus one wave per zeta zero ½ + iγ: each zero adds an oscillation ≈ cos(γ ln x), and
 * adding more (slider, or play) sharpens the curve into the staircase. The strip below shows the
 * wave of the newest zero. Links: "pi" (slot 5, staircase), "li" (slot 1), "xlog" (slot 2),
 * "R" (slot 4), "zeros" (slot 3, the explicit-formula curve and the waves).
 */
export function PrimeStaircase({ xmax: X0 = 100, explicit = false, zeros: z0 = 0, curves = ["li", "xlog"], x: probe0, title, task }: PrimeStaircaseProps) {
  const [xmax, setXmax] = useState(X0);
  const [ex, setEx] = useState(explicit);
  const [nz, setNz] = useState(z0);
  const [show, setShow] = useState<Set<string>>(new Set(curves));
  const [probe, setProbe] = useState(probe0 ?? Math.round(X0 * 0.6) + 0.5);
  const [playing, setPlaying] = useState(false);
  const [acc, setAcc] = useState(0);
  const announce = useAnnounce();
  const L = { pi: useLink("pi"), li: useLink("li"), xlog: useLink("xlog"), R: useLink("R"), zeros: useLink("zeros") };
  const exOk = ex && xmax <= 1000;

  const ymax = Math.max(4, piAt(xmax) * 1.15);
  const sx = (x: number) => PAD + ((x - 0) / xmax) * (VW - PAD - 8);
  const sy = (y: number) => VH - 22 - (y / ymax) * (VH - 34);

  const stair = useMemo(() => {
    let d = `M${sx(0)},${sy(0)}`;
    let c = 0;
    for (let k = 2; k <= xmax; k++)
      if (TABLE[k] > c) {
        d += `H${sx(k).toFixed(1)}V${sy(TABLE[k]).toFixed(1)}`;
        c = TABLE[k];
      }
    return d + `H${sx(xmax)}`;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [xmax]);
  const smooth = useMemo(() => {
    const curve = (f: (x: number) => number, from: number) => {
      let d = "";
      for (let i = 0; i <= 200; i++) {
        const x = from + ((xmax - from) * i) / 200;
        d += `${i ? "L" : "M"}${sx(x).toFixed(1)},${sy(f(x)).toFixed(1)}`;
      }
      return d;
    };
    return { li: curve(Li, 2), xlog: curve((x) => x / Math.log(x), 2.2), R: curve(riemannR, 1.5) };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [xmax]);
  const xs = useMemo(() => {
    const M = 900;
    const r = Math.log(xmax / 2);
    return Array.from({ length: M + 1 }, (_, i) => 2 * Math.exp((r * i) / M));
  }, [xmax]);
  const W = useMemo(() => (exOk ? explicitWaves(xs) : null), [exOk, xs]);
  const exPath = useMemo(() => {
    if (!W) return "";
    let d = "";
    xs.forEach((x, i) => {
      let v = W.base[i];
      for (let k = 0; k < nz; k++) v += W.waves[k][i];
      d += `${i ? "L" : "M"}${sx(x).toFixed(1)},${sy(v).toFixed(1)}`;
    });
    return d;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [W, nz]);
  const strip = useMemo(() => {
    if (!W || nz === 0) return "";
    const w = W.waves[nz - 1];
    const amp = Math.max(0.3, ...Array.from(w).map(Math.abs));
    let d = "";
    xs.forEach((x, i) => (d += `${i ? "L" : "M"}${sx(x).toFixed(1)},${(30 - (w[i] / amp) * 22).toFixed(1)}`));
    return d;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [W, nz]);

  useRaf(playing && exOk, (dt) => {
    const t = acc + dt;
    if (t > 0.25) {
      setAcc(0);
      if (nz >= 50) setPlaying(false);
      else setNz(nz + 1);
    } else setAcc(t);
  });

  const exAt = (x: number) => {
    if (!W) return NaN;
    // nearest grid sample
    const i = Math.round((Math.log(x / 2) / Math.log(xmax / 2)) * (xs.length - 1));
    const j = Math.max(0, Math.min(xs.length - 1, i));
    let v = W.base[j];
    for (let k = 0; k < nz; k++) v += W.waves[k][j];
    return v;
  };
  const pv = piAt(probe);
  const value = task?.on === "x" ? probe : task?.on === "pi" ? pv : task?.on === "err" ? Math.abs(exAt(probe) - pv) : nz;
  const done = useTask(task, value);
  const toggle = (k: string) =>
    setShow((s) => {
      const n = new Set(s);
      if (n.has(k)) n.delete(k);
      else n.add(k);
      return n;
    });
  const ticks = xmax <= 30 ? [10, 20, 30] : xmax <= 100 ? [25, 50, 75, 100] : xmax <= 1000 ? [250, 500, 750, 1000] : [2500, 5000, 7500, 10000];

  return (
    <Frame
      title={title ?? "The prime staircase"}
      desc={`π(x) up to ${xmax}: π(${xmax}) = ${piAt(xmax)}. Probe x = ${fmt(probe, 1)}: π = ${pv}, Li = ${fmt(Li(probe), 1)}, x/ln x = ${fmt(probe / Math.log(probe), 1)}.${exOk ? ` Explicit formula with ${nz} zeros.` : ""}`}
      controls={
        <>
          <Choice
            label="up to"
            value={xmax}
            options={[30, 100, 1000, 10000].map((v) => ({ id: v, label: v.toLocaleString("en-US") }))}
            onChange={(v) => {
              setXmax(v);
              setProbe(Math.round(v * 0.6) + 0.5);
              announce(`Up to ${v}: ${piAt(v)} primes.`);
            }}
          />
          <div role="group" aria-label="curves" className="flex flex-wrap gap-1.5">
            <Button pressed={show.has("li")} onClick={() => toggle("li")}>
              <span style={{ color: "var(--link-1)" }}>Li(x)</span>
            </Button>
            <Button pressed={show.has("xlog")} onClick={() => toggle("xlog")}>
              <span style={{ color: "var(--link-2)" }}>x / ln x</span>
            </Button>
            <Button pressed={show.has("R")} onClick={() => toggle("R")}>
              <span style={{ color: "var(--link-4)" }}>R(x)</span>
            </Button>
            <Button pressed={ex} onClick={() => setEx((v) => !v)}>
              <span style={{ color: "var(--link-3)" }}>zeta-zero waves</span>
            </Button>
          </div>
          <Slider label="x" value={probe} min={2.5} max={xmax} step={xmax <= 100 ? 0.5 : xmax / 200} onChange={setProbe} format={(v) => fmt(v, 1)} />
          {ex && (
            <>
              <Slider
                label="zeros"
                value={nz}
                min={0}
                max={50}
                onChange={(v) => {
                  setNz(v);
                  if (v) announce(`${v} zeros; newest at height ${ZETA_ZEROS[v - 1].toFixed(2)}`);
                }}
                color="var(--link-3)"
              />
              <PlayButton playing={playing} onToggle={() => (nz >= 50 ? (setNz(0), setPlaying(true)) : setPlaying((p) => !p))} />
            </>
          )}
          <p className="w-full font-mono text-sm">
            x = {fmt(probe, 1)}: <span className="text-accent">π(x) = {pv}</span>
            {show.has("li") && <span style={{ color: "var(--link-1)" }}> · Li ≈ {fmt(Li(probe), 1)}</span>}
            {show.has("xlog") && <span style={{ color: "var(--link-2)" }}> · x/ln x ≈ {fmt(probe / Math.log(probe), 1)}</span>}
            {show.has("R") && <span style={{ color: "var(--link-4)" }}> · R ≈ {fmt(riemannR(probe), 1)}</span>}
            {exOk && <span style={{ color: "var(--link-3)" }}> · {nz} zeros ≈ {fmt(exAt(probe), 2)}</span>}
            {ex && !exOk && <span className="block text-muted">Zero waves are drawn up to x = 1000.</span>}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox={`0 0 ${VW} ${VH}`} className="mx-auto w-full max-w-xl select-none" role="img" aria-label="Prime counting staircase and smooth approximations">
        <line x1={PAD} x2={VW - 8} y1={sy(0)} y2={sy(0)} stroke="var(--muted)" />
        <line x1={PAD} x2={PAD} y1={8} y2={sy(0)} stroke="var(--muted)" />
        {ticks.map((t) => (
          <g key={t} aria-hidden>
            <line x1={sx(t)} x2={sx(t)} y1={8} y2={sy(0)} stroke="var(--line)" strokeOpacity={0.5} />
            <text x={sx(t)} y={VH - 6} fontSize={13} textAnchor={t === ticks[ticks.length - 1] ? "end" : "middle"} fill="var(--muted)" className="font-mono">
              {t.toLocaleString("en-US")}
            </text>
          </g>
        ))}
        <text x={PAD - 4} y={sy(piAt(xmax))} fontSize={13} textAnchor="end" fill="var(--muted)" className="font-mono" aria-hidden>
          {piAt(xmax)}
        </text>
        {show.has("xlog") && <path d={smooth.xlog} fill="none" stroke="var(--link-2)" strokeWidth={L.xlog.on ? 4 : 2} {...L.xlog.props} />}
        {show.has("li") && <path d={smooth.li} fill="none" stroke="var(--link-1)" strokeWidth={L.li.on ? 4 : 2} {...L.li.props} />}
        {show.has("R") && <path d={smooth.R} fill="none" stroke="var(--link-4)" strokeWidth={L.R.on ? 4 : 2} {...L.R.props} />}
        <path d={stair} fill="none" stroke="var(--accent)" strokeWidth={L.pi.on ? 4 : 2.5} {...L.pi.props} />
        {exOk && <path d={exPath} fill="none" stroke="var(--link-3)" strokeWidth={L.zeros.on ? 3.5 : 2} strokeOpacity={0.95} {...L.zeros.props} />}
        <line x1={sx(probe)} x2={sx(probe)} y1={8} y2={sy(0)} stroke="var(--ink)" strokeDasharray="3 4" />
        <circle cx={sx(probe)} cy={sy(pv)} r={4.5} fill="var(--accent)" />
      </svg>
      {exOk && nz > 0 && (
        <svg viewBox={`0 0 ${VW} 60`} className="mx-auto w-full max-w-xl select-none" role="img" aria-label={`Wave contributed by the zero at height ${ZETA_ZEROS[nz - 1].toFixed(2)}`}>
          <line x1={PAD} x2={VW - 8} y1={30} y2={30} stroke="var(--line)" />
          <path d={strip} fill="none" stroke="var(--link-3)" strokeWidth={1.5} {...L.zeros.props} />
          <text x={PAD} y={12} fontSize={12} fill="var(--muted)" className="font-mono">
            wave of zero #{nz}: ρ = ½ + {ZETA_ZEROS[nz - 1].toFixed(3)}i
          </text>
        </svg>
      )}
    </Frame>
  );
}

export const demo: PrimeStaircaseProps = { xmax: 100, explicit: true, zeros: 10, curves: ["li"] };
