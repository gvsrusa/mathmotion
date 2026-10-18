"use client";
// @visual view
// @height 640
import { useDeferredValue, useMemo, useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { ISING_KC, blockSpin, effectiveK, isingSample, magnetization, neighbourAgreement, type Spins } from "@/lib/math/fields";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type LatticeZoomProps = {
  title?: string;
  /** Coupling K = J/kT (0.1–0.8, default 0.3). K_c = ½ ln(1+√2) ≈ 0.4407 is the critical point. */
  K?: number;
  /** Starting zoom level 0–3 (0 = 81×81 spins, 3 = 3×3 blocks). */
  level?: number;
  /** Show the coupling slider (default true). */
  control?: boolean;
  /** Random seed for the sample. */
  seed?: number;
  /**
   * on: "level" (zoom level 0–3) | "K" (the slider value) | "agreement" (fraction of agreeing neighbours at
   * the current level) | "keff" (effective coupling at the current level) | "flow" (K_eff after 3 zoom-outs − K).
   */
  task?: TaskSpec & { on?: "level" | "K" | "agreement" | "keff" | "flow" };
};

const L0 = 81, SZ = 300;

/** SVG path of the "up" cells of an M×M lattice drawn into a SZ×SZ square. */
function upPath(s: Spins, M: number): string {
  const c = SZ / M;
  let d = "";
  for (let i = 0; i < M; i++) {
    let j = 0;
    while (j < M) {
      if (s[i * M + j] !== 1) { j++; continue; }
      const j0 = j;
      while (j < M && s[i * M + j] === 1) j++;
      d += `M${(j0 * c).toFixed(2)},${(i * c).toFixed(2)}h${((j - j0) * c).toFixed(2)}v${c.toFixed(2)}h${(-(j - j0) * c).toFixed(2)}z`;
    }
  }
  return d;
}

/**
 * Block-spin renormalisation of a 2D Ising magnet. An 81×81 lattice of ±1 spins is sampled at coupling
 * K (heat-bath + Wolff cluster Monte Carlo). "Zoom out" replaces each 3×3 block by the majority spin
 * (Kadanoff), giving 27×27, 9×9, 3×3. For every level we measure the fraction of agreeing neighbours and
 * convert it to an effective coupling K_eff via Onsager's exact nearest-neighbour correlation. The flow
 * line shows K_eff level by level: hot lattices (K < K_c) flow towards K = 0 (random noise), cold ones
 * towards large K (all aligned), and near K_c the picture looks the same at every zoom (fixed point).
 * Links: "lattice" (slot 1 blue, the spins), "block" (slot 5 accent, the 3×3 blocks), "flow" (slot 2 green,
 * the K_eff flow), "fixed" (slot 3 yellow, the critical fixed point K_c).
 */
export function LatticeZoom({ title, K: K0 = 0.3, level: lv0 = 0, control = true, seed: seed0 = 1, task }: LatticeZoomProps) {
  const announce = useAnnounce();
  const [K, setK] = useState(Math.max(0.1, Math.min(0.8, K0)));
  const [level, setLevel] = useState(Math.max(0, Math.min(3, Math.round(lv0))));
  const [seed, setSeed] = useState(seed0);
  const Kd = useDeferredValue(K);

  const levels = useMemo(() => {
    const out: { s: Spins; M: number }[] = [{ s: isingSample(L0, Kd, seed), M: L0 }];
    while (out[out.length - 1].M > 3) {
      const { s, M } = out[out.length - 1];
      out.push({ s: blockSpin(s, M, 3), M: M / 3 });
    }
    return out;
  }, [Kd, seed]);
  const stats = useMemo(
    () => levels.map(({ s, M }) => { const a = neighbourAgreement(s, M); return { a, keff: effectiveK(2 * a - 1), m: magnetization(s) }; }),
    [levels],
  );
  const cur = levels[level];
  const paths = useMemo(() => levels.map(({ s, M }) => upPath(s, M)), [levels]);

  const value =
    task?.on === "level" ? level : task?.on === "K" ? K : task?.on === "agreement" ? stats[level].a : task?.on === "keff" ? stats[level].keff : task?.on === "flow" ? stats[3].keff - stats[0].keff : level;
  const done = useTask(task, value);
  const latL = useLink("lattice"), blkL = useLink("block"), flowL = useLink("flow"), fixL = useLink("fixed");

  const zoom = (d: number) => {
    const n = Math.max(0, Math.min(3, level + d));
    setLevel(n);
    announce(`Level ${n}: ${levels[n].M} by ${levels[n].M} ${n ? "blocks" : "spins"}. ${fmt(stats[n].a * 100, 0)}% of neighbours agree; effective coupling ${fmt(stats[n].keff, 2)}.`);
  };

  // flow line geometry
  const FW = 320, FH = 70, kx = (k: number) => 16 + (Math.min(k, 1) / 1) * (FW - 32);
  const phase = K < ISING_KC - 0.02 ? "hot: flows to randomness" : K > ISING_KC + 0.02 ? "cold: flows to order" : "near critical: looks the same at every zoom";
  const c = SZ / cur.M;

  const desc = `Coupling K = ${fmt(K, 2)} (${phase}). Level ${level}: ${cur.M}×${cur.M}. Agreeing neighbours by level: ${stats.map((s) => `${fmt(s.a * 100, 0)}%`).join(", ")}. Effective couplings: ${stats.map((s) => fmt(s.keff, 2)).join(" → ")}.`;

  return (
    <Frame
      title={title ?? "Zoom out of a magnet"}
      desc={desc}
      controls={
        <>
          {control && (
            <Slider label="coupling K" value={K} min={0.1} max={0.8} step={0.01} onChange={setK} format={(v) => fmt(v, 2)} />
          )}
          <div className="flex flex-wrap gap-2" role="group" aria-label="Zoom">
            <Button onClick={() => zoom(1)}>zoom out (3×3 → 1)</Button>
            <Button onClick={() => zoom(-1)}>zoom in</Button>
            <Button onClick={() => setSeed((s) => s + 1)}>new sample</Button>
          </div>
          <p className="w-full font-mono text-sm" aria-live="polite">
            <span className="text-muted">level {level} · {cur.M}×{cur.M} · </span>
            <span>{fmt(stats[level].a * 100, 0)}% neighbours agree</span>
            <span className="text-muted"> · </span>
            <span style={{ color: "var(--link-2)" }}>K_eff = {stats[level].keff >= 1.5 ? "≥1.5" : fmt(stats[level].keff, 2)}</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="grid items-start gap-3 md:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <svg viewBox={`-2 -2 ${SZ + 4} ${SZ + 4}`} className="mx-auto block w-full max-w-sm" role="img" aria-label={`Spin lattice, ${cur.M} by ${cur.M}; white = up, dark = down.`}>
          <rect x={0} y={0} width={SZ} height={SZ} fill="var(--surface)" stroke="var(--line)" />
          <path d={paths[level]} fill="var(--ink)" fillOpacity={latL.on ? 1 : 0.85} {...(latL.props as React.SVGProps<SVGPathElement>)} data-link-el="lattice" />
          {cur.M >= 9 && (
            <g {...(blkL.props as React.SVGProps<SVGGElement>)} data-link-el="block" stroke="var(--accent)" strokeOpacity={blkL.on ? 0.9 : 0.45} strokeWidth={blkL.on ? 1.6 : 0.8}>
              {Array.from({ length: cur.M / 3 - 1 }, (_, i) => (
                <g key={i}>
                  <line x1={(i + 1) * 3 * c} x2={(i + 1) * 3 * c} y1={0} y2={SZ} />
                  <line y1={(i + 1) * 3 * c} y2={(i + 1) * 3 * c} x1={0} x2={SZ} />
                </g>
              ))}
            </g>
          )}
          {cur.M === 3 && <rect x={0} y={0} width={SZ} height={SZ} fill="none" stroke="var(--accent)" strokeWidth={2} />}
        </svg>
        <div className="flex flex-col gap-3">
          <div className="grid grid-cols-4 gap-2" role="group" aria-label="Levels">
            {levels.map((lv, i) => (
              <button
                key={i}
                type="button"
                onClick={() => { setLevel(i); announce(`Level ${i}`); }}
                aria-pressed={level === i}
                className="flex flex-col items-center gap-1 rounded-md border border-line p-1 aria-pressed:border-accent"
              >
                <svg viewBox={`0 0 ${SZ} ${SZ}`} className="block w-full" aria-hidden>
                  <rect width={SZ} height={SZ} fill="var(--surface)" stroke="var(--line)" strokeWidth={6} />
                  <path d={paths[i]} fill="var(--ink)" fillOpacity={0.85} />
                </svg>
                <span className="font-mono text-[10px] leading-none text-muted sm:text-xs"><span className="sr-only">Level {i}: </span>{lv.M}×{lv.M}</span>
                <span className="font-mono text-[10px] leading-none sm:text-xs">{fmt(stats[i].a * 100, 0)}%</span>
              </button>
            ))}
          </div>
          <figure>
            <svg viewBox={`0 0 ${FW} ${FH}`} className="block w-full" role="img" aria-label={`Effective coupling flow: ${stats.map((s) => fmt(s.keff, 2)).join(" then ")}.`}>
              <line x1={kx(0)} x2={kx(1)} y1={44} y2={44} stroke="var(--muted)" strokeWidth={1.5} />
              {[0, 0.25, 0.5, 0.75, 1].map((t) => (
                <g key={t}>
                  <line x1={kx(t)} x2={kx(t)} y1={40} y2={48} stroke="var(--muted)" />
                  <text x={kx(t)} y={62} textAnchor="middle" fontSize={10} fill="var(--muted)" className="font-mono">{t === 1 ? "1+" : t}</text>
                </g>
              ))}
              <g {...(fixL.props as React.SVGProps<SVGGElement>)} data-link-el="fixed">
                <line x1={kx(ISING_KC)} x2={kx(ISING_KC)} y1={30} y2={52} stroke="var(--link-3)" strokeWidth={fixL.on ? 3.5 : 2} />
                <text x={kx(ISING_KC)} y={24} textAnchor="middle" fontSize={10} fill="var(--link-3)" className="font-mono">K_c</text>
              </g>
              <text x={kx(0)} y={24} fontSize={10} fill="var(--muted)" className="font-mono">random</text>
              <text x={kx(1)} y={24} textAnchor="end" fontSize={10} fill="var(--muted)" className="font-mono">ordered</text>
              <g {...(flowL.props as React.SVGProps<SVGGElement>)} data-link-el="flow">
                {stats.slice(0, -1).map((s, i) => {
                  const a = kx(s.keff), b = kx(stats[i + 1].keff);
                  const h = 8 + 4 * i;
                  return <path key={i} d={`M${a},44 Q${(a + b) / 2},${44 - h * 2} ${b},44`} fill="none" stroke="var(--link-2)" strokeWidth={flowL.on ? 2.6 : 1.6} strokeOpacity={i < level ? 1 : 0.35} />;
                })}
                {stats.map((s, i) => (
                  <circle key={i} cx={kx(s.keff)} cy={44} r={i === level ? 5.5 : 3.5} fill={i === 0 ? "var(--ink)" : "var(--link-2)"} opacity={i <= level ? 1 : 0.4} />
                ))}
              </g>
            </svg>
            <figcaption className="text-center font-mono text-xs text-muted">effective coupling K_eff at each zoom · {phase}</figcaption>
          </figure>
        </div>
      </div>
    </Frame>
  );
}

export const demo: LatticeZoomProps = { K: 0.3 };
