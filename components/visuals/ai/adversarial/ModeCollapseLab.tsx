"use client";
// @visual view
// @height 780
// Mode collapse on the 8-Gaussian ring (the test of Metz et al. 2017) and the Wasserstein fix (WGAN-GP,
// Gulrajani et al. 2017), trained live in a Web Worker on lib/ml/adversarial.ts. Heatmap idea after GAN Lab
// (Poloclub, Apache-2.0), rebuilt from scratch.
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { PX, PY, Pills, PlaneGrid, useThemeRGB } from "../aiKit";
import { EIGHT_MODES, EIGHT_SD, type GanLoss } from "@/lib/ml/adversarial";
import { useGan } from "./useGan";
import { DMap, Fakes, Meter, Reals } from "./parts";

type Preset = "collapse" | "fix" | "fair";
const PRESETS: Record<Preset, { label: string; loss: GanLoss; dSteps: number; gSteps: number; lrG: number }> = {
  collapse: { label: "Over-eager forger", loss: "nonsaturating", dSteps: 1, gSteps: 8, lrG: 0.01 },
  fair: { label: "Fair game", loss: "nonsaturating", dSteps: 1, gSteps: 1, lrG: 0.003 },
  fix: { label: "Wasserstein critic", loss: "wgan-gp", dSteps: 5, gSteps: 1, lrG: 0.003 },
};

export type ModeCollapseLabProps = {
  /** starting recipe: "collapse" (GAN, 8 forger steps per detective step, lr G 0.01), "fair" (GAN, 1:1), "fix" (WGAN-GP critic, 5 critic steps) */
  preset?: Preset;
  /** show the recipe buttons and sliders (default true) */
  controls?: boolean;
  autoplay?: boolean;
  seed?: number;
  title?: string;
  /** on: "modes" (islands with ≥ 4 % of the fakes), "quality" (share of fakes on an island), "round" */
  task?: TaskSpec & { on?: "modes" | "quality" | "round" };
};

/** Canvas strip: 8 rows (islands) × time, brightness = share of fakes on that island. */
function IslandStrip({ counts, label }: { counts: number[][]; label: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const rgb = useThemeRGB();
  const T = 150;
  useEffect(() => {
    const ctx = ref.current?.getContext("2d");
    if (!ctx) return;
    const img = ctx.createImageData(T, 8);
    const bg = rgb["--surface"];
    const ac = rgb["--accent"];
    const data = counts.slice(-T);
    for (let t = 0; t < T; t++)
      for (let k = 0; k < 8; k++) {
        const c = data[t - (T - data.length)];
        const v = c ? Math.min(1, (c[k] / 240) * 5) : 0;
        img.data.set([bg[0] + (ac[0] - bg[0]) * v, bg[1] + (ac[1] - bg[1]) * v, bg[2] + (ac[2] - bg[2]) * v, 255], 4 * (k * T + t));
      }
    ctx.putImageData(img, 0, 0);
  }, [counts, rgb]);
  return (
    <figure className="m-0">
      <canvas ref={ref} width={T} height={8} role="img" aria-label={label} className="h-24 w-full rounded border border-line" style={{ imageRendering: "pixelated" }} />
      <figcaption className="mt-1 text-xs text-muted">Rows: islands 1–8 (top to bottom). Time runs left → right.</figcaption>
    </figure>
  );
}

/**
 * ModeCollapseLab — the "eight islands" test: real data (green) sits on 8 small islands. An over-eager forger
 * (8 generator steps per detective step) finds whichever island the detective currently trusts, piles every fake
 * there, then hops to the next island when the detective catches on: mode collapse, visible in the island strip as
 * one bright row jumping between rows. "Wasserstein critic" swaps the detective for a WGAN-GP critic (gradient
 * penalty, 5 critic steps per forger step) whose smooth score keeps pointing every fake towards the nearest
 * uncovered island. Dashed rings mark islands; they fill orange when they hold ≥ 4 % of the fakes. Links:
 * "modes" (5 accent, covered islands), "real" (2 green), "critic" (4 pink, the heatmap), "ratio" (1 blue, the
 * step sliders).
 */
export function ModeCollapseLab({ preset: p0 = "collapse", controls = true, autoplay = true, seed = 1, title = "Eight islands", task }: ModeCollapseLabProps) {
  const announce = useAnnounce();
  const [preset, setPreset] = useState<Preset>(p0);
  const [loss, setLoss] = useState<GanLoss>(PRESETS[p0].loss);
  const [dSteps, setDSteps] = useState(PRESETS[p0].dSteps);
  const [gSteps, setGSteps] = useState(PRESETS[p0].gSteps);
  const [lrG, setLrG] = useState(PRESETS[p0].lrG);
  const cfg = useMemo(() => ({ real: "eight" as const, loss, dSteps, gSteps, lrG, lrD: 0.003, activation: "leaky" as const, seed, speed: 2 }), [loss, dSteps, gSteps, lrG, seed]);
  const gan = useGan(cfg, { autoplay, reducedRounds: 800 });
  const s = gan.snap;
  const lModes = useLink("modes");
  const lReal = useLink("real");
  const lCritic = useLink("critic");
  const lRatio = useLink("ratio");
  const counts = useMemo(() => (s?.history ?? []).map((h) => h.counts ?? new Array(8).fill(0)), [s?.history]);
  const now = counts.at(-1) ?? new Array(8).fill(0);
  const value = !s ? NaN : task?.on === "quality" ? s.quality : task?.on === "round" ? s.round : s.modes;
  const done = useTask(task, value);
  const pick = (p: Preset) => {
    const c = PRESETS[p];
    setPreset(p);
    setLoss(c.loss);
    setDSteps(c.dSteps);
    setGSteps(c.gSteps);
    setLrG(c.lrG);
    gan.reset(seed);
    announce(`${c.label}: training restarted.`);
  };
  const wass = loss === "wgan-gp";

  return (
    <Frame
      title={title}
      desc={s ? `${PRESETS[preset].label}. Round ${s.round}. Fakes cover ${s.modes} of 8 islands; ${Math.round(s.quality * 100)}% of fakes sit on an island.` : "Loading."}
      controls={
        <>
          <div className="flex flex-wrap gap-2">
            <PlayButton playing={gan.playing} onToggle={gan.toggle} />
            <Button onClick={() => gan.step(20)}>Step ×20</Button>
            <Button onClick={() => gan.reset(Math.floor(Math.random() * 1000) + 1)}>Reset</Button>
          </div>
          {controls && (
            <>
              <Pills label="Recipe" value={preset} options={(Object.keys(PRESETS) as Preset[]).map((k) => ({ v: k, label: PRESETS[k].label }))} onChange={pick} />
              <Pills label="Judge" value={loss} options={[{ v: "nonsaturating" as GanLoss, label: "GAN detective" }, { v: "wgan-gp" as GanLoss, label: "Wasserstein critic" }]} onChange={(l) => { setLoss(l); announce(l === "wgan-gp" ? "Wasserstein critic" : "GAN detective"); }} />
              <Slider label="forger steps" value={gSteps} min={1} max={10} onChange={setGSteps} color="var(--accent)" />
              <Slider label="judge steps" value={dSteps} min={1} max={8} onChange={setDSteps} color="var(--link-4)" />
              <Slider label="forger lr" value={lrG} min={0.001} max={0.02} step={0.001} onChange={setLrG} format={(v) => fmt(v, 3)} color="var(--link-1)" />
            </>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="grid gap-4 md:grid-cols-[minmax(0,1fr)_15rem]">
        <div className="relative mx-auto aspect-square w-full max-w-[440px]">
          <div {...lCritic.props} className="absolute inset-0" style={{ outline: lCritic.on ? "3px solid var(--link-4)" : undefined, borderRadius: 8 }}>
            <DMap grid={s?.grid ?? null} n={s?.n ?? 40} />
          </div>
          <svg viewBox="0 0 400 400" className="absolute inset-0 h-full w-full" aria-hidden>
            <PlaneGrid ticks={false} />
            <g {...lModes.props}>
              {EIGHT_MODES.map(([x, y], k) => {
                const on = now[k] >= 0.04 * 240;
                return (
                  <g key={k}>
                    <circle cx={PX(x)} cy={PY(y)} r={3 * EIGHT_SD * 200} fill={on ? "var(--accent)" : "none"} fillOpacity={0.18} stroke={on ? "var(--accent)" : "var(--ink)"} strokeOpacity={on ? 1 : 0.5} strokeWidth={on || lModes.on ? 2.2 : 1.2} strokeDasharray={on ? undefined : "4 3"} />
                    <text x={PX(x * 1.32)} y={PY(y * 1.32) + 4} fontSize={13} textAnchor="middle" fill="var(--muted)">
                      {k + 1}
                    </text>
                  </g>
                );
              })}
            </g>
            {s && (
              <g {...lReal.props}>
                <Reals real={s.real} r={lReal.on ? 3 : 1.8} opacity={0.7} />
              </g>
            )}
            {s && <Fakes fake={s.fake} arrows={s.arrows} showArrows every={3} r={3} scale={22} />}
          </svg>
        </div>
        <div className="flex flex-col gap-3">
          <p className="text-3xl font-bold tabular-nums" style={{ color: "var(--accent)" }} aria-live="polite">
            {s?.modes ?? 0}
            <span className="text-base font-normal text-muted"> / 8 islands covered</span>
          </p>
          {s && <Meter label="fakes that land on an island" value={s.quality} color="var(--accent)" text={`${Math.round(s.quality * 100)}%`} />}
          <p {...lRatio.props} className="font-mono text-xs tabular-nums" style={{ color: lRatio.on ? "var(--link-1)" : "var(--muted)" }}>
            round {s?.round ?? 0} · {wass ? "critic" : "detective"} : forger = {dSteps} : {gSteps}
          </p>
          <IslandStrip counts={counts} label={`Island strip: which islands hold fakes over time. Now covered: ${now.map((c, k) => (c >= 9.6 ? k + 1 : null)).filter(Boolean).join(", ") || "none"}.`} />
        </div>
      </div>
    </Frame>
  );
}

export const demo: ModeCollapseLabProps = {};
