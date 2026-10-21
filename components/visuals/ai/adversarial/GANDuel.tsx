"use client";
// @visual view
// @height 760
// GAN view in the spirit of GAN Lab (Kahng et al. 2018, Poloclub & Google PAIR, Apache-2.0,
// https://github.com/poloclub/ganlab): discriminator heatmap, generator gradient arrows and the generator's warped
// noise grid. Written from scratch on lib/ml/nn.ts + lib/ml/adversarial.ts, trained in a Web Worker.
import { useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { Pills, PlaneGrid, PlanePoints } from "../aiKit";
import { LineChart } from "../training/parts";
import type { GanLoss, RealKind, V2 } from "@/lib/ml/adversarial";
import type { Pt } from "@/lib/ml/nn";
import { useGan } from "./useGan";
import { DMap, Fakes, MeshPaths, Meter, Reals } from "./parts";

export type GANDuelProps = {
  /** real data: ring, blobs, sine, line, eight, or "custom" (start in draw mode with `points`) */
  real?: RealKind;
  /** starting points for custom data, [[x, y], …] in [−1, 1]² */
  points?: V2[];
  /** data choices shown as pills (default ring, blobs, sine, line + Draw) */
  presets?: RealKind[];
  /** generator loss: "nonsaturating" (default), "minimax" (saturating, the break-it), "wgan-gp" */
  loss?: GanLoss;
  /** show the loss picker */
  losses?: boolean;
  lrG?: number;
  lrD?: number;
  /** detective (D) practice steps per round */
  dSteps?: number;
  gSteps?: number;
  /** show the learning-rate and D-step sliders (default true) */
  sliders?: boolean;
  /** show the push arrows / the rubber sheet at start */
  arrows?: boolean;
  mesh?: boolean;
  autoplay?: boolean;
  seed?: number;
  title?: string;
  /**
   * on: "match" (squared MMD between fakes and reals, lower = better copy), "dFake" (mean D on fakes),
   * "round", "push" (mean generator push |−∂L_G/∂x|), "points" (custom points drawn)
   */
  task?: TaskSpec & { on?: "match" | "dFake" | "round" | "push" | "points" };
};

const LABEL: Record<string, string> = { ring: "Ring", blobs: "Two blobs", sine: "Wave", line: "Line", eight: "Eight islands", custom: "Draw" };

/**
 * GANDuel — a forger (generator G, orange dots) and a detective (discriminator D, background colour) trained against
 * each other live on 2D points. Green dots are the real data. The background is D's opinion: green = "looks real",
 * pink = "looks fake". White arrows show where each fake wants to move to fool D (−∂L_G/∂x). The faint orange
 * "rubber sheet" is G's image of a square grid of noise z: G learns to stretch and fold it over the real data. "Draw"
 * lets the learner paint their own real data (click/drag or keyboard). Both nets are 2→16→16 MLPs (leaky ReLU),
 * Adam, batch 64. Links: "real" (2 green, real data), "fake" (5 accent, fakes and the sheet), "D" (4 pink, the
 * heatmap), "push" (1 blue, the arrows).
 */
export function GANDuel({ real: r0 = "ring", points: p0, presets = ["ring", "blobs", "sine", "line"], loss: l0 = "nonsaturating", losses = false, lrG: g0 = 0.003, lrD: d0 = 0.003, dSteps: ds0 = 1, gSteps = 1, sliders = true, arrows: a0 = true, mesh: m0 = true, autoplay = true, seed = 1, title = "Forger vs detective", task }: GANDuelProps) {
  const announce = useAnnounce();
  const [real, setReal] = useState<RealKind>(r0);
  const [custom, setCustom] = useState<Pt[]>(() => (p0 ?? []).map(([x, y]) => ({ x, y, label: 2 })));
  const [loss, setLoss] = useState<GanLoss>(l0);
  const [lrG, setLrG] = useState(g0);
  const [lrD, setLrD] = useState(d0);
  const [dSteps, setDSteps] = useState(ds0);
  const [showArrows, setShowArrows] = useState(a0);
  const [showMesh, setShowMesh] = useState(m0);
  const drawing = real === "custom";
  const usable = drawing && custom.length >= 3;
  const cfg = useMemo(
    () => ({ real: (drawing ? (usable ? "custom" : "ring") : real) as RealKind, points: usable ? custom.map((p) => [p.x, p.y] as V2) : undefined, loss, lrG, lrD, dSteps, gSteps, activation: "leaky" as const, seed, speed: 5 }),
    [real, drawing, usable, custom, loss, lrG, lrD, dSteps, gSteps, seed],
  );
  const gan = useGan(cfg, { autoplay: autoplay && (!drawing || usable) });
  const s = gan.snap;
  const lReal = useLink("real");
  const lFake = useLink("fake");
  const lD = useLink("D");
  const lPush = useLink("push");

  const value = !s ? NaN : task?.on === "dFake" ? s.dFake : task?.on === "round" ? s.round : task?.on === "push" ? s.push : task?.on === "points" ? custom.length : s.mmd;
  const done = useTask(task, value);
  const wass = loss === "wgan-gp";
  const match = s ? Math.max(0, 1 - Math.sqrt(s.mmd) / 0.9) : 0;
  const hist = s?.history ?? [];

  return (
    <Frame
      title={title}
      desc={
        s
          ? `${LABEL[real]} data, round ${s.round}. ${wass ? "Critic" : "Detective"} rates real data ${fmt(s.dReal, 2)} and fakes ${fmt(s.dFake, 2)}. Match ${Math.round(match * 100)}%.`
          : "Loading the forger and the detective."
      }
      controls={
        <>
          <div className="flex flex-wrap gap-2">
            <PlayButton playing={gan.playing} onToggle={gan.toggle} />
            <Button onClick={() => gan.step(10)}>Step ×10</Button>
            <Button onClick={() => { gan.reset(Math.floor(Math.random() * 1000) + 1); announce("New forger and detective."); }}>Reset</Button>
            <Button pressed={showArrows} onClick={() => setShowArrows(!showArrows)}>Arrows</Button>
            <Button pressed={showMesh} onClick={() => setShowMesh(!showMesh)}>Rubber sheet</Button>
          </div>
          <Pills
            label="Real data"
            value={real}
            options={[...presets, "custom" as RealKind].map((k) => ({ v: k, label: LABEL[k] }))}
            onChange={(k) => {
              setReal(k);
              announce(k === "custom" ? "Draw mode: click or drag on the plane to paint real data. At least 3 points." : `${LABEL[k]} data.`);
            }}
          />
          {losses && (
            <Pills
              label="Forger's goal"
              value={loss}
              options={[
                { v: "nonsaturating", label: "−log D (used)" },
                { v: "minimax", label: "log(1 − D) (original)" },
                { v: "wgan-gp", label: "Wasserstein" },
              ]}
              onChange={(l) => { setLoss(l); announce(`Loss ${l}`); }}
            />
          )}
          {sliders && (
            <>
              <Slider label="forger speed (lr G)" value={lrG} min={0.0005} max={0.02} step={0.0005} onChange={setLrG} format={(v) => fmt(v, 4)} color="var(--accent)" />
              <Slider label="detective speed (lr D)" value={lrD} min={0} max={0.02} step={0.0005} onChange={setLrD} format={(v) => fmt(v, 4)} color="var(--link-4)" />
              <Slider label="detective practice (D steps)" value={dSteps} min={1} max={10} onChange={setDSteps} color="var(--link-4)" />
            </>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="grid gap-4 md:grid-cols-[minmax(0,1fr)_15rem]">
        <div className="relative mx-auto aspect-square w-full max-w-[460px]">
          <div {...lD.props} className="absolute inset-0" style={{ outline: lD.on ? "3px solid var(--link-4)" : undefined, borderRadius: 8 }}>
            <DMap grid={s?.grid ?? null} n={s?.n ?? 40} />
          </div>
          <PlanePoints points={drawing ? custom : []} editable={drawing} activeClass={2} classes={1} r={5} onChange={(p) => setCustom(p.map((q) => ({ ...q, label: 2 })))} label="Your real data">
            <PlaneGrid />
            <g {...lFake.props}>{s && showMesh && <MeshPaths mesh={s.mesh} lines={s.meshLines} pts={s.meshPts} on={lFake.on} />}</g>
          </PlanePoints>
          <svg viewBox="0 0 400 400" className="pointer-events-none absolute inset-0 h-full w-full" aria-hidden>
            {s && !drawing && (
              <g {...lReal.props} style={{ pointerEvents: "auto" }}>
                <Reals real={s.real} r={lReal.on ? 3.6 : 2.4} />
              </g>
            )}
            {s && (
              <g {...lPush.props} style={{ pointerEvents: drawing ? "none" : "auto" }}>
                <Fakes fake={s.fake} arrows={s.arrows} showArrows={showArrows} hot={lPush.on} r={lFake.on ? 4.2 : 3.2} />
              </g>
            )}
          </svg>
          {drawing && !usable && (
            <p className="pointer-events-none absolute inset-x-0 top-3 text-center text-sm font-semibold" style={{ color: "var(--link-2)" }}>
              Paint at least 3 real points (click or drag)
            </p>
          )}
        </div>
        <div className="flex flex-col gap-3">
          <ul className="space-y-1 text-xs">
            <li style={{ color: "var(--link-2)" }}>● real data</li>
            <li style={{ color: "var(--accent)" }}>● forger&apos;s fakes (G)</li>
            <li>
              <span style={{ color: "var(--link-2)" }}>■</span> / <span style={{ color: "var(--link-4)" }}>■</span> {wass ? "critic: higher / lower score" : "detective says real / fake"}
            </li>
            <li>→ where each fake wants to go</li>
          </ul>
          {s && !wass && (
            <>
              <Meter label="D on real data" value={s.dReal} color="var(--link-2)" text={`${Math.round(s.dReal * 100)}% real`} />
              <Meter label="D on fakes" value={s.dFake} color="var(--accent)" text={`${Math.round(s.dFake * 100)}% real`} />
            </>
          )}
          {s && <Meter label="How good is the copy?" value={match} color="var(--accent)" text={`${Math.round(match * 100)}%`} />}
          <p className="font-mono text-xs tabular-nums text-muted" aria-live="polite">
            round {s?.round ?? 0} · MMD² {fmt(s?.mmd ?? 0, 3)} · push {fmt(s?.push ?? 0, 2)}
            {s?.diverged ? " · diverged, press Reset" : ""}
          </p>
          {hist.length > 1 && (
            <LineChart
              label={wass ? "Critic loss and generator loss per round" : "Detective's average score on real data and on fakes per round. Both head to 0.5 when the forger wins."}
              series={
                wass
                  ? [
                      { label: "critic loss", pts: hist.map((h) => h.d), color: "var(--link-4)" },
                      { label: "forger loss", pts: hist.map((h) => h.g), color: "var(--accent)" },
                    ]
                  : [
                      { label: "D(real)", pts: hist.map((h) => h.dReal), color: "var(--link-2)" },
                      { label: "D(fake)", pts: hist.map((h) => h.dFake), color: "var(--accent)" },
                    ]
              }
              xMax={hist.length - 1}
              yMin={wass ? undefined : 0}
              yMax={wass ? undefined : 1}
              xLabel="time"
              yLabel=""
              height={130}
            />
          )}
        </div>
      </div>
    </Frame>
  );
}

export const demo: GANDuelProps = {};
