"use client";
// @visual view
// @height 720
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import type { ActName } from "@/lib/ml/nn";
import { ACT_INFO, CURVES, chainGain, deadUnits, mlp1, type ActKey } from "@/lib/ml/neural";
import { useTrainer } from "../useTrainer";
import { Pills } from "../aiKit";

export type ActivationGalleryProps = {
  /** "gallery": an activation f and its slope f′ with a draggable input z and a depth chain (default);
   *  "dead": the dead-ReLU lab, a 16-neuron network trained live where a big learning rate kills neurons. */
  mode?: "gallery" | "dead";
  /** gallery: the function shown first (default "relu") and the ones offered (default all) */
  fn?: ActKey;
  fns?: ActKey[];
  /** gallery: starting input z (default 1) and chain depth (default 6) */
  z?: number;
  depth?: number;
  /** dead: hidden activation relu | leaky (default "relu"), learning rate (default 0.1), seed (default 1) */
  activation?: "relu" | "leaky";
  lr?: number;
  seed?: number;
  title?: string;
  /**
   * Visual exercise. gallery `on`: "z", "f" (f(z)), "df" (f′(z)), "gain" (f′(z)^depth, what survives the chain), "depth";
   * dead `on`: "dead" (neurons dead on the data), "alive", "loss", "epoch", "lr".
   */
  task?: TaskSpec & { on?: "z" | "f" | "df" | "gain" | "depth" | "dead" | "alive" | "loss" | "epoch" | "lr" };
};

const ALL: ActKey[] = ["step", "sigmoid", "tanh", "relu", "leaky", "elu", "gelu", "silu", "softplus"];
const W = 400;
const H = 260;
const ZR = 4;
const YR: [number, number] = [-1.4, 3];
const sx = (z: number) => ((z + ZR) / (2 * ZR)) * W;
const sy = (y: number) => H - ((y - YR[0]) / (YR[1] - YR[0])) * H;

/**
 * ActivationGallery — what a neuron does after adding up its inputs. Gallery mode: the activation f(z) (accent) and its
 * slope f′(z) (green, dashed) on z ∈ [−4, 4]; drag the input z (or Tab + arrows) to read both and see the tangent line.
 * The chain of lamps below passes a signal back through `depth` layers that all sit at the same z: each lamp is
 * multiplied by f′(z), so with sigmoid (f′ ≤ ¼) the light dies fast, while ReLU passes it on unchanged (or kills it
 * when z < 0). Dead mode: a 1-input network with 16 hidden neurons learns a wave in a Web Worker; each tile is one
 * neuron's output over the data; a neuron whose input is ≤ 0 on every point is dead (grey, zero gradient) and can
 * never come back. Too big a learning rate kills most of them. Links: "f" (5 accent, the curve), "df" (2 green, the
 * slope), "z" (1 blue, the input marker), "chain" (3 yellow, the lamps), "dead" (4 pink, dead tiles).
 */
export function ActivationGallery(props: ActivationGalleryProps) {
  return props.mode === "dead" ? <DeadLab {...props} /> : <Gallery {...props} />;
}

function Gallery({ fn: fn0 = "relu", fns = ALL, z: z0 = 1, depth: d0 = 6, title = "Activation functions and their slopes", task }: ActivationGalleryProps) {
  const announce = useAnnounce();
  const [fn, setFn] = useState<ActKey>(fn0);
  const [z, setZ] = useState(z0);
  const [depth, setDepth] = useState(d0);
  const fL = useLink("f");
  const dL = useLink("df");
  const zL = useLink("z");
  const cL = useLink("chain");
  const svg = useRef<SVGSVGElement>(null);
  const drag = useRef(false);
  const A = ACT_INFO[fn];
  const fz = A.f(z);
  const dfz = A.df(z);
  const gain = chainGain(fn, z, depth);
  const path = (g: (x: number) => number) => {
    let d = "";
    let prev = NaN;
    for (let i = 0; i <= 240; i++) {
      const x = -ZR + (2 * ZR * i) / 240;
      const y = Math.max(YR[0] - 1, Math.min(YR[1] + 1, g(x)));
      const jump = Number.isFinite(prev) && Math.abs(y - prev) > 0.5; // the step function's jump: lift the pen
      d += `${!d || jump ? "M" : "L"}${sx(x).toFixed(1)},${sy(y).toFixed(1)}`;
      prev = y;
    }
    return d;
  };
  const curves = useMemo(() => ({ f: path(A.f), df: path(A.df) }), [A]);  
  const tv: Record<string, number> = { z, f: fz, df: dfz, gain, depth };
  const done = useTask(task, tv[task?.on ?? "df"]);
  const setFromPointer = (e: React.PointerEvent) => {
    const r = svg.current!.getBoundingClientRect();
    const v = Math.round((((e.clientX - r.left) / r.width) * 2 * ZR - ZR) * 10) / 10;
    setZ(Math.max(-ZR, Math.min(ZR, v)));
  };
  const tan = (x: number) => fz + dfz * (x - z);
  const lamps = Array.from({ length: depth + 1 }, (_, k) => dfz ** k);

  return (
    <Frame
      title={title}
      desc={`${A.label}: at z = ${fmt(z, 1)}, f(z) = ${fmt(fz, 3)} and the slope f′(z) = ${fmt(dfz, 3)}. A signal passed back through ${depth} such layers is multiplied by ${fmt(gain, 6)}.`}
      controls={
        <>
          <Pills label="Function" value={fn} options={fns.map((v) => ({ v, label: ACT_INFO[v].label }))} onChange={(v) => { setFn(v); announce(`${ACT_INFO[v].label}. ${ACT_INFO[v].who}`); }} />
          <span {...zL.props} className="flex min-w-0 flex-1 basis-48">
            <Slider label="input z" value={z} min={-ZR} max={ZR} step={0.1} onChange={setZ} format={(v) => fmt(v, 1)} color="var(--link-1)" />
          </span>
          <span {...cL.props} className="flex min-w-0 flex-1 basis-48">
            <Slider label="layers" value={depth} min={1} max={20} step={1} onChange={setDepth} color="var(--link-3)" />
          </span>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg
        ref={svg}
        viewBox={`0 0 ${W} ${H}`}
        className="w-full touch-none select-none rounded-xl border border-line bg-surface-2"
        role="group"
        aria-label={`Graph of ${A.label} and its slope. Drag to move the input z.`}
        onPointerDown={(e) => { drag.current = true; svg.current!.setPointerCapture(e.pointerId); setFromPointer(e); }}
        onPointerMove={(e) => drag.current && setFromPointer(e)}
        onPointerUp={() => (drag.current = false)}
      >
        {[-3, -2, -1, 1, 2, 3].map((t) => <line key={t} x1={sx(t)} x2={sx(t)} y1={0} y2={H} stroke="var(--ink)" strokeOpacity={0.06} />)}
        {[-1, 1, 2].map((t) => <line key={t} x1={0} x2={W} y1={sy(t)} y2={sy(t)} stroke="var(--ink)" strokeOpacity={0.06} />)}
        <line x1={0} x2={W} y1={sy(0)} y2={sy(0)} stroke="var(--ink)" strokeOpacity={0.3} />
        <line x1={sx(0)} x2={sx(0)} y1={0} y2={H} stroke="var(--ink)" strokeOpacity={0.3} />
        {[-4, -2, 2, 4].map((t) => <text key={t} x={sx(t) + (t === 4 ? -12 : 3)} y={sy(0) + 14} fontSize={11} fill="var(--muted)" className="font-mono">{t}</text>)}
        {[1, 2].map((t) => <text key={t} x={sx(0) + 4} y={sy(t) + 4} fontSize={11} fill="var(--muted)" className="font-mono">{t}</text>)}
        <path d={curves.df} fill="none" stroke="var(--link-2)" strokeWidth={dL.on ? 4 : 2.2} strokeDasharray="6 4" {...dL.props} />
        <path d={curves.f} fill="none" stroke="var(--accent)" strokeWidth={fL.on ? 5 : 3.2} strokeLinejoin="round" {...fL.props} />
        <line x1={sx(z - 1.2)} y1={sy(tan(z - 1.2))} x2={sx(z + 1.2)} y2={sy(tan(z + 1.2))} stroke="var(--link-2)" strokeWidth={2} strokeOpacity={0.8} />
        <line x1={sx(z)} x2={sx(z)} y1={0} y2={H} stroke="var(--link-1)" strokeWidth={zL.on ? 3 : 1.5} strokeDasharray="3 3" />
        <circle cx={sx(z)} cy={sy(Math.max(YR[0], Math.min(YR[1], fz)))} r={7} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} />
        <circle cx={sx(z)} cy={sy(Math.max(YR[0], Math.min(YR[1], dfz)))} r={5} fill="var(--link-2)" stroke="var(--surface)" strokeWidth={2} />
        <text x={8} y={18} fontSize={13} fill="var(--accent)" className="font-mono">f(z) = {fmt(fz, 3)}</text>
        <text x={8} y={36} fontSize={13} fill="var(--link-2)" className="font-mono">f′(z) = {fmt(dfz, 3)}</text>
      </svg>
      <div className="mt-3" {...cL.props}>
        <p className="mb-1 text-xs text-muted">
          A signal sent back through <span style={{ color: "var(--link-3)" }}>{depth} layers</span>, each multiplying it by f′(z) = {fmt(dfz, 3)}:
        </p>
        <div className="flex flex-wrap items-center gap-1" aria-hidden>
          {lamps.map((v, k) => {
            const b = Math.sqrt(Math.max(0, Math.min(1, Math.abs(v)))); // √ so a fading signal stays visible a few lamps longer
            return (
              <span
                key={k}
                className="grid h-9 w-9 place-items-center rounded-full border font-mono text-[10px]"
                style={{ borderColor: cL.on ? "var(--link-3)" : "var(--line)", background: `color-mix(in srgb, var(--link-3) ${Math.round(b * 85)}%, transparent)`, color: b > 0.5 ? "var(--surface)" : "var(--muted)" }}
              >
                {k}
              </span>
            );
          })}
        </div>
        <p className="mt-1 font-mono text-sm tabular-nums">
          left after {depth}: <span style={{ color: "var(--link-3)" }}>{gain === 0 ? "0 (gone)" : Math.abs(gain) < 1e-3 ? gain.toExponential(2).replace("-", "−") : fmt(gain, 4)}</span>
        </p>
      </div>
    </Frame>
  );
}

const XS = Array.from({ length: 40 }, (_, i) => -1 + (2 * i) / 39);
const TARGET = XS.map((x) => ({ x, y: 0, label: CURVES.wave.f(x) }));
const DATA = { train: TARGET, test: [] };
const LRS = [0.03, 0.1, 0.3, 0.6, 1];

function DeadLab({ activation: act0 = "relu", lr: lr0 = 0.1, seed = 1, title = "The dead-neuron lab", task }: ActivationGalleryProps) {
  const announce = useAnnounce();
  const [act, setAct] = useState<"relu" | "leaky">(act0);
  const [lr, setLr] = useState(lr0);
  const dL = useLink("dead");
  const fL = useLink("f");
  const cfg = useMemo(
    () => ({ hidden: [16], activation: act as ActName, features: ["x" as const], problem: "regression" as const, optimizer: "sgd" as const, lr, batch: 8, seed, grid: 0, neuronGrid: 0, speed: 2, maxEpochs: 1500 }),
    [act, lr, seed],
  );
  const tr = useTrainer(cfg, DATA);
  const s = tr.snap && tr.snap.sizes.join() === "1,16,1" ? tr.snap : null;
  const dead = s ? deadUnits(s.W[0], s.b[0], XS) : Array(16).fill(false);
  const nDead = dead.filter(Boolean).length;
  const tv: Record<string, number> = { dead: s ? nDead : NaN, alive: s ? 16 - nDead : NaN, loss: s?.trainLoss ?? NaN, epoch: s?.epoch ?? 0, lr };
  const done = useTask(task, tv[task?.on ?? "dead"]);
  const fit = s ? XS.map((x) => mlp1(s.W, s.b, s.sizes, s.acts, x)) : null;
  const FW = 400;
  const FH = 150;
  const fx = (x: number) => ((x + 1) / 2) * FW;
  const fy = (y: number) => FH / 2 - y * (FH / 2.4);
  const line = (ys: number[]) => ys.map((y, i) => `${i ? "L" : "M"}${fx(XS[i]).toFixed(1)},${fy(Math.max(-1.2, Math.min(1.2, y))).toFixed(1)}`).join("");

  return (
    <Frame
      title={title}
      desc={`A network with 16 ${act} neurons learning a wave, learning rate ${lr}. Epoch ${s?.epoch ?? 0}, loss ${fmt(tv.loss, 4)}. ${nDead} of 16 neurons are dead.${s?.diverged ? " Training blew up." : ""}`}
      controls={
        <>
          <Pills label="Learning rate" value={lr} options={LRS.map((v) => ({ v, label: String(v) }))} onChange={(v) => { setLr(v); tr.reset(); announce(`Learning rate ${v}. Weights re-initialised.`); }} />
          <Pills label="Activation" value={act} options={[{ v: "relu", label: "ReLU" }, { v: "leaky", label: "leaky ReLU" }]} onChange={(v) => { setAct(v); announce(v === "leaky" ? "Leaky ReLU: a small slope below zero keeps a trickle of gradient." : "ReLU"); }} />
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <PlayButton playing={tr.playing} onToggle={tr.toggle} />
        <Button onClick={() => tr.step(5)}>Step ×5</Button>
        <Button onClick={() => { tr.reset(); announce("New random neurons."); }}>↺ Reset</Button>
        <span className="font-mono text-sm tabular-nums text-muted">
          epoch <span className="text-ink">{s?.epoch ?? 0}</span> · loss <span className="text-ink">{fmt(tv.loss, 4)}</span>
        </span>
      </div>
      <svg viewBox={`0 0 ${FW} ${FH}`} className="w-full rounded-xl border border-line bg-surface-2" role="img" aria-label={`Target wave and the network's fit, loss ${fmt(tv.loss, 4)}`}>
        <line x1={0} x2={FW} y1={fy(0)} y2={fy(0)} stroke="var(--ink)" strokeOpacity={0.2} />
        {TARGET.map((p, i) => <circle key={i} cx={fx(p.x)} cy={fy(p.label)} r={3} fill="var(--link-1)" />)}
        {fit && <path d={line(fit)} fill="none" stroke="var(--accent)" strokeWidth={fL.on ? 5 : 3} {...fL.props} />}
      </svg>
      <p className="mb-1 mt-3 text-xs text-muted">
        The 16 hidden neurons (each tile: its output over the data). <span style={{ color: "var(--link-4)" }}>{act === "relu" ? `Dead: ${nDead}` : `Below zero on every point: ${nDead} (a 1% slope still lets them learn)`}</span>
      </p>
      <ul className="grid max-w-lg grid-cols-8 gap-1" {...dL.props}>
        {Array.from({ length: 16 }, (_, k) => {
          const w = s ? s.W[0][k] : 0;
          const b = s ? s.b[0][k] : 0;
          const out = XS.map((x) => (act === "relu" ? Math.max(0, w * x + b) : w * x + b > 0 ? w * x + b : 0.01 * (w * x + b)));
          const mx = Math.max(0.05, ...out.map(Math.abs));
          const d = out.map((v, i) => `${i ? "L" : "M"}${(i / 39) * 40},${36 - (v / mx) * 30}`).join("");
          return (
            <li key={k} className="relative aspect-square rounded-md border" style={{ borderColor: dead[k] ? (dL.on ? "var(--link-4)" : "var(--line)") : "var(--accent)", opacity: dead[k] ? 0.55 : 1 }}>
              <svg viewBox="0 0 40 40" className="h-full w-full" role="img" aria-label={`Neuron ${k + 1}: ${dead[k] ? "dead" : "alive"}`}>
                <path d={d} fill="none" stroke={dead[k] ? "var(--muted)" : "var(--accent)"} strokeWidth={2.2} />
              </svg>
              {dead[k] && <span className="absolute inset-0 grid place-items-center font-mono text-[10px]" style={{ color: "var(--link-4)" }} aria-hidden>zzz</span>}
            </li>
          );
        })}
      </ul>
      {s && act === "relu" && nDead >= 12 && <p className="mt-2 text-sm" style={{ color: "var(--bad)" }}>Most neurons are dead: the fit is stuck near a flat line. Their gradient is exactly zero, so no amount of training wakes them.</p>}
    </Frame>
  );
}

export const demo: ActivationGalleryProps = { fn: "sigmoid", z: 0, depth: 8 };
