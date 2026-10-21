"use client";
// @visual view
// @height 700
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { Choice } from "../../fourier/kit";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { makeRng } from "@/lib/math/probability";
import { flowForward, flowJacobian, flowKL, initFlow, makeAdam, makeMixture, trainFlowStep, type Planar, type Pt, type ShapeName } from "@/lib/ml/generative";
import { Readout, SHAPE_LABELS, drawDots, readPalette, shape, useThemeTick, useWorldCanvas, type View } from "./genKit";

export type FlowWarpProps = {
  /** Target shape the flow is trained toward (default "ring"). */
  target?: ShapeName;
  /** Targets offered as buttons (default ring, moons, smiley, two). */
  targets?: ShapeName[];
  /** Number of planar layers (default 16). */
  layers?: number;
  /** Start training on mount (default false). */
  autoplay?: boolean;
  /** Start from a flow already trained for this many Adam steps (default 0 = near-identity; keep ≤ 300). */
  pretrain?: number;
  /** Starting probe point in the base plane (default [0.6, 0.4]). */
  probe?: Pt;
  title?: string;
  /**
   * on: "kl" (estimated reverse KL(q‖p) of the flow to the target, in nats), "layers" (number of layers),
   * "det" (det J of the whole flow at the probe point = how much the probe square's area is multiplied),
   * "steps" (training steps taken), "shown" (how many layers the scrubber currently applies).
   */
  task?: TaskSpec & { on?: "kl" | "layers" | "det" | "steps" | "shown" };
};

const VIEW: View = { x0: -3, x1: 3, y0: -2.2, y1: 2.2 };
const G = 22; // grid cells per side over the base square [-3, 3]²
const BASE = 3;
const N_TRAIN = 256;

/**
 * FlowWarp — a normalizing flow you can watch. A stack of K planar layers f(z) = z + û·tanh(wᵀz + b)
 * (Rezende & Mohamed 2015) bends the plane; the standard-Gaussian "dough" (inset, top-left) is pushed
 * through it. Each grid cell is shaded by its new density q(x) = N(z)/|det J(z)| (change of variables):
 * stretched cells fade, squeezed cells glow. "Train" fits the layers to the target shape (green dots)
 * by Adam on the exact reverse KL(q‖p) with backprop through every layer. The "Layers shown" scrubber
 * plays the warp one layer at a time. Drag the probe square in the inset (or focus the map and use the
 * arrow keys): its image is drawn in the output with det J, the factor its area is multiplied by.
 * Break it: "Two islands" — an invertible, continuous map cannot tear the dough in two, so reverse KL
 * puts all the dough on one island (KL → ln 2 ≈ 0.69) or leaves a thin bridge.
 * Links: "z" (1 blue, base Gaussian & probe), "x" (5 accent, warped density), "det" (3 yellow, probe
 * area factor), "target" (2 green, target data), "kl" (4 pink, KL readout).
 */
export function FlowWarp({ target: target0 = "ring", targets = ["ring", "moons", "smiley", "two"], layers: K0 = 16, autoplay = false, pretrain = 0, probe: probe0 = [0.6, 0.4], title, task }: FlowWarpProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const themeTick = useThemeTick();
  const { wrap, canvas, w: cw, h: ch, toPx, ctx, inView } = useWorldCanvas(VIEW, 0.73);
  const [tgt, setTgt] = useState<ShapeName>(target0);
  const [K, setK] = useState(K0);
  const [training, setTraining] = useState(autoplay);
  const [shown, setShown] = useState(K0);
  const [replaying, setReplaying] = useState(false);
  const [probe, setProbe] = useState<Pt>(probe0);
  const lZ = useLink("z");
  const lX = useLink("x");
  const lDet = useLink("det");
  const lT = useLink("target");
  const lKL = useLink("kl");

  const data = useMemo(() => shape(tgt, 120), [tgt]);
  const mix = useMemo(() => makeMixture(data, 0.03), [data]);
  const [resets, setResets] = useState(0);
  // a fresh (optionally pre-trained) flow for this target / depth
  const start = useMemo(() => {
    const st = { rng: makeRng(2), zs: new Float64Array(0) as Float64Array, opt: makeAdam(5 * K), layers: initFlow(K, 3), kl: NaN, resets };
    const resample = () => {
      st.zs = Float64Array.from({ length: 2 * N_TRAIN }, () => st.rng.normal());
    };
    resample();
    for (let k = 0; k < pretrain; k++) {
      if (k % 20 === 0) resample();
      const o = trainFlowStep(st.layers, mix, st.zs, st.opt, 0.03);
      st.layers = o.layers;
      st.kl = o.kl;
    }
    if (!pretrain) st.kl = flowKL(st.layers, mix, st.zs, false).kl;
    return st;
  }, [K, pretrain, mix, resets]);
  const [tr, setTr] = useState<{ base: typeof start; layers: Planar[]; steps: number; kl: number; hist: number[] } | null>(null);
  const cur = tr && tr.base === start ? tr : { base: start, layers: start.layers, steps: pretrain, kl: start.kl, hist: [start.kl] };
  const layers = cur.layers;
  const steps = cur.steps;
  const klNow = cur.kl;
  const hist = cur.hist;
  const [prevK, setPrevK] = useState(K);
  if (prevK !== K) {
    setPrevK(K);
    setShown(K);
  }

  const render = useCallback(
    (show: number) => {
      const g = ctx();
      const el = canvas.current;
      if (!g || !el) return;
      const pal = readPalette(el);
      const L = layers;
      const kInt = Math.floor(show), frac = show - kInt;
      const map = (z: Pt): { x: Pt; ld: number } => {
        const a = flowForward(L, z, Math.min(kInt, L.length));
        if (frac > 0 && kInt < L.length) {
          const b = flowForward(L, z, kInt + 1);
          return { x: [a.x[0] + frac * (b.x[0] - a.x[0]), a.x[1] + frac * (b.x[1] - a.x[1])], ld: a.logdet + frac * (b.logdet - a.logdet) };
        }
        return { x: a.x, ld: a.logdet };
      };
      g.clearRect(0, 0, cw, ch);
      // warped grid vertices
      const V: Pt[] = [];
      const LD: number[] = [];
      for (let j = 0; j <= G; j++)
        for (let i = 0; i <= G; i++) {
          const z: Pt = [-BASE + (2 * BASE * i) / G, -BASE + (2 * BASE * j) / G];
          const m = map(z);
          V.push(toPx(m.x[0], m.x[1]));
          LD.push(m.ld);
        }
      // shade cells by pushed-forward density
      g.save();
      g.fillStyle = pal.accent;
      for (let j = 0; j < G; j++)
        for (let i = 0; i < G; i++) {
          const zc: Pt = [-BASE + (2 * BASE * (i + 0.5)) / G, -BASE + (2 * BASE * (j + 0.5)) / G];
          const ld = (LD[j * (G + 1) + i] + LD[j * (G + 1) + i + 1] + LD[(j + 1) * (G + 1) + i] + LD[(j + 1) * (G + 1) + i + 1]) / 4;
          const q = Math.exp(-(zc[0] ** 2 + zc[1] ** 2) / 2 - ld) / (2 * Math.PI);
          const a = 1 - Math.exp(-q / 0.09);
          if (a < 0.01) continue;
          g.globalAlpha = Math.min(0.95, a * (lX.on ? 1 : 0.85));
          const p00 = V[j * (G + 1) + i], p10 = V[j * (G + 1) + i + 1], p11 = V[(j + 1) * (G + 1) + i + 1], p01 = V[(j + 1) * (G + 1) + i];
          g.beginPath();
          g.moveTo(p00[0], p00[1]);
          g.lineTo(p10[0], p10[1]);
          g.lineTo(p11[0], p11[1]);
          g.lineTo(p01[0], p01[1]);
          g.closePath();
          g.fill();
        }
      g.restore();
      // grid lines
      g.save();
      g.strokeStyle = pal.ink;
      g.globalAlpha = 0.18;
      g.lineWidth = 1;
      g.beginPath();
      for (let j = 0; j <= G; j++)
        for (let i = 0; i <= G; i++) {
          const p = V[j * (G + 1) + i];
          if (i < G) {
            const q = V[j * (G + 1) + i + 1];
            g.moveTo(p[0], p[1]);
            g.lineTo(q[0], q[1]);
          }
          if (j < G) {
            const q = V[(j + 1) * (G + 1) + i];
            g.moveTo(p[0], p[1]);
            g.lineTo(q[0], q[1]);
          }
        }
      g.stroke();
      g.restore();
      // target data
      drawDots(g, data, toPx, pal.l2, lT.on ? 3 : 2, lT.on ? 1 : 0.8);
      // probe square image (true image of its edges) + Jacobian
      const h = 0.2;
      const edge: Pt[] = [];
      for (let q = 0; q <= 40; q++) {
        const s = q / 10;
        const side = Math.floor(s) % 4, f = s - Math.floor(s);
        const c: Pt =
          side === 0 ? [probe[0] - h + 2 * h * f, probe[1] - h] : side === 1 ? [probe[0] + h, probe[1] - h + 2 * h * f] : side === 2 ? [probe[0] + h - 2 * h * f, probe[1] + h] : [probe[0] - h, probe[1] + h - 2 * h * f];
        edge.push(map(c).x);
      }
      g.save();
      g.strokeStyle = pal.l3;
      g.fillStyle = pal.l3;
      g.lineWidth = lDet.on ? 3 : 2;
      g.globalAlpha = 0.95;
      g.beginPath();
      edge.forEach((p, i) => {
        const [px, py] = toPx(p[0], p[1]);
        if (i) g.lineTo(px, py);
        else g.moveTo(px, py);
      });
      g.closePath();
      g.stroke();
      g.globalAlpha = 0.25;
      g.fill();
      g.restore();
      // inset: the base Gaussian
      const S = Math.round(Math.min(cw * 0.3, ch * 0.42));
      const ix = 8, iy = 8;
      g.save();
      g.fillStyle = pal.surface;
      g.globalAlpha = 0.92;
      g.fillRect(ix, iy, S, S);
      g.globalAlpha = 1;
      g.strokeStyle = lZ.on ? pal.l1 : pal.line;
      g.lineWidth = lZ.on ? 2 : 1;
      g.strokeRect(ix + 0.5, iy + 0.5, S, S);
      const ip = (z: Pt): Pt => [ix + ((z[0] + BASE) / (2 * BASE)) * S, iy + S - ((z[1] + BASE) / (2 * BASE)) * S];
      g.fillStyle = pal.l1;
      const cell = S / G;
      for (let j = 0; j < G; j++)
        for (let i = 0; i < G; i++) {
          const zc: Pt = [-BASE + (2 * BASE * (i + 0.5)) / G, -BASE + (2 * BASE * (j + 0.5)) / G];
          const q = Math.exp(-(zc[0] ** 2 + zc[1] ** 2) / 2) / (2 * Math.PI);
          g.globalAlpha = Math.min(0.9, 1 - Math.exp(-q / 0.09));
          const [px, py] = ip([zc[0] - BASE / G, zc[1] + BASE / G]);
          g.fillRect(px, py, cell + 0.5, cell + 0.5);
        }
      g.globalAlpha = 1;
      const [a0, a1] = ip([probe[0] - h, probe[1] + h]);
      g.strokeStyle = pal.l3;
      g.lineWidth = 2;
      g.strokeRect(a0, a1, (2 * h * S) / (2 * BASE), (2 * h * S) / (2 * BASE));
      g.fillStyle = pal.muted;
      g.font = "11px ui-monospace, monospace";
      g.fillText("z ~ N(0, I)", ix + 6, iy + S - 6);
      g.restore();
    },
    [ctx, canvas, cw, ch, toPx, data, probe, layers, lX.on, lZ.on, lDet.on, lT.on],
  );

  useEffect(() => render(shown), [render, shown, themeTick]);

  const replayClock = useRef(0);
  const scratch = useRef<{ base: typeof start; rng: ReturnType<typeof makeRng>; zs: Float64Array; opt: ReturnType<typeof makeAdam> } | null>(null);
  useRaf((training || replaying) && inView, (dt) => {
    if (replaying) {
      replayClock.current += dt;
      const v = Math.min(K, (replayClock.current / 3) * K);
      setShown(v);
      if (v >= K) setReplaying(false);
      return;
    }
    if (scratch.current?.base !== cur.base) {
      const o = cur.base.opt;
      scratch.current = { base: cur.base, rng: makeRng(9), zs: Float64Array.from(cur.base.zs), opt: { m: Float64Array.from(o.m), v: Float64Array.from(o.v), t: o.t } };
    }
    const st = scratch.current;
    let L = cur.layers;
    let kl = NaN;
    for (let k = 0; k < 3; k++) {
      if ((cur.steps + k) % 20 === 0) st.zs = Float64Array.from({ length: 2 * N_TRAIN }, () => st.rng.normal());
      const o = trainFlowStep(L, mix, st.zs, st.opt, 0.03);
      L = o.layers;
      kl = o.kl;
    }
    const n = cur.steps + 3;
    setTr({ base: cur.base, layers: L, steps: n, kl, hist: cur.hist.length > 400 ? [...cur.hist.filter((_, i) => i % 2 === 0), kl] : [...cur.hist, kl] });
    if (n % 300 === 0) announce(`Training step ${n}: mismatch ${fmt(Math.max(0, kl), 2)} nats.`);
  });

  // probe: drag in the inset, or arrow keys
  const insetHit = (clientX: number, clientY: number): Pt | null => {
    const r = canvas.current?.getBoundingClientRect();
    if (!r) return null;
    const S = Math.round(Math.min(cw * 0.3, ch * 0.42));
    const x = clientX - r.left - 8, y = clientY - r.top - 8;
    if (x < 0 || y < 0 || x > S || y > S) return null;
    return [-BASE + (x / S) * 2 * BASE, BASE - (y / S) * 2 * BASE];
  };
  const drag = useRef(false);
  const clampP = (p: Pt): Pt => [Math.max(-2.7, Math.min(2.7, p[0])), Math.max(-2.7, Math.min(2.7, p[1]))];
  const onDown = (e: React.PointerEvent) => {
    const z = insetHit(e.clientX, e.clientY);
    if (!z) return;
    drag.current = true;
    (e.target as Element).setPointerCapture?.(e.pointerId);
    setProbe(clampP(z));
  };
  const onMove = (e: React.PointerEvent) => {
    if (!drag.current) return;
    const r = canvas.current?.getBoundingClientRect();
    if (!r) return;
    const S = Math.round(Math.min(cw * 0.3, ch * 0.42));
    setProbe(clampP([-BASE + ((e.clientX - r.left - 8) / S) * 2 * BASE, BASE - ((e.clientY - r.top - 8) / S) * 2 * BASE]));
  };
  const onUp = () => {
    drag.current = false;
  };
  const onKey = (e: React.KeyboardEvent) => {
    const d = e.shiftKey ? 0.5 : 0.1;
    const mv: Record<string, Pt> = { ArrowLeft: [-d, 0], ArrowRight: [d, 0], ArrowUp: [0, d], ArrowDown: [0, -d] };
    if (mv[e.key]) {
      e.preventDefault();
      setProbe((p) => clampP([p[0] + mv[e.key][0], p[1] + mv[e.key][1]]));
    }
  };

  const J = flowJacobian(layers, probe, Math.round(shown));
  const det = J[0] * J[3] - J[1] * J[2];
  const value = task?.on === "kl" ? klNow : task?.on === "layers" ? K : task?.on === "det" ? det : task?.on === "steps" ? steps : task?.on === "shown" ? shown : NaN;
  const done = useTask(task, value);

  // KL sparkline
  const SW = 220, SH = 46;
  const hmax = Math.max(0.5, ...hist.filter(Number.isFinite));
  const spark = hist.map((v, i) => `${i ? "L" : "M"}${((i / Math.max(1, hist.length - 1)) * SW).toFixed(1)},${(SH - 4 - (Math.max(0, Math.min(hmax, v)) / hmax) * (SH - 8)).toFixed(1)}`).join("");

  return (
    <Frame
      title={title ?? "A normalizing flow: knead the Gaussian into a shape"}
      desc={`${K} planar layers, target ${SHAPE_LABELS[tgt]}. Training steps ${steps}. Mismatch KL ≈ ${fmt(Math.max(0, klNow), 2)} nats. Probe at (${fmt(probe[0], 1)}, ${fmt(probe[1], 1)}): area multiplied by det J = ${fmt(det, 2)}.`}
      controls={
        <>
          <div className="flex flex-wrap gap-2">
            <PlayButton playing={training} onToggle={() => setTraining((v) => !v)} />
            <Button
              onClick={() => {
                setTraining(false);
                setResets((r) => r + 1);
                setShown(K);
              }}
            >
              ↺ Reset
            </Button>
            <Button
              onClick={() => {
                setTraining(false);
                if (reduced) {
                  setShown(K);
                  return;
                }
                replayClock.current = 0;
                setShown(0);
                setReplaying(true);
              }}
            >
              ▷ Replay the warp
            </Button>
          </div>
          <Choice label="Target" value={tgt} options={targets.map((t) => ({ id: t, label: SHAPE_LABELS[t] }))} onChange={setTgt} />
          <Slider label="Layers K" value={K} min={1} max={32} step={1} onChange={setK} />
          <Slider label="Layers shown" value={shown} min={0} max={K} step={0.05} format={(v) => fmt(v, 1)} onChange={(v) => setShown(v)} />
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div
        ref={wrap}
        role="group"
        tabIndex={0}
        aria-label="Flow map. Drag the yellow probe square in the small Gaussian panel, or use the arrow keys to move it."
        onKeyDown={onKey}
        className="relative w-full touch-none select-none rounded-lg focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent"
      >
        <canvas ref={canvas} aria-hidden className="block w-full rounded-lg" style={{ height: ch }} onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} onPointerCancel={onUp} />
      </div>
      <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs">
        {[
          { l: lZ, c: "var(--link-1)", t: "dough z ~ N(0, I)" },
          { l: lX, c: "var(--accent)", t: "warped density q(x)" },
          { l: lT, c: "var(--link-2)", t: "target shape" },
          { l: lDet, c: "var(--link-3)", t: "probe square" },
        ].map(({ l, c, t }) => (
          <span key={t} {...l.props} className={`inline-flex items-center gap-1.5 ${l.on ? "font-semibold" : ""}`}>
            <span aria-hidden className="inline-block h-2.5 w-2.5 rounded-sm" style={{ background: c }} />
            <span className="text-muted">{t}</span>
          </span>
        ))}
      </div>
      <div className="mt-2 flex flex-wrap items-end gap-2">
        <span {...lDet.props}>
          <Readout label="probe area × det J" value={fmt(det, 2)} color="var(--link-3)" />
        </span>
        <span {...lKL.props}>
          <Readout label="mismatch KL(q‖p), nats" value={Number.isFinite(klNow) ? fmt(Math.max(0, klNow), 2) : "—"} color="var(--link-4)" />
        </span>
        <Readout label="training steps" value={String(steps)} />
        <svg viewBox={`0 0 ${SW} ${SH}`} className="h-12 w-full max-w-[220px]" role="img" aria-label={`Mismatch over training, now ${fmt(Math.max(0, klNow), 2)} nats`}>
          <line x1={0} y1={SH - 4} x2={SW} y2={SH - 4} stroke="var(--line)" />
          <path d={spark} fill="none" stroke="var(--link-4)" strokeWidth={lKL.on ? 2.5 : 1.6} />
        </svg>
      </div>
    </Frame>
  );
}

export const demo: FlowWarpProps = { target: "ring" };
