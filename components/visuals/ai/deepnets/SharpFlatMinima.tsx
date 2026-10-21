"use client";
// @visual view
// @height 760
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { makeRng } from "@/lib/ml/nn";
import { MARBLE, marbleCurvature, marbleLoss, marbleSharpness, marbleShifts, marbleStep } from "@/lib/ml/deepnets";
import { Pills } from "../aiKit";
import { Handle, svgPoint } from "../training/parts";

export type SharpFlatMinimaProps = {
  /** Start position of the single marble (default: the sharp minimum, −1.2). */
  start?: number;
  /** Learning rate η (0.005–0.15, default 0.02). */
  lr?: number;
  /** Mini-batch size: 1, 4 or 40 (= all the data; default 1). */
  batch?: number;
  /** How far the test data is shifted from the training data (0–0.3, default 0.1). */
  shift?: number;
  /** Shake radius ρ (0–0.4, default 0.2). */
  rho?: number;
  /** Start with a swarm of 20 marbles instead of one (default false). */
  swarm?: boolean;
  title?: string;
  /**
   * on: "gap" (test − train loss at the single marble), "w" (its position), "flat" (swarm marbles resting in the wide
   * valley), "sharpness" (worst loss rise within ±ρ), "curv" (curvature L″ at the marble), "lr".
   */
  task?: TaskSpec & { on?: "gap" | "w" | "flat" | "sharpness" | "curv" | "lr" };
};

const LO = -2.6;
const HI = 2.6;
const W = 640;
const H = 300;
const YMAX = 1.3;
const BATCHES = [1, 4, 40];
const sx = (w: number) => 24 + ((w - LO) / (HI - LO)) * (W - 40);
const sy = (l: number) => H - 26 - (Math.max(0, Math.min(YMAX, l)) / YMAX) * (H - 50);
const swarmStart = () => Array.from({ length: 20 }, (_, i) => -2.3 + (4.6 * i) / 19);

/**
 * SharpFlatMinima — a marble in a crack vs a marble in a bowl. The curve is a real training loss: the average of 40
 * examples' losses ℓ(w − sᵢ), each the same two-valley shape nudged by a little noise sᵢ. On the left the valley is
 * narrow (sharp minimum), on the right wide (flat minimum); both are about as deep. The dashed blue curve is the
 * loss on test data, shifted a bit (new data is never quite like the old). Drag the marble or run real mini-batch
 * SGD (η and batch size are yours); "Shake" jiggles it by up to ±ρ and the pink bar shows the worst loss rise
 * (sharpness). "Drop 20 marbles" runs a whole swarm: with big noisy steps almost none can stay in the crack.
 * Links: "L" (5 accent, training loss and marble), "test" (1 blue, test loss), "rho" (4 pink, shake window and
 * sharpness), "eta" (2 green, step-size readout), "curv" (3 yellow, the curvature parabola).
 */
export function SharpFlatMinima({ start = MARBLE.sharp, lr: lr0 = 0.02, batch: b0 = 1, shift: d0 = 0.1, rho: r0 = 0.2, swarm: s0 = false, title = "Crack or bowl?", task }: SharpFlatMinimaProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const train = useMemo(() => marbleShifts(40, 0, 0.06, 1), []);
  const [shift, setShift] = useState(d0);
  const test = useMemo(() => marbleShifts(40, shift, 0.06, 2), [shift]);
  const [lr, setLr] = useState(lr0);
  const [B, setB] = useState(BATCHES.includes(b0) ? b0 : 1);
  const [rho, setRho] = useState(r0);
  const [w, setW] = useState(start);
  const [balls, setBalls] = useState<number[] | null>(s0 ? swarmStart() : null);
  const [playing, setPlaying] = useState(false);
  const [steps, setSteps] = useState(0);
  const [shake, setShake] = useState(0);
  const rng = useRef(makeRng(11));
  const acc = useRef(0);
  const drag = useRef(false);
  const lL = useLink("L");
  const lT = useLink("test");
  const lR = useLink("rho");
  const lE = useLink("eta");
  const lC = useLink("curv");

  const advance = (n: number) => {
    const r = rng.current;
    if (balls) setBalls((bs) => bs!.map((b) => { let x = b; for (let k = 0; k < n; k++) x = marbleStep(x, train, lr, B, r); return x; }));
    else setW((x0) => { let x = x0; for (let k = 0; k < n; k++) x = marbleStep(x, train, lr, B, r); return x; });
    setSteps((s) => s + n);
  };
  useRaf(playing, (dt) => {
    acc.current += dt * 25;
    const n = Math.floor(acc.current);
    if (n > 0) {
      acc.current -= n;
      advance(n);
      if (steps + n >= 500) setPlaying(false);
    }
  });
  useRaf(shake > 0, (dt) => setShake((t) => Math.max(0, t - dt)));

  const curve = (ss: number[]) => {
    let d = "";
    for (let k = 0; k <= 220; k++) {
      const x = LO + ((HI - LO) * k) / 220;
      d += `${k ? "L" : "M"}${sx(x).toFixed(1)} ${sy(marbleLoss(x, ss)).toFixed(1)}`;
    }
    return d;
  };
  const trainPath = useMemo(() => curve(train), [train]);  
  const testPath = useMemo(() => curve(test), [test]);  

  const Ltr = marbleLoss(w, train);
  const Lte = marbleLoss(w, test);
  const curv = marbleCurvature(w, train);
  const sharp = marbleSharpness(w, train, rho);
  const flatCount = balls ? balls.filter((b) => Math.abs(b - MARBLE.flat) < 0.5).length : 0;
  const sharpCount = balls ? balls.filter((b) => Math.abs(b - MARBLE.sharp) < 0.25).length : 0;
  const value = task?.on === "w" ? w : task?.on === "flat" ? flatCount : task?.on === "sharpness" ? sharp : task?.on === "curv" ? curv : task?.on === "lr" ? lr : Lte - Ltr;
  const done = useTask(task, value);

  // worst point in the shake window
  let worstX = w;
  for (let k = -20; k <= 20; k++) {
    const x = w + (rho * k) / 20;
    if (marbleLoss(x, train) > marbleLoss(worstX, train)) worstX = x;
  }
  const jig = shake > 0 && !reduced ? Math.sin(shake * 53) * rho * Math.min(1, shake * 2) : 0;
  const shown = Math.max(LO, Math.min(HI, w + jig));
  const parab = curv > 0 ? Array.from({ length: 41 }, (_, k) => {
    const half = Math.min(0.5, Math.sqrt((2 * Math.max(0, YMAX - Ltr)) / curv));
    const x = w - half + (2 * half * k) / 40;
    return `${k ? "L" : "M"}${sx(x).toFixed(1)} ${sy(Ltr + 0.5 * curv * (x - w) ** 2).toFixed(1)}`;
  }).join("") : "";

  const place = (x: number) => {
    setPlaying(false);
    setBalls(null);
    setW(Math.max(LO, Math.min(HI, x)));
    setSteps(0);
  };
  const where = (x: number) => (Math.abs(x - MARBLE.sharp) < 0.3 ? "in the narrow crack" : Math.abs(x - MARBLE.flat) < 0.6 ? "in the wide bowl" : "on a slope");

  return (
    <Frame
      title={title}
      desc={balls ? `Swarm of 20 marbles after ${steps} SGD steps: ${flatCount} in the wide bowl, ${sharpCount} in the narrow crack.` : `Marble at w = ${fmt(w, 2)}, ${where(w)}. Training loss ${fmt(Ltr, 3)}, test loss ${fmt(Lte, 3)}, gap ${fmt(Lte - Ltr, 3)}. Curvature ${fmt(curv, 1)}. Worst rise within ±${fmt(rho, 2)}: ${fmt(sharp, 3)}.`}
      controls={
        <>
          <div className="flex flex-wrap gap-2">
            <PlayButton playing={playing && !reduced} onToggle={() => (reduced ? advance(300) : setPlaying(!playing))} />
            <Button onClick={() => advance(10)}>+10 steps</Button>
            <Button onClick={() => { setBalls(swarmStart()); setSteps(0); if (!reduced) setPlaying(true); else advance(300); announce("Twenty marbles dropped across the landscape."); }}>Drop 20 marbles</Button>
            <Button onClick={() => { setShake(1.2); announce(`Shaking by up to ${fmt(rho, 2)}: the loss can rise by ${fmt(sharp, 3)}.`); }}>Shake</Button>
            <Button onClick={() => place(start)}>Reset</Button>
          </div>
          <span {...lE.props} className="contents">
            <Slider label="step size η" value={lr} min={0.005} max={0.15} step={0.005} onChange={setLr} format={(v) => fmt(v, 3)} color="var(--link-2)" />
          </span>
          <Pills label="batch" value={B} options={BATCHES.map((b) => ({ v: b, label: b === 40 ? "all 40" : String(b) }))} onChange={setB} />
          <Slider label="test shift" value={shift} min={0} max={0.3} step={0.01} onChange={setShift} format={(v) => fmt(v, 2)} color="var(--link-1)" />
          <Slider label="shake ρ" value={rho} min={0} max={0.4} step={0.01} onChange={setRho} format={(v) => fmt(v, 2)} color="var(--link-4)" />
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="w-full touch-none select-none"
        role="group"
        aria-label="Loss against the weight w: a narrow valley on the left, a wide one on the right"
        onPointerDown={(e) => {
          drag.current = true;
          (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
          const [px] = svgPoint(e, W, H);
          place(LO + ((px - 24) / (W - 40)) * (HI - LO));
        }}
        onPointerMove={(e) => {
          if (!drag.current || !e.buttons) return;
          const [px] = svgPoint(e, W, H);
          place(LO + ((px - 24) / (W - 40)) * (HI - LO));
        }}
        onPointerUp={() => (drag.current = false)}
      >
        <rect width={W} height={H} fill="transparent" />
        <line x1={24} x2={W - 16} y1={sy(0)} y2={sy(0)} stroke="var(--line)" />
        <text x={W - 16} y={H - 8} fontSize={12} textAnchor="end" fill="var(--muted)">weight w →</text>
        <text x={26} y={16} fontSize={12} fill="var(--muted)">loss ↑</text>
        <text x={sx(MARBLE.sharp)} y={sy(0) + 16} fontSize={12} textAnchor="middle" fill="var(--muted)">crack (sharp)</text>
        <text x={sx(MARBLE.flat)} y={sy(0) + 16} fontSize={12} textAnchor="middle" fill="var(--muted)">bowl (flat)</text>
        <g {...lT.props}>
          <path d={testPath} fill="none" stroke="var(--link-1)" strokeWidth={lT.on ? 3.5 : 2} strokeDasharray="6 4" />
        </g>
        <g {...lL.props}>
          <path d={trainPath} fill="none" stroke="var(--accent)" strokeWidth={lL.on ? 4 : 2.5} />
        </g>
        {!balls && (
          <>
            <g {...lR.props}>
              <rect x={sx(w - rho)} y={sy(Ltr) + 14} width={Math.max(1, sx(w + rho) - sx(w - rho))} height={6} rx={3} fill="var(--link-4)" fillOpacity={lR.on ? 0.9 : 0.55} />
              <line x1={sx(worstX)} x2={sx(worstX)} y1={sy(Ltr)} y2={sy(marbleLoss(worstX, train))} stroke="var(--link-4)" strokeWidth={lR.on ? 4 : 3} />
              <circle cx={sx(worstX)} cy={sy(marbleLoss(worstX, train))} r={4} fill="var(--link-4)" />
            </g>
            <g {...lC.props}>
              <path d={parab} fill="none" stroke="var(--link-3)" strokeWidth={lC.on ? 3 : 1.6} strokeDasharray="3 3" />
            </g>
            <line x1={sx(w)} x2={sx(w)} y1={sy(Ltr)} y2={sy(Lte)} stroke="var(--link-1)" strokeWidth={2} strokeOpacity={0.7} />
            <circle cx={sx(w)} cy={sy(Lte)} r={4} fill="var(--link-1)" />
            <circle cx={sx(shown)} cy={sy(marbleLoss(shown, train)) - 9} r={9} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} />
            <Handle
              cx={sx(w)}
              cy={sy(Ltr) - 9}
              r={9}
              label="Marble position (left and right arrows move it)"
              valueText={`w ${fmt(w, 2)}, loss ${fmt(Ltr, 3)}`}
              onKey={(dx) => place(w + dx * 0.02)}
              onPointerDown={() => {}}
            />
          </>
        )}
        {balls?.map((b, i) => (
          <circle key={i} cx={sx(b)} cy={sy(marbleLoss(b, train)) - 6} r={6} fill="var(--accent)" fillOpacity={0.85} stroke="var(--surface)" strokeWidth={1.5} />
        ))}
      </svg>
      <p className="mt-1 font-mono text-sm tabular-nums">
        {balls ? (
          <>
            step {steps} · <span style={{ color: "var(--accent)" }}>{flatCount} in the bowl</span> · {sharpCount} in the crack
          </>
        ) : (
          <>
            w = {fmt(w, 2)} · <span style={{ color: "var(--accent)" }}>train {fmt(Ltr, 3)}</span> · <span style={{ color: "var(--link-1)" }}>test {fmt(Lte, 3)}</span> · gap {fmt(Lte - Ltr, 3)} ·{" "}
            <span style={{ color: "var(--link-4)" }}>shake rise {fmt(sharp, 3)}</span> · <span style={{ color: "var(--link-3)" }}>curvature {fmt(curv, 1)}</span>
          </>
        )}
      </p>
      {!balls && curv > 0 && (
        <p className="mt-1 text-sm">
          <span style={{ color: "var(--link-2)" }}>η × curvature = {fmt(lr * curv, 2)}</span>
          {lr * curv > 2 ? ": bigger than 2, so gradient steps overshoot this valley and cannot settle in it." : ": below 2, so gradient steps can settle here."}
        </p>
      )}
    </Frame>
  );
}

export const demo: SharpFlatMinimaProps = {};
