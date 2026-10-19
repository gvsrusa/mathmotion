"use client";
// @visual ssr
// @height 520
import { useEffect, useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { classifyF, diffuse, djProbZero, groverOptimal, groverSuccess, meanOf, oracleFlip, uniform } from "@/lib/math/quantum";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { useSvgScale } from "./useSvgScale";

export type GroverBarsProps = {
  /** "grover" (default): amplitude amplification; "interference": Deutsch–Jozsa sign flips */
  mode?: "grover" | "interference";
  /** number of qubits n (N = 2ⁿ bars), 2–6 (default 4 → 16 bars) */
  qubits?: number;
  /** marked item(s) for Grover (default [11]) */
  marked?: number[];
  /** interference mode: starting truth table f as a 0/1 string of length 2ⁿ (default all 0) */
  f?: string;
  /** allow changing the number of qubits */
  sizable?: boolean;
  title?: string;
  /** on: "prob" = P(marked) now; "iterations" = Grover iterations done; "p0" = P(|0…0⟩) in interference mode;
   *  "balanced" = 1 when f is balanced (interference mode) */
  task?: TaskSpec & { on?: "prob" | "iterations" | "p0" | "balanced" };
};

type Phase = "start" | "oracle" | "mean" | "diffused";

/**
 * GroverBars — one bar per basis state, height = amplitude (bars below the axis are negative).
 * **Grover mode**: tap a bar to mark it. "Oracle" flips the marked bar's sign; "Diffuse" draws the mean
 * (dashed) and reflects every bar about it (a → 2·mean − a), animated. Each oracle+diffuse pair is one
 * Grover iteration: the marked bar grows by about 2/√N each time, peaks after ⌊π/4·√N⌋ iterations, then
 * shrinks if you keep going. The strip below shows P(marked) = sin²((2k+1)θ) for every k.
 * **Interference mode** (Deutsch–Jozsa): tap bars to set f(x) (flipped bar = f(x) = 1). After the final
 * Hadamards the amplitude of |0…0⟩ equals √N × the mean, so P(|0…0⟩) = mean²·N: 1 for constant f, 0 for
 * balanced f — the signs cancel.
 * Links: "marked" (slot 5, marked bar), "mean" (slot 3, mean line), "amp" (slot 1, other bars).
 */
export function GroverBars({ mode = "grover", qubits = 4, marked: marked0 = [11], f: f0, sizable = true, title, task }: GroverBarsProps) {
  const [n, setN] = useState(Math.max(2, Math.min(6, qubits)));
  const N = 2 ** n;
  const [marked, setMarked] = useState<number[]>(marked0.filter((m) => m < N).length ? marked0.filter((m) => m < N) : [N - 1]);
  const [amps, setAmps] = useState<number[]>(() => uniform(N));
  const [phase, setPhase] = useState<Phase>("start");
  const [iters, setIters] = useState(0);
  // an oracle flip is waiting to be paired with a diffusion (only oracle + diffuse counts as an iteration)
  const [flipped, setFlipped] = useState(false);
  const [f, setF] = useState<number[]>(() => (f0 && f0.length === N ? [...f0].map((c) => (c === "1" ? 1 : 0)) : new Array(N).fill(0)));
  const [playing, setPlaying] = useState(false);
  const [anim, setAnim] = useState<{
    from: number[];
    to: number[];
    t: number;
  } | null>(null);
  const reduced = useReducedMotion();
  const [svgRef, fk] = useSvgScale(520);
  const announce = useAnnounce();
  const L = {
    marked: useLink("marked"),
    mean: useLink("mean"),
    amp: useLink("amp"),
  };
  const isG = mode === "grover";
  const optimal = groverOptimal(N, marked.length);

  const view = isG ? amps : f.map((v) => (v ? -1 : 1) / Math.sqrt(N));
  const shownAmps = anim ? anim.from.map((a, i) => a + (anim.to[i] - a) * ease(anim.t)) : view;
  const mean = meanOf(view);
  const pMarked = marked.reduce((s, m) => s + amps[m] ** 2, 0);
  const p0 = djProbZero(f);
  const kind = classifyF(f);

  const value = task?.on === "iterations" ? iters : task?.on === "p0" ? p0 : task?.on === "balanced" ? +(kind === "balanced") : pMarked;
  const done = useTask(task, value);

  const animate = (from: number[], to: number[]) => {
    if (!reduced) setAnim({ from, to, t: 0 });
  };
  useRaf(!!anim, (dt) => setAnim((a) => (!a || a.t + dt / 0.7 >= 1 ? null : { ...a, t: a.t + dt / 0.7 })));

  const oracle = () => {
    const to = oracleFlip(amps, marked);
    animate(amps, to);
    setAmps(to);
    setPhase("oracle");
    setFlipped(!flipped);
    announce(`Oracle: marked amplitude flipped to ${fmt(to[marked[0]], 3)}.`);
  };
  const diffusion = () => {
    if (phase !== "mean") {
      setPhase("mean");
      announce(`Mean amplitude ${fmt(meanOf(amps), 3)}. Press diffuse again to reflect every bar about it.`);
      return;
    }
    const to = diffuse(amps);
    animate(amps, to);
    setAmps(to);
    setPhase("diffused");
    const p = marked.reduce((s, m) => s + to[m] ** 2, 0);
    if (flipped) {
      setIters((k) => k + 1);
      setFlipped(false);
      announce(`Inversion about the mean. Iteration ${iters + 1}: P(marked) = ${Math.round(p * 100)}%.`);
    } else announce(`Inversion about the mean without the oracle first — not a Grover iteration. P(marked) = ${Math.round(p * 100)}%.`);
  };
  const fullStep = () => {
    const a1 = oracleFlip(amps, marked);
    const a2 = diffuse(a1);
    animate(amps, a2);
    setAmps(a2);
    setPhase("diffused");
    setFlipped(false);
    setIters((k) => k + 1);
    announce(`Iteration ${iters + 1}: P(marked) = ${Math.round(marked.reduce((s, m) => s + a2[m] ** 2, 0) * 100)}%.`);
  };
  // autoplay: one iteration every ~0.9 s, stopping after twice the optimum (to show the overshoot)
  useEffect(() => {
    if (!playing || anim) return;
    const id = setTimeout(() => (iters >= optimal * 2 + 1 ? setPlaying(false) : fullStep()), reduced ? 900 : 250);
    return () => clearTimeout(id);
  });
  const reset = (k = n, m = marked) => {
    const NN = 2 ** k;
    setAnim(null);
    setAmps(uniform(NN));
    setPhase("start");
    setIters(0);
    setFlipped(false);
    setPlaying(false);
    setMarked(m);
  };
  const resize = (k: number) => {
    const NN = 2 ** k;
    setN(k);
    setF(new Array(NN).fill(0));
    reset(k, [Math.min(marked[0] ?? 0, NN - 1)]);
    announce(`${k} qubits: ${NN} items.`);
  };
  const tapBar = (i: number) => {
    if (isG) {
      const m = marked.includes(i) ? (marked.length > 1 ? marked.filter((x) => x !== i) : marked) : [...marked, i].slice(-2);
      reset(n, m);
      announce(`Marked: ${m.join(", ")}.`);
    } else {
      const nf = f.map((v, j) => (j === i ? 1 - v : v));
      setF(nf);
      announce(`f(${i}) = ${nf[i]}. P(|0…0⟩) = ${Math.round(djProbZero(nf) * 100)}%.`);
    }
  };

  // ---------- geometry
  const W = 520,
    Hh = 240,
    mid = 120,
    scale = isG ? 100 : 90 * Math.sqrt(N); // Grover: amplitude 1 ↔ 100 px; interference: ±1/√N ↔ ±90 px
  const left = Math.round((isG ? 30 : 36) + 14 * fk),
    right = 10;
  const bw = (W - left - right) / N;
  const yOf = (a: number) => mid - a * scale;
  const showMean = !isG || phase === "mean";
  const meanY = yOf(mean);
  const pZeroAmp = Math.sqrt(N) * mean;

  // success curve strip
  const kMax = Math.max(4, optimal * 2 + 1);
  const sb = 66 + 12 * fk; // baseline of the success strip (room for the title above, k labels below)
  const curve = useMemo(() => Array.from({ length: 81 }, (_, j) => (j / 80) * kMax).map((k) => [k, groverSuccess(N, k, marked.length)]), [N, kMax, marked.length]);

  return (
    <Frame
      title={title ?? (isG ? "Grover: amplitude amplification" : "Interference: do the signs cancel?")}
      desc={
        isG
          ? `${N} items, marked ${marked.join(", ")}. Iteration ${iters}. Marked amplitude ${fmt(amps[marked[0]], 3)}, probability ${Math.round(pMarked * 100)}%. Optimal ${optimal} iterations.`
          : `f has ${f.filter(Boolean).length} ones out of ${N} (${kind}). Mean amplitude ${fmt(mean, 3)}; probability of measuring all zeros ${Math.round(p0 * 100)}%.`
      }
      controls={
        <>
          {isG ? (
            <>
              <Button onClick={oracle}>① oracle</Button>
              <Button onClick={diffusion} pressed={phase === "mean"}>
                ② diffuse
              </Button>
              <Button onClick={fullStep}>⏭ one iteration</Button>
              <PlayButton playing={playing} onToggle={() => setPlaying(!playing)} />
              <Button onClick={() => reset()}>reset</Button>
            </>
          ) : (
            <>
              <Button onClick={() => setF(new Array(N).fill(0))}>f = 0</Button>
              <Button onClick={() => setF(new Array(N).fill(1))}>f = 1</Button>
              <Button onClick={() => setF(Array.from({ length: N }, (_, i) => i & 1))}>f = last bit</Button>
              <Button onClick={() => setF(Array.from({ length: N }, (_, i) => popcount(i) & 1))}>f = parity</Button>
            </>
          )}
          {sizable && <Slider label="qubits n" value={n} min={2} max={6} onChange={resize} format={(v) => `${v} (N=${2 ** v})`} />}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg ref={svgRef} viewBox={`0 0 ${W} ${Hh}`} className="w-full" role="group" aria-label={isG ? "amplitude bars; tap a bar to mark it" : "sign bars; tap a bar to flip f"}>
        {(isG ? [1, 0.5, -0.5, -1] : [1 / Math.sqrt(N), -1 / Math.sqrt(N)]).map((a) => (
          <g key={a}>
            <line x1={left} x2={W - right} y1={yOf(a)} y2={yOf(a)} stroke="var(--line)" strokeOpacity={0.5} />
            <text x={left - 4} y={yOf(a) + 4} fontSize={11 * fk} textAnchor="end" fill="var(--muted)" className="font-mono">
              {isG ? fmt(a) : a > 0 ? "+1/√N" : "−1/√N"}
            </text>
          </g>
        ))}
        <line x1={left} x2={W - right} y1={mid} y2={mid} stroke="var(--ink)" strokeWidth={1.2} />
        <text x={left - 4} y={mid + 4} fontSize={11 * fk} textAnchor="end" fill="var(--muted)" className="font-mono">
          0
        </text>
        {shownAmps.map((a, i) => {
          const isM = isG && marked.includes(i);
          const x = left + i * bw;
          const y = yOf(Math.max(0, a));
          const h = Math.abs(a) * scale;
          const col = isM ? "var(--link-5)" : "var(--link-1)";
          const lk = isM ? L.marked : L.amp;
          return (
            <g
              key={i}
              {...lk.props}
              role="button"
              tabIndex={0}
              aria-label={`${isG ? `item ${i}${isM ? " (marked)" : ""}` : `x = ${i}, f = ${f[i]}`}, amplitude ${fmt(view[i], 3)}`}
              aria-pressed={isG ? isM : f[i] === 1}
              onClick={() => tapBar(i)}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  tapBar(i);
                }
              }}
              className="cursor-pointer outline-none [&:focus-visible>rect:first-child]:stroke-[var(--accent)]"
            >
              <rect x={x} y={8} width={bw} height={Hh - 40} fill="transparent" stroke="transparent" strokeWidth={2} />
              <rect x={x + bw * 0.15} y={y} width={bw * 0.7} height={Math.max(0.5, h)} rx={2} fill={col} fillOpacity={lk.on ? 1 : 0.85} stroke={lk.on ? "var(--ink)" : "none"} />
              {N <= 32 && (N <= 16 || fk < 1.2 || i % 2 === 0) && (
                <text x={x + bw / 2} y={Hh - 8} fontSize={(N <= 16 ? 12 : 9) * (N <= 16 ? fk : Math.min(fk, 1.3))} textAnchor="middle" fill={isM ? "var(--link-5)" : "var(--muted)"} className="font-mono">
                  {i}
                </text>
              )}
            </g>
          );
        })}
        {showMean && (
          <g {...L.mean.props}>
            <line x1={left} x2={W - right} y1={meanY} y2={meanY} stroke="var(--link-3)" strokeWidth={L.mean.on ? 3.5 : 2} strokeDasharray="6 4" />
            <text x={left + 4} y={meanY - 5} fontSize={13 * fk} fill="var(--link-3)" stroke="var(--surface)" strokeWidth={4} paintOrder="stroke" className="font-mono">
              mean {fmt(mean, 3)}
            </text>
          </g>
        )}
      </svg>
      <p className="font-mono text-xs text-muted sm:text-sm">
        {isG ? `iteration ${iters} · best after ${optimal} · P(marked) = ${fmt(pMarked * 100, 1)}%` : `amplitude of |0…0⟩ after H⊗ⁿ = √N·mean = ${fmt(pZeroAmp, 3)} → P = ${fmt(p0 * 100, 1)}%`}
      </p>
      {isG ? (
        <svg viewBox={`0 0 520 ${sb + 4 + 12 * fk}`} className="mt-1 w-full" role="img" aria-label={`success probability versus iterations, peaking at ${optimal}`}>
          <text x={6} y={12 * fk} fontSize={12 * fk} fill="var(--muted)">
            P(marked) vs iterations k
          </text>
          <line x1={34} x2={510} y1={sb} y2={sb} stroke="var(--line)" />
          <polyline fill="none" stroke="var(--link-5)" strokeWidth={1.8} points={curve.map(([k, p]) => `${34 + (k / kMax) * 476},${sb - p * 60}`).join(" ")} />
          {Array.from({ length: kMax + 1 }, (_, k) => (
            <g key={k}>
              <circle cx={34 + (k / kMax) * 476} cy={sb - groverSuccess(N, k, marked.length) * 60} r={k === iters ? 5 : 2.5} fill={k === iters ? "var(--accent)" : "var(--link-5)"} />
              {(kMax <= 14 || k % 2 === 0) && (
                <text x={34 + (k / kMax) * 476} y={sb + 2 + 11 * fk} fontSize={11 * fk} textAnchor="middle" fill={k === optimal ? "var(--accent)" : "var(--muted)"} className="font-mono">
                  {k}
                </text>
              )}
            </g>
          ))}
        </svg>
      ) : (
        <p className={`mt-1 text-center text-sm ${kind === "neither" ? "text-muted" : "text-ok"}`} aria-live="polite">
          f is <strong>{kind}</strong>
          {kind === "constant"
            ? " — every sign agrees, the mean is as big as it can be: you always read 0…0."
            : kind === "balanced"
              ? " — half the signs cancel the other half: 0…0 never appears."
              : " — the promise is broken: the answer is a gamble."}
        </p>
      )}
    </Frame>
  );
}

const ease = (t: number) => (t >= 1 ? 1 : t < 0.5 ? 2 * t * t : 1 - 2 * (1 - t) * (1 - t));
const popcount = (x: number) => {
  let c = 0;
  for (; x; x &= x - 1) c++;
  return c;
};

export const demo: GroverBarsProps = { qubits: 4, marked: [11] };
