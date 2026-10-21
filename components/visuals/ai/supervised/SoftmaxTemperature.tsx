"use client";
// @visual view
// @height 700
import { useId, useRef, useState } from "react";
import { Button, Frame, Slider, fmt } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { makeRng } from "@/lib/ml/nn";
import { crossEntropy, entropy, sampleCat, softmaxGrad, softmaxT } from "@/lib/ml/supervised";
import { classColor } from "../aiKit";
import { svgPoint } from "../training/parts";

export type SoftmaxTemperatureProps = {
  /** Starting logits (scores), one per class, each in [−4, 4] (default [2, 1, 0.2, −1]). */
  logits?: number[];
  /** Class names (default cat, dog, fox, owl). */
  labels?: string[];
  /** Temperature T (default 1). */
  temperature?: number;
  /** Index of the right answer (default 0); −1 = none chosen yet. */
  answer?: number;
  title?: string;
  /** on: "top" (largest probability), "pTrue" (probability of the right answer), "entropy" (bits), "T", "loss" (−ln p of the right answer) */
  task?: TaskSpec & { on?: "top" | "pTrue" | "entropy" | "T" | "loss" };
};

const W = 440;
const ZMAX = 4;
const BAR_TOP = 22;
const BAR_BOT = 200;
const zy = (z: number) => (BAR_TOP + BAR_BOT) / 2 - (z / ZMAX) * ((BAR_BOT - BAR_TOP) / 2);
const yz = (y: number) => (((BAR_TOP + BAR_BOT) / 2 - y) / ((BAR_BOT - BAR_TOP) / 2)) * ZMAX;

/**
 * SoftmaxTemperature — scores in, probabilities out. Left: one logit (score) bar per class: drag a bar's top (or
 * Tab + ↑/↓). Right: softmax(z/T) as tubes of liquid that always add up to 100%. The temperature slider sharpens
 * (T → 0: the top score takes everything) or flattens (T → ∞: every class equal). Pick the right answer to see the
 * cross-entropy loss −ln p and the pink gradient arrows: training would raise the right score and lower the others,
 * each by (p − y)/T. "+1 to all" shows that adding a constant to every score changes nothing. "Roll 20" samples 20
 * guesses from the tubes.
 * Links: "logits" (1 blue, the score bars), "probs" (5 accent, the tubes), "T" (3 yellow, the temperature),
 * "grad" (4 pink, the arrows), "answer" (2 green, the right-answer marker).
 */
export function SoftmaxTemperature({ logits: z0 = [2, 1, 0.2, -1], labels = ["cat", "dog", "fox", "owl"], temperature = 1, answer: a0 = 0, title = "Scores → probabilities", task }: SoftmaxTemperatureProps) {
  const announce = useAnnounce();
  const K = z0.length;
  const uid = useId().replace(/[^a-zA-Z0-9]/g, "");
  const [z, setZ] = useState(z0);
  const [logT, setLogT] = useState(Math.log10(temperature));
  const [ans, setAns] = useState(a0);
  const [rolls, setRolls] = useState<number[] | null>(null);
  const rollSeed = useRef(11);
  const drag = useRef<number | null>(null);
  const zL = useLink("logits");
  const pL = useLink("probs");
  const tL = useLink("T");
  const gL = useLink("grad");
  const aL = useLink("answer");
  const T = 10 ** logT;
  const H = rolls ? 300 : 238;
  const p = softmaxT(z, T);
  const H2 = entropy(p, 2);
  const loss = ans >= 0 ? crossEntropy(p, ans) : NaN;
  const grad = ans >= 0 ? softmaxGrad(p, ans, T) : null;
  const top = Math.max(...p);
  const tv = { top, pTrue: ans >= 0 ? p[ans] : NaN, entropy: H2, T, loss };
  const done = useTask(task, tv[task?.on ?? "top"]);

  const colW = 180 / K;
  const bx = (i: number) => 30 + i * colW + colW / 2;
  const tubeW = Math.min(34, 200 / K - 10);
  const tx = (i: number) => 240 + i * (190 / K) + 190 / K / 2;
  const setLogit = (i: number, v: number) => {
    setZ((cur) => cur.map((u, j) => (j === i ? Math.max(-ZMAX, Math.min(ZMAX, Math.round(v * 10) / 10)) : u)));
    setRolls(null);
  };
  const roll = () => {
    rollSeed.current += 1;
    const r = makeRng(rollSeed.current);
    const counts = Array(K).fill(0);
    for (let i = 0; i < 20; i++) counts[sampleCat(p, r())]++;
    setRolls(counts);
    announce(`20 guesses: ${counts.map((c, i) => `${c} ${labels[i]}`).join(", ")}.`);
  };

  return (
    <Frame
      title={title}
      desc={`Scores ${z.map((v, i) => `${labels[i]} ${fmt(v, 1)}`).join(", ")}; temperature ${fmt(T, 2)}. Probabilities ${p.map((v, i) => `${labels[i]} ${Math.round(v * 100)}%`).join(", ")}. Entropy ${fmt(H2, 2)} bits.${ans >= 0 ? ` Right answer ${labels[ans]}: loss ${fmt(loss, 3)}.` : ""}`}
      controls={
        <>
          <div {...tL.props} className="flex min-w-0 flex-1 basis-64">
            <Slider label="temperature T" value={logT} min={-1.3} max={1.3} step={0.02} onChange={(v) => { setLogT(v); setRolls(null); }} format={(v) => fmt(10 ** v, 2)} color="var(--link-3)" />
          </div>
          <div className="flex flex-wrap gap-2">
            <Button onClick={() => { setZ(z.map((v) => Math.min(ZMAX, v + 1))); announce("Added 1 to every score. The probabilities did not change (unless a bar hit the top)."); }}>+1 to all</Button>
            <Button onClick={roll}>🎲 Roll 20</Button>
            <Button onClick={() => { setZ(z0); setLogT(Math.log10(temperature)); setRolls(null); }}>Reset</Button>
          </div>
          <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Right answer" {...aL.props}>
            <span className="mr-1 text-xs text-muted">Right answer</span>
            {labels.slice(0, K).map((l, i) => (
              <button key={l} type="button" aria-pressed={ans === i} onClick={() => setAns(ans === i ? -1 : i)} className="min-h-9 rounded-md border border-line px-2 py-1 text-xs aria-pressed:border-[var(--link-2)] aria-pressed:text-[var(--link-2)]">
                {l}
              </button>
            ))}
          </div>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="mx-auto w-full max-w-xl touch-none select-none"
        role="group"
        aria-label="Score bars on the left, probability tubes on the right"
        onPointerMove={(e) => {
          if (drag.current === null || !e.buttons) return;
          setLogit(drag.current, yz(svgPoint(e, W, H)[1]));
        }}
        onPointerUp={() => (drag.current = null)}
      >
        <text x={30} y={14} fontSize={14} fill="var(--muted)">scores z (drag)</text>
        <text x={240} y={14} fontSize={14} fill="var(--muted)">p = softmax(z / T)</text>
        <line x1={24} x2={214} y1={zy(0)} y2={zy(0)} stroke="var(--muted)" strokeOpacity={0.6} />
        {[-4, -2, 2, 4].map((t) => (
          <g key={t}>
            <line x1={24} x2={214} y1={zy(t)} y2={zy(t)} stroke="var(--line)" strokeWidth={0.6} />
            <text x={20} y={zy(t) + 4} fontSize={13} textAnchor="end" fill="var(--muted)">{t}</text>
          </g>
        ))}
        <text x={20} y={zy(0) + 4} fontSize={13} textAnchor="end" fill="var(--muted)">0</text>
        {z.map((v, i) => {
          const x = bx(i);
          const bw = Math.min(30, colW - 12);
          const g = grad?.[i] ?? 0;
          const arrow = Math.max(-1, Math.min(1, -g)) * 40; // −gradient: where training pushes the score
          return (
            <g key={i}>
              <rect x={x - bw / 2} y={Math.min(zy(v), zy(0))} width={bw} height={Math.max(1, Math.abs(zy(v) - zy(0)))} fill={classColor(i)} fillOpacity={zL.on ? 0.95 : 0.7} rx={3} {...zL.props} />
              <g
                role="slider"
                tabIndex={0}
                aria-label={`Score for ${labels[i]}`}
                aria-valuemin={-4}
                aria-valuemax={4}
                aria-valuenow={v}
                aria-valuetext={`${fmt(v, 1)}, probability ${Math.round(p[i] * 100)}%`}
                className="cursor-ns-resize outline-none [&:focus-visible>rect:last-child]:stroke-[var(--ink)]"
                onPointerDown={(e) => {
                  drag.current = i;
                  ((e.currentTarget as SVGGraphicsElement).ownerSVGElement)?.setPointerCapture?.(e.pointerId);
                }}
                onKeyDown={(e) => {
                  const s = e.shiftKey ? 1 : 0.2;
                  if (e.key === "ArrowUp" || e.key === "ArrowRight") setLogit(i, v + s);
                  else if (e.key === "ArrowDown" || e.key === "ArrowLeft") setLogit(i, v - s);
                  else return;
                  e.preventDefault();
                }}
              >
                <rect x={x - bw / 2 - 4} y={zy(v) - 14} width={bw + 8} height={28} fill="transparent" />
                <rect x={x - bw / 2 - 2} y={zy(v) - 4} width={bw + 4} height={8} rx={3} fill="var(--ink)" stroke="var(--surface)" strokeWidth={1.5} />
              </g>
              <text x={x} y={v >= 0 ? zy(v) - 9 : zy(v) + 18} fontSize={14} textAnchor="middle" fill="var(--ink)" className="font-mono" pointerEvents="none">{fmt(v, 1)}</text>
              {grad && Math.abs(arrow) > 1.5 && (
                <g {...gL.props} pointerEvents="none">
                  <line x1={x + bw / 2 + 5} x2={x + bw / 2 + 5} y1={zy(v)} y2={zy(v) - arrow} stroke="var(--link-4)" strokeWidth={gL.on ? 4 : 2.5} />
                  <path d={`M${x + bw / 2 + 5} ${zy(v) - arrow - (arrow > 0 ? 6 : -6)}l-4 ${arrow > 0 ? 7 : -7}h8z`} fill="var(--link-4)" />
                </g>
              )}
              <text x={x} y={BAR_BOT + 22} fontSize={15} textAnchor="middle" fill={ans === i ? "var(--link-2)" : "var(--muted)"}>{labels[i]}</text>
            </g>
          );
        })}
        <path d="M222 112h10l-4-4m4 4l-4 4" stroke="var(--muted)" fill="none" strokeWidth={1.5} />
        {p.map((v, i) => {
          const x = tx(i);
          const top0 = 46;
          const h = BAR_BOT - top0;
          return (
            <g key={i} {...pL.props}>
              <rect x={x - tubeW / 2} y={top0} width={tubeW} height={h} rx={tubeW / 2} fill="none" stroke={ans === i ? "var(--link-2)" : "var(--line)"} strokeWidth={ans === i ? 3 : 1.5} />
              <clipPath id={`sm-${uid}-${i}`}>
                <rect x={x - tubeW / 2} y={top0} width={tubeW} height={h} rx={tubeW / 2} />
              </clipPath>
              <rect clipPath={`url(#sm-${uid}-${i})`} x={x - tubeW / 2} y={BAR_BOT - v * h} width={tubeW} height={v * h} fill={classColor(i)} fillOpacity={pL.on ? 1 : 0.8} style={{ transition: "y 0.25s, height 0.25s" }} />
              <text x={x} y={top0 - 6} fontSize={15} textAnchor="middle" className="font-mono" fill="var(--ink)">{Math.round(v * 100)}%</text>
              <text x={x} y={BAR_BOT + 22} fontSize={15} textAnchor="middle" fill={ans === i ? "var(--link-2)" : "var(--muted)"}>{labels[i]}</text>
              {rolls && (
                <g>
                  {Array.from({ length: rolls[i] }, (_, k) => (
                    <circle key={k} cx={x - tubeW / 2 + 5 + (k % 4) * ((tubeW - 10) / 3)} cy={BAR_BOT + 38 + Math.floor(k / 4) * 11} r={4} fill={classColor(i)} />
                  ))}
                </g>
              )}
            </g>
          );
        })}
      </svg>
      <dl className="mt-1 grid grid-cols-3 gap-2 font-mono text-xs tabular-nums">
        <div className="rounded-lg border border-line px-2 py-1.5" {...tL.props}>
          <dt className="text-muted">temperature</dt>
          <dd className="text-base" style={{ color: "var(--link-3)" }}>{fmt(T, 2)}</dd>
        </div>
        <div className="rounded-lg border border-line px-2 py-1.5">
          <dt className="text-muted">surprise (entropy)</dt>
          <dd className="text-base">{fmt(H2, 2)} bits</dd>
        </div>
        <div className="rounded-lg border border-line px-2 py-1.5" {...gL.props}>
          <dt className="text-muted">loss −ln p{ans >= 0 ? `(${labels[ans]})` : ""}</dt>
          <dd className="text-base" style={{ color: "var(--link-4)" }}>{ans >= 0 ? fmt(loss, 3) : "—"}</dd>
        </div>
      </dl>
    </Frame>
  );
}

export const demo: SoftmaxTemperatureProps = {};
