"use client";
// @visual ssr
// @height 640
import { useMemo, useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { correctionFor, logicalErrorRate, simulateRepetition, syndrome } from "@/lib/math/quantum";
import { mulberry32 } from "@/lib/math/probability";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { useSvgScale } from "./useSvgScale";

export type RepetitionCodeProps = {
  /** logical state to protect: "0" | "1" | "+" (default "+") */
  logical?: "0" | "1" | "+";
  /** physical flip probability p for the chart (default 0.1) */
  p?: number;
  /** show the logical-error-rate chart (default true) */
  chart?: boolean;
  title?: string;
  /** on: "fixed" = 1 after a correction that restored the state (with ≥ 1 error injected); "fooled" = 1 after a
   *  correction that produced a logical error; "pL" = 3p² − 2p³ at the slider's p; "p" = slider p */
  task?: TaskSpec & { on?: "fixed" | "fooled" | "pL" | "p" };
};

type Stage = "errors" | "measured" | "corrected";
const LOGICAL: Record<string, [number, number]> = {
  "0": [1, 0],
  "1": [0, 1],
  "+": [Math.SQRT1_2, Math.SQRT1_2],
};

/**
 * RepetitionCode — the 3-qubit bit-flip code. A logical qubit α|0⟩+β|1⟩ is stored as α|000⟩+β|111⟩.
 * Tap a data qubit to inject an X (bit-flip) error, or roll random errors with probability p each. "Measure
 * syndrome" reads the two parities q0⊕q1 and q1⊕q2 (via ancillas) — they point at the flipped qubit without
 * revealing α or β. "Correct" flips that qubit back. One error is always fixed; two or three fool the
 * majority and give a logical error. The chart compares an unprotected qubit (error rate p, dashed) with
 * the code (3p² − 2p³) and a seeded Monte-Carlo estimate; they cross at p = ½.
 * Links: "syndrome" (slot 3, parity checks), "pL" (slot 5, the code's curve), "p" (slot 1, the bare qubit),
 * "error" (slot 4, flipped qubits).
 */
export function RepetitionCode({ logical = "+", p: p0 = 0.1, chart = true, title = "3-qubit repetition code", task }: RepetitionCodeProps) {
  const [lg, setLg] = useState(logical);
  const [flips, setFlips] = useState<boolean[]>([false, false, false]);
  const [stage, setStage] = useState<Stage>("errors");
  const [corrected, setCorrected] = useState<{
    ok: boolean;
    injected: number;
  } | null>(null);
  const [p, setP] = useState(p0);
  const [seed, setSeed] = useState(1);
  const [sim, setSim] = useState<{
    p: number;
    rate: number;
    trials: number;
  } | null>(null);
  const announce = useAnnounce();
  const [qRef, qk] = useSvgScale(400);
  const [cRef, ck] = useSvgScale(420);
  const L = {
    syn: useLink("syndrome"),
    pL: useLink("pL"),
    p: useLink("p"),
    err: useLink("error"),
  };

  const [alpha, beta] = LOGICAL[lg];
  const syn = syndrome(flips);
  const fix = correctionFor(syn);
  const nFlips = flips.filter(Boolean).length;
  const pL = logicalErrorRate(p);

  const value = task?.on === "pL" ? pL : task?.on === "p" ? p : task?.on === "fooled" ? +(!!corrected && !corrected.ok) : +(!!corrected && corrected.ok && corrected.injected > 0);
  const done = useTask(task, value);

  const bits = (b: number) => flips.map((f) => (f ? 1 - b : b)).join("");
  const ket = [alpha ? `${fmt(alpha, 2)}|${bits(0)}⟩` : "", beta ? `${fmt(beta, 2)}|${bits(1)}⟩` : ""].filter(Boolean).join(" + ");

  const flip = (i: number) => {
    if (stage === "corrected") {
      setStage("errors");
      setCorrected(null);
    }
    const nf = flips.map((f, j) => (j === i ? !f : f));
    setFlips(nf);
    setStage("errors");
    announce(`X error on qubit ${i}. ${nf.filter(Boolean).length} flipped.`);
  };
  const randomErrors = () => {
    const rnd = mulberry32(seed * 104729);
    const nf = [rnd() < p, rnd() < p, rnd() < p];
    setSeed(seed + 1);
    setFlips(nf);
    setStage("errors");
    setCorrected(null);
    announce(`${nf.filter(Boolean).length} random error${nf.filter(Boolean).length === 1 ? "" : "s"}. Measure the syndrome to find out where.`);
  };
  const measureSyn = () => {
    setStage("measured");
    announce(`Syndrome ${syn[0]}${syn[1]}: ${fix < 0 ? "no error detected" : `qubit ${fix} looks flipped`}.`);
  };
  const correct = () => {
    // the decoder only knows the syndrome, so it has to be measured first
    if (stage !== "measured") {
      announce(stage === "corrected" ? "Already corrected. Tap a qubit to inject a new error." : "Measure the syndrome first — the code can only fix what the parity checks tell it.");
      return;
    }
    const after = flips.map((f, j) => (j === fix ? !f : f));
    const ok = after.every((f) => !f);
    setCorrected({ ok, injected: nFlips });
    setFlips(after);
    setStage("corrected");
    announce(ok ? "Corrected: the logical state is back." : "Logical error: the majority was wrong, all three bits are now flipped.");
  };
  const reset = () => {
    setFlips([false, false, false]);
    setStage("errors");
    setCorrected(null);
  };
  const runTrials = () => {
    const rate = simulateRepetition(p, 2000, seed * 13 + 1);
    setSeed(seed + 1);
    setSim({ p, rate, trials: 2000 });
    announce(`2000 trials at p = ${fmt(p, 2)}: ${fmt(rate * 100, 1)}% logical errors (exact ${fmt(pL * 100, 1)}%).`);
  };

  // ---------- geometry
  const QX = [70, 200, 330];
  const curve = useMemo(() => Array.from({ length: 61 }, (_, i) => i / 100).map((x) => [x, logicalErrorRate(x)]), []);
  const cxp = (x: number) => 40 + (x / 0.6) * 360;
  const cyp = (y: number) => 170 - (y / 0.6) * 150;
  const known = stage !== "errors";

  return (
    <Frame
      title={title}
      desc={`Logical state ${lg}. Physical state ${ket}. ${nFlips} bit flips.${known ? ` Syndrome ${syn.join("")}.` : ""}${corrected ? (corrected.ok ? " Corrected successfully." : " Logical error.") : ""} At p = ${fmt(p, 2)} the logical error rate is ${fmt(pL, 4)}.`}
      controls={
        <>
          <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="logical state">
            <span className="text-sm text-muted">protect</span>
            {(["0", "1", "+"] as const).map((s) => (
              <Button
                key={s}
                pressed={lg === s}
                onClick={() => {
                  setLg(s);
                  reset();
                }}
              >
                |{s}⟩
              </Button>
            ))}
          </div>
          <div className="flex flex-wrap gap-1.5">
            <Button onClick={randomErrors}>🎲 random errors (p)</Button>
            <Button onClick={measureSyn} pressed={stage === "measured"}>
              ① measure syndrome
            </Button>
            <Button onClick={correct}>② correct</Button>
            <Button onClick={reset}>reset</Button>
          </div>
          {chart && (
            <>
              <Slider label="p" value={p} min={0} max={0.6} step={0.01} onChange={setP} format={(v) => fmt(v, 2)} color="var(--link-1)" />
              <Button onClick={runTrials}>run 2000 trials</Button>
            </>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg ref={qRef} viewBox="0 0 400 200" className="w-full" role="group" aria-label="three data qubits with two parity checks">
        <text x={200} y={18} textAnchor="middle" fontSize={16} fill="var(--ink)" className="font-mono">
          {ket}
        </text>
        {/* parity checks */}
        {[0, 1].map((s) => {
          const x = (QX[s] + QX[s + 1]) / 2;
          return (
            <g key={s} {...L.syn.props}>
              <line x1={QX[s]} y1={92} x2={x} y2={150} stroke="var(--link-3)" strokeOpacity={0.6} strokeWidth={L.syn.on ? 2.5 : 1.3} />
              <line x1={QX[s + 1]} y1={92} x2={x} y2={150} stroke="var(--link-3)" strokeOpacity={0.6} strokeWidth={L.syn.on ? 2.5 : 1.3} />
              <rect
                x={x - 40}
                y={150}
                width={80}
                height={36}
                rx={8}
                fill={known && syn[s] ? "color-mix(in srgb, var(--link-3) 25%, var(--surface))" : "var(--surface)"}
                stroke="var(--link-3)"
                strokeWidth={L.syn.on ? 3 : 1.6}
              />
              <text x={x} y={166} textAnchor="middle" fontSize={12 * qk} fill="var(--muted)" className="font-mono">
                q{s}⊕q{s + 1}
              </text>
              <text x={x} y={182} textAnchor="middle" fontSize={16} fill="var(--link-3)" className="font-mono">
                {known ? syn[s] : "?"}
              </text>
            </g>
          );
        })}
        {/* data qubits */}
        {QX.map((x, i) => {
          const f = flips[i];
          const target = known && stage === "measured" && fix === i;
          return (
            <g key={i}>
              <g
                {...(f ? L.err.props : {})}
                role="button"
                tabIndex={0}
                aria-label={`${f ? "X ✗" : "ok"} — qubit ${i}${f ? " flipped" : ""}, press to inject an X error`}
                aria-pressed={f}
                onClick={() => flip(i)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    flip(i);
                  }
                }}
                className="cursor-pointer outline-none [&:focus-visible>circle:first-child]:stroke-[var(--accent)]"
              >
                <circle
                  cx={x}
                  cy={64}
                  r={30}
                  fill={f ? "color-mix(in srgb, var(--link-4) 22%, var(--surface))" : "var(--surface)"}
                  stroke={target ? "var(--accent)" : f ? "var(--link-4)" : "var(--ink)"}
                  strokeWidth={target || (f && L.err.on) ? 4 : 2}
                  strokeDasharray={target ? "5 3" : undefined}
                />
                <text x={x} y={79} textAnchor="middle" fontSize={15} fill={f ? "var(--link-4)" : "var(--ink)"} className="font-mono">
                  {f ? "X ✗" : "ok"}
                </text>
              </g>
              <text x={x} y={58} textAnchor="middle" fontSize={12 * qk} fill="var(--muted)" className="font-mono" pointerEvents="none" aria-hidden>
                q{i}
              </text>
            </g>
          );
        })}
      </svg>
      <p className={`text-center text-sm ${corrected ? (corrected.ok ? "text-ok" : "text-bad") : "text-muted"}`} aria-live="polite">
        {corrected
          ? corrected.ok
            ? corrected.injected
              ? `✓ Corrected: back to ${ket} — α and β survived untouched.`
              : "Nothing was wrong, nothing was changed."
            : `✗ Logical error: ${corrected.injected} flips outvoted the good bit — the code now holds the wrong state.`
          : stage === "measured"
            ? fix < 0
              ? "Syndrome 00: no error detected."
              : `Syndrome ${syn.join("")} → flip qubit ${fix} back.`
            : nFlips
              ? "Now press ① measure syndrome (the code can't see the errors until it does)."
              : "Tap a qubit to flip it, then measure the syndrome."}
      </p>
      {chart && (
        <svg ref={cRef} viewBox="0 0 420 210" className="mt-2 w-full" role="img" aria-label={`error rate chart: bare qubit p = ${fmt(p, 2)} versus code ${fmt(pL, 4)}; curves cross at one half`}>
          <line x1={40} x2={400} y1={170} y2={170} stroke="var(--line)" />
          <line x1={40} x2={40} y1={20} y2={170} stroke="var(--line)" />
          {[0, 0.2, 0.4, 0.6].map((t) => (
            <g key={t}>
              <text x={cxp(t)} y={185} fontSize={11 * ck} textAnchor="middle" fill="var(--muted)" className="font-mono">
                {t}
              </text>
              <text x={34} y={cyp(t) + 4} fontSize={11 * ck} textAnchor="end" fill="var(--muted)" className="font-mono">
                {t}
              </text>
            </g>
          ))}
          <text x={400} y={202} fontSize={11 * ck} textAnchor="end" fill="var(--muted)">
            physical p
          </text>
          <line x1={cxp(0.5)} x2={cxp(0.5)} y1={20} y2={170} stroke="var(--muted)" strokeDasharray="2 3" />
          <text x={cxp(0.5) - 4} y={162} fontSize={11 * ck} textAnchor="end" fill="var(--muted)">
            break-even ½
          </text>
          <g {...L.p.props}>
            <line x1={cxp(0)} y1={cyp(0)} x2={cxp(0.6)} y2={cyp(0.6)} stroke="var(--link-1)" strokeDasharray="6 4" strokeWidth={L.p.on ? 3 : 1.6} />
            <circle cx={cxp(p)} cy={cyp(p)} r={4} fill="var(--link-1)" />
            <text x={cxp(0.3) - 6} y={cyp(0.3) - 8} fontSize={12 * ck} textAnchor="end" fill="var(--link-1)">
              no code: p
            </text>
          </g>
          <g {...L.pL.props}>
            <polyline fill="none" stroke="var(--link-5)" strokeWidth={L.pL.on ? 3.5 : 2.2} points={curve.map(([x, y]) => `${cxp(x)},${cyp(y)}`).join(" ")} />
            <circle cx={cxp(p)} cy={cyp(pL)} r={5} fill="var(--link-5)" />
            <text x={cxp(0.36) + 6} y={cyp(logicalErrorRate(0.36)) + 20} fontSize={12 * ck} fill="var(--link-5)">
              code: 3p²−2p³
            </text>
          </g>
          {sim && <rect x={cxp(sim.p) - 4} y={cyp(sim.rate) - 4} width={8} height={8} fill="none" stroke="var(--link-2)" strokeWidth={2} />}
          <text x={48} y={14} fontSize={12 * ck} fill="var(--ink)" className="font-mono">
            p = {fmt(p, 2)} → logical {fmt(pL, 4)}
          </text>
          {sim && (
            <text x={48} y={16 + 14 * ck} fontSize={12 * ck} fill="var(--link-2)" className="font-mono">
              □ simulated {fmt(sim.rate, 4)} ({sim.trials} runs)
            </text>
          )}
        </svg>
      )}
    </Frame>
  );
}

export const demo: RepetitionCodeProps = { logical: "+", p: 0.1 };
