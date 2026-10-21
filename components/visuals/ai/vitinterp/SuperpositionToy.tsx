"use client";
// @visual view
// @height 760
// Elhage et al. (2022) "Toy Models of Superposition", trained live: n sparse features squeezed
// through m = 2 hidden dimensions and read back by x' = ReLU(WᵀWx + b) (lib/ml/interp.ts).
// Written from scratch.
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt } from "../../shared";
import { Choice } from "../../fourier/kit";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { makeRng } from "@/lib/ml/nn";
import { createToy, importance, toyColumn, toyForward, toyStats, toyStep, type ToyRun } from "@/lib/ml/interp";
import { Stat, useBudgetLoop, useInView } from "./kit";

export type SuperpositionToyProps = {
  /** Number of features n (3–8). Default 5. */
  n?: number;
  /** Sparsity S: chance that a feature is off (0–0.99). Default 0.9. */
  sparsity?: number;
  /** Importance decay: feature i matters decayⁱ (0.5–1). Default 0.7. */
  decay?: number;
  /** Train on first view (default true). */
  autoplay?: boolean;
  /** Show the "switch features on" probe (default true). */
  probe?: boolean;
  title?: string;
  /**
   * on: "represented" (features with ‖Wᵢ‖ > 0.5), "sparsity", "dims" (dimensions per feature
   * m/‖W‖²_F), "loss", "n", "leak" (largest wrong output in the probe).
   */
  task?: TaskSpec & { on?: "represented" | "sparsity" | "dims" | "loss" | "n" | "leak" };
};

const FEAT = ["var(--accent)", "var(--link-1)", "var(--link-2)", "var(--link-4)", "var(--link-3)", "var(--ink)", "var(--ok)", "var(--muted)"];
const R = 120; // plot radius in px for length 1.25

/**
 * SuperpositionToy — can 5 things fit in 2 drawers? A tiny network must squeeze n features into
 * 2 numbers and unpack them again (x' = ReLU(WᵀWx + b)). Each arrow is one feature's direction
 * Wᵢ in the 2-D hidden space; it trains live. Slide sparsity up (features rarely on at the same
 * time) and the arrows spread into a pentagon: 5 features in 2 dimensions, each using 2/5 of a
 * dimension. Dense features: only the 2 most important survive, at right angles. Probe: switch
 * features on and see the output bars — two features on together leak into each other
 * (interference), the price of superposition. Bars: importance (outline), ‖Wᵢ‖ (fill), and the
 * feature's dimensionality Dᵢ = ‖Wᵢ‖²/Σⱼ(Ŵᵢ·Wⱼ)².
 * Links: "W" (5 accent: feature arrows), "x" (1 blue: input), "xhat" (2 green: output),
 * "b" (3 yellow: bias), "interf" (4 pink: interference / Gram matrix off-diagonal), "S" (sparsity).
 */
export function SuperpositionToy({ n: n0 = 5, sparsity = 0.9, decay: d0 = 0.7, autoplay = true, probe = true, title = "Five features, two dimensions", task }: SuperpositionToyProps) {
  const reduced = useReducedMotion();
  const [vref, inView] = useInView<HTMLDivElement>();
  const announce = useAnnounce();
  const [n, setN] = useState(Math.max(3, Math.min(8, n0)));
  const [S, setS] = useState(sparsity);
  const [decay, setDecay] = useState(d0);
  const [playing, setPlaying] = useState(autoplay && !reduced);
  const [view, setView] = useState<{ run: ToyRun | null; steps: number }>({ run: null, steps: 0 });
  const [on, setOn] = useState<number[]>([0]);
  const lW = useLink("W"), lX = useLink("x"), lXh = useLink("xhat"), lB = useLink("b"), lI = useLink("interf"), lS = useLink("S");

  const runRef = useRef<ToyRun | null>(null);
  const rng = useRef(makeRng(5));
  const params = useRef({ S, decay });
  const reset = useCallback(() => {
    runRef.current = createToy(n, 2, 1);
    rng.current = makeRng(5);
    if (reduced) for (let i = 0; i < 3000; i++) toyStep(runRef.current, rng.current, params.current.S, importance(n, params.current.decay), 256);
    setView({ run: runRef.current, steps: runRef.current.steps });
  }, [n, reduced]);
  useEffect(() => reset(), [reset]);

  const step = useCallback(() => {
    const r = runRef.current;
    if (!r) return false;
    toyStep(r, rng.current, params.current.S, importance(r.toy.n, params.current.decay), 256);
  }, []);
  const paint = useCallback(() => {
    const r = runRef.current;
    if (r) setView({ run: r, steps: r.steps });
  }, []);
  useBudgetLoop(inView && (playing), step, paint, 5);
  const burst = (k = 1500) => {
    for (let i = 0; i < k; i++) step();
    paint();
  };
  const setSp = (v: number) => {
    setS(v);
    params.current.S = v;
    if (reduced) burst();
  };
  const setDc = (v: number) => {
    setDecay(v);
    params.current.decay = v;
    if (reduced) burst();
  };

  const toy = view.run?.toy ?? null;
  const st = useMemo(() => (toy ? toyStats(toy) : null), [toy, view]); // eslint-disable-line react-hooks/exhaustive-deps
  const cols = useMemo(() => (toy ? Array.from({ length: toy.n }, (_, i) => toyColumn(toy, i)) : []), [toy, view]); // eslint-disable-line react-hooks/exhaustive-deps
  const imp = importance(n, decay);
  const x = useMemo(() => Float32Array.from({ length: n }, (_, i) => (on.includes(i) ? 1 : 0)), [on, n]);
  const out = useMemo(() => (toy && toy.n === n ? toyForward(toy, x).out : new Float32Array(n)), [toy, x, n, view]); // eslint-disable-line react-hooks/exhaustive-deps
  const leak = Array.from(out).reduce((m, v, i) => Math.max(m, Math.abs(v - x[i])), 0);
  // polygon through the represented arrows, in angle order
  const poly = useMemo(() => {
    if (!st) return "";
    const pts = cols.map((c, i) => ({ i, a: Math.atan2(c[1], c[0]), c })).filter((p) => st.norms[p.i] > 0.5).sort((a, b) => a.a - b.a);
    if (pts.length < 3) return "";
    return pts.map((p) => `${(p.c[0] / 1.25) * R},${(-p.c[1] / 1.25) * R}`).join(" ");
  }, [cols, st]);

  const value = (() => {
    switch (task?.on) {
      case "sparsity": return S;
      case "dims": return st?.dimsPerFeature ?? 0;
      case "loss": return view.run?.loss ?? 0;
      case "n": return n;
      case "leak": return leak;
      default: return st?.represented ?? 0;
    }
  })();
  const done = useTask(task, value);

  const desc = st
    ? `${n} features, sparsity ${fmt(S, 2)}. ${st.represented} features have their own arrow; ${fmt(st.dimsPerFeature, 2)} dimensions per feature. Lengths: ${st.norms.map((v) => fmt(v, 2)).join(", ")}.${probe ? ` Probe: features ${on.map((i) => i + 1).join(" and ") || "none"} on; largest error ${fmt(leak, 2)}.` : ""}`
    : "Training.";

  return (
    <Frame
      title={title}
      desc={desc}
      controls={
        <>
          {reduced ? <Button onClick={() => burst()}>Train 1,500 steps</Button> : <PlayButton playing={playing} onToggle={() => setPlaying((v) => !v)} />}
          <Button onClick={reset}>Reset</Button>
          <Choice label="features" value={String(n)} options={[3, 4, 5, 6, 7, 8].map((k) => ({ id: String(k), label: String(k) }))} onChange={(v) => { setN(+v); setOn([0]); announce(`${v} features.`); }} />
          <span {...lS.props} className="contents">
            <Slider label="sparsity S" value={S} min={0} max={0.99} step={0.01} onChange={setSp} format={(v) => fmt(v, 2)} />
          </span>
          <Slider label="importance decay" value={decay} min={0.5} max={1} step={0.05} onChange={setDc} format={(v) => fmt(v, 2)} />
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div ref={vref}>
      <p className="mb-2 text-xs text-muted">
        Each feature is on only {Math.round((1 - S) * 100)}% of the time{S > 0.85 ? " — rarely two at once" : S < 0.3 ? " — usually several at once" : ""}.
      </p>
      <div className="flex flex-wrap items-start gap-4">
        <svg viewBox={`${-R - 14} ${-R - 14} ${2 * R + 28} ${2 * R + 28}`} className="w-full max-w-[300px] shrink-0" role="img" aria-label={`hidden space with ${n} feature arrows`}>
          <circle r={R / 1.25} fill="none" stroke="var(--line)" strokeDasharray="3 4" />
          <line x1={-R} x2={R} y1={0} y2={0} stroke="var(--line)" />
          <line y1={-R} y2={R} x1={0} x2={0} stroke="var(--line)" />
          {poly && <polygon points={poly} fill="color-mix(in srgb, var(--accent) 8%, transparent)" stroke="var(--accent)" strokeOpacity={0.35} strokeDasharray="4 3" />}
          <g {...lW.props}>
            {cols.map((c, i) => {
              const px = (c[0] / 1.25) * R, py = (-c[1] / 1.25) * R, len = Math.hypot(px, py);
              const ux = len ? px / len : 0, uy = len ? py / len : 0;
              const lit = on.includes(i);
              return (
                <g key={i}>
                  <line x1={0} y1={0} x2={px} y2={py} stroke={FEAT[i]} strokeWidth={lW.on || lit ? 4 : 2.6} strokeLinecap="round" />
                  {len > 6 && <path d={`M ${px} ${py} L ${px - 9 * ux + 5 * uy} ${py - 9 * uy - 5 * ux} L ${px - 9 * ux - 5 * uy} ${py - 9 * uy + 5 * ux} z`} fill={FEAT[i]} />}
                  <text x={px + 12 * ux} y={py + 12 * uy + 4} textAnchor="middle" fontSize={12} fontWeight={700} fill={FEAT[i]}>{i + 1}</text>
                </g>
              );
            })}
          </g>
        </svg>

        <div className="flex min-w-0 flex-1 basis-60 flex-col gap-3">
          <div>
            <p className="mb-1 text-xs text-muted">feature: importance (outline) · arrow length (fill) · share of a dimension</p>
            <ul className="flex flex-col gap-1">
              {Array.from({ length: n }, (_, i) => (
                <li key={i} className="flex items-center gap-2 text-xs">
                  <span className="w-4 font-mono font-bold" style={{ color: FEAT[i] }}>{i + 1}</span>
                  <span className="relative h-3 flex-1 rounded-sm" style={{ maxWidth: 160 }}>
                    <span className="absolute inset-y-0 left-0 rounded-sm border border-line" style={{ width: `${imp[i] * 100}%` }} />
                    <span className="absolute inset-y-0.5 left-0 rounded-sm" style={{ width: `${Math.min(1, (st?.norms[i] ?? 0) / 1.2) * 100}%`, background: FEAT[i], opacity: 0.85 }} />
                  </span>
                  <span className="w-10 text-right font-mono tabular-nums">{st ? fmt(st.dims[i], 2) : ""}</span>
                </li>
              ))}
            </ul>
          </div>
          <div className="flex flex-wrap gap-2">
            <Stat label="features with an arrow" value={`${st?.represented ?? 0} / ${n}`} color="var(--accent)" />
            <Stat label="dimensions per feature" value={st ? fmt(st.dimsPerFeature, 2) : "–"} />
            <Stat label="loss" value={view.run ? fmt(view.run.loss, 4) : "–"} />
            <Stat label="steps" value={String(view.steps)} />
          </div>
          {st && (
            <div className="flex items-start gap-3">
              <div {...lI.props} role="img" aria-label="Gram matrix W transpose W" className="grid shrink-0 gap-px" style={{ gridTemplateColumns: `repeat(${n}, 14px)` }}>
                {st.gram.flatMap((row, i) =>
                  row.map((v, j) => {
                    const t = Math.min(1, Math.abs(v));
                    const c = i === j ? "var(--accent)" : v >= 0 ? "var(--link-4)" : "var(--link-1)";
                    return <span key={`${i}-${j}`} style={{ width: 14, height: 14, outline: lI.on && i !== j ? "1px solid var(--link-4)" : undefined, background: `color-mix(in srgb, ${c} ${Math.round(8 + 85 * Math.sqrt(t))}%, var(--surface))` }} />;
                  }),
                )}
              </div>
              <p className="text-xs text-muted">
                <b className="text-ink">WᵀW</b>: diagonal = how well each feature comes back; <span style={{ color: "var(--link-4)" }}>off-diagonal = interference</span> (pink +, blue −). The{" "}
                <span {...lB.props} style={{ color: "var(--link-3)", fontWeight: lB.on ? 700 : 400 }}>bias b</span> goes negative to hide small leaks behind the ReLU.
              </p>
            </div>
          )}
        </div>
      </div>

      {probe && (
        <div className="mt-3 rounded-lg border border-line p-2">
          <div className="flex flex-wrap items-center gap-1" role="group" aria-label="switch features on">
            <span className="mr-1 text-xs text-muted">Switch on:</span>
            {Array.from({ length: n }, (_, i) => (
              <button key={i} type="button" aria-pressed={on.includes(i)} onClick={() => setOn((o) => (o.includes(i) ? o.filter((k) => k !== i) : [...o, i]))}
                className="min-h-11 min-w-11 rounded-lg border-2 px-2 font-mono text-sm" style={{ borderColor: on.includes(i) ? FEAT[i] : "var(--line)", color: FEAT[i] }}>
                {i + 1}
              </button>
            ))}
          </div>
          <div className="mt-2 grid gap-1" style={{ gridTemplateColumns: `auto repeat(${n}, minmax(0, 1fr))` }}>
            <span className="pr-1 text-xs" {...lX.props} style={{ color: "var(--link-1)", fontWeight: lX.on ? 700 : 400 }}>in x</span>
            {Array.from(x).map((v, i) => (
              <span key={i} className="h-6 rounded-sm border border-line" style={{ background: `color-mix(in srgb, var(--link-1) ${Math.round(v * 80)}%, var(--surface))` }} />
            ))}
            <span className="pr-1 text-xs" {...lXh.props} style={{ color: "var(--link-2)", fontWeight: lXh.on ? 700 : 400 }}>out x&apos;</span>
            {Array.from(out).map((v, i) => {
              const err = Math.abs(v - x[i]) > 0.15;
              return (
                <span key={i} className="relative h-6 overflow-hidden rounded-sm border" style={{ borderColor: err ? "var(--bad)" : "var(--line)" }}>
                  <span className="absolute inset-x-0 bottom-0" style={{ height: `${Math.min(1, v) * 100}%`, background: "var(--link-2)" }} />
                  <span className="absolute inset-0 flex items-center justify-center"><span className="rounded bg-surface px-1 font-mono text-[10px] leading-4 text-ink">{fmt(v, 1)}</span></span>
                </span>
              );
            })}
          </div>
          <p className="mt-1 text-xs text-muted">
            {leak > 0.15 ? <span style={{ color: "var(--bad)" }}>Leak! Biggest mistake {fmt(leak, 2)}: features sharing directions get mixed up when they come together.</span> : `Clean: biggest mistake ${fmt(leak, 2)}.`}
          </p>
        </div>
      )}
    </div>
    </Frame>
  );
}

export const demo: SuperpositionToyProps = { n: 5, sparsity: 0.9 };
