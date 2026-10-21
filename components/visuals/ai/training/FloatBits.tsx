"use client";
// @visual view
// @height 640
import { useId, useMemo, useState } from "react";
import { Button, Frame, Slider, fmt } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { FLOATS, decode, encode, histogram, intBits, intFromBits, maxFinite, minNormal, minSubnormal, neighbors, quantScale, quantize, roundTo, sampleGrads, sampleWeights, ulp, type FloatName } from "@/lib/ml/optim";

type Fmt = FloatName | "int8" | "int4";
export type FloatBitsProps = {
  /** "bits": flip the bits of one number; "weights": quantize a layer's weight histogram; "grads": FP16 underflow and loss scaling. Default "bits". */
  panel?: "bits" | "weights" | "grads";
  /** Starting format: "fp32", "fp16", "bf16", "fp8" (E4M3), "int8", "int4" (int4 only in "weights"). Default "fp16". */
  format?: Fmt;
  /** Starting number for the "bits" panel (default 0.1). */
  value?: number;
  /** Start with the outlier weights switched on ("weights" panel). */
  outliers?: boolean;
  title?: string;
  /**
   * on: "value" (the stored number), "error" (|typed − stored|), "rel" (relative error), "exp" (unbiased exponent) in
   * "bits"; "rmse" (relative RMS error of the quantized weights) in "weights"; "lost" (% of gradients flushed to zero or overflowed to ∞),
   * "scale" (log₂ loss scale) in "grads". `format` (if given) must also be selected for the task to count.
   */
  task?: TaskSpec & { on?: "value" | "error" | "rel" | "exp" | "rmse" | "lost" | "scale"; format?: Fmt };
};

const LABEL: Record<Fmt, string> = { fp32: "FP32", fp16: "FP16", bf16: "BF16", fp8: "FP8 E4M3", int8: "INT8", int4: "INT4" };
const WIDTH: Record<Fmt, number> = { fp32: 32, fp16: 16, bf16: 16, fp8: 8, int8: 8, int4: 4 };
const PRESETS: [string, number][] = [["0.1", 0.1], ["π", Math.PI], ["1/3", 1 / 3], ["65504", 65504], ["70000", 70000], ["0.00000006", 6e-8]];
const short = (v: number) => (v === 0 ? "0" : Math.abs(v) < 1e-3 || Math.abs(v) >= 1e6 ? v.toExponential(3).replace("-", "−") : fmt(v, 6));
const show = (v: number) => {
  if (!Number.isFinite(v)) return Number.isNaN(v) ? "NaN" : v > 0 ? "+∞" : "−∞";
  const s = String(v);
  return (s.length > 20 ? v.toPrecision(12) : s).replace("-", "−");
};

/**
 * FloatBits — how computers store numbers, bit by bit, and what deep learning gives up to go faster. Panel "bits":
 * a row of switches for sign (4 pink), exponent (1 blue) and mantissa/fraction (2 green) of FP32, FP16, BF16 or FP8
 * E4M3, or the two's-complement bits of INT8 (with scale = 1/127); type or pick a number and see the stored value,
 * the rounding error and the neighbouring representable numbers on a zoomed number line. Panel "weights": 4,000
 * layer weights quantized to FP16/BF16/FP8/INT8/INT4 (symmetric absmax scale), with an outliers switch, the levels
 * used, the relative RMS error and the memory of a 7-billion-weight model. Panel "grads": gradient sizes on a log
 * axis; FP16 flushes the tiny ones to zero, and a loss-scale slider rescues them. Links: "sign" (4), "exp" (1),
 * "man" (2), "err" (5 accent, rounding error / quantized values).
 */
export function FloatBits({ panel = "bits", format, value = 0.1, outliers = false, title, task }: FloatBitsProps) {
  if (panel === "weights") return <Weights f0={format ?? "int8"} out0={outliers} title={title ?? "Squeeze a layer's weights"} task={task} />;
  if (panel === "grads") return <Grads title={title ?? "Tiny gradients vanish in FP16"} task={task} />;
  return <Bits f0={format ?? "fp16"} x0={value} title={title ?? "Flip the bits"} task={task} />;
}

function Bits({ f0, x0, title, task }: { f0: Fmt; x0: number; title: string; task?: FloatBitsProps["task"] }) {
  const announce = useAnnounce();
  const id = useId();
  const [f, setF] = useState<Fmt>(f0 === "int4" ? "int8" : f0);
  const [x, setX] = useState(x0);
  const [text, setText] = useState(String(x0));
  const lS = useLink("sign");
  const lE = useLink("exp");
  const lM = useLink("man");
  const lR = useLink("err");
  const isInt = f === "int8";
  const F = isInt ? null : FLOATS[f as FloatName];
  const scale = 1 / 127;
  const bits = F ? encode(x, F) : intBits(quantize(x, scale, 8), 8);
  const stored = F ? decode(bits, F) : intFromBits(bits) * scale;
  const err = Math.abs(x - stored);
  const rel = x !== 0 ? err / Math.abs(x) : 0;
  let E = 0;
  if (F) for (let i = 0; i < F.exp; i++) E = E * 2 + bits[1 + i];
  const expUnbiased = F ? (E === 0 ? 1 - F.bias : E - F.bias) : 0;
  const v = task?.on === "error" ? err : task?.on === "rel" ? rel : task?.on === "exp" ? expUnbiased : stored;
  const done = useTask(task, task?.format && task.format !== f ? NaN : v);

  const setNum = (n: number) => {
    setX(n);
    setText(String(n));
    const st = F ? roundTo(n, F) : quantize(n, scale, 8) * scale;
    announce(`${LABEL[f]} stores ${show(st)}. Rounding error ${show(Math.abs(n - st))}.`);
  };
  const flip = (i: number) => {
    const b = bits.slice();
    b[i] = 1 - b[i];
    const nv = F ? decode(b, F) : intFromBits(b) * scale;
    setX(nv);
    setText(show(nv).replace("−", "-"));
    announce(`Bit ${i + 1} flipped: ${show(nv)}`);
  };
  const role = (i: number) => (isInt ? (i === 0 ? "sign" : "man") : i === 0 ? "sign" : i <= F!.exp ? "exp" : "man");
  const col = { sign: "var(--link-4)", exp: "var(--link-1)", man: "var(--link-2)" } as const;
  const lk = { sign: lS, exp: lE, man: lM };
  // zoomed number line around the stored value
  const nb = F ? (Number.isFinite(stored) ? neighbors(stored, F, 3) : []) : [-3, -2, -1, 0, 1, 2, 3].map((d) => (intFromBits(bits) + d) * scale).filter((q) => Math.abs(q) <= 127 * scale + 1e-12);
  const lo = nb.length ? Math.min(nb[0], x) : 0;
  const hi = nb.length ? Math.max(nb[nb.length - 1], x) : 1;
  const pad = (hi - lo) * 0.08 || 1;
  const NX = (q: number) => 12 + ((q - lo + pad) / (hi - lo + 2 * pad)) * 336;

  return (
    <Frame
      title={title}
      desc={`${LABEL[f]}: bits ${bits.join("")}. Typed ${show(x)}, stored ${show(stored)}, error ${show(err)}.`}
      controls={
        <>
          <div className="flex flex-wrap gap-2" role="group" aria-label="Number format">
            {(["fp32", "fp16", "bf16", "fp8", "int8"] as Fmt[]).map((g) => (
              <Button key={g} pressed={f === g} onClick={() => { setF(g); announce(`${LABEL[g]}, ${WIDTH[g]} bits`); }}>
                {LABEL[g]}
              </Button>
            ))}
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <label htmlFor={id} className="text-sm">type a number</label>
            <input
              id={id}
              inputMode="decimal"
              value={text}
              onChange={(e) => {
                setText(e.target.value);
                const n = Number(e.target.value);
                if (e.target.value.trim() !== "" && !Number.isNaN(n)) setX(n);
              }}
              className="min-h-11 w-36 rounded-lg border border-line bg-surface px-2 font-mono text-sm"
            />
            {PRESETS.map(([l, n]) => (
              <Button key={l} onClick={() => setNum(n)}>
                {l}
              </Button>
            ))}
          </div>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mb-1 flex flex-wrap gap-x-4 text-xs">
        <span style={{ color: col.sign }} {...lS.props}>■ sign</span>
        {!isInt && <span style={{ color: col.exp }} {...lE.props}>■ exponent ({F!.exp} bits): how big</span>}
        <span style={{ color: col.man }} {...lM.props}>■ {isInt ? "value bits" : `fraction (${F!.man} bits): which digits`}</span>
      </div>
      <div className="flex flex-wrap gap-[3px]" role="group" aria-label={`${WIDTH[f]} bits`}>
        {bits.map((b, i) => {
          const r = role(i);
          const on = lk[r].on;
          return (
            <button
              key={`${f}-${i}`}
              type="button"
              onClick={() => flip(i)}
              aria-pressed={b === 1}
              aria-label={`${b}, bit ${i + 1} (${r === "sign" ? "sign" : r === "exp" ? "exponent" : isInt ? "value" : "fraction"})`}
              className="h-9 w-6 rounded font-mono text-sm"
              style={{ border: `${on ? 3 : 1.5}px solid ${col[r]}`, background: b ? col[r] : "transparent", color: b ? "var(--surface)" : col[r] }}
            >
              {b}
            </button>
          );
        })}
      </div>
      <p className="mt-3 font-mono text-sm tabular-nums">
        {isInt ? (
          <>q = {intFromBits(bits)} → q × scale (1/127) = </>
        ) : E === 0 ? (
          <>tiny (subnormal): <span style={{ color: col.man }}>0.fraction</span> × 2<sup>{1 - F!.bias}</sup> = </>
        ) : (
          <>
            <span style={{ color: col.sign }}>{bits[0] ? "−" : "+"}</span>
            <span style={{ color: col.man }}>1.fraction</span> × 2<sup style={{ color: col.exp }}>{expUnbiased}</sup> ={" "}
          </>
        )}
        <strong>{show(stored)}</strong>
      </p>
      <p className="font-mono text-sm tabular-nums" {...lR.props}>
        typed {show(x)} · <span style={{ color: "var(--link-5)", fontWeight: lR.on ? 700 : undefined }}>rounding error {short(err)}{x !== 0 && Number.isFinite(rel) ? ` (${fmt(rel * 100, 4)}%)` : ""}</span>
      </p>
      {F && (
        <p className="text-xs text-muted">
          range: largest {show(maxFinite(F))} · smallest normal {short(minNormal(F))} · smallest at all {short(minSubnormal(F))}
          {Number.isFinite(stored) ? ` · gap to the next number here ${short(ulp(stored, F))}` : ""}
        </p>
      )}
      {nb.length > 0 && (
        <svg viewBox="0 0 360 64" className="mt-2 w-full max-w-xl" role="img" aria-label={`Zoomed number line: the representable numbers nearest to ${show(x)} are ${nb.map(show).join(", ")}.`}>
          <line x1={8} x2={352} y1={34} y2={34} stroke="var(--line)" />
          {nb.map((q) => (
            <g key={q}>
              <line x1={NX(q)} x2={NX(q)} y1={26} y2={42} stroke={q === stored ? "var(--link-2)" : "var(--muted)"} strokeWidth={q === stored ? 3 : 1.5} />
            </g>
          ))}
          <text x={NX(stored)} y={58} fontSize={10} textAnchor="middle" fill="var(--link-2)" className="font-mono">stored</text>
          <path d={`M${NX(x)} 22 l-5 -8 h10 z`} fill="var(--link-5)" />
          <text x={NX(x)} y={10} fontSize={10} textAnchor="middle" fill="var(--link-5)" className="font-mono">typed</text>
        </svg>
      )}
    </Frame>
  );
}

const WFMT: Fmt[] = ["fp16", "bf16", "fp8", "int8", "int4"];
function Weights({ f0, out0, title, task }: { f0: Fmt; out0: boolean; title: string; task?: FloatBitsProps["task"] }) {
  const [f, setF] = useState<Fmt>(WFMT.includes(f0) ? f0 : "int8");
  const [out, setOut] = useState(out0);
  const lR = useLink("err");
  const w = useMemo(() => sampleWeights(4000, 0.02, out ? 4 : 0), [out]);
  const { q, levels, rmse } = useMemo(() => {
    let qs: number[];
    if (f === "int8" || f === "int4") {
      const b = f === "int8" ? 8 : 4;
      const s = quantScale(w, b);
      qs = w.map((v) => quantize(v, s, b) * s);
    } else qs = w.map((v) => roundTo(v, FLOATS[f as FloatName]));
    const e = Math.sqrt(qs.reduce((a, v, i) => a + (v - w[i]) ** 2, 0) / w.length);
    const r = Math.sqrt(w.reduce((a, v) => a + v * v, 0) / w.length);
    return { q: qs, levels: new Set(qs.filter((v) => Math.abs(v) <= 0.08)).size, rmse: e / r };
  }, [w, f]);
  const done = useTask(task, task?.format && task.format !== f ? NaN : rmse);
  const BINS = 120;
  const hw = histogram(w, -0.08, 0.08, BINS);
  const hq = histogram(q, -0.08, 0.08, BINS);
  const top = Math.max(...hw, 1);
  const topQ = Math.max(...hq, 1);
  const X = (k: number) => 10 + (k / BINS) * 340;
  const bits = WIDTH[f];
  return (
    <Frame
      title={title}
      desc={`${LABEL[f]} (${bits} bits per weight). ${levels} distinct values used in the middle. Relative error ${fmt(rmse * 100, 2)}%. A 7-billion-weight model needs ${fmt((7 * bits) / 8, 1)} GB.`}
      controls={
        <>
          <div className="flex flex-wrap gap-2" role="group" aria-label="Number format">
            {WFMT.map((g) => (
              <Button key={g} pressed={f === g} onClick={() => setF(g)}>
                {LABEL[g]}
              </Button>
            ))}
            <Button pressed={out} onClick={() => setOut(!out)}>Add 4 outliers</Button>
          </div>
          <p className="w-full font-mono text-sm tabular-nums">
            {bits} bits/weight · {levels} levels used ·{" "}
            <span style={{ color: "var(--link-5)" }} {...lR.props}>error {fmt(rmse * 100, 2)}%</span> · 7B-weight model: {fmt((7 * bits) / 8, 1)} GB (FP32: 28 GB)
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox="0 0 360 180" className="w-full max-w-2xl" role="img" aria-label={`Histogram of 4000 weights (grey) and their ${LABEL[f]} versions (orange spikes).`}>
        <line x1={10} x2={350} y1={160} y2={160} stroke="var(--line)" />
        {hw.map((c, k) => (c ? <rect key={k} x={X(k)} y={160 - (c / top) * 120} width={340 / BINS} height={(c / top) * 120} fill="var(--muted)" fillOpacity={0.45} /> : null))}
        {hq.map((c, k) => (c ? <rect key={`q${k}`} x={X(k) + 340 / BINS / 4} y={160 - Math.min(150, (c / topQ) * 150)} width={340 / BINS / 2} height={Math.min(150, (c / topQ) * 150)} fill="var(--link-5)" fillOpacity={lR.on ? 1 : 0.8} /> : null))}
        {[-0.08, -0.04, 0, 0.04, 0.08].map((t) => (
          <text key={t} x={10 + ((t + 0.08) / 0.16) * 340} y={175} fontSize={10} textAnchor={t === -0.08 ? "start" : t === 0.08 ? "end" : "middle"} fill="var(--muted)" className="font-mono">
            {t}
          </text>
        ))}
        {out && <text x={350} y={14} fontSize={10} textAnchor="end" fill="var(--link-4)">4 outliers near ±0.3 (off the chart) set the INT scale</text>}
      </svg>
    </Frame>
  );
}

function Grads({ title, task }: { title: string; task?: FloatBitsProps["task"] }) {
  const [f, setF] = useState<"fp16" | "bf16">("fp16");
  const [k, setK] = useState(0);
  const lR = useLink("err");
  const g = useMemo(() => sampleGrads(3000, -10, -2, 5), []);
  const F = FLOATS[f];
  const S = 2 ** k;
  const zero = (g.filter((v) => roundTo(v * S, F) === 0).length / g.length) * 100;
  const over = (g.filter((v) => !Number.isFinite(roundTo(v * S, F))).length / g.length) * 100;
  const lost = zero + over;
  const sub = (g.filter((v) => Math.abs(v * S) < minNormal(F) && roundTo(v * S, F) !== 0).length / g.length) * 100;
  const v = task?.on === "scale" ? k : lost;
  const done = useTask(task, task?.format && task.format !== f ? NaN : v);
  const BINS = 64;
  const logs = g.map((x) => Math.log10(Math.abs(x)));
  const h = histogram(logs, -10, -2, BINS);
  const top = Math.max(...h, 1);
  const X = (lg: number) => 10 + ((lg + 10) / 8) * 340;
  const zeroAt = Math.log10(minSubnormal(F) / 2 / S);
  const normAt = Math.log10(minNormal(F) / S);
  const infAt = Math.log10((maxFinite(F) + ulp(maxFinite(F), F) / 2) / S);
  return (
    <Frame
      title={title}
      desc={`${LABEL[f]} with loss scale 2^${k}. ${fmt(zero, 1)}% of gradients become zero, ${fmt(over, 1)}% overflow to infinity, ${fmt(sub, 1)}% lose precision.`}
      controls={
        <>
          <div className="flex flex-wrap gap-2" role="group" aria-label="Number format">
            {(["fp16", "bf16"] as const).map((g2) => (
              <Button key={g2} pressed={f === g2} onClick={() => setF(g2)}>
                {LABEL[g2]}
              </Button>
            ))}
          </div>
          <Slider label="loss scale 2^k" value={k} min={0} max={24} onChange={setK} format={(v2) => `2^${v2}`} color="var(--link-3)" />
          <p className="w-full font-mono text-sm tabular-nums">
            <span style={{ color: "var(--bad)" }}>{fmt(zero, 1)}% become 0</span> · <span style={{ color: "var(--bad)" }}>{fmt(over, 1)}% overflow to ∞</span> · <span style={{ color: "var(--link-3)" }}>{fmt(sub, 1)}% squeezed (subnormal)</span> · the rest are fine
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox="0 0 360 170" className="w-full max-w-2xl" role="img" aria-label={`Histogram of gradient sizes from 1e-10 to 1e-2. Sizes left of ${fmt(zeroAt, 1)} on the log axis round to zero.`} {...lR.props}>
        {zeroAt > -10 && <rect x={10} y={10} width={Math.min(340, X(zeroAt) - 10)} height={140} fill="var(--bad)" fillOpacity={0.15} />}
        {normAt > -10 && <rect x={Math.max(10, X(zeroAt))} y={10} width={Math.max(0, Math.min(350, X(normAt)) - Math.max(10, X(zeroAt)))} height={140} fill="var(--link-3)" fillOpacity={0.12} />}
        {h.map((c, i) => {
          const lg = -10 + ((i + 0.5) / BINS) * 8;
          const dead = lg < zeroAt || lg > infAt;
          return <rect key={i} x={X(-10 + (i / BINS) * 8)} y={150 - (c / top) * 110} width={340 / BINS - 1} height={(c / top) * 110} fill={dead ? "var(--bad)" : "var(--link-2)"} fillOpacity={0.8} />;
        })}
        <line x1={10} x2={350} y1={150} y2={150} stroke="var(--line)" />
        {[-10, -8, -6, -4, -2].map((t) => (
          <text key={t} x={X(t)} y={165} fontSize={10} textAnchor={t === -10 ? "start" : t === -2 ? "end" : "middle"} fill="var(--muted)" className="font-mono">
            1e{t}
          </text>
        ))}
        {zeroAt > -10 && <text x={14} y={24} fontSize={10} fill="var(--bad)">rounds to 0</text>}
        {infAt < -2 && <rect x={X(infAt)} y={10} width={350 - X(infAt)} height={140} fill="var(--bad)" fillOpacity={0.15} />}
        {infAt < -2 && <text x={346} y={24} fontSize={10} textAnchor="end" fill="var(--bad)">overflows to ∞</text>}
      </svg>
    </Frame>
  );
}

export const demo: FloatBitsProps = { panel: "bits", format: "fp16", value: 0.1 };
