"use client";
// @visual view
// @height 680
// The seq2seq bottleneck (Sutskever et al. 2014; Cho et al. 2014): an encoder squeezes a whole
// sentence into one fixed-size vector, a decoder must rebuild it from that vector alone. Here the
// encoder is a linear recurrent network that rotates its memory before adding each letter's code,
// and the decoder un-rotates and peels letters off one by one (lib/ml/seq.ts). Nothing is trained,
// so what you see is the pure capacity limit of one vector; accuracy is measured on the stories.
import { useEffect, useMemo, useState } from "react";
import { Frame, fmt } from "../../shared";
import { Pills } from "../aiKit";
import { divFill, maxAbs } from "../gptKit";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { S2S_ALPHABET, buildBottleneck, roundTrip, type Bottleneck } from "@/lib/ml/seq";
import { loadStories } from "@/lib/ml/loadSeq";

const SIZES = [8, 16, 32, 64];
const MAX_LEN = 24;
const cache = new Map<number, Bottleneck>();

export type Seq2SeqBottleneckProps = {
  /** Sentence to squeeze (a–z and spaces, up to 24 letters; default "dot ran home"). */
  text?: string;
  /** Size of the bottleneck vector (one of 8, 16, 32, 64; default 64). */
  size?: number;
  /** Start with "peek at every step" (no bottleneck, attention-style) on (default false). */
  peek?: boolean;
  /** Offer the peek toggle (default true). */
  peekToggle?: boolean;
  title?: string;
  /**
   * on: "size"; "length" (letters in the input); "correct" (letters rebuilt correctly); "wrong" (letters rebuilt wrong);
   * "accuracy" (fraction correct, 2 dp); "peek" (1 when peeking).
   */
  task?: TaskSpec & { on?: "size" | "length" | "correct" | "wrong" | "accuracy" | "peek" };
};

/**
 * Seq2SeqBottleneck — the encoder (a recurrent network: turn the memory, add the new letter's
 * code) reads your sentence letter by letter and keeps only its final memory: a list of `size` numbers (the coloured cells in the neck of the
 * funnel). The decoder must rebuild every letter from that one vector. Short sentences come back
 * perfectly; long ones blur (wrong letters in pink). The chart shows the measured accuracy on unseen
 * snippets of the story corpus for every length: it holds perfectly, then falls off a cliff;
 * bigger vectors push the cliff further out, but every fixed size runs out. "Peek at every step" lets the decoder read the encoder's memory right after each
 * letter instead — no bottleneck, the idea that became attention. Links: "enc" (1 blue, encoder
 * and input), "z" (5 accent, the bottleneck vector), "dec" (2 green, decoder and output),
 * "acc" (3 yellow, the accuracy curve).
 */
export function Seq2SeqBottleneck({ text: t0 = "dot ran home", size: s0 = 64, peek: p0 = false, peekToggle = true, title = "Squeeze a sentence into one list of numbers, then unsqueeze it", task }: Seq2SeqBottleneckProps) {
  const announce = useAnnounce();
  const [text, setText] = useState(t0);
  const [size, setSize] = useState(SIZES.includes(s0) ? s0 : 64);
  const [peek, setPeek] = useState(p0);
  const [corpus, setCorpus] = useState<string | null>(null);
  const [model, setModel] = useState<Bottleneck | null>(null);
  const lE = useLink("enc"), lZ = useLink("z"), lD = useLink("dec"), lA = useLink("acc");

  useEffect(() => {
    loadStories().then((s) => setCorpus(s.slice(0, 30000)), () => setCorpus("the fox ran to the pond and the owl sang a song in the tree "));
  }, []);
  useEffect(() => {
    if (!corpus) return;
    const hit = cache.get(size);
    if (hit) {
      setModel(hit); // eslint-disable-line react-hooks/set-state-in-effect
      return;
    }
    const id = setTimeout(() => {
      const b = buildBottleneck(corpus, size, { maxLen: MAX_LEN, test: 80 });
      cache.set(size, b);
      setModel(b);
    }, 30);
    return () => clearTimeout(id);
  }, [corpus, size]);

  const ready = model && model.d === size;
  const rt = useMemo(() => (ready ? roundTrip(model, text, peek) : null), [ready, model, text, peek]);
  const L = rt?.ids.length ?? 0;
  const correct = rt ? rt.out.filter((o, i) => o === rt.ids[i]).length : 0;
  const value = task?.on === "size" ? size : task?.on === "length" ? L : task?.on === "correct" ? (rt ? correct : NaN) : task?.on === "wrong" ? (rt ? L - correct : NaN) : task?.on === "peek" ? (peek ? 1 : 0) : rt && L ? Math.round((correct / L) * 100) / 100 : NaN;
  const done = useTask(task, value);

  useEffect(() => {
    if (rt && L) announce(`Rebuilt "${rt.out.map((o) => S2S_ALPHABET[o]).join("")}": ${correct} of ${L} letters right.`);
  }, [rt]); // eslint-disable-line react-hooks/exhaustive-deps

  // geometry
  const W = 400;
  const cw = Math.min(19, (W - 8) / Math.max(L, 8));
  const x0 = (W - cw * L) / 2;
  const cols = Math.min(size, 8), rows = Math.ceil(size / cols);
  const zc = Math.min(14, 110 / cols);
  const zx = W / 2 - (cols * zc) / 2, zy = 92;
  const zH = rows * zc;
  const outY = zy + zH + 66;
  const final = rt?.states[L - 1] ?? [];
  const ch = (id: number) => (id === 0 ? "␣" : S2S_ALPHABET[id]);

  // chart
  const CW = 400, CH = 120, PL = 34, PB = 22;
  const px = (len: number) => PL + ((len - 1) / (MAX_LEN - 1)) * (CW - PL - 8);
  const py = (a: number) => 8 + (1 - a) * (CH - PB - 8);

  return (
    <Frame
      title={title}
      desc={ready ? `Vector of ${size} numbers. Input "${text}" (${L} letters). ${peek ? "Peeking at every step." : ""} Rebuilt ${correct} of ${L} letters correctly. Average accuracy at this length on new snippets: ${Math.round((model.accuracy[Math.max(0, L - 1)] ?? 0) * 100)} percent.` : "Training the decoders."}
      controls={
        <>
          <Pills label="vector size" value={size} options={SIZES.map((s) => ({ v: s, label: String(s) }))} onChange={(s) => { setSize(s); announce(`Bottleneck of ${s} numbers.`); }} />
          {peekToggle && (
            <Pills label="decoder sees" value={peek ? 1 : 0} options={[{ v: 0, label: "only the final vector" }, { v: 1, label: "peek at every step" }]} onChange={(v) => setPeek(v === 1)} />
          )}
          <label className="flex w-full flex-col gap-1 text-sm">
            <span className="text-muted">sentence to squeeze (letters and spaces, up to {MAX_LEN})</span>
            <input value={text} maxLength={MAX_LEN} onChange={(e) => setText(e.target.value)} className="min-h-11 rounded-lg border border-line bg-surface px-3 py-2 font-mono text-ink" />
          </label>
          {rt && (
            <p className="w-full font-mono text-sm tabular-nums" aria-live="off">
              rebuilt <b style={{ color: correct === L ? "var(--ok)" : "var(--link-4)" }}>{correct}/{L}</b> letters · {L} letters → {peek ? `${L} × ${size}` : size} numbers
            </p>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {!ready && <p className="text-sm text-muted">Training the decoders on the storybook…</p>}
      {rt && (
        <svg viewBox={`0 0 ${W} ${outY + 40}`} className="mx-auto w-full max-w-2xl" role="img" aria-label={`Input letters flow through a funnel into ${size} numbers, then back out as letters.`}>
          <g {...lE.props}>
            <text x={4} y={14} fontSize={11} fill="var(--link-1)">encoder reads</text>
            {rt.ids.map((id, i) => (
              <g key={i}>
                <rect x={x0 + i * cw + 1} y={22} width={cw - 2} height={24} rx={4} fill="color-mix(in srgb, var(--link-1) 20%, var(--surface))" stroke={lE.on ? "var(--link-1)" : "var(--line)"} />
                <text x={x0 + i * cw + cw / 2} y={39} fontSize={Math.min(14, cw * 0.8)} textAnchor="middle" fill="var(--ink)" fontFamily="monospace">{ch(id)}</text>
              </g>
            ))}
            {!peek && <path d={`M${x0},50 L${zx - 6},${zy - 6} M${x0 + L * cw},50 L${zx + cols * zc + 6},${zy - 6}`} stroke="var(--link-1)" strokeWidth={2} fill="none" />}
          </g>
          {peek && (
            <g>
              {rt.ids.map((_, i) => (
                <line key={i} x1={x0 + i * cw + cw / 2} y1={48} x2={x0 + i * cw + cw / 2} y2={outY - 4} stroke="var(--link-1)" strokeOpacity={0.35} strokeWidth={2} />
              ))}
            </g>
          )}
          <g {...lZ.props}>
            {peek ? (
              <text x={W / 2} y={zy + zH / 2 + 4} fontSize={12} textAnchor="middle" fill="var(--accent)" paintOrder="stroke" stroke="var(--surface)" strokeWidth={4}>a memory after every letter: no squeeze</text>
            ) : (
              <>
                <rect x={zx - 4} y={zy - 4} width={cols * zc + 8} height={zH + 8} rx={4} fill="none" stroke="var(--accent)" strokeWidth={lZ.on ? 4 : 2} />
                {final.map((v, k) => (
                  <rect key={k} x={zx + (k % cols) * zc + 0.5} y={zy + Math.floor(k / cols) * zc + 0.5} width={zc - 1} height={zc - 1} fill={divFill(v, maxAbs(final))} />
                ))}
                <text x={zx + cols * zc + 12} y={zy + zH / 2 + 4} fontSize={11} fill="var(--accent)">{size} numbers</text>
              </>
            )}
          </g>
          <g {...lD.props}>
            {!peek && <path d={`M${zx - 6},${zy + zH + 6} L${x0},${outY - 6} M${zx + cols * zc + 6},${zy + zH + 6} L${x0 + L * cw},${outY - 6}`} stroke="var(--link-2)" strokeWidth={2} fill="none" />}
            <text x={4} y={outY - 8} fontSize={11} fill="var(--link-2)">decoder writes</text>
            {rt.out.map((o, i) => {
              const ok = o === rt.ids[i];
              return (
                <g key={i}>
                  <rect x={x0 + i * cw + 1} y={outY} width={cw - 2} height={24} rx={4} fill={ok ? "color-mix(in srgb, var(--link-2) 25%, var(--surface))" : "color-mix(in srgb, var(--link-4) 40%, var(--surface))"} stroke={ok ? (lD.on ? "var(--link-2)" : "var(--line)") : "var(--link-4)"} opacity={0.45 + 0.55 * rt.conf[i]} />
                  <text x={x0 + i * cw + cw / 2} y={outY + 17} fontSize={Math.min(14, cw * 0.8)} textAnchor="middle" fill="var(--ink)" fontFamily="monospace" textDecoration={ok ? undefined : "underline"}>{ch(o)}</text>
                </g>
              );
            })}
          </g>
        </svg>
      )}
      {ready && (
        <div {...lA.props}>
          <p className="mt-2 text-xs text-muted">how often letters come back right, on story snippets it never saw</p>
          <svg viewBox={`0 0 ${CW} ${CH}`} className="w-full max-w-2xl" role="img" aria-label={`Accuracy by sentence length for ${size} numbers: ${model.accuracy.map((a, i) => `${i + 1}: ${Math.round(a * 100)}%`).join(", ")}.`}>
            {[0, 0.5, 1].map((a) => (
              <g key={a}>
                <line x1={PL} x2={CW - 8} y1={py(a)} y2={py(a)} stroke="var(--line)" />
                <text x={PL - 4} y={py(a) + 4} fontSize={10} textAnchor="end" fill="var(--muted)">{a * 100}%</text>
              </g>
            ))}
            <line x1={PL} x2={CW - 8} y1={py(1)} y2={py(1)} stroke="var(--link-2)" strokeDasharray="5 4" strokeWidth={peek ? 3 : 1.5} />
            <text x={CW - 10} y={py(1) + 13} fontSize={10} textAnchor="end" fill="var(--link-2)">peek at every step</text>
            <path d={model.accuracy.map((a, i) => `${i ? "L" : "M"}${px(i + 1)},${py(a)}`).join("")} fill="none" stroke="var(--accent)" strokeWidth={lA.on ? 4 : 2.5} opacity={peek ? 0.5 : 1} />
            {L > 0 && <circle cx={px(L)} cy={py(peek ? 1 : model.accuracy[L - 1])} r={5} fill="var(--link-3)" />}
            <text x={PL} y={CH - 4} fontSize={10} fill="var(--muted)">1 letter</text>
            <text x={CW - 8} y={CH - 4} fontSize={10} textAnchor="end" fill="var(--muted)">{MAX_LEN} letters</text>
            <text x={px(Math.max(1, L))} y={CH - 4} fontSize={10} textAnchor="middle" fill="var(--link-3)">{L > 2 && L < MAX_LEN - 2 ? `yours: ${L}` : ""}</text>
          </svg>
          <p className="text-xs text-muted">size {size}: {fmt(model.accuracy[0] * 100, 0)}% at 1 letter → {fmt(model.accuracy[MAX_LEN - 1] * 100, 0)}% at {MAX_LEN} letters</p>
        </div>
      )}
    </Frame>
  );
}

export const demo: Seq2SeqBottleneckProps = {};
