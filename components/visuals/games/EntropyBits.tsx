"use client";
// @visual view
// @height 560
import { useId, useMemo, useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { binaryEntropy, entropy, huffman, questionsNeeded, rng, surprisal, type HuffNode } from "@/lib/math/games";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

type Part = "guess" | "coin" | "huffman";
const bitsStr = (v: number, d = 3) => `${fmt(v, d)} bit${fmt(v, d) === "1" ? "" : "s"}`;
type Q = { m: number; yes: boolean; bits: number };

export type EntropyBitsProps = {
  /** Which parts: "guess" (guess-the-number with yes/no questions), "coin" (entropy of a biased coin), "huffman" (code tree). Default ["guess"]. */
  parts?: Part[];
  /** Guess game: the secret is a whole number from 1 to n (default 100). */
  n?: number;
  /** Seed for the secret number. */
  seed?: number;
  /** Coin: chance of heads (default 0.5). */
  p?: number;
  /** Huffman: the message whose letter counts are coded (default "ABRACADABRA"). */
  text?: string;
  title?: string;
  /**
   * Visual exercise. `on`: "found" (1 once the secret is pinned down), "questions" (questions asked so far — pair with
   * atMost), "bits" (information gained so far), "p", "H" (coin entropy), "avg" (Huffman bits per letter), "saving"
   * (bits saved vs a fixed-length code, whole message).
   */
  task?: TaskSpec & { on?: "found" | "questions" | "bits" | "p" | "H" | "avg" | "saving" };
};

/**
 * EntropyBits — information measured in yes/no questions. Guess: a secret number in 1…n; ask "is it ≥ m?" (pick m, or
 * press the halving question) and watch the candidate range shrink; each answer is worth log₂(before/after) bits, a
 * fair split gives exactly 1 bit, and ⌈log₂ n⌉ questions always suffice. Coin: the entropy curve H(p) with the
 * surprise −log₂ of each side. Huffman: type a message, see letter counts merged into a code tree (0 = left,
 * 1 = right), the codes, and average bits per letter vs the entropy and a fixed-length code.
 * Links: "bits" (2 green, information gained / questions), "H" (5 accent, entropy), "p" (1 blue, the coin's bias),
 * "code" (3 yellow, code lengths).
 */
export function EntropyBits({ parts = ["guess"], n = 100, seed = 1, p: p0 = 0.5, text: t0 = "ABRACADABRA", title = "Information in bits", task }: EntropyBitsProps) {
  const announce = useAnnounce();
  // --- guess ---
  const [round, setRound] = useState(0);
  const secret = useMemo(() => 1 + Math.floor(rng(seed * 7919 + round)() * n), [seed, round, n]);
  const [lo, setLo] = useState(1);
  const [hi, setHi] = useState(n);
  const [m, setM] = useState(Math.floor(n / 2) + 1);
  const [log, setLog] = useState<Q[]>([]);
  const found = lo === hi;
  const bits = log.reduce((a, q) => a + q.bits, 0);
  // --- coin ---
  const [p, setP] = useState(p0);
  const H = binaryEntropy(p);
  // --- huffman ---
  const [text, setText] = useState(t0);
  const freqs = useMemo(() => {
    const f: Record<string, number> = {};
    for (const ch of text.slice(0, 60)) f[ch] = (f[ch] ?? 0) + 1;
    return f;
  }, [text]);
  const huff = useMemo(() => huffman(freqs), [freqs]);
  const nSym = Object.keys(freqs).length;
  const fixed = questionsNeeded(Math.max(2, nSym));
  const Htext = entropy(Object.values(freqs));
  const len = Math.min(60, text.length);

  const on = task?.on ?? "found";
  const tv: Record<string, number> = { found: found ? 1 : 0, questions: found ? log.length : NaN, bits, p, H, avg: huff.avg, saving: (fixed - huff.avg) * len };
  const done = useTask(task, tv[on] ?? NaN);

  const ask = (mm: number) => {
    if (found || mm <= lo || mm > hi) return;
    const size = hi - lo + 1;
    const yes = secret >= mm;
    const [nlo, nhi] = yes ? [mm, hi] : [lo, mm - 1];
    const after = nhi - nlo + 1;
    const b = Math.log2(size / after);
    setLog((l) => [...l, { m: mm, yes, bits: b }]);
    setLo(nlo);
    setHi(nhi);
    setM(Math.floor((nlo + nhi + 1) / 2));
    announce(`Is it at least ${mm}? ${yes ? "Yes" : "No"}. ${nlo === nhi ? `Found it: ${nlo}, in ${log.length + 1} questions.` : `${after} numbers left; that answer was worth ${fmt(b, 2)} bits.`}`);
  };
  const half = () => ask(Math.floor((lo + hi + 1) / 2));
  const reset = () => {
    setRound((r) => r + 1);
    setLo(1);
    setHi(n);
    setM(Math.floor(n / 2) + 1);
    setLog([]);
  };

  const desc =
    (parts.includes("guess") ? `Guessing a number from 1 to ${n}: ${found ? `found ${lo} after ${log.length} questions` : `${hi - lo + 1} candidates left after ${log.length} questions`}, ${fmt(bits, 2)} bits learned of ${fmt(Math.log2(n), 2)}. ` : "") +
    (parts.includes("coin") ? `Coin with P(heads) = ${fmt(p)} has entropy ${fmt(H, 3)} bits. ` : "") +
    (parts.includes("huffman") ? `Message "${text.slice(0, 60)}": ${nSym} symbols, entropy ${fmt(Htext, 3)} bits per letter, Huffman ${fmt(huff.avg, 3)}, fixed-length ${fixed}.` : "");

  return (
    <Frame title={title} desc={desc}>
      <TaskBanner task={task} done={done} />
      {parts.includes("guess") && (
        <Guess n={n} lo={lo} hi={hi} m={m} setM={setM} log={log} found={found} bits={bits} ask={ask} half={half} reset={reset} />
      )}
      {parts.includes("coin") && <Coin p={p} setP={setP} H={H} />}
      {parts.includes("huffman") && <Huffman text={text} setText={setText} freqs={freqs} huff={huff} fixed={fixed} Htext={Htext} len={len} />}
    </Frame>
  );
}

function Guess({ n, lo, hi, m, setM, log, found, bits, ask, half, reset }: { n: number; lo: number; hi: number; m: number; setM: (v: number) => void; log: Q[]; found: boolean; bits: number; ask: (m: number) => void; half: () => void; reset: () => void }) {
  const bL = useLink("bits");
  const W = 360;
  const X = (v: number) => 10 + ((v - 1) / Math.max(1, n)) * (W - 20);
  const need = questionsNeeded(n);
  return (
    <div className="mb-4">
      <p className="mb-2 text-sm">
        I&apos;m thinking of a whole number from <b>1</b> to <b>{n}</b>. Ask yes/no questions: <i>is it at least m?</i>
      </p>
      <svg viewBox={`0 0 ${W} 54`} className="w-full max-w-xl" role="img" aria-label={`Candidates ${lo} to ${hi}`}>
        <rect x={10} y={14} width={W - 20} height={18} rx={4} fill="var(--surface-2)" stroke="var(--line)" />
        <rect x={X(lo)} y={14} width={Math.max(3, X(hi + 1) - X(lo))} height={18} rx={4} fill="var(--link-2)" opacity={0.85} {...bL.props} />
        {!found && <line x1={X(m)} x2={X(m)} y1={6} y2={40} stroke="var(--link-5)" strokeWidth={3} />}
        <text x={10} y={51} fontSize={13} fill="var(--muted)">1</text>
        <text x={W - 10} y={51} fontSize={13} textAnchor="end" fill="var(--muted)">{n}</text>
        <text x={Math.min(W - 60, Math.max(40, X((lo + hi) / 2)))} y={51} fontSize={13} textAnchor="middle" fill="var(--link-2)">
          {found ? `it's ${lo}!` : `${lo}…${hi}`}
        </text>
      </svg>
      <div className="mt-2 flex flex-wrap items-center gap-x-5 gap-y-3">
        {!found && <Slider label="m" value={m} min={Math.min(lo + 1, hi)} max={hi} onChange={setM} color="var(--link-5)" />}
        <div className="flex flex-wrap gap-2" role="group" aria-label="Questions">
          {!found && <Button onClick={() => ask(m)}>Is it ≥ {m}?</Button>}
          {!found && <Button onClick={half}>Ask the halving question</Button>}
          <Button onClick={reset}>New secret</Button>
        </div>
      </div>
      {log.length > 0 && (
        <ol className="mt-2 grid gap-x-4 gap-y-0.5 font-mono text-xs sm:grid-cols-2">
          {log.map((q, i) => (
            <li key={i}>
              {i + 1}. ≥ {q.m}? {q.yes ? "yes" : "no "} → <span style={{ color: "var(--link-2)" }}>{fmt(q.bits, 2)} bits</span>
            </li>
          ))}
        </ol>
      )}
      <p className="mt-2 text-sm">
        <span style={{ color: "var(--link-2)" }}>
          {log.length} question{log.length === 1 ? "" : "s"}, {fmt(bits, 2)} bits learned
        </span>{" "}
        of the <span style={{ color: "var(--link-5)" }}>log₂ {n} ≈ {fmt(Math.log2(n), 2)}</span> needed. Halving always finishes within <b>{need}</b>.
        {found && (log.length <= need ? " Optimal!" : " Lopsided questions cost extra on average.")}
      </p>
    </div>
  );
}

function Coin({ p, setP, H }: { p: number; setP: (v: number) => void; H: number }) {
  const hL = useLink("H");
  const pL = useLink("p");
  const W = 320;
  const Ht = 170;
  const X = (v: number) => 34 + v * (W - 50);
  const Y = (v: number) => 12 + (1 - v) * (Ht - 44);
  const curve = useMemo(() => Array.from({ length: 101 }, (_, i) => `${X(i / 100)},${Y(binaryEntropy(i / 100))}`).join(" "), []);
  const sH = p > 0 ? surprisal(p) : Infinity;
  const sT = p < 1 ? surprisal(1 - p) : Infinity;
  return (
    <div className="mb-4 grid items-center gap-3 sm:grid-cols-[3fr_2fr]">
      <svg viewBox={`0 0 ${W} ${Ht}`} className="w-full max-w-md" role="img" aria-label={`Entropy of a coin: H(${fmt(p)}) = ${fmt(H, 3)} bits`}>
        {[0, 0.5, 1].map((v) => (
          <g key={v}>
            <line x1={X(0)} x2={X(1)} y1={Y(v)} y2={Y(v)} stroke="var(--line)" />
            <text x={X(0) - 4} y={Y(v) + 4} fontSize={12} textAnchor="end" fill="var(--muted)">{v}</text>
            <text x={X(v)} y={Ht - 18} fontSize={12} textAnchor="middle" fill="var(--muted)">{v}</text>
          </g>
        ))}
        <polyline points={curve} fill="none" stroke="var(--link-5)" strokeWidth={hL.on ? 5 : 2.5} {...hL.props} />
        <line x1={X(p)} x2={X(p)} y1={Y(0)} y2={Y(H)} stroke="var(--link-1)" strokeWidth={pL.on ? 4 : 2} strokeDasharray="4 3" {...pL.props} />
        <circle cx={X(p)} cy={Y(H)} r={5} fill="var(--link-5)" />
        <text x={X(0.5)} y={Ht - 3} fontSize={12} textAnchor="middle" fill="var(--link-1)">p = chance of heads</text>
        <text x={X(0) + 6} y={11} fontSize={12} fill="var(--link-5)">H bits</text>
      </svg>
      <div className="space-y-2 text-sm">
        <Slider label="p" value={p} min={0} max={1} step={0.01} onChange={setP} format={(v) => fmt(v)} color="var(--link-1)" />
        <p>
          <span style={{ color: "var(--link-5)" }}>H = {bitsStr(H)}</span> per flip.
        </p>
        <p className="text-muted">
          Surprise of heads: {Number.isFinite(sH) ? bitsStr(sH, 2) : "∞"} · tails: {Number.isFinite(sT) ? bitsStr(sT, 2) : "∞"}. H is the average surprise.
        </p>
      </div>
    </div>
  );
}

function Huffman({ text, setText, freqs, huff, fixed, Htext, len }: { text: string; setText: (t: string) => void; freqs: Record<string, number>; huff: ReturnType<typeof huffman>; fixed: number; Htext: number; len: number }) {
  const id = useId();
  const cL = useLink("code");
  const hL = useLink("H");
  const layout = useMemo(() => {
    const nodes: { n: HuffNode; x: number; depth: number; code: string }[] = [];
    let leaf = 0;
    let maxD = 0;
    const walk = (n: HuffNode, d: number, code: string): number => {
      maxD = Math.max(maxD, d);
      if (!n.left || !n.right) {
        const x = leaf++;
        nodes.push({ n, x, depth: d, code });
        return x;
      }
      const a = walk(n.left, d + 1, code + "0");
      const b = walk(n.right, d + 1, code + "1");
      const x = (a + b) / 2;
      nodes.push({ n, x, depth: d, code });
      return x;
    };
    if (huff.tree) walk(huff.tree, 0, "");
    return { nodes, leaves: leaf, maxD };
  }, [huff]);
  const W = Math.max(300, layout.leaves * 46);
  const H = 40 + layout.maxD * 52 + 44;
  const X = (x: number) => 23 + x * ((W - 46) / Math.max(1, layout.leaves - 1));
  const Y = (d: number) => 22 + d * 52;
  const pos = new Map(layout.nodes.map((v) => [v.n.id, v]));
  const show = (ch: string) => (ch === " " ? "␣" : ch);
  const syms = Object.keys(freqs).sort((a, b) => freqs[b] - freqs[a] || a.localeCompare(b));
  return (
    <div>
      <label htmlFor={id} className="flex flex-wrap items-center gap-2 text-sm">
        <span>Message</span>
        <input id={id} value={text} maxLength={60} onChange={(e) => setText(e.target.value.toUpperCase())} className="min-w-0 flex-1 rounded border border-line bg-surface px-2 py-1 font-mono" />
      </label>
      <div className="mt-2 flex flex-wrap gap-2" role="group" aria-label="Example messages">
        {["ABRACADABRA", "MISSISSIPPI", "AAAAAAAB", "HELLO WORLD"].map((t) => (
          <Button key={t} pressed={text === t} onClick={() => setText(t)}>
            {t}
          </Button>
        ))}
      </div>
      {huff.tree && (
        <div className="mt-2 overflow-x-auto" tabIndex={0} role="group" aria-label="Huffman tree">
          <svg viewBox={`0 0 ${W} ${H}`} style={{ width: `${W}px`, maxWidth: "100%", minWidth: Math.min(W, 300) }} role="img" aria-label={`Huffman tree. Codes: ${syms.map((s) => `${show(s)} ${huff.codes[s]}`).join(", ")}`}>
            {layout.nodes.map(({ n }) =>
              [n.left, n.right].map((c, k) => {
                if (!c) return null;
                const a = pos.get(n.id)!;
                const b = pos.get(c.id)!;
                return (
                  <g key={`${n.id}-${k}`}>
                    <line x1={X(a.x)} y1={Y(a.depth)} x2={X(b.x)} y2={Y(b.depth)} stroke="var(--line)" strokeWidth={2} />
                    <text x={(X(a.x) + X(b.x)) / 2 + (k ? 6 : -6)} y={(Y(a.depth) + Y(b.depth)) / 2} fontSize={13} textAnchor={k ? "start" : "end"} fill="var(--link-3)">
                      {k}
                    </text>
                  </g>
                );
              }),
            )}
            {layout.nodes.map(({ n, x, depth, code }) => (
              <g key={n.id}>
                <circle cx={X(x)} cy={Y(depth)} r={14} fill="var(--surface)" stroke={n.sym !== undefined ? "var(--link-2)" : "var(--muted)"} strokeWidth={2} />
                <text x={X(x)} y={Y(depth) + 5} fontSize={13} textAnchor="middle" fill="var(--ink)">
                  {n.sym !== undefined ? show(n.sym) : n.w}
                </text>
                {n.sym !== undefined && (
                  <>
                    <text x={X(x)} y={Y(depth) + 29} fontSize={12} textAnchor="middle" fill="var(--muted)">×{n.w}</text>
                    <text x={X(x)} y={Y(depth) + 43} fontSize={13} textAnchor="middle" fontFamily="monospace" fill="var(--link-3)" {...cL.props}>{code || "0"}</text>
                  </>
                )}
              </g>
            ))}
          </svg>
        </div>
      )}
      <p className="mt-2 text-sm">
        <span style={{ color: "var(--link-3)" }}>Huffman: {fmt(huff.avg, 3)} bits/letter</span> · <span style={{ color: "var(--link-5)" }} {...hL.props}>entropy {fmt(Htext, 3)}</span> · fixed-length code: {fixed} bits/letter.{" "}
        <span className="text-muted">
          Whole message: {Math.round(huff.avg * len)} bits instead of {fixed * len}.
        </span>
      </p>
    </div>
  );
}

export const demo: EntropyBitsProps = { parts: ["guess", "coin", "huffman"] };
