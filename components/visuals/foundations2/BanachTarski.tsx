"use client";
// @visual view
// @height 640
import { useMemo, useState } from "react";
import { Frame, Button, PlayButton, useRaf } from "../shared";
import { fMul, freeReduce, piece, reducedWords, type Letter } from "@/lib/math/foundations2";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type BanachTarskiProps = {
  /** Depth of the Cayley tree drawn (3–6). */
  depth?: number;
  /** Start with both copies assembled. */
  assembled?: boolean;
  title?: string;
  /** on: "copies" (0, 1 or 2 copies rebuilt) | "length" of the word walked | "piece" (1 a, 2 a⁻¹, 3 b, 4 b⁻¹, 0 e) of the word. */
  task?: TaskSpec & { on?: "copies" | "length" | "piece" };
};

const VW = 400;
const L0 = 92;
const DIR: Record<Letter, [number, number]> = { a: [1, 0], A: [-1, 0], b: [0, -1], B: [0, 1] };
const COLOR: Record<Letter | "e", string> = { a: "var(--link-1)", A: "var(--link-2)", b: "var(--link-3)", B: "var(--link-4)", e: "var(--ink)" };
const SHOW: Record<string, string> = { a: "a", A: "a⁻¹", b: "b", B: "b⁻¹" };
const word = (w: string) => (w ? [...w].map((c) => SHOW[c]).join("") : "e");

/** Vertex positions: e at the centre, each letter a step of length L0 / 2^(k) in its direction. */
function layout(depth: number) {
  const words = reducedWords(depth);
  const pos = new Map<string, [number, number]>();
  pos.set("", [0, 0]);
  for (const w of words) {
    if (!w) continue;
    const [px, py] = pos.get(w.slice(0, -1))!;
    const d = DIR[w[w.length - 1] as Letter];
    const len = L0 / 2 ** (w.length - 1);
    pos.set(w, [px + d[0] * len, py + d[1] * len]);
  }
  return { words, pos };
}

/**
 * The paradox at the heart of Banach–Tarski, on the free group F₂ = ⟨a, b⟩. Its Cayley graph is a
 * fractal tree; every reduced word starts with a, a⁻¹, b or b⁻¹, giving four pieces S(a), S(a⁻¹),
 * S(b), S(b⁻¹) (plus e). Left-multiplying by a slides S(a⁻¹) onto everything except S(a), so
 * S(a) ∪ a·S(a⁻¹) is all of F₂ — and likewise S(b) ∪ b·S(b⁻¹). Two pieces make one copy, the other
 * two make a second copy. Press play to watch the slides; walk a word with the letter buttons.
 * Links: "Sa" (slot 1), "SA" (slot 2), "Sb" (slot 3), "SB" (slot 4), "e" (ink).
 */
export function BanachTarski({ depth: d0 = 5, assembled = false, title, task }: BanachTarskiProps) {
  const depth = Math.max(3, Math.min(6, d0));
  const { words, pos } = useMemo(() => layout(depth), [depth]);
  const [t1, setT1] = useState(assembled ? 1 : 0);
  const [t2, setT2] = useState(assembled ? 1 : 0);
  const [playing, setPlaying] = useState(false);
  const [w, setW] = useState("");
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const Ls = { a: useLink("Sa"), A: useLink("SA"), b: useLink("Sb"), B: useLink("SB") } as Record<Letter, ReturnType<typeof useLink>>;
  const Le = useLink("e");

  useRaf(playing, (dt) => {
    if (t1 < 1) setT1(Math.min(1, t1 + dt / 1.8));
    else if (t2 < 1) setT2(Math.min(1, t2 + dt / 1.8));
    else setPlaying(false);
  });
  const T1 = reduced && playing ? 1 : t1;
  const T2 = reduced && playing ? 1 : t2;
  const copies = (t1 >= 1 ? 1 : 0) + (t2 >= 1 ? 1 : 0);
  const pieceIdx = { e: 0, a: 1, A: 2, b: 3, B: 4 }[piece(w)];
  const value = task?.on === "length" ? w.length : task?.on === "piece" ? pieceIdx : copies;
  const done = useTask(task, value);

  // draw one panel: the edges of the given pieces, with an optional affine slide p ↦ (1+t)p + t·c on one piece
  const panel = (cx: number, cy: number, S: number, pieces: (Letter | "e")[], slide?: { piece: Letter; t: number; c: [number, number] }, k = 0) => (
    <g key={k}>
      {words.map((u) => {
        if (!u) return null;
        const pc = piece(u) as Letter;
        if (!pieces.includes(pc)) return null;
        let [x1, y1] = pos.get(u.slice(0, -1))!;
        let [x2, y2] = pos.get(u)!;
        let sw = (S * 5) / 2 ** ((u.length - 1) * 0.55);
        if (slide && slide.piece === pc) {
          const f = 1 + slide.t;
          [x1, y1] = [f * x1 + slide.t * slide.c[0], f * y1 + slide.t * slide.c[1]];
          [x2, y2] = [f * x2 + slide.t * slide.c[0], f * y2 + slide.t * slide.c[1]];
          sw *= f;
        }
        const on = Ls[pc].on;
        const inPath = w.startsWith(u) && !slide && pieces.length === 5;
        return (
          <line
            key={u}
            x1={cx + x1 * S}
            y1={cy + y1 * S}
            x2={cx + x2 * S}
            y2={cy + y2 * S}
            stroke={inPath ? "var(--accent)" : COLOR[pc]}
            strokeWidth={(inPath ? 4 : sw) * (on ? 1.8 : 1)}
            strokeLinecap="round"
            {...Ls[pc].props}
          />
        );
      })}
      {pieces.includes("e") && <circle cx={cx} cy={cy} r={Le.on ? 6 : 4} fill="var(--ink)" {...Le.props} />}
    </g>
  );
  const posW = pos.get(w.slice(0, depth));

  return (
    <Frame
      title={title ?? "One group becomes two"}
      desc={`Free group on a and b, split into four pieces by first letter. ${copies} of 2 copies rebuilt. Word ${word(w)} lies in piece ${piece(w) === "e" ? "e" : `S(${SHOW[piece(w)]})`}.`}
      controls={
        <>
          <PlayButton
            playing={playing}
            onToggle={() => {
              if (t1 >= 1 && t2 >= 1) {
                setT1(0);
                setT2(0);
              }
              setPlaying((p) => !p);
              announce("Slide a inverse's piece by a, and b inverse's piece by b.");
            }}
          />
          <Button onClick={() => (setT1(1), announce("Copy 1: S(a) together with a times S(a inverse) is the whole group."))}>Build copy 1</Button>
          <Button onClick={() => (setT2(1), announce("Copy 2: S(b) together with b times S(b inverse) is the whole group."))}>Build copy 2</Button>
          <Button onClick={() => (setT1(0), setT2(0), setPlaying(false))}>Reset</Button>
          <div role="group" aria-label="walk a word" className="flex flex-wrap items-center gap-1.5">
            <span className="text-sm text-muted">walk</span>
            {(["a", "A", "b", "B"] as Letter[]).map((c) => (
              <Button
                key={c}
                onClick={() => {
                  const nw = freeReduce(w + c);
                  setW(nw);
                  announce(`${word(nw)}: in ${piece(nw) === "e" ? "e" : `S(${SHOW[piece(nw)]})`}`);
                }}
              >
                <span style={{ color: COLOR[c] }}>{SHOW[c]}</span>
              </Button>
            ))}
            <Button onClick={() => setW("")}>e</Button>
          </div>
          <p className="w-full font-mono text-sm">
            word <span className="text-accent">{word(w)}</span> (length {w.length}) is in{" "}
            <span style={{ color: COLOR[piece(w)] }}>{piece(w) === "e" ? "{e}" : `S(${SHOW[piece(w)]})`}</span>
            {piece(w) === "A" && <span className="text-muted"> · a·({word(w)}) = {word(fMul("a", w))} — not in S(a)</span>}
            {piece(w) === "B" && <span className="text-muted"> · b·({word(w)}) = {word(fMul("b", w))} — not in S(b)</span>}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox={`0 0 ${VW} 404`} className="mx-auto w-full max-w-xl select-none" role="img" aria-label="Cayley tree of the free group split into pieces, and two rebuilt copies">
        <text x={200} y={18} textAnchor="middle" fontSize={15} fill="var(--muted)" className="font-mono">
          F₂ = {"{e}"} ∪ S(a) ∪ S(a⁻¹) ∪ S(b) ∪ S(b⁻¹)
        </text>
        {panel(200, 114, 0.47, ["e", "a", "A", "b", "B"], undefined, 0)}
        {posW && w.length <= depth && <circle cx={200 + posW[0] * 0.47} cy={114 + posW[1] * 0.47} r={6} fill="var(--accent)" />}
        <line x1={10} x2={390} y1={206} y2={206} stroke="var(--line)" />
        <text x={100} y={226} textAnchor="middle" fontSize={14} fill="var(--ink)" className="font-mono">
          S(a) ∪ a·S(a⁻¹)
        </text>
        <text x={300} y={226} textAnchor="middle" fontSize={14} fill="var(--ink)" className="font-mono">
          S(b) ∪ b·S(b⁻¹)
        </text>
        {panel(100, 308, 0.4, ["a", "A"], { piece: "A", t: T1, c: [2 * L0, 0] }, 1)}
        {panel(300, 308, 0.4, ["b", "B"], { piece: "B", t: T2, c: [0, -2 * L0] }, 2)}
        <text x={100} y={400} textAnchor="middle" fontSize={13} fill={t1 >= 1 ? "var(--ok)" : "var(--muted)"} className="font-mono">
          {t1 >= 1 ? "= F₂ ✓" : t1 > 0 ? "sliding…" : "press play"}
        </text>
        <text x={300} y={400} textAnchor="middle" fontSize={13} fill={t2 >= 1 ? "var(--ok)" : "var(--muted)"} className="font-mono">
          {t2 >= 1 ? "= F₂ ✓" : t2 > 0 ? "sliding…" : "waiting"}
        </text>
      </svg>
    </Frame>
  );
}

export const demo: BanachTarskiProps = { depth: 5 };
