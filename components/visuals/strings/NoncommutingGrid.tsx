"use client";
// @visual ssr
// @height 660
import { useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { Choice } from "../algebra2/kit";
import { MOVES, applyAffine, frob, matSub, normalOrder, thenMat, wordOnBead, type Mat, type MoveId } from "@/lib/math/strings";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { MathText } from "@/components/lesson/MathText";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type NoncommutingGridProps = {
  /** "moves" (plane moves A, B applied in both orders) or "quantum" (the quantum plane xy = q·yx, clock & shift). */
  mode?: "moves" | "quantum";
  modeToggle?: boolean;
  /** First and second move (moves mode). */
  a?: MoveId;
  b?: MoveId;
  /** Which moves the pickers offer. */
  moves?: MoveId[];
  /** Starting word in x and y (quantum mode), e.g. "yx". */
  word?: string;
  /** Order n of q = e^{2πi/n} (quantum mode, 3–8). */
  n?: number;
  title?: string;
  /**
   * on: "commute" (1 if two different moves A ≠ B commute), "differ" (1 if order matters), "size" (‖AB − BA‖, Frobenius norm),
   * "power" (quantum: k in word = q^k·x^a y^b), "length" (quantum: letters in the word).
   */
  task?: TaskSpec & { on?: "commute" | "differ" | "size" | "power" | "length" };
};

const F_SHAPE: [number, number][] = [
  [0, 0], [0.45, 0], [0.45, 0.8], [1, 0.8], [1, 1.15], [0.45, 1.15], [0.45, 1.5], [1.2, 1.5], [1.2, 1.9], [0, 1.9],
];
const S = 22; // px per unit
const lerpMat = (A: Mat, B: Mat, s: number): Mat => A.map((r, i) => r.map((v, j) => v + (B[i][j] - v) * s));
const I3: Mat = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

function MatView({ m, color, label }: { m: Mat; color: string; label: string }) {
  return (
    <div className="text-center">
      <div className="text-xs" style={{ color }}>
        {label}
      </div>
      <div className="inline-grid grid-cols-3 gap-x-2 rounded border-x-2 px-1.5 font-mono text-xs tabular-nums" style={{ borderColor: color }}>
        {m.flat().map((v, i) => (
          <span key={i}>{fmt(v)}</span>
        ))}
      </div>
    </div>
  );
}

/**
 * NoncommutingGrid — does order matter? **Moves mode:** pick move A and move B (slide → , slide ↑, turn 90°,
 * mirror, shear, grow ×2). The F is moved "A then B" (blue) and "B then A" (green); press play to watch.
 * Two slides commute, turn and grow commute, but turn and slide do not: the commutator AB − BA (3×3 affine
 * matrices) is shown. **Quantum mode:** build a word in x and y with x·y = q·y·x. Pushing every x left gives
 * q^k·x^a y^b. The ring shows x = clock (multiply bead k by q^k) and y = shift (move the bead) acting on bead 0:
 * the word and its sorted version land on the same bead with phases differing by q^k.
 * Links: "AB" (slot 1, A then B), "BA" (slot 2, B then A), "comm" (slot 5, the commutator / phase q^k).
 */
export function NoncommutingGrid({
  mode: m0 = "moves",
  modeToggle = true,
  a: a0 = "rot",
  b: b0 = "right",
  moves = ["right", "up", "rot", "flip", "shear", "scale"],
  word: w0 = "yx",
  n: n0 = 6,
  title = "Coordinates that do not commute",
  task,
}: NoncommutingGridProps) {
  const [mode, setMode] = useState(m0);
  const [a, setA] = useState<MoveId>(a0);
  const [b, setB] = useState<MoveId>(b0);
  const [s, setS] = useState(2);
  const [playing, setPlaying] = useState(false);
  const [word, setWord] = useState(w0);
  const [n, setN] = useState(n0);
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const L = { AB: useLink("AB"), BA: useLink("BA"), comm: useLink("comm") };
  useRaf(playing && mode === "moves", (dt) => {
    const ns = s + dt * 0.8;
    if (ns >= 2) {
      setS(2);
      setPlaying(false);
    } else setS(ns);
  });

  const AB = thenMat(a, b);
  const BA = thenMat(b, a);
  const C = matSub(AB, BA);
  const size = frob(C);
  const commute = size < 1e-9;
  const no = normalOrder(word);
  const value =
    task?.on === "power" ? no.power : task?.on === "length" ? word.length : task?.on === "size" ? size : task?.on === "differ" ? (commute ? 0 : 1) : commute && a !== b ? 1 : 0;
  const done = useTask(task, value);

  // animated stage: s in [0,1] first move, [1,2] second move
  const stage = (first: MoveId, second: MoveId) => {
    const ss = reduced ? 2 : s;
    if (ss <= 1) return lerpMat(I3, MOVES[first].m, ss);
    return lerpMat(MOVES[first].m, thenMat(first, second), ss - 1);
  };
  const poly = (M: Mat) => F_SHAPE.map((p) => applyAffine(M, p)).map(([x, y]) => `${(x * S).toFixed(1)},${(-y * S).toFixed(1)}`).join(" ");
  const pick = (which: "A" | "B", v: MoveId) => {
    if (which === "A") setA(v);
    else setB(v);
    const na = which === "A" ? v : a;
    const nb = which === "B" ? v : b;
    const c = frob(matSub(thenMat(na, nb), thenMat(nb, na))) < 1e-9;
    setS(0);
    setPlaying(!reduced);
    announce(`${MOVES[na].label} and ${MOVES[nb].label}: ${c ? "they commute" : "order matters"}.`);
  };

  const sorted = "x".repeat(no.a) + "y".repeat(no.b);
  const bw = wordOnBead(word, n);
  const bs = wordOnBead(sorted, n);
  const ring = (cx: number, st: { pos: number; phase: number }, label: string, color: string, link: ReturnType<typeof useLink>) => (
    <g {...link.props}>
      <circle cx={cx} cy={90} r={52} fill="none" stroke="var(--line)" />
      {Array.from({ length: n }, (_, k) => {
        const th = Math.PI / 2 - (2 * Math.PI * k) / n;
        const x = cx + 52 * Math.cos(th);
        const y = 90 - 52 * Math.sin(th);
        const on = k === st.pos;
        return (
          <g key={k}>
            <circle cx={x} cy={y} r={on ? 11 : 6} fill={on ? color : "var(--surface)"} stroke={on ? color : "var(--muted)"} strokeWidth={link.on ? 3 : 1.5} />
            <text x={cx + 70 * Math.cos(th)} y={90 - 70 * Math.sin(th) + 4} textAnchor="middle" fontSize={14} fill="var(--muted)">
              {k}
            </text>
            {on && (
              <line
                x1={x}
                y1={y}
                x2={x + 18 * Math.cos((2 * Math.PI * st.phase) / n)}
                y2={y - 18 * Math.sin((2 * Math.PI * st.phase) / n)}
                stroke="var(--ink)"
                strokeWidth={2.5}
                strokeLinecap="round"
              />
            )}
          </g>
        );
      })}
      <text x={cx} y={178} textAnchor="middle" fontSize={15} fill={color}>
        {label}
      </text>
    </g>
  );

  return (
    <Frame
      title={title}
      desc={
        mode === "moves"
          ? `A = ${MOVES[a].label}, B = ${MOVES[b].label}. ${commute ? "A then B equals B then A: they commute." : `Order matters: the commutator has size ${fmt(size)}.`}`
          : `Word ${word || "empty"} equals q to the ${no.power} times x^${no.a} y^${no.b}, with q a ${n}th root of unity.`
      }
      controls={
        <>
          {modeToggle && (
            <Choice
              label="Show"
              value={mode}
              onChange={setMode}
              options={[
                { id: "moves", label: "moves" },
                { id: "quantum", label: "quantum plane" },
              ]}
            />
          )}
          {mode === "moves" ? (
            <>
              <Choice label="A" value={a} onChange={(v) => pick("A", v)} options={moves.map((id) => ({ id, label: MOVES[id].label }))} />
              <Choice label="B" value={b} onChange={(v) => pick("B", v)} options={moves.map((id) => ({ id, label: MOVES[id].label }))} />
              {!reduced && <PlayButton playing={playing} onToggle={() => (s >= 2 && setS(0), setPlaying((p) => !p))} />}
              <Slider label="stage" value={s} min={0} max={2} step={0.01} onChange={(v) => (setS(v), setPlaying(false))} format={(v) => (v <= 1 ? "1st move" : "2nd move")} />
            </>
          ) : (
            <>
              <div role="group" aria-label="Build a word" className="flex flex-wrap items-center gap-1.5">
                <span className="mr-1 text-sm text-muted">word</span>
                {["x", "y"].map((ch) => (
                  <Button key={ch} onClick={() => word.length < 10 && (setWord(word + ch), announce(`Word ${word + ch}.`))}>
                    + {ch}
                  </Button>
                ))}
                <Button onClick={() => setWord(word.slice(0, -1))}>⌫ undo</Button>
                <Button onClick={() => setWord("")}>clear</Button>
              </div>
              <Slider label="q order n" value={n} min={3} max={8} onChange={setN} />
            </>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {mode === "moves" ? (
        <div className="grid items-center gap-3 md:grid-cols-[3fr_2fr]">
          <svg viewBox={`${-5.5 * S} ${-5.5 * S} ${11 * S} ${11 * S}`} className="mx-auto w-full max-w-sm" role="img" aria-label={`Grid: the F moved A then B and B then A; ${commute ? "the two results coincide" : "the two results differ"}`}>
            {Array.from({ length: 11 }, (_, k) => k - 5).map((k) => (
              <g key={k}>
                <line x1={k * S} y1={-5 * S} x2={k * S} y2={5 * S} stroke="var(--line)" strokeWidth={k === 0 ? 1.5 : 0.6} />
                <line x1={-5 * S} y1={k * S} x2={5 * S} y2={k * S} stroke="var(--line)" strokeWidth={k === 0 ? 1.5 : 0.6} />
              </g>
            ))}
            <polygon points={poly(I3)} fill="none" stroke="var(--muted)" strokeDasharray="3 2" />
            <polygon points={poly(stage(a, b))} fill="var(--link-1)" fillOpacity={0.3} stroke="var(--link-1)" strokeWidth={L.AB.on ? 4 : 2} {...L.AB.props} />
            <polygon points={poly(stage(b, a))} fill="var(--link-2)" fillOpacity={0.3} stroke="var(--link-2)" strokeWidth={L.BA.on ? 4 : 2} strokeDasharray={commute ? "6 4" : undefined} {...L.BA.props} />
          </svg>
          <div className="space-y-2 text-sm">
            <p>
              <span style={{ color: "var(--link-1)" }}>A then B</span> vs <span style={{ color: "var(--link-2)" }}>B then A</span>
            </p>
            <div className="flex flex-wrap items-end gap-3">
              <MatView m={AB} color="var(--link-1)" label="A then B" />
              <MatView m={BA} color="var(--link-2)" label="B then A" />
              <span {...L.comm.props}>
                <MatView m={C} color="var(--accent)" label="difference" />
              </span>
            </div>
            <p className={commute ? "text-ok" : "text-bad"} aria-live="polite">
              {commute ? "✓ same result: A and B commute" : `✗ order matters (size of difference ${fmt(size)})`}
            </p>
          </div>
        </div>
      ) : (
        <div className="space-y-2">
          <p className="text-center text-lg" aria-live="polite">
            <MathText>{`$${word || "1"} = ${no.power === 0 ? "" : `q^{${no.power}}\\,`}${no.a ? (no.a > 1 ? `x^{${no.a}}` : "x") : ""}${no.b ? (no.b > 1 ? `y^{${no.b}}` : "y") : ""}${!no.a && !no.b ? "1" : ""}$`}</MathText>
          </p>
          <svg viewBox="0 0 400 185" className="w-full" role="img" aria-label={`Ring of ${n} beads: the word and its sorted version both land on bead ${bw.pos}; their phases differ by ${(((bw.phase - bs.phase) % n) + n) % n} steps of q`}>
            {ring(100, bw, `word ${word || "1"}`, "var(--link-1)", L.AB)}
            {ring(300, bs, `sorted ${sorted || "1"}`, "var(--link-2)", L.BA)}
          </svg>
          <p className="text-center text-sm">
            <span style={{ color: "var(--accent)" }} {...L.comm.props}>
              phase difference q^{no.power} = e^(2πi·{no.power}/{n})
            </span>
            <span className="text-muted"> · x = clock, y = shift, rightmost letter acts first</span>
          </p>
        </div>
      )}
    </Frame>
  );
}

export const demo: NoncommutingGridProps = { a: "rot", b: "right" };
