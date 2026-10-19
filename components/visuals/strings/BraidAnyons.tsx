"use client";
// @visual ssr
// @height 720
import { useMemo, useState } from "react";
import { Button, Frame, PlayButton, useRaf } from "../shared";
import { Choice } from "../algebra2/kit";
import { braidSlots, components, jones, kauffmanBracket, nameOf, polyTex, polyText, writhe, type Braid } from "@/lib/math/strings";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { MathText } from "@/components/lesson/MathText";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type BraidAnyonsProps = {
  /** Number of particles / strands (2–4). */
  strands?: number;
  /** Starting braid word: ±i = σᵢ^{±1} (strand i passes over / under strand i+1). */
  word?: Braid;
  /** Draw the closure (strands joined bottom to top) and show the knot invariants. */
  closure?: boolean;
  /** Show the Kauffman bracket line (in A) as well as the Jones polynomial. */
  bracket?: boolean;
  /** Most crossings allowed (≤ 12). */
  maxCrossings?: number;
  title?: string;
  /**
   * on: "crossings" (letters in the word), "components" (of the closure), "writhe",
   * "trefoil" (1 if the closure's Jones polynomial is a trefoil's), "knot" (1 if the closure is one component
   * with Jones ≠ 1, i.e. provably knotted), "unknotted" (1 if ≥ 2 crossings and Jones = 1).
   */
  task?: TaskSpec & { on?: "crossings" | "components" | "writhe" | "trefoil" | "knot" | "unknotted" };
};

const PCOL = ["var(--accent)", "var(--link-1)", "var(--link-2)", "var(--link-4)"];
const PNAME = ["orange", "blue", "green", "pink"];
const SUB = ["₀", "₁", "₂", "₃", "₄"];
const SP = 60;
const HS = 34;
const X0 = 40;
const TOP = 34;
const PRESETS: { id: string; label: string; strands: number; word: Braid }[] = [
  { id: "trefoil", label: "trefoil", strands: 2, word: [1, 1, 1] },
  { id: "hopf", label: "Hopf link", strands: 2, word: [1, 1] },
  { id: "fig8", label: "figure-eight", strands: 3, word: [1, -2, 1, -2] },
  { id: "borro", label: "Borromean", strands: 3, word: [1, -2, 1, -2, 1, -2] },
  { id: "r1", label: "σ₁σ₂σ₁", strands: 3, word: [1, 2, 1] },
  { id: "r2", label: "σ₂σ₁σ₂", strands: 3, word: [2, 1, 2] },
];

const wordTex = (w: Braid) => (w.length ? w.map((g) => `\\sigma_{${Math.abs(g)}}${g < 0 ? "^{-1}" : ""}`).join("") : "e");

/**
 * BraidAnyons — braid particles by swapping neighbours. Each button σᵢ swaps particles in slots i and i+1
 * with the left one passing **over** (σᵢ⁻¹: under). The world-lines (time runs down) form a braid; press
 * play to watch the particles dance in the plane (the over-strand passes in front). Close the braid (join
 * the bottom to the top) and it becomes a knot or link: the Kauffman bracket ⟨D⟩ (state sum, d = −A² − A⁻²)
 * and the Jones polynomial V(t) = (−A³)^{−w}⟨D⟩ at A = t^{−1/4} are computed live and matched against
 * known knots. σ₁σ₂σ₁ and σ₂σ₁σ₂ give the same invariants (braid relation). Abelian anyons only see the
 * writhe w; the Jones polynomial is what non-abelian anyons compute.
 * Links: "word" (slot 1, the braid / crossings), "w" (slot 3, writhe), "bracket" (slot 2, ⟨D⟩), "V" (slot 5, Jones polynomial).
 */
export function BraidAnyons({ strands: n0 = 3, word: w0 = [1, 1, 1], closure: c0 = true, bracket = true, maxCrossings = 10, title = "Braiding particles", task }: BraidAnyonsProps) {
  const [n, setN] = useState(Math.max(2, Math.min(4, n0)));
  const [word, setWord] = useState<Braid>(w0.filter((g) => Math.abs(g) < Math.max(2, Math.min(4, n0))));
  const [closed, setClosed] = useState(c0);
  const [s, setS] = useState(w0.length);
  const [playing, setPlaying] = useState(false);
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const L = { word: useLink("word"), w: useLink("w"), bracket: useLink("bracket"), V: useLink("V") };
  const maxC = Math.min(12, maxCrossings);
  const c = word.length;
  useRaf(playing, (dt) => {
    const ns = s + dt * 1.2;
    if (ns >= c) {
      setS(c);
      setPlaying(false);
    } else setS(ns);
  });

  const inv = useMemo(() => {
    const V = jones(word, n);
    return { V, kb: kauffmanBracket(word, n), comps: components(word, n), wr: writhe(word), name: nameOf(V) };
  }, [word, n]);
  const slots = useMemo(() => braidSlots(word, n), [word, n]);
  const isOne = inv.V.size === 1 && inv.V.get(0) === 1;
  const value =
    task?.on === "crossings"
      ? c
      : task?.on === "components"
        ? inv.comps
        : task?.on === "writhe"
          ? inv.wr
          : task?.on === "knot"
            ? inv.comps === 1 && !isOne ? 1 : 0
            : task?.on === "unknotted"
              ? c >= 2 && isOne ? 1 : 0
              : inv.name?.includes("trefoil") ? 1 : 0;
  const done = useTask(task, value);

  const push = (g: number) => {
    if (c >= maxC) return;
    const nw = [...word, g];
    setWord(nw);
    setS(nw.length);
    const V = jones(nw, n);
    const nm = nameOf(V);
    announce(`σ${Math.abs(g)}${g < 0 ? " inverse" : ""}. ${nw.length} crossings. Jones polynomial ${polyText(V)}${nm ? `: ${nm}` : ""}.`);
  };
  const xs = (j: number) => X0 + j * SP;
  const yOf = (t: number) => TOP + t * HS;
  const right = xs(n - 1) + 26;
  const W = Math.max(250, right + n * 14 + 16);
  const H = yOf(Math.max(c, 1)) + 34;
  const ss = reduced ? c : Math.min(s, c);

  // particle positions in the plane at time ss (top view): over-strand passes in front (lower y)
  const parts = useMemo(() => {
    const t = Math.min(Math.floor(ss), c - 1);
    const f = c === 0 ? 0 : ss - t;
    const base = slots[Math.max(0, t)] ?? slots[0];
    const pos = base.map((_, j) => ({ x: xs(j), y: 45 }));
    if (c > 0 && t >= 0 && ss < c) {
      const g = word[t];
      const i = Math.abs(g) - 1;
      const bump = 22 * Math.sin(Math.PI * f);
      // the particle in slot i moves right; with σ (g>0) it passes over = in front
      pos[i] = { x: xs(i) + SP * f, y: 45 + (g > 0 ? bump : -bump) };
      pos[i + 1] = { x: xs(i + 1) - SP * f, y: 45 + (g > 0 ? -bump : bump) };
    }
    const at = ss >= c ? slots[c] : base;
    return at.map((p, j) => ({ p, ...pos[j] }));
  }, [ss, c, slots, word]);

  const strandsSvg: React.ReactNode[] = [];
  word.forEach((g, t) => {
    const i = Math.abs(g) - 1;
    const y0 = yOf(t);
    const y1 = yOf(t + 1);
    const ym = (y0 + y1) / 2;
    for (let j = 0; j < n; j++)
      if (j !== i && j !== i + 1) strandsSvg.push(<line key={`${t}-${j}`} x1={xs(j)} y1={y0} x2={xs(j)} y2={y1} stroke={PCOL[slots[t][j]]} strokeWidth={4} strokeLinecap="round" />);
    const leftToRight = `M ${xs(i)} ${y0} C ${xs(i)} ${ym} ${xs(i + 1)} ${ym} ${xs(i + 1)} ${y1}`;
    const rightToLeft = `M ${xs(i + 1)} ${y0} C ${xs(i + 1)} ${ym} ${xs(i)} ${ym} ${xs(i)} ${y1}`;
    const [under, over, uc, oc] = g > 0 ? [rightToLeft, leftToRight, slots[t][i + 1], slots[t][i]] : [leftToRight, rightToLeft, slots[t][i], slots[t][i + 1]];
    strandsSvg.push(
      <g key={`x${t}`} {...L.word.props}>
        <path d={under} fill="none" stroke={PCOL[uc]} strokeWidth={4} strokeLinecap="round" />
        <path d={over} fill="none" stroke="var(--surface)" strokeWidth={13} />
        <path d={over} fill="none" stroke={PCOL[oc]} strokeWidth={L.word.on ? 6 : 4} strokeLinecap="round" />
      </g>,
    );
  });
  if (c === 0) for (let j = 0; j < n; j++) strandsSvg.push(<line key={`e${j}`} x1={xs(j)} y1={yOf(0)} x2={xs(j)} y2={yOf(1)} stroke={PCOL[j]} strokeWidth={4} />);
  const yEnd = yOf(Math.max(c, 1));
  const closures = closed
    ? Array.from({ length: n }, (_, j) => {
        const k = n - 1 - j;
        const xr = right + k * 14;
        const yb = yEnd + 10 + k * 6;
        const yt = TOP - 10 - k * 6;
        return (
          <path
            key={`c${j}`}
            d={`M ${xs(j)} ${yEnd} C ${xs(j)} ${yb} ${xs(j)} ${yb} ${xs(j) + 10} ${yb} L ${xr - 8} ${yb} Q ${xr} ${yb} ${xr} ${yb - 8} L ${xr} ${yt + 8} Q ${xr} ${yt} ${xr - 8} ${yt} L ${xs(j) + 10} ${yt} C ${xs(j)} ${yt} ${xs(j)} ${yt} ${xs(j)} ${TOP}`}
            fill="none"
            stroke="var(--muted)"
            strokeWidth={2}
            strokeDasharray="5 3"
          />
        );
      })
    : null;

  return (
    <Frame
      title={title}
      desc={`${n} particles, braid word ${word.map((g) => `σ${Math.abs(g)}${g < 0 ? "⁻¹" : ""}`).join(" ") || "empty"}. Closure: ${inv.comps} component${inv.comps > 1 ? "s" : ""}, writhe ${inv.wr}, Jones polynomial ${polyText(inv.V)}${inv.name ? ` (${inv.name})` : ""}.`}
      controls={
        <>
          <div role="group" aria-label="Swap neighbouring particles" className="flex flex-wrap items-center gap-1.5">
            <span className="mr-1 text-sm text-muted">swap</span>
            {Array.from({ length: n - 1 }, (_, i) => i + 1).flatMap((i) => [
              <button key={`p${i}`} type="button" disabled={c >= maxC} onClick={() => push(i)} aria-label={`σ${SUB[i]}: slot ${i} passes over slot ${i + 1}`} className="min-h-11 min-w-11 rounded-lg border border-line px-2 py-1 font-mono text-sm hover:border-accent disabled:opacity-40">
                σ{SUB[i]}
              </button>,
              <button key={`m${i}`} type="button" disabled={c >= maxC} onClick={() => push(-i)} aria-label={`σ${SUB[i]}⁻¹: slot ${i} passes under slot ${i + 1}`} className="min-h-11 min-w-11 rounded-lg border border-line px-2 py-1 font-mono text-sm hover:border-accent disabled:opacity-40">
                σ{SUB[i]}⁻¹
              </button>,
            ])}
          </div>
          <Button onClick={() => (setWord(word.slice(0, -1)), setS(Math.max(0, c - 1)))}>⌫ undo</Button>
          <Button onClick={() => (setWord([]), setS(0))}>clear</Button>
          {!reduced && <PlayButton playing={playing} onToggle={() => (s >= c && setS(0), setPlaying((p) => !p))} />}
          <Choice
            label="particles"
            value={n}
            onChange={(v) => {
              setN(v);
              setWord(word.filter((g) => Math.abs(g) < v));
              setS(0);
            }}
            options={[2, 3, 4].map((v) => ({ id: v, label: String(v) }))}
          />
          <Choice
            label="preset"
            value={PRESETS.find((p) => p.strands === n && p.word.join() === word.join())?.id ?? ""}
            onChange={(id) => {
              const p = PRESETS.find((q) => q.id === id)!;
              setN(p.strands);
              setWord(p.word);
              setS(0);
              setPlaying(!reduced);
              announce(`${p.label}.`);
            }}
            options={PRESETS.map((p) => ({ id: p.id, label: p.label }))}
          />
          <Button onClick={() => setClosed(!closed)} pressed={closed}>
            close the braid
          </Button>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="grid items-start gap-3 md:grid-cols-[1fr_1fr]">
        <div>
          <svg viewBox={`0 0 ${W} 90`} className="mx-auto w-full max-w-xs" role="img" aria-label={`Particles seen from above: ${parts.map((q) => PNAME[q.p]).join(", ")}`}>
            <rect x={4} y={4} width={W - 8} height={82} rx={10} fill="none" stroke="var(--line)" />
            {parts.map((q) => (
              <circle key={q.p} cx={q.x} cy={q.y} r={10} fill={PCOL[q.p]} stroke="var(--ink)" strokeWidth={1} />
            ))}
            <text x={10} y={18} fontSize={9} fill="var(--muted)">
              the plane, from above
            </text>
          </svg>
          <svg viewBox={`0 0 ${W} ${H}`} className="mx-auto w-full max-w-xs" role="img" aria-label={`Braid diagram with ${c} crossings${closed ? ", closed up" : ""}`}>
            {closures}
            {strandsSvg}
            {!reduced && c > 0 && <line x1={10} x2={right} y1={yOf(ss)} y2={yOf(ss)} stroke="var(--ink)" strokeOpacity={0.35} strokeDasharray="2 3" />}
            {Array.from({ length: n }, (_, j) => (
              <circle key={j} cx={xs(j)} cy={TOP} r={6} fill={PCOL[j]} />
            ))}
            <text x={6} y={H - 6} fontSize={9} fill="var(--muted)">
              time ↓
            </text>
          </svg>
        </div>
        <div className="space-y-2 text-sm">
          <p {...L.word.props}>
            <span style={{ color: "var(--link-1)" }}>braid</span> <MathText>{`$${wordTex(word)}$`}</MathText>
          </p>
          <p>
            closure: {inv.comps} component{inv.comps > 1 ? "s" : ""} ·{" "}
            <span style={{ color: "var(--link-3)" }} className={L.w.on ? "underline" : ""} {...L.w.props}>
              writhe w = {inv.wr}
            </span>
          </p>
          {bracket && (
            <p className={L.bracket.on ? "underline" : ""} {...L.bracket.props}>
              <span style={{ color: "var(--link-2)" }}>
                <MathText>{"$\\langle D\\rangle$"}</MathText>
              </span>{" "}
              = <MathText>{`$${polyTex(inv.kb, "A", 1)}$`}</MathText>
            </p>
          )}
          <p className={`text-base ${L.V.on ? "underline" : ""}`} {...L.V.props}>
            <span style={{ color: "var(--accent)" }}>
              <MathText>{"$V(t)$"}</MathText>
            </span>{" "}
            = <MathText>{`$${polyTex(inv.V)}$`}</MathText>
          </p>
          <p className={inv.name ? "text-ok" : "text-muted"} aria-live="polite">
            {inv.name ? `Jones polynomial matches: ${inv.name}` : "not in the little table of known knots"}
          </p>
          <p className="text-xs text-muted">
            Abelian anyons pick up a phase per swap, so they only see w (total phase <MathText>{`$e^{i\\,${inv.wr}\\,\\theta}$`}</MathText>). Non-abelian anyons see the whole braid.
          </p>
        </div>
      </div>
    </Frame>
  );
}

export const demo: BraidAnyonsProps = { strands: 2, word: [1, 1, 1] };
