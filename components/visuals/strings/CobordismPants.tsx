"use client";
// @visual ssr
// @height 680
import { useMemo, useState } from "react";
import { Button, Frame, fmt } from "../shared";
import { Choice } from "../algebra2/kit";
import { PIECES, genusPieces, glue, type Piece } from "@/lib/math/strings";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type CobordismPantsProps = {
  /** Starting stack of pieces, top to bottom ("birth" | "death" | "merge" | "split" | "tube"). */
  pieces?: Piece[];
  /** Circles at the top edge (0–3). */
  start?: number;
  /** n for the algebra A = C[Z/n] (dimension of the vector space on one circle), 1–3. */
  n?: number;
  title?: string;
  /**
   * on: "Z" (the number Z(M) of a closed surface; NaN otherwise), "genus" (closed connected surfaces),
   * "chi" (Euler characteristic), "out" (circles at the bottom), "pieces".
   */
  task?: TaskSpec & { on?: "Z" | "genus" | "chi" | "out" | "pieces" };
};

const MAXC = 3;
const MAXP = 9;
const DX = 70;
const X0 = 50;
const H = 46;
const RX = 22;
const RY = 6;
const COL: Record<Piece, string> = { merge: "var(--link-1)", split: "var(--link-2)", birth: "var(--link-3)", death: "var(--link-4)", tube: "var(--muted)" };
const LINK: Record<Piece, string> = { merge: "m", split: "delta", birth: "eta", death: "eps", tube: "id" };
const PRESETS: { id: string; label: string; start: number; pieces: Piece[] }[] = [
  { id: "sphere", label: "sphere", start: 0, pieces: genusPieces(0) },
  { id: "torus", label: "torus", start: 0, pieces: genusPieces(1) },
  { id: "g2", label: "genus 2", start: 0, pieces: genusPieces(2) },
  { id: "pants", label: "pants", start: 2, pieces: ["merge"] },
];

/** Count connected components of the stacked cobordism (union–find on circles). */
function connected(pieces: Piece[], start: number) {
  let next = 0;
  const parent: number[] = [];
  const mk = () => (parent.push(next), next++);
  const find = (x: number): number => (parent[x] === x ? x : (parent[x] = find(parent[x])));
  let cur = Array.from({ length: start }, mk);
  for (const p of pieces) {
    const P = PIECES[p];
    if (cur.length < P.inn) break;
    const keep = cur.slice(0, cur.length - P.inn);
    const ins = cur.slice(cur.length - P.inn);
    if (p === "birth") cur = [...keep, mk()];
    else if (p === "death") cur = keep;
    else if (p === "tube") cur = [...keep, ins[0]];
    else if (p === "merge") {
      parent[find(ins[0])] = find(ins[1]);
      cur = [...keep, ins[0]];
    } else cur = [...keep, ins[0], ins[0]];
  }
  const roots = new Set(parent.map((_, i) => find(i)));
  return roots.size;
}

/**
 * CobordismPants — 2D cobordisms built from elementary pieces stacked top to bottom: cup (a circle is born,
 * 0→1), cap (a circle dies, 1→0), pants (two circles merge, 2→1), upside-down pants (split, 1→2), cylinder.
 * Each piece acts on the right-most circles. A 2D TQFT assigns the vector space A to a circle and a linear
 * map to each piece — here A = C[Z/n]: cup = unit η, cap = counit ε, pants = multiplication m, split =
 * comultiplication Δ. Gluing = composing matrices. A closed surface becomes a number: sphere 1, torus n = dim A,
 * genus g → nᵍ. Shows χ, genus and the matrix Z(M). Presets: sphere, torus, genus 2, pants.
 * Links: "m" (slot 1, pants), "delta" (slot 2, split), "eta" (slot 3, cup), "eps" (slot 4, cap), "Z" (slot 5, the answer).
 */
export function CobordismPants({ pieces: p0 = genusPieces(1), start: s0 = 0, n: n0 = 2, title = "Cobordism pants", task }: CobordismPantsProps) {
  const [pieces, setPieces] = useState<Piece[]>(p0);
  const [start, setStart] = useState(s0);
  const [n, setN] = useState(n0);
  const announce = useAnnounce();
  const L = { m: useLink("m"), delta: useLink("delta"), eta: useLink("eta"), eps: useLink("eps"), Z: useLink("Z") };
  const linkOf = (p: Piece) => (p === "tube" ? null : L[LINK[p] as "m" | "delta" | "eta" | "eps"]);
  const g = useMemo(() => glue(pieces, n, start), [pieces, n, start]);
  const comps = useMemo(() => connected(pieces, start), [pieces, start]);
  const kOut = g.counts[g.counts.length - 1];
  const closed = start === 0 && kOut === 0 && pieces.length > 0;
  const genus = closed && comps === 1 ? (2 - g.chi) / 2 : NaN;
  const Zval = closed ? g.Z[0][0] : NaN;
  const value = task?.on === "genus" ? genus : task?.on === "chi" ? g.chi : task?.on === "out" ? kOut : task?.on === "pieces" ? pieces.length : Zval;
  const done = useTask(task, value);

  const fits = (p: Piece) => kOut >= PIECES[p].inn && kOut - PIECES[p].inn + PIECES[p].out <= MAXC && pieces.length < MAXP;
  const add = (p: Piece) => {
    const np = [...pieces, p];
    setPieces(np);
    const r = glue(np, n, start);
    const k = r.counts[r.counts.length - 1];
    announce(`${PIECES[p].label} added: ${k} circle${k === 1 ? "" : "s"} at the bottom.${start === 0 && k === 0 ? ` Closed surface, Z = ${r.Z[0][0]}.` : ""}`);
  };
  const xOf = (j: number) => X0 + j * DX;
  const totalH = 20 + H * Math.max(1, pieces.length) + 20;
  const width = X0 + DX * (MAXC - 1) + 50;

  const layer = (p: Piece, t: number) => {
    const k = g.counts[t];
    const y0 = 20 + t * H;
    const y1 = y0 + H;
    const out: React.ReactNode[] = [];
    const P = PIECES[p];
    // untouched circles: straight tubes
    for (let j = 0; j < k - P.inn; j++)
      out.push(
        <g key={`t${j}`} stroke="var(--ink)" strokeWidth={1.8}>
          <line x1={xOf(j) - RX} y1={y0} x2={xOf(j) - RX} y2={y1} />
          <line x1={xOf(j) + RX} y1={y0} x2={xOf(j) + RX} y2={y1} />
        </g>,
      );
    const j = k - P.inn; // first affected slot
    const x = xOf(j);
    const lk = linkOf(p);
    const sw = lk?.on ? 3.5 : 1.8;
    let d = "";
    if (p === "tube") d = `M ${x - RX} ${y0} L ${x - RX} ${y1} L ${x + RX} ${y1} L ${x + RX} ${y0} Z`;
    else if (p === "birth") d = `M ${x - RX} ${y1} C ${x - RX} ${y0 + 14} ${x + RX} ${y0 + 14} ${x + RX} ${y1} Z`;
    else if (p === "death") d = `M ${x - RX} ${y0} C ${x - RX} ${y1 - 14} ${x + RX} ${y1 - 14} ${x + RX} ${y0} Z`;
    else if (p === "merge") {
      const xb = xOf(j + 1);
      d = `M ${x - RX} ${y0} C ${x - RX} ${y0 + 20} ${x - RX} ${y1 - 18} ${x - RX} ${y1} L ${x + RX} ${y1} C ${x + RX} ${y1 - 18} ${xb + RX} ${y0 + 24} ${xb + RX} ${y0} L ${xb - RX} ${y0} C ${xb - RX} ${y0 + 22} ${x + RX} ${y0 + 22} ${x + RX} ${y0} Z`;
    } else {
      const xb = xOf(j + 1);
      d = `M ${x - RX} ${y1} C ${x - RX} ${y1 - 20} ${x - RX} ${y0 + 18} ${x - RX} ${y0} L ${x + RX} ${y0} C ${x + RX} ${y0 + 18} ${xb + RX} ${y1 - 24} ${xb + RX} ${y1} L ${xb - RX} ${y1} C ${xb - RX} ${y1 - 22} ${x + RX} ${y1 - 22} ${x + RX} ${y1} Z`;
    }
    out.push(<path key="p" d={d} fill={COL[p]} fillOpacity={p === "tube" ? 0.08 : 0.22} stroke="var(--ink)" strokeWidth={sw} strokeLinejoin="round" {...(lk?.props ?? {})} />);
    return <g key={t}>{out}</g>;
  };

  const showMatrix = g.Z.length <= 9 && g.Z[0].length <= 9 && !closed;

  return (
    <Frame
      title={title}
      desc={`${pieces.length} pieces: ${pieces.map((p) => PIECES[p].label).join(", ") || "none"}. ${start} circles in, ${kOut} out. Euler characteristic ${g.chi}. ${closed ? `Closed surface${comps === 1 ? ` of genus ${genus}` : ` with ${comps} components`}: Z = ${Zval}.` : `Z is a ${g.Z.length} by ${g.Z[0].length} matrix.`}`}
      controls={
        <>
          <div role="group" aria-label="Add a piece at the bottom" className="flex flex-wrap items-center gap-1.5">
            <span className="mr-1 text-sm text-muted">add</span>
            {(Object.keys(PIECES) as Piece[]).map((p) => (
              <button
                key={p}
                type="button"
                disabled={!fits(p)}
                onClick={() => add(p)}
                className="min-h-11 rounded-lg border border-line px-2.5 py-1 text-sm hover:border-accent disabled:opacity-40"
                style={{ color: p === "tube" ? undefined : COL[p] }}
              >
                {PIECES[p].label}
              </button>
            ))}
          </div>
          <Button onClick={() => setPieces(pieces.slice(0, -1))}>⌫ undo</Button>
          <Button onClick={() => setPieces([])}>clear</Button>
          <Choice
            label="preset"
            value={PRESETS.find((q) => q.start === start && q.pieces.join() === pieces.join())?.id ?? ""}
            onChange={(id) => {
              const q = PRESETS.find((x) => x.id === id)!;
              setStart(q.start);
              setPieces(q.pieces);
              announce(`${q.label}.`);
            }}
            options={PRESETS.map((q) => ({ id: q.id, label: q.label }))}
          />
          <Choice label="top circles" value={start} onChange={(v) => (setStart(v), setPieces([]))} options={[0, 1, 2].map((v) => ({ id: v, label: String(v) }))} />
          <Choice label="dim A" value={n} onChange={setN} options={[1, 2, 3].map((v) => ({ id: v, label: String(v) }))} />
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="grid items-start gap-3 md:grid-cols-[1fr_1fr]">
        <div>
          <svg viewBox={`0 0 ${width} ${totalH}`} className="mx-auto w-full max-w-sm" role="img" aria-label={`Cobordism from ${start} to ${kOut} circles`}>
            {pieces.map((p, t) => layer(p, t))}
            {g.counts.map((k, t) =>
              Array.from({ length: k }, (_, j) => (
                <ellipse
                  key={`${t}-${j}`}
                  cx={xOf(j)}
                  cy={20 + t * H}
                  rx={RX}
                  ry={RY}
                  fill="var(--surface)"
                  fillOpacity={0.6}
                  stroke={t === 0 || t === g.counts.length - 1 ? "var(--accent)" : "var(--ink)"}
                  strokeWidth={t === 0 || t === g.counts.length - 1 ? 2.2 : 1}
                  strokeDasharray={t === 0 || t === g.counts.length - 1 ? undefined : "3 2"}
                />
              )),
            )}
            {pieces.length === 0 && (
              <text x={width / 2} y={50} textAnchor="middle" fontSize={12} fill="var(--muted)">
                add a piece
              </text>
            )}
          </svg>
        </div>
        <div className="space-y-2 text-sm">
          <p>
            circles: <span className="font-mono">{g.counts.join(" → ")}</span>
          </p>
          <p>
            Euler characteristic χ = <span className="font-mono">{g.chi}</span>
            {closed && comps === 1 && (
              <>
                {" "}
                · genus <span className="font-mono">{genus}</span>
              </>
            )}
            {closed && comps > 1 && <> · {comps} pieces</>}
          </p>
          <p {...L.Z.props} className={L.Z.on ? "underline" : ""}>
            <span style={{ color: "var(--accent)" }}>
              Z(M) : A<sup>⊗{start}</sup> → A<sup>⊗{kOut}</sup>
            </span>
            <span className="text-muted"> (dim A = {n})</span>
          </p>
          {closed ? (
            <p className="text-2xl font-semibold" style={{ color: "var(--accent)" }} aria-live="polite">
              Z = {fmt(Zval)}
            </p>
          ) : showMatrix ? (
            <div aria-label="Matrix of Z(M)" role="group">
              <div className="inline-grid gap-x-2 rounded border-x-2 border-accent px-1.5 font-mono text-xs tabular-nums" style={{ gridTemplateColumns: `repeat(${g.Z[0].length}, minmax(0, auto))` }}>
                {g.Z.flat().map((v, i) => (
                  <span key={i} className={v ? "" : "text-muted"}>
                    {fmt(v)}
                  </span>
                ))}
              </div>
            </div>
          ) : (
            <p className="text-muted">
              a {g.Z.length} × {g.Z[0].length} matrix
            </p>
          )}
          <p className="text-xs text-muted">Each piece is a matrix; stacking pieces multiplies them. Same surface, same answer, however you slice it.</p>
        </div>
      </div>
    </Frame>
  );
}

export const demo: CobordismPantsProps = { pieces: genusPieces(1), n: 2 };
