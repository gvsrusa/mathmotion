"use client";
// @visual view
// @height 720
import { useState } from "react";
import { Button, Frame, fmt, useRaf } from "../shared";
import { characterOf, characterTable, compose, decompose, groupElements, groupOrder, permMatrix, stdMatrix, type GroupElement, type GroupName, type M2 } from "@/lib/math/lie";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type RepMatricesProps = {
  title?: string;
  /** D3 (symmetries of a triangle, default), C4 (rotations of a square) or D4 (all symmetries of a square). */
  group?: GroupName;
  /** Group buttons: true = all three, false = none, or a list. */
  groups?: boolean | GroupName[];
  /** Which matrices to show: "standard" (2×2), "perm" (vertex permutation), or "both" (default). */
  show?: "standard" | "perm" | "both";
  /** Show the character table with the permutation-rep row and its decomposition (default true). */
  table?: boolean;
  /** A vector v (pink) that the matrices also act on. */
  vector?: [number, number];
  /** on: "trace" | "det" (standard matrix of the current element) | "fixed" (vertices fixed = trace of the permutation matrix) | "steps" (moves made) | "home" (1 once you are back at e after ≥ 2 moves). */
  task?: TaskSpec & { on?: "trace" | "det" | "fixed" | "steps" | "home" };
};

const VC = ["var(--link-1)", "var(--link-2)", "var(--link-3)", "var(--link-4)"];
const ap = (M: M2, v: [number, number]): [number, number] => [M[0][0] * v[0] + M[0][1] * v[1], M[1][0] * v[0] + M[1][1] * v[1]];
const lerpM = (A: M2, B: M2, t: number): M2 => [[A[0][0] + (B[0][0] - A[0][0]) * t, A[0][1] + (B[0][1] - A[0][1]) * t], [A[1][0] + (B[1][0] - A[1][0]) * t, A[1][1] + (B[1][1] - A[1][1]) * t]];
const cplx = ([re, im]: [number, number]) => (im === 0 ? fmt(re) : re === 0 ? (im === 1 ? "i" : im === -1 ? "−i" : `${fmt(im)}i`) : `${fmt(re)}${im > 0 ? "+" : "−"}${fmt(Math.abs(im))}i`);

function MatBox({ m, color, label, link }: { m: number[][]; color: string; label: string; link: ReturnType<typeof useLink> }) {
  return (
    <span className="inline-flex items-center gap-1.5 font-mono text-sm tabular-nums" {...(link.props as React.HTMLAttributes<HTMLSpanElement>)}>
      <span style={{ color }}>{label} =</span>
      <span className={`inline-grid gap-x-2 border-x-2 px-1.5 leading-tight ${link.on ? "border-accent" : "border-ink"}`} style={{ gridTemplateColumns: `repeat(${m[0].length}, auto)` }}>
        {m.flatMap((r, i) => r.map((x, j) => <span key={`${i}${j}`} className="text-right" style={{ color: x !== 0 ? color : "var(--muted)" }}>{fmt(x)}</span>))}
      </span>
    </span>
  );
}

/**
 * Symmetries as matrices. Tap a symmetry (r = turn by 360°/n, s = flip in the horizontal axis) and it
 * is applied to the polygon (numbered, coloured corners) and to a vector v; the running product is
 * shown as its 2×2 "standard" matrix and its permutation matrix (which corner goes where). The
 * character table lists traces of the irreducible representations by conjugacy class (current class
 * highlighted) and decomposes the permutation representation, e.g. for D₃: perm = trivial ⊕ standard.
 * Links: "rho" (slot 5 accent, the standard matrix), "perm" (slot 1 blue, permutation matrix),
 * "chi" (slot 3 yellow, characters / traces), "v" (slot 4 pink, the vector).
 */
export function RepMatrices({ title = "Symmetries become matrices", group = "D3", groups = false, show = "both", table = true, vector = [0.55, 0.25], task }: RepMatricesProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [g, setG] = useState<GroupName>(group);
  const els = groupElements(g);
  const [cur, setCur] = useState<GroupElement>(els[0]);
  const [prev, setPrev] = useState<GroupElement>(els[0]);
  const [anim, setAnim] = useState(1);
  const [history, setHistory] = useState<string[]>([]);
  useRaf(anim < 1, (dt) => setAnim((a) => Math.min(1, a + dt * 2.2)));
  const n = groupOrder(g);
  const rhoL = useLink("rho"), pL = useLink("perm"), cL = useLink("chi"), vL = useLink("v");

  const apply = (e: GroupElement) => {
    const next = compose(g, e, cur);
    setPrev(cur);
    setCur(next);
    setAnim(reduced ? 1 : 0);
    setHistory((h) => [...h, e.name].slice(-12));
    announce(`Applied ${e.name}. Total so far: ${next.name}, trace ${fmt(stdMatrix(g, next)[0][0] + stdMatrix(g, next)[1][1])}`);
  };
  const reset = () => { setCur(els[0]); setPrev(els[0]); setHistory([]); setAnim(1); };
  const M = stdMatrix(g, cur);
  const Mshow = lerpM(stdMatrix(g, prev), M, anim);
  const P = permMatrix(g, cur);
  const tr = M[0][0] + M[1][1], det = M[0][0] * M[1][1] - M[0][1] * M[1][0];
  const fixed = P.reduce((s, r, i) => s + r[i], 0);
  const { classes, irreps } = characterTable(g);
  const cls = classes.findIndex((c) => c.includes(cur.name));
  const permChi = characterOf(g, (e) => permMatrix(g, e));
  const mult = decompose(g, permChi);
  const stdMult = decompose(g, characterOf(g, (e) => stdMatrix(g, e)));
  const sumOf = (m: number[]) => irreps.map((ir, i) => (m[i] ? `${m[i] > 1 ? m[i] : ""}${ir.name}` : null)).filter(Boolean).join(" ⊕ ");
  const value = task?.on === "det" ? det : task?.on === "fixed" ? fixed : task?.on === "steps" ? history.length : task?.on === "home" ? (cur.name === "e" && history.length >= 2 ? 1 : 0) : tr;
  const done = useTask(task, value);

  // drawing
  const S = 95, cx = 150, cy = 130;
  const base = Array.from({ length: n }, (_, k) => [Math.cos((2 * Math.PI * k) / n), Math.sin((2 * Math.PI * k) / n)] as [number, number]);
  // corner k of the original polygon is now drawn at Mshow·base[k]
  const pts = base.map((b) => ap(Mshow, b));
  const X = (p: [number, number]) => [cx + p[0] * S, cy - p[1] * S] as const;
  const v = ap(Mshow, vector);
  const desc = `Current symmetry ${cur.name}. Standard matrix [[${fmt(M[0][0])}, ${fmt(M[0][1])}], [${fmt(M[1][0])}, ${fmt(M[1][1])}]], trace ${fmt(tr)}, ${fixed} corner${fixed === 1 ? "" : "s"} fixed.`;

  const gList: GroupName[] = groups === true ? ["D3", "C4", "D4"] : groups === false ? [] : groups;
  const gName = (x: GroupName) => (x === "D3" ? "D₃ triangle" : x === "C4" ? "C₄ turns of a square" : "D₄ square");

  return (
    <Frame
      title={title}
      desc={desc}
      controls={
        <>
          {gList.length > 1 && (
            <div className="flex flex-wrap gap-2" role="group" aria-label="Group">
              {gList.map((x) => (
                <Button key={x} pressed={x === g} onClick={() => { setG(x); const e0 = groupElements(x)[0]; setCur(e0); setPrev(e0); setHistory([]); }}>{gName(x)}</Button>
              ))}
            </div>
          )}
          <div className="flex flex-wrap gap-2" role="group" aria-label="Apply a symmetry">
            {els.map((e) => (
              <Button key={e.name} onClick={() => apply(e)}>{e.name === "e" ? "e (do nothing)" : e.name}</Button>
            ))}
            <Button onClick={reset}>↺ reset</Button>
          </div>
          <p className="w-full font-mono text-sm text-muted" aria-live="polite">
            moves: {history.length ? history.join(" then ") : "none"} → total <span style={{ color: "var(--accent)" }}>{cur.name}</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="grid items-center gap-3 md:grid-cols-[1fr_1fr]">
        <svg viewBox="0 0 300 260" className="mx-auto block w-full max-w-sm" role="img" aria-label={desc}>
          <line x1={20} x2={280} y1={cy} y2={cy} stroke="var(--line)" strokeDasharray={g === "C4" ? "none" : "5 4"} />
          <line y1={20} y2={240} x1={cx} x2={cx} stroke="var(--line)" />
          {g !== "C4" && <text x={20} y={252} fontSize={11} fill="var(--muted)" className="font-mono">s = flip across the dashed line</text>}
          <polygon points={base.map((b) => X(b).join(",")).join(" ")} fill="none" stroke="var(--muted)" strokeDasharray="3 4" strokeOpacity={0.6} />
          <polygon points={pts.map((p) => X(p).join(",")).join(" ")} fill="var(--accent)" fillOpacity={0.12} stroke="var(--ink)" strokeWidth={2} />
          {pts.map((p, k) => (
            <g key={k}>
              <circle cx={X(p)[0]} cy={X(p)[1]} r={12} fill={VC[k]} />
              <text x={X(p)[0]} y={X(p)[1] + 4.5} textAnchor="middle" fontSize={13} fontWeight={700} fill="var(--surface)" className="font-mono">{k + 1}</text>
            </g>
          ))}
          <g {...(vL.props as React.SVGProps<SVGGElement>)} data-link-el="v">
            <line x1={cx} y1={cy} x2={X(v)[0]} y2={X(v)[1]} stroke="var(--link-4)" strokeWidth={vL.on ? 5 : 3} strokeLinecap="round" />
            <circle cx={X(v)[0]} cy={X(v)[1]} r={4.5} fill="var(--link-4)" />
            <text x={X(v)[0] + 8} y={X(v)[1] - 6} fontSize={13} fill="var(--link-4)" className="font-mono" stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">v</text>
          </g>
        </svg>
        <div className="flex flex-col items-start gap-3">
          {show !== "perm" && <MatBox m={M} color="var(--accent)" label={`ρ(${cur.name})`} link={rhoL} />}
          {show !== "standard" && <MatBox m={P} color="var(--link-1)" label={`P(${cur.name})`} link={pL} />}
          <p className="font-mono text-sm" {...(cL.props as React.HTMLAttributes<HTMLParagraphElement>)}>
            <span style={{ color: "var(--link-3)" }}>χ = trace: {fmt(tr)}</span>
            <span className="text-muted"> (standard) · {fixed} (perm = corners fixed) · det {fmt(det)}</span>
          </p>
        </div>
      </div>
      {table && (
        <div className="mt-3 overflow-x-auto" tabIndex={0} role="region" aria-label="Character table">
          <table className="w-full min-w-[20rem] border-collapse text-center font-mono text-sm">
            <thead>
              <tr>
                <th className="border-b border-line p-1 text-left text-muted">class →</th>
                {classes.map((c, i) => (
                  <th key={i} className={`border-b border-line p-1 ${i === cls ? "text-accent" : ""}`}>{`{${c.join(", ")}}`}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {irreps.map((ir) => (
                <tr key={ir.name}>
                  <th className="p-1 text-left font-normal" style={{ color: "var(--link-3)" }}>{ir.name}</th>
                  {ir.chi.map((x, i) => (
                    <td key={i} className={`p-1 ${i === cls ? "bg-[color-mix(in_oklab,var(--accent)_18%,transparent)]" : ""}`}>{cplx(x)}</td>
                  ))}
                </tr>
              ))}
              <tr className="border-t border-line">
                <th className="p-1 text-left font-normal" style={{ color: "var(--link-1)" }}>perm</th>
                {classes.map((c, i) => {
                  const e = els.findIndex((x) => x.name === c[0]);
                  return <td key={i} className={`p-1 ${i === cls ? "bg-[color-mix(in_oklab,var(--accent)_18%,transparent)]" : ""}`}>{permChi[e]}</td>;
                })}
              </tr>
            </tbody>
          </table>
          <p className="mt-1 text-sm text-muted">
            perm = {sumOf(mult)} · 2×2 picture = {sumOf(stdMult)}
          </p>
        </div>
      )}
    </Frame>
  );
}

export const demo: RepMatricesProps = { group: "D3", groups: true };
