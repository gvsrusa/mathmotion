"use client";
// @visual ssr
// @height 640
import { useMemo, useRef, useState } from "react";
import { Button, Frame, useRaf } from "../shared";
import { Check, Choice, OpTable } from "./kit";
import {
  checkGroupAxioms,
  dihedralCompose,
  dihedralElements,
  dihedralIndex,
  dihedralMatrix,
  dihedralName,
  dihedralOrder,
  dihedralSubgroup,
  type DihedralEl,
} from "@/lib/math/groups";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type SymmetryGroupProps = {
  /** Number of corners: 3 (triangle), 4 (square) or 6 (hexagon). */
  n?: 3 | 4 | 6;
  /** Show the shape switch. */
  shapes?: boolean;
  /** "dihedral" = rotations and flips (Dₙ), "cyclic" = rotations only (Cₙ). */
  group?: "dihedral" | "cyclic";
  /** Show the Dₙ / Cₙ switch. */
  groupToggle?: boolean;
  /** Show the Cayley table (default true). */
  table?: boolean;
  /** Start with the whole table filled in. */
  filled?: boolean;
  /** Show the subgroup highlighter. */
  subgroups?: boolean;
  title?: string;
  /**
   * on: "filled" (Cayley-table cells discovered), "visited" (distinct positions reached),
   * "order" (order of the current position), "subgroup" (size of the highlighted subgroup).
   */
  task?: TaskSpec & { on?: "filled" | "visited" | "order" | "subgroup" };
};

type M2 = [number, number, number, number];
const ap = (A: M2, p: [number, number]): [number, number] => [A[0] * p[0] + A[1] * p[1], A[2] * p[0] + A[3] * p[1]];

/** Partial motion at time t ∈ [0, 1]: a rotation turns by t·θ; a reflection "flips over" its axis like a card. */
function partial(move: DihedralEl, n: number, t: number): (p: [number, number]) => [number, number] {
  if (!move.f) {
    const k = move.k > n / 2 ? move.k - n : move.k;
    const th = (2 * Math.PI * k * t) / n;
    return ([x, y]) => [x * Math.cos(th) - y * Math.sin(th), x * Math.sin(th) + y * Math.cos(th)];
  }
  const al = Math.PI / 2 + (Math.PI * move.k) / n; // axis of the reflection rᵏs
  const a: [number, number] = [Math.cos(al), Math.sin(al)];
  const c = Math.cos(Math.PI * t);
  return ([x, y]) => {
    const d = x * a[0] + y * a[1];
    return [d * a[0] + c * (x - d * a[0]), d * a[1] + c * (y - d * a[1])];
  };
}

const vert = (i: number, n: number, R = 1): [number, number] => [R * Math.cos(Math.PI / 2 + (2 * Math.PI * i) / n), R * Math.sin(Math.PI / 2 + (2 * Math.PI * i) / n)];

/**
 * SymmetryGroup — the symmetries of a regular triangle / square / hexagon with numbered corners.
 * Press a move (e, r, r², …, s, rs, …) and the shape turns or flips; the move is composed with the
 * current position (new = move ∘ old) and that product is written into the live Cayley table
 * (row = move done second, column = position before). Highlight a subgroup (⟨r⟩, ⟨s⟩, ⟨r², s⟩ …) and
 * switch between the cyclic group Cₙ and the dihedral group Dₙ; an axiom panel checks the table.
 * Links: "r" (slot 1, rotations), "s" (slot 4, reflections / mirror axis), "e" (slot 5, identity).
 */
export function SymmetryGroup({
  n: n0 = 4,
  shapes = true,
  group: g0 = "dihedral",
  groupToggle = true,
  table = true,
  filled = false,
  subgroups = true,
  title = "Symmetries of a shape",
  task,
}: SymmetryGroupProps) {
  const [n, setN] = useState<3 | 4 | 6>(n0);
  const [grp, setGrp] = useState(g0);
  const cyclic = grp === "cyclic";
  const els = useMemo(() => dihedralElements(n, cyclic), [n, cyclic]);
  const N = els.length;
  const [pos, setPos] = useState<DihedralEl>({ k: 0, f: 0 });
  const [found, setFound] = useState<Set<string>>(() => new Set(filled ? els.flatMap((_, i) => els.map((__, j) => `${i},${j}`)) : []));
  const [visited, setVisited] = useState<Set<number>>(() => new Set([0]));
  const [last, setLast] = useState<[number, number] | null>(null);
  const [sub, setSub] = useState<string>("none");
  const [anim, setAnim] = useState<{ from: DihedralEl; move: DihedralEl; t: number } | null>(null);
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const L = { r: useLink("r"), s: useLink("s"), e: useLink("e") };
  const svgRef = useRef<SVGSVGElement>(null);

  useRaf(!!anim, (dt) => setAnim((a) => (a ? (a.t + dt * 2.2 >= 1 ? null : { ...a, t: a.t + dt * 2.2 }) : a)));

  const reset = (nn = n, c = cyclic) => {
    setPos({ k: 0, f: 0 });
    setVisited(new Set([0]));
    setLast(null);
    setAnim(null);
    setSub("none");
    const E = dihedralElements(nn, c);
    setFound(new Set(filled ? E.flatMap((_, i) => E.map((__, j) => `${i},${j}`)) : []));
  };

  const doMove = (m: DihedralEl) => {
    const next = dihedralCompose(m, pos, n);
    const i = dihedralIndex(m, n);
    const j = dihedralIndex(pos, n);
    setFound((f) => new Set(f).add(`${i},${j}`));
    setVisited((v) => new Set(v).add(dihedralIndex(next, n)));
    setLast([i, j]);
    if (!reduced) setAnim({ from: pos, move: m, t: 0 });
    setPos(next);
    announce(`${dihedralName(m)} ∘ ${dihedralName(pos)} = ${dihedralName(next)}. Corner 1 is now at position p${next.k + 1}.`);
  };

  // subgroup options
  const subOptions = useMemo(() => {
    const opts: { id: string; label: string; gens: DihedralEl[] }[] = [{ id: "none", label: "none", gens: [] }];
    for (let d = 1; d < n; d++) if (n % d === 0) opts.push({ id: `r${d}`, label: `⟨${dihedralName({ k: d, f: 0 })}⟩`, gens: [{ k: d, f: 0 }] });
    if (!cyclic) {
      opts.push({ id: "s", label: "⟨s⟩", gens: [{ k: 0, f: 1 }] });
      for (let d = 2; d < n; d++)
        if (n % d === 0)
          opts.push({
            id: `r${d}s`,
            label: `⟨${dihedralName({ k: d, f: 0 })}, s⟩`,
            gens: [
              { k: d, f: 0 },
              { k: 0, f: 1 },
            ],
          });
    }
    return opts;
  }, [n, cyclic]);
  const H = useMemo(() => {
    const o = subOptions.find((s) => s.id === sub);
    return o && o.gens.length ? dihedralSubgroup(o.gens, n) : null;
  }, [sub, subOptions, n]);
  const inH = (el: DihedralEl) => !H || H.has(dihedralIndex(el, n));

  // table
  const values = els.map((a, i) => els.map((b, j) => (found.has(`${i},${j}`) ? dihedralIndex(dihedralCompose(a, b, n), n) : null)));
  const nameOf = (idx: number) => dihedralName(idx >= n ? { k: idx - n, f: 1 } : { k: idx, f: 0 });
  const full = found.size === N * N;
  const ax = useMemo(
    () =>
      full
        ? checkGroupAxioms(
            els.map((a) =>
              els.map((b) =>
                els.findIndex((x) => {
                  const c = dihedralCompose(a, b, n);
                  return x.k === c.k && x.f === c.f;
                }),
              ),
            ),
          )
        : null,
    [full, els, n],
  );
  const elColor = (idx: number) => (idx === 0 ? "var(--accent)" : idx >= n ? "var(--link-4)" : "var(--link-1)");
  const linkOn = (idx: number) => (idx === 0 && L.e.on) || (idx > 0 && idx < n && L.r.on) || (idx >= n && L.s.on);

  // drawing
  const G = dihedralMatrix(pos, n);
  const shapeMap = (p: [number, number]): [number, number] => {
    if (!anim) return ap(G, p);
    const F = dihedralMatrix(anim.from, n);
    return partial(anim.move, n, anim.t)(ap(F, p));
  };
  const S = 88;
  const toSvg = ([x, y]: [number, number]) => `${(x * S).toFixed(2)},${(-y * S).toFixed(2)}`;
  const poly = Array.from({ length: n }, (_, i) => toSvg(shapeMap(vert(i, n))));
  const flag = [
    vert(0, n, 0.82),
    vert(0, n, 0.5),
    [vert(0, n, 0.62)[0] * 0.55 + vert(1, n, 0.62)[0] * 0.45, vert(0, n, 0.62)[1] * 0.55 + vert(1, n, 0.62)[1] * 0.45] as [number, number],
  ];
  const order = dihedralOrder(pos, n);
  const value = task?.on === "visited" ? visited.size : task?.on === "order" ? order : task?.on === "subgroup" ? (H?.size ?? 0) : found.size;
  const done = useTask(task, value);
  const showAxis = (m: DihedralEl) => {
    const al = Math.PI / 2 + (Math.PI * m.k) / n;
    return [Math.cos(al) * 1.25 * S, -Math.sin(al) * 1.25 * S];
  };
  const axis = anim?.move.f ? showAxis(anim.move) : null;

  return (
    <Frame
      title={title}
      desc={`${cyclic ? "Cyclic" : "Dihedral"} group of the ${n === 3 ? "triangle" : n === 4 ? "square" : "hexagon"}, ${N} symmetries. Current position ${dihedralName(pos)} of order ${order}. ${found.size} of ${N * N} table cells found.`}
      controls={
        <>
          {shapes && (
            <Choice
              label="Shape"
              value={n}
              onChange={(v) => {
                setN(v);
                reset(v, cyclic);
              }}
              options={[
                { id: 3, label: "▲" },
                { id: 4, label: "■" },
                { id: 6, label: "⬢" },
              ]}
            />
          )}
          {groupToggle && (
            <Choice
              label="Group"
              value={grp}
              onChange={(v) => {
                setGrp(v);
                reset(n, v === "cyclic");
              }}
              options={[
                { id: "dihedral", label: `D${sub2(n)}` },
                { id: "cyclic", label: `C${sub2(n)}` },
              ]}
            />
          )}
          {table && (
            <>
              <Button onClick={() => setFound(new Set(els.flatMap((_, i) => els.map((__, j) => `${i},${j}`))))}>Fill table</Button>
              <Button onClick={() => reset()}>Reset</Button>
            </>
          )}
          {subgroups && <Choice label="Subgroup" value={sub} onChange={setSub} options={subOptions.map(({ id, label }) => ({ id, label }))} />}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className={table ? "grid items-start gap-4 md:grid-cols-[minmax(0,5fr)_minmax(0,6fr)]" : ""}>
        <div>
          <svg ref={svgRef} viewBox="-130 -125 260 250" className="mx-auto w-full max-w-xs" role="img" aria-label={`The shape in position ${dihedralName(pos)}`}>
            {/* fixed position slots */}
            {Array.from({ length: n }, (_, i) => {
              const [x, y] = vert(i, n, 1.18);
              return (
                <text key={i} x={x * S} y={-y * S} dy="0.35em" textAnchor="middle" fontSize={11} fill="var(--muted)">
                  {`p${i + 1}`}
                </text>
              );
            })}
            <polygon points={Array.from({ length: n }, (_, i) => toSvg(vert(i, n))).join(" ")} fill="none" stroke="var(--line)" strokeDasharray="4 4" />
            {axis && <line x1={axis[0]} y1={axis[1]} x2={-axis[0]} y2={-axis[1]} stroke="var(--link-4)" strokeWidth={L.s.on ? 4 : 2} strokeDasharray="6 4" {...L.s.props} />}
            <polygon points={poly.join(" ")} fill="var(--surface-2)" fillOpacity={0.9} stroke="var(--ink)" strokeWidth={2.5} strokeLinejoin="round" />
            <polygon points={flag.map((p) => toSvg(shapeMap(p))).join(" ")} fill="var(--accent)" />
            {Array.from({ length: n }, (_, i) => {
              const [x, y] = shapeMap(vert(i, n, 0.86));
              return (
                <g key={i}>
                  <circle cx={x * S} cy={-y * S} r={11} fill="var(--bg)" stroke={i === 0 ? "var(--accent)" : "var(--ink)"} strokeWidth={1.5} />
                  <text x={x * S} y={-y * S} dy="0.36em" textAnchor="middle" fontSize={13} fontWeight={700} fill="var(--ink)">
                    {i + 1}
                  </text>
                </g>
              );
            })}
          </svg>
          <p className="mt-1 text-center font-mono text-sm tabular-nums" aria-live="polite">
            position <span style={{ color: elColor(dihedralIndex(pos, n)) }}>{dihedralName(pos)}</span> · order {order}
            {pos.k === 0 && pos.f === 0 ? " (home)" : ""}
          </p>
          <div className="mt-2 flex flex-wrap justify-center gap-1.5" role="group" aria-label="Moves">
            {els.map((m, i) => {
              const lk = i === 0 ? L.e : m.f ? L.s : L.r;
              return (
                <button
                  key={i}
                  type="button"
                  onClick={() => doMove(m)}
                  {...lk.props}
                  className={`min-h-10 min-w-10 rounded-lg border px-2 font-mono text-base hover:border-accent ${inH(m) ? "" : "opacity-40"} ${linkOn(i) ? "border-accent" : "border-line"}`}
                  style={{ color: elColor(i) }}
                  aria-label={`Apply ${dihedralName(m)}: ${m.f ? `flip over axis ${m.k + 1}` : m.k ? `turn ${(360 * m.k) / n} degrees` : "do nothing"}`}
                >
                  {dihedralName(m)}
                </button>
              );
            })}
          </div>
        </div>
        {table && (
          <div>
            <OpTable
              op="∘"
              rows={els.map(dihedralName)}
              cols={els.map(dihedralName)}
              values={values}
              label={nameOf}
              ariaLabel={`Cayley table, ${found.size} of ${N * N} cells found`}
              style={(v, i, j) => ({
                fill: v === null ? undefined : elColor(v),
                opacity: v !== null && linkOn(v) ? 0.75 : undefined,
                ring: last && last[0] === i && last[1] === j ? "var(--accent)" : H && H.has(i) && H.has(j) ? "var(--ink)" : undefined,
                dim: !!H && !(H.has(i) && H.has(j)),
              })}
              rowStyle={(i) => ({ text: elColor(i) })}
              colStyle={(j) => ({ text: elColor(j) })}
            />
            <p className="mt-2 flex flex-wrap justify-center gap-x-3 gap-y-1 text-sm">
              <span className="font-mono tabular-nums text-muted">
                {found.size}/{N * N} found
              </span>
              <Check ok={full ? ax!.closure : null}>closure</Check>
              <Check ok={full ? ax!.identity === 0 : null}>identity</Check>
              <Check ok={full ? ax!.inverses : null}>inverses</Check>
              <Check ok={full ? ax!.associative : null}>associative</Check>
              {full && <span className={ax!.abelian ? "text-ok" : "text-muted"}>{ax!.abelian ? "abelian (ab = ba)" : "not abelian"}</span>}
              {H && <span className="text-ink">|H| = {H.size}</span>}
            </p>
            <p className="mt-1 text-center text-xs text-muted">row ∘ column = do the column first, then the row</p>
          </div>
        )}
      </div>
    </Frame>
  );
}

const SUBS = ["₀", "₁", "₂", "₃", "₄", "₅", "₆", "₇", "₈", "₉"];
const sub2 = (k: number) =>
  String(k)
    .split("")
    .map((d) => SUBS[Number(d)])
    .join("");

export const demo: SymmetryGroupProps = { n: 4 };
