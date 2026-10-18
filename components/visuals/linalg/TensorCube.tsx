"use client";
// @visual view
// @height 640
import { useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { outer3 } from "@/lib/math/linalg";
import { useLink } from "@/components/lesson/LessonContext";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";

export type TensorCubeProps = {
  title?: string;
  /** Starting order (number of indices) 0–3 (default 3). */
  order?: number;
  /** Rank-1 factors: T[i][j][k] = u_i · v_j · w_k (each of length n, default n = 3). */
  u?: number[];
  v?: number[];
  w?: number[];
  /** Let the learner change the order (default true). */
  orderButtons?: boolean;
  /** Let the learner edit u, v, w entries (default true). */
  editable?: boolean;
  /** Selected cell [i, j, k], 1-based (default [1, 1, 1]). */
  cell?: [number, number, number];
  /** on: order | count (number of entries nᵒʳᵈᵉʳ) | entry (value of the selected cell) | factors (numbers needed for the rank-1 recipe: n·order). */
  task?: TaskSpec & { on: "order" | "count" | "entry" | "factors" };
};

const S = 44; // cell size
const D = 0.5; // depth shear (cabinet projection)
const mix = (c: string, pct: number) => `color-mix(in srgb, ${c} ${pct}%, var(--surface))`;

/**
 * Tensors as multi-index arrays: order 0 = one number, 1 = a column, 2 = a grid (matrix),
 * 3 = a cube of numbers T[i][j][k]. Built as the rank-1 outer product u ⊗ v ⊗ w (u link "u",
 * slot 1 blue; v link "v", slot 2 green; w link "w", slot 3 yellow): every cell is u_i·v_j·w_k. Cell
 * colour: accent = positive, blue = negative, strength = size (link "T", slot 5). The selected
 * slice k is shown flat on the right; i, j, k sliders select a cell and spell out its product.
 */
export function TensorCube({
  title = "Tensors: boxes of numbers with several indices",
  order: o0 = 3,
  u: u0 = [1, 2, -1],
  v: v0 = [2, 1, 1],
  w: w0 = [1, -1, 2],
  orderButtons = true,
  editable = true,
  cell = [1, 1, 1],
  task,
}: TensorCubeProps) {
  const n = u0.length;
  const [order, setOrder] = useState(Math.max(0, Math.min(3, o0)));
  const [u, setU] = useState(u0);
  const [v, setV] = useState(v0.slice(0, n));
  const [w, setW] = useState(w0.slice(0, n));
  const [sel, setSel] = useState<[number, number, number]>([cell[0] - 1, cell[1] - 1, cell[2] - 1]);
  const lT = useLink("T");
  const lu = useLink("u");
  const lv = useLink("v");
  const lw = useLink("w");
  // pad the unused factors with a single 1 so lower orders reuse the same code
  const U = order >= 1 ? u : [1];
  const V = order >= 2 ? v : [1];
  const W = order >= 3 ? w : [1];
  const T = outer3(U, V, W);
  const ni = U.length;
  const nj = V.length;
  const nk = W.length;
  const si = Math.min(sel[0], ni - 1);
  const sj = Math.min(sel[1], nj - 1);
  const sk = Math.min(sel[2], nk - 1);
  const max = Math.max(1e-9, ...T.flat(2).map(Math.abs));
  const entry = T[si][sj][sk];
  const count = n ** order;
  const value = !task ? NaN : { order, count, entry, factors: n * order }[task.on];
  const done = useTask(task, value);

  const ox = 30 + (3 - nj) * S * 0.5;
  const oy = 30 + nk * S * D + (3 - ni) * S * 0.3;
  const P = (i: number, j: number, k: number): [number, number] => [ox + j * S + k * S * D, oy + i * S - k * S * D];
  const fill = (x: number, face: number) => mix(x >= 0 ? "var(--accent)" : "var(--link-1)", Math.round((15 + 70 * (Math.abs(x) / max)) * face));
  const cells: { i: number; j: number; k: number }[] = [];
  for (let k = nk - 1; k >= 0; k--) for (let i = ni - 1; i >= 0; i--) for (let j = 0; j < nj; j++) cells.push({ i, j, k });
  const idx = ["i", "j", "k"].slice(0, order);
  const factorRow = (name: string, arr: number[], set: (a: number[]) => void, color: string, link: ReturnType<typeof useLink>) => (
    <div className="flex items-center gap-1.5" {...(link.props as React.HTMLAttributes<HTMLDivElement>)}>
      <span className="w-5 font-mono" style={{ color }}>
        {name}
      </span>
      {arr.map((x, i) => (
        <input
          key={i}
          type="number"
          min={-3}
          max={3}
          step={1}
          value={x}
          aria-label={`${name} entry ${i + 1}`}
          onChange={(e) => {
            const val = Math.max(-3, Math.min(3, Math.round(Number(e.target.value) || 0)));
            set(arr.map((y, j) => (j === i ? val : y)));
          }}
          className="w-12 rounded-md border border-line bg-surface px-1 py-0.5 text-right font-mono tabular-nums"
          style={{ color }}
        />
      ))}
    </div>
  );
  const desc =
    order === 0 ? `Order 0: a single number, ${fmt(entry)}.` : `Order ${order}: ${count} numbers indexed by ${idx.join(", ")}. Selected entry ${fmt(entry)}.`;

  return (
    <Frame
      title={title}
      desc={desc}
      controls={
        <>
          {orderButtons && (
            <div className="flex w-full flex-wrap gap-2" role="group" aria-label="Order">
              {[0, 1, 2, 3].map((r) => (
                <Button key={r} pressed={order === r} onClick={() => setOrder(r)}>
                  {["order 0 · scalar", "order 1 · vector", "order 2 · matrix", "order 3 · cube"][r]}
                </Button>
              ))}
            </div>
          )}
          {editable && order >= 1 && (
            <div className="flex w-full flex-wrap gap-x-5 gap-y-2 text-sm">
              {factorRow("u", u, setU, "var(--link-1)", lu)}
              {order >= 2 && factorRow("v", v, setV, "var(--link-2)", lv)}
              {order >= 3 && factorRow("w", w, setW, "var(--link-3)", lw)}
            </div>
          )}
          {order >= 1 && (
            <div className="grid w-full grid-cols-1 gap-x-6 gap-y-2 sm:grid-cols-3">
              <Slider label="i" value={si + 1} min={1} max={ni} onChange={(x) => setSel([x - 1, sel[1], sel[2]])} />
              {order >= 2 && <Slider label="j" value={sj + 1} min={1} max={nj} onChange={(x) => setSel([sel[0], x - 1, sel[2]])} />}
              {order >= 3 && <Slider label="k" value={sk + 1} min={1} max={nk} onChange={(x) => setSel([sel[0], sel[1], x - 1])} />}
            </div>
          )}
          <div className="w-full space-y-1 font-mono text-sm tabular-nums" aria-live="polite">
            <p>
              {order === 0 ? (
                <>T = {fmt(entry)} (just a number)</>
              ) : (
                <>
                  T[
                  {[si, sj, sk]
                    .slice(0, order)
                    .map((x) => x + 1)
                    .join("][")}
                  ] = <span style={{ color: "var(--link-1)" }}>{fmt(U[si])}</span>
                  {order >= 2 && (
                    <>
                      {" "}
                      × <span style={{ color: "var(--link-2)" }}>{fmt(V[sj])}</span>
                    </>
                  )}
                  {order >= 3 && (
                    <>
                      {" "}
                      × <span style={{ color: "var(--link-3)" }}>{fmt(W[sk])}</span>
                    </>
                  )}{" "}
                  = <b style={{ color: "var(--accent)" }}>{fmt(entry)}</b>
                </>
              )}
            </p>
            <p className="text-muted">
              {n}
              <sup>{order}</sup> = {count} number{count === 1 ? "" : "s"}
              {order >= 2 ? `, but this rank-1 tensor needs only ${n} × ${order} = ${n * order} to describe` : ""}
            </p>
          </div>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="flex flex-wrap items-center justify-center gap-4">
        <svg viewBox="0 0 330 300" className="block w-full max-w-[400px]" role="img" aria-label={desc} {...(lT.props as React.SVGProps<SVGSVGElement>)}>
          {cells.map(({ i, j, k }) => {
            const x = T[i][j][k];
            const [px, py] = P(i, j, k);
            const isSel = i === si && j === sj && k === sk;
            const inSlice = order < 3 || k === sk;
            const dz = S * D;
            return (
              <g key={`${i}${j}${k}`} opacity={inSlice ? 1 : 0.45} onClick={() => setSel([i, j, k])} className="cursor-pointer">
                {order >= 3 && (
                  <>
                    <polygon
                      points={`${px + S},${py} ${px + S + dz},${py - dz} ${px + S + dz},${py + S - dz} ${px + S},${py + S}`}
                      fill={fill(x, 0.7)}
                      stroke="var(--line)"
                    />
                    <polygon points={`${px},${py} ${px + dz},${py - dz} ${px + S + dz},${py - dz} ${px + S},${py}`} fill={fill(x, 1.15)} stroke="var(--line)" />
                  </>
                )}
                <rect
                  x={px}
                  y={py}
                  width={S}
                  height={S}
                  fill={fill(x, 1)}
                  stroke={isSel ? "var(--ink)" : "var(--line)"}
                  strokeWidth={isSel ? 3 : lT.on ? 2 : 1}
                />
                {inSlice && (
                  <text x={px + S / 2} y={py + S / 2 + 5} textAnchor="middle" fontSize={14} fill="var(--ink)" className="font-mono">
                    {fmt(x, 1)}
                  </text>
                )}
              </g>
            );
          })}
          {/* index arrows */}
          {order >= 1 && (
            <text x={P(0, 0, 0)[0] - 16} y={P(0, 0, 0)[1] + (ni * S) / 2} fontSize={13} fill="var(--link-1)" className="font-mono" textAnchor="middle">
              i↓
            </text>
          )}
          {order >= 2 && (
            <text
              x={P(ni - 1, 0, 0)[0] + (nj * S) / 2}
              y={P(ni - 1, 0, 0)[1] + S + 18}
              fontSize={13}
              fill="var(--link-2)"
              className="font-mono"
              textAnchor="middle"
            >
              j →
            </text>
          )}
          {order >= 3 && (
            <text x={P(ni - 1, nj - 1, nk - 1)[0] + S + 12} y={P(ni - 1, nj - 1, nk - 1)[1] + S + 4} fontSize={13} fill="var(--link-3)" className="font-mono">
              k ↗
            </text>
          )}
        </svg>
        {/* right panel: the selected slice laid flat */}
        <svg viewBox="-4 -26 160 150" className="block w-full max-w-[240px]" aria-hidden>
          <g>
            <text x={0} y={-12} fontSize={12} fill="var(--muted)" className="font-mono">
              {order === 3 ? `slice k = ${sk + 1}: a matrix` : order === 2 ? "the matrix u vᵀ" : order === 1 ? "the vector u" : "the scalar"}
            </text>
            {T.map((row, i) =>
              row.map((cellv, j) => {
                const x = cellv[sk];
                return (
                  <g key={`f${i}${j}`}>
                    <rect
                      x={j * 50}
                      y={i * 40}
                      width={48}
                      height={38}
                      rx={4}
                      fill={fill(x, 1)}
                      stroke={i === si && j === sj ? "var(--ink)" : "var(--line)"}
                      strokeWidth={i === si && j === sj ? 2.5 : 1}
                    />
                    <text x={j * 50 + 24} y={i * 40 + 24} textAnchor="middle" fontSize={14} fill="var(--ink)" className="font-mono">
                      {fmt(x, 1)}
                    </text>
                  </g>
                );
              }),
            )}
          </g>
        </svg>
      </div>
    </Frame>
  );
}

export const demo: TensorCubeProps = {};
