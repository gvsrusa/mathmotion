"use client";
// @visual ssr
// @height 600
import { useMemo, useState } from "react";
import { Button, Frame, Slider } from "../shared";
import { binomialTex, nCk, pascalRowsMod } from "@/lib/math/discrete";
import { tex } from "@/components/lesson/MathText";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type PascalPathsProps = {
  /** "paths": walk down the lattice and count routes; "mod": colour by remainder (Sierpiński); "binomial": rows as (a+b)ⁿ coefficients */
  mode?: "paths" | "mod" | "binomial";
  /** rows drawn (paths/binomial 3–12, mod 4–64) */
  rows?: number;
  /** modulus for "mod" mode (2–7) */
  modulus?: number;
  /** show the rows / modulus sliders */
  sliders?: boolean;
  title?: string;
  /** on: "value" = number in the selected cell, "row" = selected row (or rows slider), "steps" = steps walked */
  task?: TaskSpec & { on?: "value" | "row" | "steps" };
};

/**
 * Pascal's triangle three ways. "paths": each number counts the routes from the top that only go
 * down-left or down-right; walk one route with the ↙ ↘ buttons, or tap a cell to light up every
 * edge any of its routes can use — the cell's number is the sum of the two above it because every
 * route arrives from one of them. "mod": colour each number by its remainder mod m and the odd
 * numbers draw Sierpiński's triangle. "binomial": row n gives the coefficients of (a+b)ⁿ.
 * Props: mode, rows, modulus, sliders, task { on: "value" | "row" | "steps" }.
 * Links: "left" (1, ↙ steps), "right" (2, ↘ steps), "cell" (5, the chosen number), "row" (3).
 */
export function PascalPaths({ mode = "paths", rows: r0 = 7, modulus: m0 = 2, sliders = true, title, task }: PascalPathsProps) {
  const maxRows = mode === "mod" ? 64 : 12;
  const [rows, setRows] = useState(Math.max(3, Math.min(maxRows, r0)));
  const [m, setM] = useState(Math.max(2, Math.min(7, m0)));
  const [path, setPath] = useState<number[]>([]); // 0 = left, 1 = right
  const [pick, setPick] = useState<[number, number] | null>(mode === "binomial" ? [Math.min(4, rows - 1), 0] : null);
  const announce = useAnnounce();
  const L = { left: useLink("left"), right: useLink("right"), cell: useLink("cell"), row: useLink("row") };

  const end: [number, number] = [path.length, path.filter((s) => s === 1).length];
  const sel: [number, number] = pick ?? end;
  const val = nCk(sel[0], sel[1]);
  const value = task?.on === "row" ? sel[0] : task?.on === "steps" ? path.length : val;
  const done = useTask(task, value);
  const modRows = useMemo(() => (mode === "mod" ? pascalRowsMod(rows, m) : null), [mode, rows, m]);

  const W = 440;
  const dx = Math.min(40, (W - 30) / rows);
  const dy = mode === "mod" ? dx * 0.866 : Math.min(42, dx * 1.05);
  const H = 30 + rows * dy;
  const pos = (n: number, k: number) => [W / 2 + (k - n / 2) * dx, 22 + n * dy];
  const showNums = mode !== "mod" || rows <= 16;

  const step = (s: 0 | 1) => {
    if (path.length >= rows - 1) {
      announce("That's the bottom row. Press back to top to walk another route.");
      return;
    }
    const p = [...path, s];
    setPath(p);
    setPick(null);
    const n = p.length, k = p.filter((x) => x === 1).length;
    announce(`${s ? "Right" : "Left"}. Now at row ${n}, position ${k}: ${nCk(n, k)} routes lead here.`);
  };
  const choose = (n: number, k: number) => {
    setPick([n, k]);
    announce(mode === "mod" ? `Row ${n}, position ${k}: C(${n},${k}) leaves remainder ${modRows?.[n][k]} mod ${m}.` : `Row ${n}, position ${k}: ${nCk(n, k)}${mode === "paths" ? " routes" : ""}.`);
  };

  // edges usable by some route to sel: (i,j)→(i+1,j') with j ≤ sel.k, i−j ≤ sel.n − sel.k
  const onRoute = (i: number, j: number) => mode === "paths" && i <= sel[0] && j <= sel[1] && i - j <= sel[0] - sel[1];
  const pathPts = [[0, 0]];
  path.forEach((s, i) => pathPts.push([i + 1, pathPts[i][1] + s]));

  const edges: React.ReactNode[] = [];
  if (mode === "paths")
    for (let i = 0; i < rows - 1; i++)
      for (let j = 0; j <= i; j++)
        for (const s of [0, 1]) {
          const [x1, y1] = pos(i, j);
          const [x2, y2] = pos(i + 1, j + s);
          const lit = onRoute(i, j) && onRoute(i + 1, j + s);
          edges.push(<line key={`${i}-${j}-${s}`} x1={x1} y1={y1} x2={x2} y2={y2} stroke={lit ? (s ? "var(--link-2)" : "var(--link-1)") : "var(--line)"} strokeOpacity={lit ? 0.75 : 1} strokeWidth={lit ? 2.5 : 1} />);
        }

  const cells: React.ReactNode[] = [];
  for (let n = 0; n < rows; n++)
    for (let k = 0; k <= n; k++) {
      const [x, y] = pos(n, k);
      const isSel = sel[0] === n && sel[1] === k && (mode !== "mod" || pick !== null);
      const inRow = mode === "binomial" && sel[0] === n;
      const v = modRows ? modRows[n][k] : 0;
      const fill = modRows ? (v === 0 ? "var(--surface)" : m === 2 ? "var(--accent)" : `var(--link-${((v - 1) % 4) + 1})`) : isSel ? "var(--accent)" : inRow ? "color-mix(in srgb, var(--link-3) 30%, var(--surface))" : "var(--surface)";
      const r = mode === "mod" ? dx * 0.5 : Math.min(17, dx * 0.46);
      const num = nCk(n, k);
      cells.push(
        <g
          key={`${n}-${k}`}
          role="button"
          tabIndex={mode === "mod" && rows > 16 ? -1 : 0}
          aria-label={`Row ${n}, position ${k}: ${num}`}
          onClick={() => choose(n, k)}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              choose(n, k);
            }
          }}
          className="cursor-pointer outline-none [&:focus-visible>*:first-child]:stroke-[var(--ink)]"
          {...(isSel ? L.cell.props : inRow ? L.row.props : {})}
        >
          {mode === "mod" ? (
            <polygon points={`${x},${y - dy * 0.62} ${x - dx / 2},${y + dy * 0.38} ${x + dx / 2},${y + dy * 0.38}`} fill={fill} stroke={isSel ? "var(--ink)" : "var(--line)"} strokeWidth={isSel ? 2 : 0.5} />
          ) : (
            <circle cx={x} cy={y} r={r} fill={fill} stroke={isSel ? "var(--accent)" : onRoute(n, k) ? "var(--ink)" : "var(--line)"} strokeWidth={isSel && L.cell.on ? 4 : 1.5} />
          )}
          {showNums && (
            <text x={x} y={y + (mode === "mod" ? dy * 0.1 : 0) + 4} textAnchor="middle" fontSize={mode === "mod" ? Math.min(13, dx * 0.36 * (num > 99 ? 0.8 : 1)) : Math.min(15, r * 0.9) * (num > 99 ? 0.8 : 1)} className="font-mono" fill={isSel && mode !== "mod" ? "var(--surface)" : modRows && v !== 0 && m === 2 ? "var(--surface)" : "var(--ink)"} pointerEvents="none">
              {num}
            </text>
          )}
        </g>,
      );
    }

  const walk =
    mode === "paths" && path.length > 0 ? (
      <polyline points={pathPts.map(([n, k]) => pos(n, k).join(",")).join(" ")} fill="none" stroke="var(--accent)" strokeWidth={4} strokeLinecap="round" strokeLinejoin="round" opacity={0.85} pointerEvents="none" />
    ) : null;

  const tTitle = title ?? (mode === "paths" ? "Routes down Pascal's triangle" : mode === "mod" ? "Pascal's triangle mod " + m : "Rows are (a + b)ⁿ");
  const word = path.map((s) => (s ? "R" : "L")).join("");
  return (
    <Frame
      title={tTitle}
      desc={`${rows} rows. Selected row ${sel[0]}, position ${sel[1]}: ${val}.${mode === "paths" ? ` Route so far: ${word || "at the top"}.` : ""}`}
      controls={
        <>
          {mode === "paths" && (
            <>
              <span {...L.left.props}><Button onClick={() => step(0)}>↙ left</Button></span>
              <span {...L.right.props}><Button onClick={() => step(1)}>↘ right</Button></span>
              <Button onClick={() => { setPath([]); setPick(null); }}>↺ back to top</Button>
            </>
          )}
          {sliders && <Slider label="rows" value={rows} min={mode === "mod" ? 4 : 3} max={maxRows} onChange={(v) => { setRows(v); setPath([]); setPick(mode === "binomial" ? [Math.min(sel[0], v - 1), 0] : null); }} />}
          {sliders && mode === "mod" && <Slider label="mod" value={m} min={2} max={7} onChange={setM} />}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {mode === "paths" && (
        <p className="mb-1 text-center font-mono text-sm">
          {pick ? `row ${sel[0]}, position ${sel[1]}` : word ? <>route <span className="text-accent">{word}</span></> : "at the top"} → <span className="font-bold text-accent">{val}</span> route{val === 1 ? "" : "s"}
          {sel[0] > 0 && sel[1] > 0 && sel[1] < sel[0] && (
            <span className="text-muted"> = {nCk(sel[0] - 1, sel[1] - 1)} + {nCk(sel[0] - 1, sel[1])}</span>
          )}
        </p>
      )}
      <div className="overflow-x-auto" tabIndex={0} role="region" aria-label={`${tTitle}: triangle`}>
        <svg viewBox={`0 0 ${W} ${H}`} className="mx-auto w-full max-w-xl" style={{ minWidth: 300 }} role="group" aria-label="Pascal's triangle cells">
          {edges}
          {walk}
          {cells}
        </svg>
      </div>
      {mode === "mod" && (
        <p className="mt-1 text-center font-mono text-sm" aria-live="off">
          {pick ? (
            <>
              row {sel[0]}, position {sel[1]}: {Number.isSafeInteger(val) ? val : "a huge number"} → remainder <span className="font-bold text-accent">{modRows?.[sel[0]]?.[sel[1]]}</span>
              {m === 2 && <span className="text-muted"> ({modRows?.[sel[0]]?.[sel[1]] ? "odd" : "even"})</span>}
            </>
          ) : (
            <span className="text-muted">tap a cell to see its row and number</span>
          )}
        </p>
      )}
      {mode === "mod" && <p className="text-center text-xs text-muted">{m === 2 ? "orange = odd, blank = even" : `colour = remainder 1…${m - 1}, blank = divisible by ${m}`}</p>}
      {mode === "binomial" && (
        <div className="mt-1 overflow-x-auto text-center" tabIndex={0} role="region" aria-label={`${tTitle}: binomial expansion`}>
          <span dangerouslySetInnerHTML={{ __html: tex(`(a+b)^{${sel[0]}} = ${binomialTex(sel[0])}`, true) }} />
          <p className="text-xs text-muted">tap any cell to choose its row</p>
        </div>
      )}
    </Frame>
  );
}

export const demo: PascalPathsProps = { mode: "paths", rows: 7 };
