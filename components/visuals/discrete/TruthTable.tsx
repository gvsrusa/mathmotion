"use client";
// @visual ssr
// @height 560
import { useMemo, useState } from "react";
import { Button, Frame } from "../shared";
import { TokenPad, TF, parseOr } from "./kit";
import { assignments, bits, circuitClosed, evalProp, show, toCircuit, varsOf, type Circuit, type Env, type Prop } from "@/lib/math/discrete";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type TruthTableProps = {
  /** starting formula: letters p q r, ¬ ∧ ∨ → ↔ (or ~ & | -> <->) and brackets */
  formula?: string;
  /** variables always shown (default p, q; any extra letters in the formula are added) */
  vars?: string[];
  /** show the keypad so the learner can build their own formula */
  editable?: boolean;
  /** keypad tokens when `editable` (default p q r ¬ ∧ ∨ → ↔ ( )) — e.g. drop → and ↔ to enforce "only ∧, ∨, ¬" */
  keys?: string[];
  /** show the switch-circuit view (AND = series, OR = parallel, ¬ = switch that opens when pressed) */
  circuit?: boolean;
  /** show the in-between columns (sub-formulas) */
  steps?: boolean;
  /** a goal truth column, e.g. "1011" (rows in table order); shows a goal column and a match check */
  goal?: string;
  title?: string;
  /** on: "trueRows" = rows where the formula is T, "output" = current output (1/0), "match" = 1 when the column equals `goal` */
  task?: TaskSpec & { on?: "trueRows" | "output" | "match" };
};

const SLOT: Record<string, number> = { p: 1, q: 2, r: 3 };
const varColor = (v: string) => `var(--link-${SLOT[v] ?? 4})`;

/** non-variable sub-formulas, inner first, without duplicates */
function subformulas(p: Prop): Prop[] {
  const out: Prop[] = [];
  const seen = new Set<string>();
  const go = (q: Prop) => {
    if (q.k === "var" || q.k === "const") return;
    if (q.k === "not") go(q.a);
    else { go(q.a); go(q.b); }
    const s = show(q);
    if (!seen.has(s)) { seen.add(s); out.push(q); }
  };
  go(p);
  return out;
}

/* ─── circuit layout: each block has width w, height h and its wire at height ty ─── */
type Box = { w: number; h: number; ty: number };
const SW = { w: 64, h: 44 };
function measure(c: Circuit): Box {
  if (c.k === "sw" || c.k === "const") return { w: SW.w, h: SW.h, ty: SW.h / 2 };
  const ms = c.parts.map(measure);
  if (c.k === "ser") {
    const ty = Math.max(...ms.map((m) => m.ty));
    return { w: ms.reduce((s, m) => s + m.w, 0), h: ty + Math.max(...ms.map((m) => m.h - m.ty)), ty };
  }
  return { w: Math.max(...ms.map((m) => m.w)) + 24, h: ms.reduce((s, m) => s + m.h, 0), ty: ms[0].ty };
}

function drawCircuit(c: Circuit, x: number, y: number, env: Env, key: string, links: Record<string, ReturnType<typeof useLink>>): React.ReactNode[] {
  const m = measure(c);
  const wy = y + m.ty;
  if (c.k === "const") return [<line key={key} x1={x} x2={x + m.w} y1={wy} y2={wy} stroke={c.v ? "var(--ink)" : "var(--line)"} strokeDasharray={c.v ? undefined : "4 4"} strokeWidth={2} />];
  if (c.k === "sw") {
    const closed = env[c.v] !== c.neg;
    const l = links[c.v];
    const col = varColor(c.v);
    const sw = l?.on ? 4 : 2.5;
    return [
      <g key={key} {...(l?.props ?? {})}>
        <line x1={x} x2={x + 18} y1={wy} y2={wy} stroke="var(--ink)" strokeWidth={2} />
        <line x1={x + 46} x2={x + m.w} y1={wy} y2={wy} stroke="var(--ink)" strokeWidth={2} />
        <circle cx={x + 18} cy={wy} r={3} fill="var(--ink)" />
        <circle cx={x + 46} cy={wy} r={3} fill="var(--ink)" />
        <line x1={x + 18} y1={wy} x2={x + 46} y2={closed ? wy : wy - 16} stroke={closed ? "var(--accent)" : col} strokeWidth={sw} strokeLinecap="round" />
        <text x={x + 32} y={wy + 18} fontSize={13} textAnchor="middle" fill={col} className="font-mono">
          {c.neg ? `¬${c.v}` : c.v}
        </text>
      </g>,
    ];
  }
  const ms = c.parts.map(measure);
  const out: React.ReactNode[] = [];
  if (c.k === "ser") {
    let cx = x;
    c.parts.forEach((p, i) => {
      out.push(...drawCircuit(p, cx, wy - ms[i].ty, env, `${key}s${i}`, links));
      cx += ms[i].w;
    });
    return out;
  }
  let cy = y;
  const ys: number[] = [];
  c.parts.forEach((p, i) => {
    const py = cy + ms[i].ty;
    ys.push(py);
    out.push(<line key={`${key}l${i}`} x1={x} x2={x + 12} y1={py} y2={py} stroke="var(--ink)" strokeWidth={2} />);
    out.push(...drawCircuit(p, x + 12, cy, env, `${key}p${i}`, links));
    out.push(<line key={`${key}r${i}`} x1={x + 12 + ms[i].w} x2={x + m.w} y1={py} y2={py} stroke="var(--ink)" strokeWidth={2} />);
    cy += ms[i].h;
  });
  out.push(<line key={`${key}L`} x1={x} x2={x} y1={ys[0]} y2={ys[ys.length - 1]} stroke="var(--ink)" strokeWidth={2} />);
  out.push(<line key={`${key}R`} x1={x + m.w} x2={x + m.w} y1={ys[0]} y2={ys[ys.length - 1]} stroke="var(--ink)" strokeWidth={2} />);
  return out;
}

/**
 * Truth tables and switching circuits. Build a formula from ¬ ∧ ∨ → ↔ (keypad when `editable`),
 * flip the input switches and watch the current row light up; the full table lists every row in
 * textbook order (first variable slowest, T before F). The circuit view rewrites the formula with
 * only AND / OR / NOT — AND becomes switches in series, OR in parallel — and the lamp is lit exactly
 * when the formula is true. Props: formula, vars, editable, keys (keypad tokens), circuit, steps (sub-formula columns),
 * goal (target column like "1011"), task { on: "trueRows" | "output" | "match" }.
 * Links: "p" (1), "q" (2), "r" (3), "out" (5 — output column and lamp).
 */
export function TruthTable({ formula = "p ∧ q", vars = ["p", "q"], editable = false, keys = ["p", "q", "r", "¬", "∧", "∨", "→", "↔", "(", ")"], circuit = false, steps = false, goal, title = "Truth table", task }: TruthTableProps) {
  const [src, setSrc] = useState(formula);
  const [env, setEnv] = useState<Env>({ p: true, q: true, r: true });
  const [view, setView] = useState<"table" | "circuit">(circuit ? "circuit" : "table");
  const announce = useAnnounce();
  const links = { p: useLink("p"), q: useLink("q"), r: useLink("r") } as Record<string, ReturnType<typeof useLink>>;
  const lOut = useLink("out");

  const p = useMemo(() => parseOr(src), [src]);
  const vs = useMemo(() => [...new Set([...vars, ...(p ? varsOf(p) : [])])].sort(), [p, vars]);
  const rows = useMemo(() => assignments(vs), [vs]);
  const subs = useMemo(() => (p && steps ? subformulas(p).slice(0, -1) : []), [p, steps]);
  const col = p ? bits(p, vs) : "";
  const out = p ? evalProp(p, env) : false;
  const trueRows = [...col].filter((c) => c === "1").length;
  const match = !!goal && col === goal;
  const curRow = rows.findIndex((r) => vs.every((v) => r[v] === !!env[v]));
  const value = task?.on === "match" ? (match ? 1 : 0) : task?.on === "output" ? (out ? 1 : 0) : trueRows;
  const done = useTask(task, value);
  const circ = useMemo(() => (p ? toCircuit(p) : null), [p]);

  const flip = (v: string) => {
    const e = { ...env, [v]: !env[v] };
    setEnv(e);
    if (p) announce(`${v} is ${TF(e[v])}. Output ${TF(evalProp(p, e))}.`);
  };
  const pickRow = (r: Env) => {
    setEnv({ ...env, ...r });
    if (p) announce(`Row ${vs.map((v) => `${v} ${TF(r[v])}`).join(", ")}: output ${TF(evalProp(p, r))}.`);
  };

  const cell = (b: boolean, strong?: boolean) => (
    <span className={b ? (strong ? "font-bold text-accent" : "text-ink") : "text-muted"}>{TF(b)}</span>
  );

  const m = circ ? measure(circ) : { w: 64, h: 44, ty: 22 };
  const CW = m.w + 150;
  const CH = Math.max(m.h + 30, 110);
  const top = (CH - m.h) / 2;
  const wire = top + m.ty;
  const lit = circ ? circuitClosed(circ, env) : false;

  return (
    <Frame
      title={title}
      desc={p ? `Formula ${show(p)}. Inputs ${vs.map((v) => `${v} ${TF(!!env[v])}`).join(", ")}; output ${TF(out)}. True in ${trueRows} of ${rows.length} rows.${goal ? (match ? " Matches the goal." : " Does not match the goal yet.") : ""}` : "Formula not finished."}
      controls={
        <>
          <div className="flex flex-wrap gap-2" role="group" aria-label="Input switches">
            {vs.map((v) => (
              <button
                key={v}
                type="button"
                aria-pressed={!!env[v]}
                onClick={() => flip(v)}
                {...links[v]?.props}
                className="min-h-11 rounded-lg border px-3 py-1.5 font-mono text-sm"
                style={{ borderColor: varColor(v), color: varColor(v), background: env[v] ? "color-mix(in srgb, currentColor 14%, transparent)" : undefined }}
              >
                {v} = {TF(!!env[v])}
              </button>
            ))}
          </div>
          <div className="flex gap-2">
            <Button pressed={view === "table"} onClick={() => setView("table")}>Table</Button>
            <Button pressed={view === "circuit"} onClick={() => setView("circuit")}>Circuit</Button>
          </div>
          {editable && <TokenPad src={src} setSrc={setSrc} tokens={keys} />}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <p className="mb-2 text-center font-mono text-xl" aria-live="off">
        {p ? show(p) : <span className="text-muted">{src || "…"}</span>}
        <span className="ml-3 text-base" {...lOut.props}>
          = <span className={out ? "font-bold text-accent" : "text-muted"}>{p ? TF(out) : "?"}</span>
        </span>
      </p>
      {view === "table" ? (
        <div className="overflow-x-auto" tabIndex={0} role="region" aria-label={`${title}: truth table`}>
          <table className="mx-auto border-collapse text-center font-mono text-sm">
            <thead>
              <tr>
                {vs.map((v) => (
                  <th key={v} scope="col" className="border-b border-line px-3 py-1" style={{ color: varColor(v) }} {...links[v]?.props}>
                    {v}
                  </th>
                ))}
                {subs.map((s, i) => (
                  <th key={i} scope="col" className="border-b border-l border-line px-3 py-1 font-normal text-muted">
                    {show(s)}
                  </th>
                ))}
                <th scope="col" className="border-b border-l border-line px-3 py-1 text-accent" {...lOut.props} style={{ outline: lOut.on ? "2px solid var(--accent)" : undefined }}>
                  {p ? show(p) : "?"}
                </th>
                {goal && <th scope="col" className="border-b border-l border-line px-3 py-1 text-muted">goal</th>}
              </tr>
            </thead>
            <tbody>
              {rows.map((r, i) => (
                <tr
                  key={i}
                  onClick={() => pickRow(r)}
                  tabIndex={0}
                  aria-label={`Row ${vs.map((v) => `${v} ${TF(r[v])}`).join(", ")}${p ? `: ${TF(evalProp(p, r))}` : ""}. Press to set the switches to this row.`}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      pickRow(r);
                    }
                  }}
                  className="cursor-pointer outline-none focus-visible:outline-2 focus-visible:outline-accent"
                  style={{ background: i === curRow ? "color-mix(in srgb, var(--accent) 16%, transparent)" : undefined }}
                  aria-current={i === curRow ? "true" : undefined}
                >
                  {vs.map((v) => (
                    <td key={v} className="px-3 py-1">{cell(r[v])}</td>
                  ))}
                  {subs.map((s, j) => (
                    <td key={j} className="border-l border-line px-3 py-1">{cell(evalProp(s, r))}</td>
                  ))}
                  <td className="border-l border-line px-3 py-1">{p ? cell(evalProp(p, r), true) : "?"}</td>
                  {goal && (
                    <td className="border-l border-line px-3 py-1">
                      <span className={col[i] === goal[i] ? "text-ok" : "text-bad"}>{goal[i] === "1" ? "T" : "F"}</span>
                    </td>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : circ ? (
        <div className="overflow-x-auto" tabIndex={0} role="region" aria-label={`${title}: switch circuit`}>
          <svg viewBox={`0 0 ${CW} ${CH}`} className="mx-auto w-full" style={{ maxWidth: CW * 1.4, minWidth: Math.min(CW, 320) }} role="img" aria-label={`Switch circuit; lamp ${lit ? "on" : "off"}`}>
            {/* battery */}
            <line x1={14} x2={14} y1={wire - 12} y2={wire + 12} stroke="var(--ink)" strokeWidth={2} />
            <line x1={22} x2={22} y1={wire - 6} y2={wire + 6} stroke="var(--ink)" strokeWidth={4} />
            <line x1={22} x2={40} y1={wire} y2={wire} stroke="var(--ink)" strokeWidth={2} />
            {drawCircuit(circ, 40, top, env, "c", links)}
            <line x1={40 + m.w} x2={CW - 60} y1={wire} y2={wire} stroke="var(--ink)" strokeWidth={2} />
            {/* lamp */}
            <g {...lOut.props}>
              {lit && <circle cx={CW - 40} cy={wire} r={lOut.on ? 24 : 20} fill="var(--accent)" fillOpacity={0.25} />}
              <circle cx={CW - 40} cy={wire} r={13} fill={lit ? "var(--accent)" : "none"} stroke={lit ? "var(--accent)" : "var(--muted)"} strokeWidth={2} />
              <path d={`M${CW - 46} ${wire - 6} L${CW - 34} ${wire + 6} M${CW - 34} ${wire - 6} L${CW - 46} ${wire + 6}`} stroke={lit ? "var(--surface)" : "var(--muted)"} strokeWidth={2} />
            </g>
            {/* return wire */}
            <path d={`M${CW - 27} ${wire} H${CW - 8} V${CH - 6} H6 V${wire} H14`} fill="none" stroke="var(--line)" strokeWidth={2} />
          </svg>
          <p className="text-center text-xs text-muted">AND → series · OR → parallel · ¬p → a switch that is closed when p is off</p>
        </div>
      ) : (
        <p className="text-center text-sm text-muted">Finish the formula to see its circuit.</p>
      )}
      {goal && p && (
        <p className={`mt-2 text-center text-sm ${match ? "text-ok" : "text-muted"}`}>{match ? "✓ Your column matches the goal." : "Make the orange column match the goal column."}</p>
      )}
    </Frame>
  );
}

export const demo: TruthTableProps = { formula: "p → q", editable: true, circuit: true, steps: true };
