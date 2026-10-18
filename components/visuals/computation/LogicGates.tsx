"use client";
// @visual ssr
// @height 720
import { useMemo, useState } from "react";
import { Button, Frame } from "../shared";
import { CIRCUIT_PRESETS, GATE_TYPES, arity, assignments, evalCircuit, truthTable, type Circuit, type Gate, type GateType, type Src } from "@/lib/math/computation";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLesson } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

type PresetName = "blank" | "halfAdder" | "fullAdder" | "deMorgan" | "nandOnly";

export type LogicGatesProps = {
  /** starting circuit */
  preset?: PresetName;
  /** override the input names (2–3) — the circuit starts empty-wired for new names */
  inputs?: string[];
  /** override the output names (1–2), unwired */
  outputs?: string[];
  /** gate types offered in the palette (default all seven) */
  palette?: GateType[];
  /** show preset buttons */
  presets?: boolean;
  /** target truth table(s), one 0/1 string per output in counting order, e.g. "0110" for XOR */
  goal?: string | string[];
  /** show the "do the two outputs agree on every row?" check (default: on for the De Morgan preset) */
  compare?: boolean;
  /** allow adding / moving / deleting gates and rewiring */
  editable?: boolean;
  title?: string;
  /** on: "goal" = 1 when every output matches `goal`; "gates" = number of gates; "row" = current input row
   *  (binary value of the inputs); "out" = current value of the first output; "equal" = 1 when the first two
   *  outputs agree on every row */
  task?: TaskSpec & { on?: "goal" | "gates" | "row" | "out" | "equal" };
};

const COLS = [150, 270, 390];
const ROWS = [45, 115, 185, 255];
const OUT_X = 488;
const IN_X = 34;
const spread = (k: number) => (k === 1 ? [150] : k === 2 ? [80, 220] : [55, 150, 245]);
const LINK_IN = ["var(--link-1)", "var(--link-2)", "var(--link-3)"];
const LINK_OUT = ["var(--link-5)", "var(--link-4)"];

const BODY: Record<GateType, string> = {
  AND: "M-22,-18 H0 A18,18 0 0 1 0,18 H-22 Z",
  NAND: "M-22,-18 H0 A18,18 0 0 1 0,18 H-22 Z",
  OR: "M-26,-18 Q-4,-18 20,0 Q-4,18 -26,18 Q-15,0 -26,-18 Z",
  NOR: "M-26,-18 Q-4,-18 20,0 Q-4,18 -26,18 Q-15,0 -26,-18 Z",
  XOR: "M-22,-18 Q-2,-18 20,0 Q-2,18 -22,18 Q-11,0 -22,-18 Z M-30,-18 Q-19,0 -30,18",
  XNOR: "M-22,-18 Q-2,-18 20,0 Q-2,18 -22,18 Q-11,0 -22,-18 Z M-30,-18 Q-19,0 -30,18",
  NOT: "M-20,-16 L14,0 L-20,16 Z",
};
const BUBBLE: Partial<Record<GateType, number>> = { NAND: 22, NOR: 24, XNOR: 24, NOT: 18 };

const clone = (c: Circuit): Circuit => ({ inputs: [...c.inputs], gates: c.gates.map((g) => ({ ...g, ins: [...g.ins] })), outputs: c.outputs.map((o) => ({ ...o })) });

/** Build logic circuits. Tap an input (A, B…) to flip it between 0 and 1; wires glow orange when they carry 1.
 *  To wire: tap a source port (an input's or gate's right-hand dot), then a gate's left-hand dot or an output
 *  terminal. Tapping a wired destination with nothing selected unplugs it. Palette buttons drop a gate into the
 *  next free slot; a selected gate can be moved, changed or deleted. Wires only run left → right, so there are
 *  no loops. Below: the live truth table (tap a row to set the inputs), a goal column when `goal` is given, and an
 *  "outputs agree on every row" check for two outputs (De Morgan). Links: "a", "b", "c" (inputs, 1–3),
 *  "out1" (5), "out2" (4). */
export function LogicGates({ preset = "halfAdder", inputs, outputs, palette = GATE_TYPES, presets = true, goal, compare, editable = true, title = "Logic gate workbench", task }: LogicGatesProps) {
  const initial = useMemo(() => {
    const c = clone(CIRCUIT_PRESETS[preset] ?? CIRCUIT_PRESETS.blank);
    if (inputs) {
      c.inputs = inputs.slice(0, 3);
      c.gates.forEach((g) => (g.ins = g.ins.map((s) => (s && !c.inputs.includes(s) && !s.startsWith("g") ? null : s))));
    }
    if (outputs) c.outputs = outputs.slice(0, 2).map((name) => ({ name, src: null }));
    return c;
  }, [preset, inputs, outputs]);
  const [c, setC] = useState<Circuit>(initial);
  const [vals, setVals] = useState<Record<string, boolean>>(() => Object.fromEntries(initial.inputs.map((n) => [n, false])));
  const [pending, setPending] = useState<Src>(null);
  const [sel, setSel] = useState<string | null>(null);
  const [cmp, setCmp] = useState(compare ?? preset === "deMorgan");
  const announce = useAnnounce();
  const { active, setActive } = useLesson();
  const link = (id: string) => ({ on: active === id, props: { onPointerEnter: () => setActive(id), onPointerLeave: () => setActive(null), "data-link-el": id } });

  const live = evalCircuit(c, vals);
  const table = useMemo(() => truthTable(c), [c]);
  const rows = useMemo(() => assignments(c.inputs), [c.inputs]);
  const rowIdx = c.inputs.reduce((acc, n) => acc * 2 + (vals[n] ? 1 : 0), 0);
  const goals = goal === undefined ? null : Array.isArray(goal) ? goal : [goal];
  const goalOk = !!goals && goals.every((g, i) => table[i] === g);
  const equal = table.length >= 2 && table[0] === table[1];

  const value =
    task?.on === "gates" ? c.gates.length : task?.on === "row" ? rowIdx : task?.on === "out" ? (live[`out:${c.outputs[0]?.name}`] ? 1 : 0) : task?.on === "equal" ? (equal ? 1 : 0) : goalOk ? 1 : 0;
  const done = useTask(task, value);

  // ---------- geometry
  const inY = spread(c.inputs.length);
  const outY = spread(c.outputs.length);
  const colOf = (s: Src) => (s === null ? -2 : c.inputs.includes(s) ? -1 : (c.gates.find((g) => g.id === s)?.col ?? -2));
  const srcPos = (s: Src): [number, number] | null => {
    if (s === null) return null;
    const i = c.inputs.indexOf(s);
    if (i >= 0) return [IN_X + 22, inY[i]];
    const g = c.gates.find((x) => x.id === s);
    return g ? [COLS[g.col] + 34, ROWS[g.row]] : null;
  };
  const inPorts = (g: Gate): [number, number][] => (arity(g.type) === 1 ? [[COLS[g.col] - 34, ROWS[g.row]]] : [[COLS[g.col] - 34, ROWS[g.row] - 10], [COLS[g.col] - 34, ROWS[g.row] + 10]]);
  const wire = (from: [number, number], to: [number, number], on: boolean, key: string, color?: string) => {
    const dx = Math.max(24, (to[0] - from[0]) / 2);
    return (
      <path
        key={key}
        d={`M${from[0]},${from[1]} C${from[0] + dx},${from[1]} ${to[0] - dx},${to[1]} ${to[0]},${to[1]}`}
        fill="none"
        stroke={on ? "var(--accent)" : (color ?? "var(--muted)")}
        strokeWidth={on ? 3 : 1.8}
        strokeOpacity={on ? 1 : 0.8}
      />
    );
  };
  const gname = (g: Gate) => `${g.type} (column ${g.col + 1}, row ${g.row + 1})`;
  const name = (s: Src) => {
    if (s === null) return "nothing";
    if (c.inputs.includes(s)) return `input ${s}`;
    const g = c.gates.find((x) => x.id === s);
    return g ? gname(g) : "nothing";
  };

  // ---------- editing
  const edit = (fn: (d: Circuit) => void) => {
    const d = clone(c);
    fn(d);
    // drop wires that now run backwards
    const col = (s: Src) => (s === null ? -2 : d.inputs.includes(s) ? -1 : (d.gates.find((g) => g.id === s)?.col ?? 99));
    d.gates.forEach((g) => (g.ins = g.ins.map((s) => (s !== null && col(s) >= g.col ? null : s))));
    d.outputs.forEach((o) => o.src !== null && col(o.src) === 99 && (o.src = null));
    setC(d);
  };
  const pickSource = (s: string) => {
    if (!editable) return;
    setPending(pending === s ? null : s);
    announce(pending === s ? "Cancelled" : `Wiring from ${name(s)}. Now choose a gate input or an output.`);
  };
  const pickDest = (target: { gate: string; port: number } | { out: number }) => {
    if (!editable) return;
    if (pending === null) {
      edit((d) => {
        if ("out" in target) d.outputs[target.out].src = null;
        else d.gates.find((g) => g.id === target.gate)!.ins[target.port] = null;
      });
      announce("Unplugged");
      return;
    }
    if ("gate" in target) {
      const g = c.gates.find((x) => x.id === target.gate)!;
      if (colOf(pending) >= g.col) {
        announce("Wires run left to right: pick a source further left.");
        return;
      }
    }
    edit((d) => {
      if ("out" in target) d.outputs[target.out].src = pending;
      else d.gates.find((g) => g.id === target.gate)!.ins[target.port] = pending;
    });
    announce(`Connected ${name(pending)}`);
    setPending(null);
  };
  const freeSlot = (col0 = 0): [number, number] | null => {
    for (let col = col0; col < COLS.length; col++) for (let row = 0; row < ROWS.length; row++) if (!c.gates.some((g) => g.col === col && g.row === row)) return [col, row];
    return null;
  };
  const addGate = (type: GateType) => {
    const slot = freeSlot();
    if (!slot) return announce("The board is full.");
    const id = `g${Math.max(0, ...c.gates.map((g) => Number(g.id.slice(1)) || 0)) + 1}`;
    edit((d) => d.gates.push({ id, type, col: slot[0], row: slot[1], ins: arity(type) === 1 ? [null] : [null, null] }));
    setSel(id);
    announce(`${type} gate added. Wire its inputs from the left.`);
  };
  const selGate = c.gates.find((g) => g.id === sel) ?? null;
  const move = (dc: number, dr: number) => {
    if (!selGate) return;
    // slide in that direction to the next free slot (jumping over occupied ones)
    let col = selGate.col + dc,
      row = selGate.row + dr;
    while (col >= 0 && col < COLS.length && row >= 0 && row < ROWS.length && c.gates.some((g) => g.col === col && g.row === row)) {
      col += dc;
      row += dr;
    }
    if (col < 0 || col >= COLS.length || row < 0 || row >= ROWS.length) return;
    edit((d) => Object.assign(d.gates.find((g) => g.id === sel)!, { col, row }));
  };
  const setType = (type: GateType) =>
    edit((d) => {
      const g = d.gates.find((x) => x.id === sel)!;
      g.type = type;
      g.ins = arity(type) === 1 ? [g.ins[0] ?? null] : [g.ins[0] ?? null, g.ins[1] ?? null];
    });
  const remove = () => {
    edit((d) => {
      d.gates = d.gates.filter((g) => g.id !== sel);
      d.gates.forEach((g) => (g.ins = g.ins.map((s) => (s === sel ? null : s))));
      d.outputs.forEach((o) => o.src === sel && (o.src = null));
    });
    setSel(null);
  };
  const loadPreset = (p: PresetName) => {
    const d = clone(CIRCUIT_PRESETS[p]);
    setC(d);
    setVals(Object.fromEntries(d.inputs.map((n) => [n, false])));
    setPending(null);
    setSel(null);
    setCmp(compare ?? p === "deMorgan");
  };
  const setRow = (r: number) => setVals(rows[r]);
  const key = (fn: () => void) => (e: React.KeyboardEvent) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fn();
    } else if (e.key === "Escape") setPending(null);
  };
  const outName = c.outputs.map((o) => o.name);
  const status = pending !== null ? `Wiring from ${name(pending)} — choose a destination (Esc cancels).` : selGate ? `${selGate.type} gate selected.` : editable ? "Tap an input to flip it. Tap a right-hand dot to start a wire." : "Tap an input to flip it.";

  return (
    <Frame
      title={title}
      desc={`Inputs ${c.inputs.map((n) => `${n}=${vals[n] ? 1 : 0}`).join(", ")}. ${c.gates.length} gates. Outputs ${c.outputs.map((o) => `${o.name}=${live[`out:${o.name}`] ? 1 : 0}`).join(", ")}. Truth table ${c.outputs.map((o, i) => `${o.name}: ${table[i]}`).join("; ")}.`}
      controls={
        editable ? (
          <>
            <div className="flex flex-wrap gap-2" role="group" aria-label="add a gate">
              {palette.map((t) => (
                <Button key={t} onClick={() => addGate(t)}>
                  + {t}
                </Button>
              ))}
            </div>
            {selGate && (
              <div className="flex flex-wrap items-center gap-2" role="group" aria-label="selected gate">
                <span className="text-sm text-muted">{selGate.type}:</span>
                <Button onClick={() => move(-1, 0)}>◀</Button>
                <Button onClick={() => move(1, 0)}>▶</Button>
                <Button onClick={() => move(0, -1)}>▲</Button>
                <Button onClick={() => move(0, 1)}>▼</Button>
                <label className="flex items-center gap-1 text-sm">
                  type
                  <select value={selGate.type} onChange={(e) => setType(e.target.value as GateType)} className="rounded border border-line bg-surface px-1 py-1">
                    {palette.map((t) => (
                      <option key={t}>{t}</option>
                    ))}
                  </select>
                </label>
                <Button onClick={remove}>🗑 delete</Button>
              </div>
            )}
            {presets && (
              <div className="flex flex-wrap gap-2" role="group" aria-label="presets">
                <Button onClick={() => loadPreset("blank")}>clear</Button>
                <Button onClick={() => loadPreset("halfAdder")}>half adder</Button>
                <Button onClick={() => loadPreset("fullAdder")}>full adder</Button>
                <Button onClick={() => loadPreset("deMorgan")}>De Morgan</Button>
                <Button onClick={() => loadPreset("nandOnly")}>OR from NAND</Button>
              </div>
            )}
          </>
        ) : undefined
      }
    >
      <TaskBanner task={task} done={done} />
      <p className="mb-1 text-sm text-muted" aria-live="polite">
        {status}
      </p>
      <svg viewBox="0 0 520 290" className="w-full" role="group" aria-label="circuit board">
        {/* slot grid */}
        {editable &&
          COLS.flatMap((x, ci) =>
            ROWS.map((y, ri) => <rect key={`s${ci}${ri}`} x={x - 40} y={y - 26} width={80} height={52} rx={8} fill="none" stroke="var(--line)" strokeDasharray="3 4" strokeOpacity={0.6} />),
          )}
        {/* wires */}
        {c.gates.flatMap((g) =>
          g.ins.map((s, p) => {
            const from = srcPos(s);
            return from ? wire(from, inPorts(g)[p], !!live[s!], `${g.id}-${p}`) : null;
          }),
        )}
        {c.outputs.map((o, i) => {
          const from = srcPos(o.src);
          return from ? wire(from, [OUT_X - 18, outY[i]], !!live[`out:${o.name}`], `o${i}`) : null;
        })}
        {/* inputs */}
        {c.inputs.map((n, i) => {
          const l = link(["a", "b", "c"][i]);
          const v = !!vals[n];
          return (
            <g key={n} {...l.props}>
              <text x={IN_X - 2} y={inY[i] - 23} fontSize={14} textAnchor="middle" fill={LINK_IN[i]}>
                {n}
              </text>
              <g
                role="button"
                tabIndex={0}
                aria-label={`${v ? 1 : 0}: input ${n}, press to flip`}
                aria-pressed={v}
                onClick={() => setVals({ ...vals, [n]: !v })}
                onKeyDown={key(() => setVals({ ...vals, [n]: !v }))}
                className="cursor-pointer outline-none [&:focus-visible>rect]:stroke-[var(--accent)]"
              >
                <rect x={IN_X - 22} y={inY[i] - 18} width={40} height={36} rx={8} fill={v ? "var(--accent)" : "var(--surface)"} stroke={LINK_IN[i]} strokeWidth={l.on ? 4 : 2} />
                <text x={IN_X - 2} y={inY[i] + 6} fontSize={17} textAnchor="middle" fill={v ? "var(--surface)" : "var(--ink)"} className="font-mono">
                  {v ? 1 : 0}
                </text>
              </g>
              {editable && (
                <g role="button" tabIndex={0} aria-label={`wire from input ${n}`} aria-pressed={pending === n} onClick={() => pickSource(n)} onKeyDown={key(() => pickSource(n))} className="cursor-pointer outline-none [&:focus-visible>circle:last-child]:stroke-[var(--accent)]">
                  <circle cx={IN_X + 22} cy={inY[i]} r={14} fill="transparent" />
                  <circle cx={IN_X + 22} cy={inY[i]} r={6.5} fill={pending === n ? "var(--accent)" : "var(--surface)"} stroke="var(--ink)" strokeWidth={1.5} />
                </g>
              )}
            </g>
          );
        })}
        {/* gates */}
        {c.gates.map((g) => {
          const x = COLS[g.col],
            y = ROWS[g.row];
          const v = !!live[g.id];
          const isSel = sel === g.id;
          return (
            <g key={g.id}>
              <g
                role="button"
                tabIndex={editable ? 0 : -1}
                aria-label={`${gname(g)} gate, output ${v ? 1 : 0}${isSel ? ", selected" : ""}`}
                aria-pressed={editable ? isSel : undefined}
                onClick={() => editable && setSel(isSel ? null : g.id)}
                onKeyDown={key(() => editable && setSel(isSel ? null : g.id))}
                className={editable ? "cursor-pointer outline-none [&:focus-visible>path]:stroke-[var(--accent)]" : ""}
              >
                <rect x={x - 32} y={y - 24} width={64} height={48} fill="transparent" />
                {arity(g.type) === 1 ? (
                  <line x1={x - 34} x2={x - 20} y1={y} y2={y} stroke="var(--ink)" strokeWidth={1.5} />
                ) : (
                  <>
                    <line x1={x - 34} x2={x - 20} y1={y - 10} y2={y - 10} stroke="var(--ink)" strokeWidth={1.5} />
                    <line x1={x - 34} x2={x - 20} y1={y + 10} y2={y + 10} stroke="var(--ink)" strokeWidth={1.5} />
                  </>
                )}
                <line x1={x + 16} x2={x + 34} y1={y} y2={y} stroke="var(--ink)" strokeWidth={1.5} />
                <path transform={`translate(${x} ${y})`} d={BODY[g.type]} fill={v ? "color-mix(in srgb, var(--accent) 22%, var(--surface))" : "var(--surface)"} stroke={isSel ? "var(--accent)" : "var(--ink)"} strokeWidth={isSel ? 3 : 1.8} />
                {BUBBLE[g.type] && <circle cx={x + BUBBLE[g.type]!} cy={y} r={4.5} fill="var(--surface)" stroke={isSel ? "var(--accent)" : "var(--ink)"} strokeWidth={1.8} />}
                <text x={x - 4} y={y + 34} fontSize={10.5} textAnchor="middle" fill="var(--muted)" className="font-mono">
                  {g.type}
                </text>
              </g>
              {inPorts(g).map(([px, py], p) => (
                <g
                  key={p}
                  role={editable ? "button" : undefined}
                  tabIndex={editable ? 0 : -1}
                  aria-label={editable ? `${gname(g)} input ${p + 1}${g.ins[p] ? `, wired to ${name(g.ins[p])}` : ", empty"}` : undefined}
                  onClick={() => pickDest({ gate: g.id, port: p })}
                  onKeyDown={key(() => pickDest({ gate: g.id, port: p }))}
                  className={editable ? "cursor-pointer outline-none [&:focus-visible>circle:last-child]:stroke-[var(--accent)]" : ""}
                >
                  <circle cx={px} cy={py} r={11} fill="transparent" />
                  <circle cx={px} cy={py} r={4.5} fill={g.ins[p] ? (live[g.ins[p]!] ? "var(--accent)" : "var(--muted)") : "var(--surface)"} stroke="var(--ink)" strokeWidth={1.3} />
                </g>
              ))}
              {editable && (
                <g role="button" tabIndex={0} aria-label={`wire from ${gname(g)} output`} aria-pressed={pending === g.id} onClick={() => pickSource(g.id)} onKeyDown={key(() => pickSource(g.id))} className="cursor-pointer outline-none [&:focus-visible>circle:last-child]:stroke-[var(--accent)]">
                  <circle cx={x + 34} cy={y} r={13} fill="transparent" />
                  <circle cx={x + 34} cy={y} r={6} fill={pending === g.id ? "var(--accent)" : "var(--surface)"} stroke="var(--ink)" strokeWidth={1.5} />
                </g>
              )}
            </g>
          );
        })}
        {/* outputs */}
        {c.outputs.map((o, i) => {
          const l = link(i ? "out2" : "out1");
          const v = !!live[`out:${o.name}`];
          return (
            <g key={o.name} {...l.props}>
              <text x={OUT_X} y={outY[i] - 24} fontSize={14} textAnchor="middle" fill={LINK_OUT[i]}>
                {o.name}
              </text>
              <g
                role={editable ? "button" : undefined}
                tabIndex={editable ? 0 : -1}
                aria-label={editable ? `${v ? 1 : 0}: output ${o.name}${o.src ? `, wired to ${name(o.src)}` : ", not wired"}` : undefined}
                onClick={() => pickDest({ out: i })}
                onKeyDown={key(() => pickDest({ out: i }))}
                className={editable ? "cursor-pointer outline-none [&:focus-visible>circle]:stroke-[var(--accent)]" : ""}
              >
                <circle cx={OUT_X} cy={outY[i]} r={18} fill={v ? LINK_OUT[i] : "var(--surface)"} stroke={LINK_OUT[i]} strokeWidth={l.on ? 4.5 : 2} />
                <text x={OUT_X} y={outY[i] + 6} fontSize={17} textAnchor="middle" fill={v ? "var(--surface)" : "var(--ink)"} className="font-mono">
                  {v ? 1 : 0}
                </text>
              </g>
            </g>
          );
        })}
      </svg>
      <div className="mt-2 overflow-x-auto" tabIndex={0} aria-label="truth table">
        <table className="mx-auto font-mono text-sm tabular-nums">
          <thead>
            <tr>
              {c.inputs.map((n, i) => (
                <th key={n} className="px-2 font-normal" style={{ color: LINK_IN[i] }}>
                  {n}
                </th>
              ))}
              <th className="px-1 font-normal text-muted">→</th>
              {outName.map((n, i) => (
                <th key={n} className="px-2 font-normal" style={{ color: LINK_OUT[i] }}>
                  {n}
                </th>
              ))}
              {goals && <th className="px-2 font-normal text-muted">goal</th>}
            </tr>
          </thead>
          <tbody>
            {rows.map((r, ri) => (
              <tr key={ri} className={ri === rowIdx ? "bg-[color-mix(in_srgb,var(--accent)_18%,transparent)]" : ""}>
                {c.inputs.map((n, i) => (
                  <td key={n} className="px-2 text-center">
                    {i === 0 ? (
                      <button type="button" onClick={() => setRow(ri)} className="w-full underline-offset-2 hover:underline" aria-label={`set inputs to row ${c.inputs.map((m) => `${m}=${r[m] ? 1 : 0}`).join(" ")}`}>
                        {r[n] ? 1 : 0}
                      </button>
                    ) : r[n] ? (
                      1
                    ) : (
                      0
                    )}
                  </td>
                ))}
                <td />
                {table.map((col, oi) => (
                  <td key={oi} className="px-2 text-center">
                    {col[ri]}
                  </td>
                ))}
                {goals && (
                  <td className="px-2 text-center">
                    {goals.map((g) => g[ri]).join(" ")} <span className={goals.every((g, oi) => g[ri] === table[oi]?.[ri]) ? "text-ok" : "text-bad"}>{goals.every((g, oi) => g[ri] === table[oi]?.[ri]) ? "✓" : "✗"}</span>
                  </td>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {cmp && c.outputs.length >= 2 && (
        <p className="mt-2 text-center text-sm" aria-live="polite">
          {equal ? (
            <span className="text-ok">
              ✓ {outName[0]} and {outName[1]} agree on all {rows.length} rows — the two circuits are equivalent
            </span>
          ) : (
            <span className="text-muted">
              {outName[0]} and {outName[1]} differ on {rows.filter((_, ri) => table[0][ri] !== table[1][ri]).length} of {rows.length} rows
            </span>
          )}
        </p>
      )}
      {goals && <p className={`mt-1 text-center text-sm ${goalOk ? "text-ok" : "text-muted"}`}>{goalOk ? "✓ goal reached" : `goal: ${goals.join(", ")}`}</p>}
    </Frame>
  );
}

export const demo: LogicGatesProps = { preset: "halfAdder" };
