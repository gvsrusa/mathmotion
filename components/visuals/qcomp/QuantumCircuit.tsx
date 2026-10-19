"use client";
// @visual ssr
// @height 620
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, fmt } from "../shared";
import { TWO_QUBIT, ketLabel, presetCircuit, probOne, runCircuit, type CircuitGate, type DJOracle, type GateType, type PresetName } from "@/lib/math/quantum";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type QuantumCircuitProps = {
  /** starting circuit: "empty" | "bell" | "ghz" | "deutsch-jozsa" | "grover" | "qft" (default "bell") */
  preset?: PresetName;
  /** number of qubits 1–10 (default: what the preset needs) */
  qubits?: number;
  /** Deutsch–Jozsa oracle: "const0" | "const1" | "balanced-x0" | "balanced-xor" */
  oracle?: DJOracle;
  /** freeze the gates (inputs, oracle buttons and "new shot" still work) */
  locked?: boolean;
  /** show the preset buttons (default: !locked) */
  presets?: boolean;
  /** minimum number of time steps (columns) to draw (default 8; grows as you build, max 20) */
  steps?: number;
  /** gates offered in the palette */
  palette?: GateType[];
  /** append a measurement (M) to every wire after the preset's last gate, so "new shot" shows single runs (default false) */
  measure?: boolean;
  /** basis state watched by task on "prob", e.g. "11" */
  watch?: string;
  title?: string;
  /** on: "prob" = probability of the `watch` basis state (0–1); "gates" = number of gates; "p1" = P(qubit 0 reads 1) */
  task?: TaskSpec & { on?: "prob" | "gates" | "p1" };
};

type G = CircuitGate & { id: number };
type Drag =
  | { kind: "new"; type: GateType; x0: number; y0: number; moved: boolean }
  | {
      kind: "move";
      id: number;
      row: number;
      x0: number;
      y0: number;
      moved: boolean;
    };
const ALL: GateType[] = ["H", "X", "Y", "Z", "S", "T", "CNOT", "CZ", "CS", "CT", "SWAP", "M"];
const NAMES: Record<GateType, string> = {
  H: "Hadamard",
  X: "X (NOT)",
  Y: "Y",
  Z: "Z (phase flip)",
  S: "S (quarter phase)",
  T: "T (eighth phase)",
  CNOT: "CNOT",
  CZ: "controlled-Z",
  CS: "controlled-S",
  CT: "controlled-T",
  SWAP: "SWAP",
  M: "measure",
};
const KEYS: Record<string, GateType> = {
  h: "H",
  x: "X",
  y: "Y",
  z: "Z",
  s: "S",
  t: "T",
  m: "M",
  c: "CNOT",
};
const ORACLES: [DJOracle, string][] = [
  ["const0", "f = 0"],
  ["const1", "f = 1"],
  ["balanced-x0", "f = x₀"],
  ["balanced-xor", "f = x₀⊕x₁"],
];
const PRESETS: [PresetName, string][] = [
  ["empty", "clear"],
  ["bell", "Bell"],
  ["ghz", "GHZ"],
  ["deutsch-jozsa", "Deutsch–Jozsa"],
  ["grover", "Grover"],
  ["qft", "QFT"],
];

const X0 = 74,
  CW = 44,
  Y0 = 26,
  RH = 44,
  MAXQ = 10,
  MAXCOL = 20;
const two = (t: GateType) => TWO_QUBIT.includes(t);
const span = (g: CircuitGate): [number, number] => (g.c === undefined ? [g.q, g.q] : [Math.min(g.q, g.c), Math.max(g.q, g.c)]);
const withIds = (gs: CircuitGate[]): G[] => gs.map((g, i) => ({ ...g, id: i + 1 }));
const fmtC = (re: number, im: number) => {
  const r = Math.abs(re) < 5e-4 ? 0 : re,
    i = Math.abs(im) < 5e-4 ? 0 : im;
  if (!i) return fmt(r, 3);
  if (!r) return `${fmt(i, 3)}i`;
  return `${fmt(r, 2)}${i < 0 ? "−" : "+"}${fmt(Math.abs(i), 2)}i`;
};

/**
 * QuantumCircuit — a ≤10-qubit state-vector circuit simulator. Wires run left → right from |0⟩ (tap a |0⟩
 * to start that wire in |1⟩). Pick a gate in the palette, then tap a cell to place it — or drag the gate
 * onto the grid; drag a placed gate to move it. Two-qubit gates (CNOT, CZ, CS, CT, SWAP) drop with the
 * control on the tapped wire and the target just below; a selected gate can be moved, have its target
 * moved, flipped or deleted. Keyboard: focus the grid, arrows move the cursor, Enter places the chosen
 * gate (or selects the gate under the cursor), Delete removes it, letters H X Y Z S T M C place directly.
 * Measurement (M) collapses the state with a seeded random draw ("new shot" re-draws). Below: every basis
 * amplitude (signed bar + phase dial) and its probability |a|². Up to 16 states are listed (the largest,
 * for many qubits). Presets: Bell, GHZ, Deutsch–Jozsa (with oracle switch), 2-qubit Grover, 3-qubit QFT.
 * Qubit 0 is the top wire and the leftmost bit of each ket.
 * Links: "amp" (slot 1, amplitude bars), "prob" (slot 5, probability bars), "gate" (slot 3, the gates).
 */
export function QuantumCircuit({ preset = "bell", qubits, oracle = "balanced-xor", locked = false, presets, steps = 8, palette = ALL, measure = false, watch, title = "Quantum circuit", task }: QuantumCircuitProps) {
  const init = useMemo(() => {
    const p = presetCircuit(preset, oracle);
    const n = Math.max(1, Math.min(MAXQ, qubits ?? p.n));
    const gs = p.gates.filter((g) => g.q < n && (g.c ?? 0) < n);
    if (measure) {
      const col = Math.max(-1, ...gs.map((g) => g.col)) + 1;
      for (let q = 0; q < n; q++) gs.push({ type: "M", col, q });
    }
    return { n, gates: withIds(gs) };
  }, [preset, oracle, qubits, measure]);
  const [n, setN] = useState(init.n);
  const [gates, setGates] = useState<G[]>(init.gates);
  const [inputs, setInputs] = useState(0);
  const [tool, setTool] = useState<GateType>(palette[0] ?? "H");
  const [sel, setSel] = useState<number | null>(null);
  const [cur, setCur] = useState<[number, number]>([0, 0]);
  const [focus, setFocus] = useState(false);
  const [seed, setSeed] = useState(1);
  const [dj, setDj] = useState<DJOracle | null>(preset === "deutsch-jozsa" ? oracle : null);
  const [drag, setDrag] = useState<{
    x: number;
    y: number;
    label: string;
  } | null>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const dragRef = useRef<Drag | null>(null);
  const suppressClick = useRef(false);
  const announce = useAnnounce();
  const L = {
    amp: useLink("amp"),
    prob: useLink("prob"),
    gate: useLink("gate"),
  };
  const showPresets = presets ?? !locked;

  const lastCol = Math.max(-1, ...gates.map((g) => g.col));
  const cols = locked ? Math.max(3, lastCol + 2) : Math.min(MAXCOL, Math.max(steps, lastCol + 2));
  const W = X0 + cols * CW + 58;
  const H = Y0 + n * RH + 6;
  const cx = (col: number) => X0 + col * CW + CW / 2;
  const cy = (q: number) => Y0 + q * RH + RH / 2;

  const inputBits = ketLabel(inputs, n);
  // hash the shot counter: consecutive small seeds give correlated first draws (shots 1–6 all read 00)
  const sim = useMemo(() => runCircuit(n, gates, inputs, Math.imul(seed, 2654435761)), [n, gates, inputs, seed]);
  const { state, measured } = sim;
  const P = useMemo(() => Array.from(state.re, (r, i) => r * r + state.im[i] * state.im[i]), [state]);
  const p1 = useMemo(() => Array.from({ length: n }, (_, k) => probOne(state, k)), [state, n]);
  const shown = useMemo(() => {
    const idx = P.map((_, i) => i);
    if (idx.length <= 16) return idx;
    return idx
      .filter((i) => P[i] > 1e-9)
      .sort((a, b) => P[b] - P[a])
      .slice(0, 16)
      .sort((a, b) => a - b);
  }, [P]);
  const hasM = gates.some((g) => g.type === "M");

  // the watched state only makes sense with exactly watch.length qubits (otherwise the task can't be met)
  const watchIdx = watch && watch.length === n ? parseInt(watch, 2) : watch ? -1 : 0;
  const value = task?.on === "gates" ? gates.length : task?.on === "p1" ? p1[0] : (P[watchIdx] ?? 0);
  const done = useTask(task, value);

  // ---------- editing
  const free = useCallback(
    (g: CircuitGate, list: G[], ignore?: number) => {
      const [a, b] = span(g);
      if (a < 0 || b >= n || g.col < 0 || g.col >= MAXCOL) return false;
      return !list.some((h) => h.id !== ignore && h.col === g.col && span(h)[0] <= b && span(h)[1] >= a);
    },
    [n],
  );
  const at = (q: number, col: number) => gates.find((g) => g.col === col && span(g)[0] <= q && span(g)[1] >= q);
  const place = (type: GateType, q: number, col: number) => {
    if (locked) return;
    let g: CircuitGate = { type, q, col };
    if (two(type)) {
      if (n < 2) return announce("Add a second qubit first.");
      const below: CircuitGate = { type, col, c: q, q: q + 1 };
      const above: CircuitGate = { type, col, c: q, q: q - 1 };
      g = free(below, gates) ? below : above;
    }
    if (!free(g, gates)) return announce("That spot is taken.");
    const id = Math.max(0, ...gates.map((h) => h.id)) + 1;
    setGates([...gates, { ...g, id }]);
    setSel(id);
    setCur([q, col]);
    announce(`${NAMES[type]} placed on qubit ${q}, step ${col + 1}${g.c !== undefined ? `, control ${g.c}, target ${g.q}` : ""}.`);
  };
  const update = (id: number, patch: Partial<CircuitGate>) => {
    const g = gates.find((h) => h.id === id);
    if (!g || locked) return false;
    const ng = { ...g, ...patch };
    if (ng.c === ng.q || !free(ng, gates, id)) {
      announce("Can't move there.");
      return false;
    }
    setGates(gates.map((h) => (h.id === id ? ng : h)));
    return true;
  };
  const remove = (id: number) => {
    if (locked) return;
    setGates(gates.filter((g) => g.id !== id));
    setSel(null);
    announce("Gate removed.");
  };
  const tapCell = (q: number, col: number) => {
    setCur([q, col]);
    const g = at(q, col);
    if (g) {
      setSel(sel === g.id ? null : g.id);
      announce(`${NAMES[g.type]} selected.`);
    } else place(tool, q, col);
  };
  const setQubits = (m: number) => {
    const k = Math.max(1, Math.min(MAXQ, m));
    setN(k);
    setGates(gates.filter((g) => span(g)[1] < k));
    setInputs(parseInt(ketLabel(inputs, n).padEnd(k, "0").slice(0, k), 2));
    setCur([Math.min(cur[0], k - 1), cur[1]]);
    announce(`${k} qubit${k > 1 ? "s" : ""}: ${2 ** k} amplitudes.`);
  };
  const load = (p: PresetName, o: DJOracle = dj ?? "balanced-xor") => {
    const c = presetCircuit(p, o);
    setN(c.n);
    setGates(withIds(c.gates));
    setInputs(0);
    setSel(null);
    setDj(p === "deutsch-jozsa" ? o : null);
    announce(`${p === "empty" ? "Empty circuit" : `${p} circuit`} loaded.`);
  };
  const setOracle = (o: DJOracle) => {
    // swap only the oracle part, keep the rest as built
    const c = presetCircuit("deutsch-jozsa", o);
    setGates(withIds(c.gates));
    setDj(o);
    setSel(null);
    announce(`Oracle ${ORACLES.find((x) => x[0] === o)?.[1]}.`);
  };
  const flipInput = (q: number) => {
    const bit = 1 << (n - 1 - q);
    setInputs(inputs ^ bit);
    announce(`Qubit ${q} starts in |${inputs & bit ? 0 : 1}⟩.`);
  };

  // ---------- pointer drag (palette → grid, gate → new cell)
  const cellAt = (clientX: number, clientY: number): [number, number] | null => {
    const svg = svgRef.current;
    const m = svg?.getScreenCTM();
    if (!svg || !m) return null;
    const p = new DOMPoint(clientX, clientY).matrixTransform(m.inverse());
    const col = Math.floor((p.x - X0) / CW),
      q = Math.floor((p.y - Y0) / RH);
    return col >= 0 && col < cols && q >= 0 && q < n ? [q, col] : null;
  };
  const dropRef = useRef<(d: Drag, x: number, y: number) => void>(() => {});
  useEffect(() => {
    dropRef.current = (d, x, y) => {
      const cell = cellAt(x, y);
      if (!cell) return;
      if (d.kind === "new") place(d.type, cell[0], cell[1]);
      else {
        const g = gates.find((h) => h.id === d.id);
        if (!g) return;
        const dq = cell[0] - d.row;
        if (
          update(d.id, {
            q: g.q + dq,
            c: g.c === undefined ? undefined : g.c + dq,
            col: cell[1],
          })
        ) {
          setSel(d.id);
          announce(`${NAMES[g.type]} moved to step ${cell[1] + 1}.`);
        }
      }
    };
  });
  useEffect(() => {
    const move = (e: PointerEvent) => {
      const d = dragRef.current;
      if (!d) return;
      if (!d.moved && Math.hypot(e.clientX - d.x0, e.clientY - d.y0) > 6) d.moved = true;
      if (d.moved)
        setDrag({
          x: e.clientX,
          y: e.clientY,
          label: d.kind === "new" ? d.type : "⋯",
        });
    };
    const up = (e: PointerEvent) => {
      const d = dragRef.current;
      if (!d) return;
      dragRef.current = null;
      setDrag(null);
      if (d.moved) {
        suppressClick.current = true;
        setTimeout(() => (suppressClick.current = false), 0);
        dropRef.current(d, e.clientX, e.clientY);
      }
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    window.addEventListener("pointercancel", up);
    return () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      window.removeEventListener("pointercancel", up);
    };
  }, []);

  const onGridKey = (e: React.KeyboardEvent) => {
    const [q, col] = cur;
    const k = e.key;
    const moves: Record<string, [number, number]> = {
      ArrowUp: [-1, 0],
      ArrowDown: [1, 0],
      ArrowLeft: [0, -1],
      ArrowRight: [0, 1],
    };
    if (moves[k]) {
      e.preventDefault();
      const nq = Math.max(0, Math.min(n - 1, q + moves[k][0])),
        nc = Math.max(0, Math.min(cols - 1, col + moves[k][1]));
      setCur([nq, nc]);
      const g = at(nq, nc);
      announce(`Qubit ${nq}, step ${nc + 1}: ${g ? NAMES[g.type] : "empty"}`);
    } else if (k === "Enter" || k === " ") {
      e.preventDefault();
      tapCell(q, col);
    } else if (k === "Delete" || k === "Backspace") {
      e.preventDefault();
      const g = at(q, col);
      if (g) remove(g.id);
    } else if (KEYS[k.toLowerCase()] && palette.includes(KEYS[k.toLowerCase()]) && !e.metaKey && !e.ctrlKey) {
      e.preventDefault();
      setTool(KEYS[k.toLowerCase()]);
      if (!at(q, col)) place(KEYS[k.toLowerCase()], q, col);
    } else if (k === "Escape") setSel(null);
  };

  const selG = gates.find((g) => g.id === sel) ?? null;
  const ketStr = shown
    .filter((i) => P[i] > 1e-6)
    .slice(0, 8)
    .map((i) => `${fmtC(state.re[i], state.im[i])}|${ketLabel(i, n)}⟩`)
    .join(" + ");

  // ---------- drawing
  const box = (x: number, y: number, label: string, on: boolean, key: string) => (
    <g key={key}>
      <rect
        x={x - 15}
        y={y - 15}
        width={30}
        height={30}
        rx={5}
        fill="var(--surface)"
        stroke={on ? "var(--accent)" : L.gate.on ? "var(--link-3)" : "var(--ink)"}
        strokeWidth={on || L.gate.on ? 3 : 1.6}
      />
      <text x={x} y={y + 5.5} textAnchor="middle" fontSize={15} fill="var(--ink)" className="font-mono">
        {label}
      </text>
    </g>
  );
  const drawGate = (g: G) => {
    const x = cx(g.col),
      y = cy(g.q);
    const on = g.id === sel;
    const stroke = on ? "var(--accent)" : L.gate.on ? "var(--link-3)" : "var(--ink)";
    const parts: React.ReactNode[] = [];
    if (g.c !== undefined) {
      const yc = cy(g.c);
      parts.push(<line key="l" x1={x} x2={x} y1={yc} y2={y} stroke={stroke} strokeWidth={on ? 3 : 2} />);
      if (g.type === "SWAP") {
        for (const yy of [y, yc]) parts.push(<path key={`s${yy}`} d={`M${x - 7},${yy - 7} L${x + 7},${yy + 7} M${x + 7},${yy - 7} L${x - 7},${yy + 7}`} stroke={stroke} strokeWidth={2.4} />);
      } else {
        parts.push(<circle key="c" cx={x} cy={yc} r={5.5} fill={stroke} />);
        if (g.type === "CNOT")
          parts.push(
            <g key="t">
              <circle cx={x} cy={y} r={12} fill="var(--surface)" stroke={stroke} strokeWidth={2} />
              <path d={`M${x - 12},${y} H${x + 12} M${x},${y - 12} V${y + 12}`} stroke={stroke} strokeWidth={2} />
            </g>,
          );
        else if (g.type === "CZ") parts.push(<circle key="t" cx={x} cy={y} r={5.5} fill={stroke} />);
        else parts.push(box(x, y, g.type === "CS" ? "S" : "T", on, "t"));
      }
    } else if (g.type === "M") {
      const m = measured[g.q];
      parts.push(
        <g key="m">
          <rect x={x - 15} y={y - 15} width={30} height={30} rx={5} fill="var(--surface)" stroke={stroke} strokeWidth={on || L.gate.on ? 3 : 1.6} />
          <path d={`M${x - 10},${y + 6} A11,11 0 0 1 ${x + 10},${y + 6}`} fill="none" stroke="var(--ink)" strokeWidth={1.5} />
          <line x1={x} y1={y + 6} x2={x + (m === 1 ? 7 : -7)} y2={y - 7} stroke="var(--accent)" strokeWidth={2} />
          <text x={x + 19} y={y - 10} fontSize={12} fill="var(--accent)" className="font-mono">
            {m}
          </text>
        </g>,
      );
    } else parts.push(box(x, y, g.type, on, "b"));
    return (
      <g
        key={g.id}
        {...L.gate.props}
        style={{
          touchAction: locked ? undefined : "none",
          cursor: locked ? undefined : "grab",
        }}
        onClick={() => !suppressClick.current && tapCell(g.q, g.col)}
        onPointerDown={(e) => {
          if (locked) return;
          const cell = cellAt(e.clientX, e.clientY);
          dragRef.current = {
            kind: "move",
            id: g.id,
            row: cell?.[0] ?? g.q,
            x0: e.clientX,
            y0: e.clientY,
            moved: false,
          };
        }}
      >
        {parts}
      </g>
    );
  };

  return (
    <Frame
      title={title}
      desc={`${n} qubit${n > 1 ? "s" : ""}, ${gates.length} gates, input |${inputBits}⟩. State: ${ketStr || "0"}.${
        hasM
          ? ` Measured: ${Object.entries(measured)
              .map(([q, b]) => `qubit ${q} = ${b}`)
              .join(", ")}.`
          : ""
      }`}
      controls={
        <>
          {!locked && (
            <div className="flex flex-wrap gap-1.5" role="group" aria-label="gate palette (tap to choose, drag onto a wire)">
              {palette.map((t) => (
                <button
                  key={t}
                  type="button"
                  aria-pressed={tool === t}
                  aria-label={`${t} — ${NAMES[t]} gate`}
                  style={{ touchAction: "none" }}
                  onPointerDown={(e) =>
                    (dragRef.current = {
                      kind: "new",
                      type: t,
                      x0: e.clientX,
                      y0: e.clientY,
                      moved: false,
                    })
                  }
                  onClick={() => {
                    if (suppressClick.current) return;
                    setTool(t);
                    announce(`${NAMES[t]} chosen. Tap a wire to place it.`);
                  }}
                  className="min-w-9 rounded-lg border border-line px-2 py-1.5 font-mono text-sm hover:border-accent aria-pressed:border-accent aria-pressed:text-accent"
                >
                  {t}
                </button>
              ))}
            </div>
          )}
          {selG && !locked && (
            <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="selected gate">
              <span className="text-sm text-muted">{NAMES[selG.type]}:</span>
              <Button onClick={() => update(selG.id, { col: selG.col - 1 })}>◀</Button>
              <Button onClick={() => update(selG.id, { col: selG.col + 1 })}>▶</Button>
              <Button
                onClick={() =>
                  update(selG.id, {
                    q: selG.q - 1,
                    c: selG.c === undefined ? undefined : selG.c - 1,
                  })
                }
              >
                ▲
              </Button>
              <Button
                onClick={() =>
                  update(selG.id, {
                    q: selG.q + 1,
                    c: selG.c === undefined ? undefined : selG.c + 1,
                  })
                }
              >
                ▼
              </Button>
              {selG.c !== undefined && (
                <>
                  <Button
                    onClick={() =>
                      update(selG.id, {
                        q: selG.q - 1 === selG.c ? selG.q - 2 : selG.q - 1,
                      })
                    }
                  >
                    target ▲
                  </Button>
                  <Button
                    onClick={() =>
                      update(selG.id, {
                        q: selG.q + 1 === selG.c ? selG.q + 2 : selG.q + 1,
                      })
                    }
                  >
                    target ▼
                  </Button>
                  <Button onClick={() => update(selG.id, { q: selG.c, c: selG.q })}>⇅ flip</Button>
                </>
              )}
              <Button onClick={() => remove(selG.id)}>🗑 delete</Button>
            </div>
          )}
          <div className="flex flex-wrap items-center gap-1.5">
            {!locked && (
              <>
                <Button onClick={() => setQubits(n - 1)}>− qubit</Button>
                <Button onClick={() => setQubits(n + 1)}>+ qubit</Button>
              </>
            )}
            {hasM && (
              <Button
                onClick={() => {
                  setSeed(seed + 1);
                  announce("New measurement shot.");
                }}
              >
                🎲 new shot
              </Button>
            )}
            {!locked && (
              <Button
                onClick={() => {
                  setN(init.n);
                  setGates(init.gates);
                  setInputs(0);
                  setSel(null);
                  setDj(preset === "deutsch-jozsa" ? oracle : null);
                  announce("Circuit reset.");
                }}
              >
                reset
              </Button>
            )}
          </div>
          {dj && (
            <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="oracle">
              <span className="text-sm text-muted">oracle:</span>
              {ORACLES.map(([o, lab]) => (
                <Button key={o} pressed={dj === o} onClick={() => setOracle(o)}>
                  {lab}
                </Button>
              ))}
            </div>
          )}
          {showPresets && (
            <div className="flex flex-wrap gap-1.5" role="group" aria-label="presets">
              {PRESETS.map(([p, lab]) => (
                <Button key={p} onClick={() => load(p, "balanced-xor")}>
                  {lab}
                </Button>
              ))}
            </div>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="overflow-x-auto" tabIndex={0} aria-label="circuit (scrolls sideways)">
        <svg ref={svgRef} viewBox={`0 0 ${W} ${H}`} className="w-full" style={{ minWidth: Math.min(W, 340 + cols * 18) }} role="group" aria-label={`circuit with ${n} wires`}>
          {/* step numbers */}
          {Array.from({ length: cols }, (_, c) => (
            <text key={c} x={cx(c)} y={14} textAnchor="middle" fontSize={9} fill="var(--muted)" className="font-mono">
              {c + 1}
            </text>
          ))}
          {/* wires + inputs + P(1) */}
          {Array.from({ length: n }, (_, q) => (
            <g key={q}>
              <line x1={X0 - 6} x2={X0 + cols * CW} y1={cy(q)} y2={cy(q)} stroke="var(--muted)" strokeWidth={1.4} />
              <g
                role="button"
                tabIndex={0}
                aria-label={`q${q} |${inputBits[q]}⟩ — input of qubit ${q}, press to flip`}
                aria-pressed={inputBits[q] === "1"}
                onClick={() => flipInput(q)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    flipInput(q);
                  }
                }}
                className="cursor-pointer outline-none [&:focus-visible>rect]:stroke-[var(--accent)]"
              >
                <rect x={6} y={cy(q) - 14} width={58} height={28} rx={6} fill="var(--surface)" stroke="var(--line)" strokeWidth={1.5} />
                <text x={35} y={cy(q) + 5} textAnchor="middle" fontSize={13} fill={inputBits[q] === "1" ? "var(--accent)" : "var(--ink)"} className="font-mono">
                  {`q${q} |${inputBits[q]}⟩`}
                </text>
              </g>
              <text x={X0 + cols * CW + 6} y={cy(q) + 4} fontSize={11} fill="var(--muted)" className="font-mono">
                {`P1 ${Math.round(p1[q] * 100)}%`}
              </text>
            </g>
          ))}
          {/* the grid: one focus stop with a roving cursor */}
          <g
            role="button"
            tabIndex={0}
            aria-roledescription="circuit grid"
            aria-label={`Cursor at qubit ${cur[0]}, step ${cur[1] + 1}: ${at(cur[0], cur[1]) ? NAMES[at(cur[0], cur[1])!.type] : "empty"}. Arrow keys move; Enter places ${NAMES[tool]}${locked ? " (locked)" : ""}; Delete removes; letters H X Y Z S T M C place a gate.`}
            onKeyDown={onGridKey}
            onFocus={() => setFocus(true)}
            onBlur={() => setFocus(false)}
            className="outline-none"
          >
            {Array.from({ length: n }, (_, q) =>
              Array.from({ length: cols }, (_, c) => (
                <rect
                  key={`${q}-${c}`}
                  x={X0 + c * CW + 2}
                  y={Y0 + q * RH + 2}
                  width={CW - 4}
                  height={RH - 4}
                  rx={6}
                  fill="transparent"
                  stroke={locked ? "none" : "var(--line)"}
                  strokeOpacity={0.35}
                  strokeDasharray="2 4"
                  onClick={() => !suppressClick.current && tapCell(q, c)}
                />
              )),
            )}
          </g>
          {/* gates sit on top of the grid (outside the focus stop, so its accessible name stays the label) */}
          {gates.map(drawGate)}
          {focus && <rect x={X0 + cur[1] * CW + 1} y={Y0 + cur[0] * RH + 1} width={CW - 2} height={RH - 2} rx={7} fill="none" stroke="var(--accent)" strokeWidth={2.5} pointerEvents="none" />}
        </svg>
      </div>
      <p className="mt-1 text-xs text-muted" aria-live="polite">
        {locked ? "Circuit locked — tap an input |0⟩ to flip it." : `Placing ${NAMES[tool]}: tap a cell or drag from the palette. Tap a gate to select it.`}
      </p>
      {/* amplitudes & probabilities */}
      <div className="mt-2 grid gap-y-0.5 text-xs sm:text-sm" role="list" aria-label="amplitudes and probabilities">
        <div className="grid grid-cols-[auto_1rem_minmax(0,1fr)_3.6rem_minmax(0,1fr)_2.6rem] items-center gap-x-2 font-mono text-[11px] uppercase tracking-wider text-muted" aria-hidden>
          <span>state</span>
          <span />
          <span className="col-span-2" style={{ color: "var(--link-1)" }}>
            amplitude
          </span>
          <span className="col-span-2" style={{ color: "var(--link-5)" }}>
            probability
          </span>
        </div>
        {shown.map((i) => {
          const re = state.re[i],
            im = state.im[i];
          const mag = Math.hypot(re, im);
          const ang = Math.atan2(im, re);
          const real = Math.abs(im) < 1e-9;
          const sgn = real && re < 0 ? -1 : 1;
          return (
            <div
              key={i}
              role="listitem"
              className="grid grid-cols-[auto_1rem_minmax(0,1fr)_3.6rem_minmax(0,1fr)_2.6rem] items-center gap-x-2 font-mono tabular-nums"
              aria-label={`|${ketLabel(i, n)}⟩ amplitude ${fmtC(re, im)}, probability ${Math.round(P[i] * 1000) / 10}%`}
            >
              <span className="text-ink">|{ketLabel(i, n)}⟩</span>
              <svg viewBox="-10 -10 20 20" className="h-4 w-4" aria-hidden>
                <circle r={9} fill="none" stroke="var(--line)" />
                {mag > 1e-6 && <line x1={0} y1={0} x2={9 * mag * Math.cos(ang)} y2={-9 * mag * Math.sin(ang)} stroke="var(--link-1)" strokeWidth={2} />}
              </svg>
              <span className="relative block h-4" {...L.amp.props}>
                <span className="absolute inset-y-0 left-1/2 w-px bg-line" />
                <span
                  className="absolute inset-y-0.5 rounded-sm"
                  style={{
                    background: "var(--link-1)",
                    opacity: real ? (L.amp.on ? 1 : 0.85) : 0.55,
                    left: sgn < 0 ? `${50 - mag * 50}%` : "50%",
                    width: `${mag * 50}%`,
                    outline: L.amp.on ? "2px solid var(--link-1)" : undefined,
                  }}
                />
              </span>
              <span className="text-right text-[11px] text-muted">{fmtC(re, im)}</span>
              <span className="relative block h-4" {...L.prob.props}>
                <span
                  className="absolute inset-y-0.5 left-0 rounded-sm"
                  style={{
                    background: "var(--link-5)",
                    width: `${P[i] * 100}%`,
                    outline: L.prob.on ? "2px solid var(--link-5)" : undefined,
                  }}
                />
              </span>
              <span className="text-right text-[11px] text-muted">{fmt(P[i] * 100, 1)}%</span>
            </div>
          );
        })}
        {shown.length < P.length && (
          <p className="text-xs text-muted">
            showing the {shown.length} largest of {P.length} amplitudes (the others are smaller)
          </p>
        )}
      </div>
      {drag && (
        <div
          className="pointer-events-none fixed z-50 rounded-md border-2 border-accent bg-surface px-2 py-1 font-mono text-sm text-ink shadow-lg"
          style={{ left: drag.x - 16, top: drag.y - 18 }}
          aria-hidden
        >
          {drag.label}
        </div>
      )}
    </Frame>
  );
}

export const demo: QuantumCircuitProps = { preset: "bell" };
