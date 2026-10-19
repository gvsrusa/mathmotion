"use client";
// @visual ssr
// @height 820
import { useId, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, useRaf } from "../shared";
import { AUTOMATA, accepts, runAutomaton, type Automaton } from "@/lib/math/computation";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLesson } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

type PresetName = "even1s" | "div3" | "endsAb" | "endsAbNfa";

export type StateMachineProps = {
  /** starting machine */
  preset?: PresetName;
  /** starting input string */
  input?: string;
  /** show the transition-table editor (DFA presets only) */
  editable?: boolean;
  /** show preset buttons */
  presets?: boolean;
  /** test suite: strings the machine should accept / reject (shows a pass list) */
  tests?: { accept: string[]; reject: string[] };
  title?: string;
  /** on: "accepted" = 1 when the whole input has been read and accepted; "rejected" likewise; "read" = symbols
   *  read; "tests" = test strings passed; "states" = number of states */
  task?: TaskSpec & { on?: "accepted" | "rejected" | "read" | "tests" | "states" };
};

const clone = (m: Automaton): Automaton => ({ ...m, states: m.states.map((s) => ({ ...s })), delta: Object.fromEntries(Object.entries(m.delta).map(([k, v]) => [k, Object.fromEntries(Object.entries(v).map(([a, t]) => [a, [...t]]))])) });

/** A finite automaton you can run and edit. Circles are states (double ring = accepting, arrow = start); an arrow
 *  labelled 1 from p to q means "in p, reading 1, go to q". Feed it a string one symbol at a time: the orange
 *  state is where it is now, the orange arrow is the move just made, and after the last symbol it accepts or
 *  rejects. The editor below changes any arrow, toggles accepting states, adds or removes states. The NFA preset
 *  can be in several states at once (all lit). Presets: even number of 1s, binary multiples of 3, ends with "ab"
 *  (DFA and NFA). Links: "start" (1), "accept" (5), "delta" (2, the transition arrows/table), "input" (3). */
export function StateMachine({ preset = "even1s", input: in0, editable = true, presets = true, tests, title = "State machine", task }: StateMachineProps) {
  const [m, setM] = useState<Automaton>(() => clone(AUTOMATA[preset]));
  const [input, setInput] = useState(in0 ?? (AUTOMATA[preset].alphabet[0] === "a" ? "abab" : "1011"));
  const [pos, setPos] = useState(0);
  const [playing, setPlaying] = useState(false);
  const acc = useRef(0);
  const announce = useAnnounce();
  const uid = useId().replace(/:/g, "");
  const { active, setActive } = useLesson();
  const link = (id: string) => ({ on: active === id, props: { onPointerEnter: () => setActive(id), onPointerLeave: () => setActive(null), "data-link-el": id } });
  const lStart = link("start"),
    lAcc = link("accept"),
    lDelta = link("delta"),
    lIn = link("input");

  const trace = useMemo(() => runAutomaton(m, input), [m, input]);
  const cur = trace[Math.min(pos, input.length)];
  const prev = pos > 0 ? trace[pos - 1] : null;
  const lastSym = pos > 0 ? input[pos - 1] : null;
  const finished = pos >= input.length;
  const isAcc = (id: string) => !!m.states.find((s) => s.id === id)?.accept;
  const accepted = cur.some(isAcc);
  const passes = tests ? tests.accept.filter((s) => accepts(m, s)).length + tests.reject.filter((s) => !accepts(m, s)).length : 0;
  const value =
    task?.on === "rejected" ? (finished && !accepted ? 1 : 0) : task?.on === "read" ? pos : task?.on === "tests" ? passes : task?.on === "states" ? m.states.length : finished && accepted ? 1 : 0;
  const done = useTask(task, value);

  const step = () => {
    if (finished) return false;
    const p = pos + 1;
    setPos(p);
    const now = trace[p];
    if (p === input.length) announce(`Read "${input}". Ended in ${now.join(", ") || "no state"}: ${now.some(isAcc) ? "accepted" : "rejected"}.`);
    else announce(`Read ${input[p - 1]}: now in ${now.join(", ") || "no state"}.`);
    return true;
  };
  useRaf(playing, (dt) => {
    acc.current += dt;
    if (acc.current > 0.6) {
      acc.current = 0;
      if (!step() || pos + 1 >= input.length) setPlaying(false);
    }
  });

  // ---------- layout
  const n = m.states.length;
  const CX = 200,
    CY = 152,
    RAD = n <= 2 ? 100 : 104;
  const raw = m.states.map((s, i) => {
    const a = n === 1 ? Math.PI : Math.PI + (2 * Math.PI * i) / n;
    return [CX + RAD * Math.cos(a), CY + RAD * Math.sin(a) * (n <= 2 ? 0 : 0.8)] as [number, number];
  });
  // centre the drawing's bounding box in the frame
  const sx = (Math.min(...raw.map((p) => p[0])) + Math.max(...raw.map((p) => p[0]))) / 2 - CX;
  const sy = (Math.min(...raw.map((p) => p[1])) + Math.max(...raw.map((p) => p[1]))) / 2 - CY;
  const P = Object.fromEntries(m.states.map((s, i) => [s.id, [raw[i][0] - sx, raw[i][1] - sy]])) as Record<string, [number, number]>;
  const R = 22;
  type Edge = { from: string; to: string; syms: string[] };
  const edges: Edge[] = [];
  for (const s of m.states)
    for (const a of [...m.alphabet, ""])
      for (const t of m.delta[s.id]?.[a] ?? []) {
        const e = edges.find((x) => x.from === s.id && x.to === t);
        if (e) e.syms.push(a || "ε");
        else edges.push({ from: s.id, to: t, syms: [a || "ε"] });
      }
  const hot = (e: Edge) => !!prev && !!lastSym && prev.includes(e.from) && e.syms.includes(lastSym) && cur.includes(e.to);
  const drawEdge = (e: Edge, k: number) => {
    const [x1, y1] = P[e.from];
    const [x2, y2] = P[e.to];
    const on = hot(e);
    const stroke = on ? "var(--accent)" : lDelta.on ? "var(--link-2)" : "var(--ink)";
    const sw = on ? 3 : lDelta.on ? 2.6 : 1.5;
    let d: string, lx: number, ly: number;
    if (e.from === e.to) {
      // loop pointing away from the centre
      const ang = Math.hypot(x1 - CX, y1 - CY) < 1 ? -Math.PI / 2 : Math.atan2(y1 - CY, x1 - CX);
      const ux = Math.cos(ang),
        uy = Math.sin(ang);
      const bx = x1 + ux * R,
        by = y1 + uy * R;
      const px = -uy,
        py = ux;
      const c1 = [bx + ux * 42 + px * 26, by + uy * 42 + py * 26];
      const c2 = [bx + ux * 42 - px * 26, by + uy * 42 - py * 26];
      d = `M${x1 + (ux * Math.cos(0.5) - uy * Math.sin(0.5)) * R},${y1 + (uy * Math.cos(0.5) + ux * Math.sin(0.5)) * R} C${c1[0]},${c1[1]} ${c2[0]},${c2[1]} ${x1 + (ux * Math.cos(-0.5) - uy * Math.sin(-0.5)) * R},${y1 + (uy * Math.cos(-0.5) + ux * Math.sin(-0.5)) * R}`;
      lx = bx + ux * 44;
      ly = by + uy * 44 + 4;
    } else {
      const dx = x2 - x1,
        dy = y2 - y1;
      const L = Math.hypot(dx, dy);
      const nx = -dy / L,
        ny = dx / L;
      const bend = 26;
      const mx = (x1 + x2) / 2 + nx * bend,
        my = (y1 + y2) / 2 + ny * bend;
      const a1 = Math.atan2(my - y1, mx - x1),
        a2 = Math.atan2(my - y2, mx - x2);
      d = `M${x1 + R * Math.cos(a1)},${y1 + R * Math.sin(a1)} Q${mx},${my} ${x2 + (R + 2) * Math.cos(a2)},${y2 + (R + 2) * Math.sin(a2)}`;
      lx = (x1 + x2) / 2 + nx * (bend * 0.5 + 12);
      ly = (y1 + y2) / 2 + ny * (bend * 0.5 + 12) + 4;
    }
    return (
      <g key={k} {...lDelta.props}>
        <path d={d} fill="none" stroke={stroke} strokeWidth={sw} markerEnd={`url(#${uid}${on ? "h" : "a"})`} />
        <text x={lx} y={ly} fontSize={15} textAnchor="middle" fill={on ? "var(--accent)" : "var(--ink)"} className="font-mono">
          {e.syms.join(",")}
        </text>
      </g>
    );
  };

  // ---------- editing
  const edit = (fn: (d: Automaton) => void) => {
    const d = clone(m);
    fn(d);
    setM(d);
    setPos(0);
    setPlaying(false);
  };
  const addState = () =>
    edit((d) => {
      let k = 0;
      while (d.states.some((s) => s.id === `q${k}`)) k++;
      const id = `q${k}`;
      d.states.push({ id, accept: false });
      d.delta[id] = Object.fromEntries(d.alphabet.map((a) => [a, [id]]));
    });
  const removeState = () =>
    edit((d) => {
      if (d.states.length <= 1) return;
      const gone = d.states.pop()!.id;
      delete d.delta[gone];
      for (const s of d.states) for (const a of d.alphabet) d.delta[s.id][a] = d.delta[s.id][a].map((t) => (t === gone ? d.start : t));
    });
  const loadPreset = (p: PresetName) => {
    const d = clone(AUTOMATA[p]);
    setM(d);
    setInput(d.alphabet[0] === "a" ? "abab" : "1011");
    setPos(0);
    setPlaying(false);
  };
  const canEdit = editable && !m.nfa;
  const setIn = (s: string) => {
    setInput([...s].filter((ch) => m.alphabet.includes(ch)).join("").slice(0, 16));
    setPos(0);
    setPlaying(false);
  };
  const W = 400;
  const cellW = Math.min(24, (W - 20) / Math.max(1, input.length));

  return (
    <Frame
      title={title}
      desc={`${m.nfa ? "NFA" : "DFA"} with states ${m.states.map((s) => `${s.id}${s.accept ? " (accepting)" : ""}`).join(", ")}; start ${m.start}. Input "${input}", read ${pos} symbols, now in ${cur.join(", ") || "no state"}.${finished ? (accepted ? " Accepted." : " Rejected.") : ""}`}
      controls={
        <>
          <div className="flex flex-wrap items-center gap-2">
            <label className="flex items-center gap-2 text-sm" {...lIn.props}>
              <span style={{ color: "var(--link-3)" }}>input</span>
              <input
                value={input}
                onChange={(e) => setIn(e.target.value)}
                aria-label={`input string over ${m.alphabet.join(", ")}`}
                className="w-36 rounded border border-line bg-surface px-2 py-1 font-mono"
                inputMode={m.alphabet[0] === "0" ? "numeric" : "text"}
              />
            </label>
            {m.alphabet.map((a) => (
              <Button key={a} onClick={() => setIn(input + a)}>
                +{a}
              </Button>
            ))}
            <Button onClick={() => setIn(input.slice(0, -1))}>⌫</Button>
          </div>
          <div className="flex flex-wrap gap-2">
            <Button onClick={step}>step ▸</Button>
            <PlayButton
              playing={playing}
              onToggle={() => {
                if (finished) setPos(0);
                setPlaying(!playing);
              }}
            />
            <Button
              onClick={() => {
                setPos(input.length);
                announce(`Ended in ${trace[input.length].join(", ") || "no state"}: ${trace[input.length].some(isAcc) ? "accepted" : "rejected"}.`);
              }}
            >
              ⏭ run all
            </Button>
            <Button
              onClick={() => {
                setPos(0);
                setPlaying(false);
              }}
            >
              ↺ reset
            </Button>
          </div>
          {presets && (
            <div className="flex flex-wrap gap-2" role="group" aria-label="presets">
              <Button onClick={() => loadPreset("even1s")}>even # of 1s</Button>
              <Button onClick={() => loadPreset("div3")}>divisible by 3</Button>
              <Button onClick={() => loadPreset("endsAb")}>ends with ab</Button>
              <Button onClick={() => loadPreset("endsAbNfa")}>NFA: ends with ab</Button>
            </div>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox={`0 0 ${W} 340`} className="w-full" role="img" aria-label="state diagram">
        <defs>
          {(["a", "h"] as const).map((k) => (
            <marker key={k} id={`${uid}${k}`} viewBox="0 0 10 10" refX={9} refY={5} markerWidth={7} markerHeight={7} orient="auto-start-reverse">
              <path d="M0,0 L10,5 L0,10 Z" fill={k === "h" ? "var(--accent)" : lDelta.on ? "var(--link-2)" : "var(--ink)"} />
            </marker>
          ))}
        </defs>
        {edges.map(drawEdge)}
        {/* start arrow */}
        {P[m.start] && (
          <g {...lStart.props}>
            <line x1={P[m.start][0] - R - 30} y1={P[m.start][1] - 30} x2={P[m.start][0] - R * 0.75} y2={P[m.start][1] - R * 0.6} stroke="var(--link-1)" strokeWidth={lStart.on ? 4 : 2.2} markerEnd={`url(#${uid}a)`} />
            <text x={P[m.start][0] - R - 30} y={P[m.start][1] - 37} fontSize={14} fill="var(--link-1)" textAnchor="middle">
              start
            </text>
          </g>
        )}
        {m.states.map((s) => {
          const [x, y] = P[s.id];
          const lit = cur.includes(s.id);
          return (
            <g key={s.id} {...(s.accept ? lAcc.props : {})}>
              <circle cx={x} cy={y} r={R} fill={lit ? "var(--accent)" : "var(--surface)"} stroke={s.accept ? "var(--link-5)" : "var(--ink)"} strokeWidth={s.accept && lAcc.on ? 4 : 2} />
              {s.accept && <circle cx={x} cy={y} r={R - 5} fill="none" stroke={lit ? "var(--surface)" : "var(--link-5)"} strokeWidth={s.accept && lAcc.on ? 3 : 1.5} />}
              <text x={x} y={y + 5} fontSize={s.id.length > 3 ? 14 : 16} textAnchor="middle" fill={lit ? "var(--surface)" : "var(--ink)"} className="font-mono">
                {s.id}
              </text>
            </g>
          );
        })}
        {/* input tape */}
        <g {...lIn.props}>
          {[...input].map((ch, i) => (
            <g key={i}>
              <rect x={10 + i * cellW} y={302} width={cellW - 2} height={26} rx={4} fill={i < pos ? "color-mix(in srgb, var(--link-3) 25%, transparent)" : "var(--surface)"} stroke={i === pos ? "var(--accent)" : lIn.on ? "var(--link-3)" : "var(--line)"} strokeWidth={i === pos ? 2.5 : 1} />
              <text x={10 + i * cellW + (cellW - 2) / 2} y={320} fontSize={14} textAnchor="middle" fill={i < pos ? "var(--muted)" : "var(--ink)"} className="font-mono">
                {ch}
              </text>
            </g>
          ))}
          {input.length === 0 && (
            <text x={10} y={320} fontSize={14} fill="var(--muted)">
              (empty string ε)
            </text>
          )}
        </g>
        {finished && (
          <text x={W - 10} y={30} fontSize={18} textAnchor="end" fill={accepted ? "var(--ok)" : "var(--bad)"} fontWeight={700}>
            {accepted ? "ACCEPT ✓" : "REJECT ✗"}
          </text>
        )}
        <text x={W - 10} y={50} fontSize={14} textAnchor="end" fill="var(--muted)">
          read {pos}/{input.length}
        </text>
      </svg>
      <div className="mt-2 overflow-x-auto" tabIndex={0} aria-label="transition table" {...lDelta.props}>
        <table className="mx-auto font-mono text-sm">
          <thead>
            <tr className="text-muted">
              <th className="px-2 font-normal">state</th>
              {m.alphabet.map((a) => (
                <th key={a} className="px-2 font-normal" style={{ color: "var(--link-2)" }}>
                  on {a}
                </th>
              ))}
              <th className="px-2 font-normal" style={{ color: "var(--link-5)" }}>
                accept?
              </th>
            </tr>
          </thead>
          <tbody>
            {m.states.map((s) => (
              <tr key={s.id} className={cur.includes(s.id) ? "bg-[color-mix(in_srgb,var(--accent)_18%,transparent)]" : ""}>
                <td className="px-2">
                  {s.id === m.start ? "→" : ""}
                  {s.id}
                </td>
                {m.alphabet.map((a) => (
                  <td key={a} className="px-2 text-center">
                    {canEdit ? (
                      <select
                        aria-label={`from ${s.id} on ${a}`}
                        value={m.delta[s.id][a][0]}
                        onChange={(e) => edit((d) => (d.delta[s.id][a] = [e.target.value]))}
                        className="rounded border border-line bg-surface px-1 py-0.5"
                      >
                        {m.states.map((t) => (
                          <option key={t.id}>{t.id}</option>
                        ))}
                      </select>
                    ) : (
                      m.nfa ? ((m.delta[s.id]?.[a] ?? []).length ? `{${m.delta[s.id][a].join(",")}}` : "∅") : (m.delta[s.id]?.[a]?.[0] ?? "")
                    )}
                  </td>
                ))}
                <td className="px-2 text-center">
                  {canEdit ? (
                    <input type="checkbox" aria-label={`${s.id} accepting`} checked={s.accept} onChange={() => edit((d) => (d.states.find((x) => x.id === s.id)!.accept = !s.accept))} />
                  ) : s.accept ? (
                    "yes"
                  ) : (
                    "no"
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {canEdit && (
        <div className="mt-2 flex flex-wrap justify-center gap-2">
          <Button onClick={addState}>+ state</Button>
          <Button onClick={removeState}>− last state</Button>
        </div>
      )}
      {tests && (
        <div className="mt-3 text-sm">
          <p className="mb-1 text-muted">
            Tests passed: <span className="font-mono">{passes}/{tests.accept.length + tests.reject.length}</span>
          </p>
          <ul className="flex flex-wrap gap-2 font-mono">
            {[...tests.accept.map((s) => [s, true] as const), ...tests.reject.map((s) => [s, false] as const)].map(([s, want]) => {
              const ok = accepts(m, s) === want;
              return (
                <li key={s + want} className={`rounded border px-2 py-0.5 ${ok ? "border-ok text-ok" : "border-bad text-bad"}`}>
                  {s || "ε"} {want ? "accept" : "reject"} {ok ? "✓" : "✗"}
                </li>
              );
            })}
          </ul>
        </div>
      )}
    </Frame>
  );
}

export const demo: StateMachineProps = { preset: "div3", input: "110" };
