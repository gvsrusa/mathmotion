"use client";
// @visual ssr
// @height 640
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, useRaf } from "../shared";
import { TMS, countSymbol, tmInit, tmStep, type TMConfig } from "@/lib/math/computation";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLesson } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

type PresetName = "increment" | "unaryAdd" | "palindrome" | "bb2" | "bb3" | "forever";
const LABEL: Record<PresetName, string> = { increment: "binary +1", unaryAdd: "unary add", palindrome: "palindrome?", bb2: "busy beaver 2", bb3: "busy beaver 3", forever: "runaway" };

export type TuringMachineSimProps = {
  preset?: PresetName;
  /** starting tape contents (default: the preset's example) */
  input?: string;
  /** step limit before giving up (10–5000) */
  limit?: number;
  /** show preset buttons */
  presets?: boolean;
  /** let the learner type a new tape */
  editableInput?: boolean;
  /** task "accept" only counts when the starting tape has at least this many symbols (default 0) */
  minInput?: number;
  title?: string;
  /** on: "steps" = steps taken once halted (NaN while running); "ones" = 1s on the tape; "halted" = 1 when halted;
   *  "accept" = 1 when halted in state accept; "gaveUp" = 1 when the step limit was hit without halting */
  task?: TaskSpec & { on?: "steps" | "ones" | "halted" | "accept" | "gaveUp" };
};

const SPEEDS = [2, 6, 20, 80];

/** A Turing machine: an infinite tape of cells, a read/write head (orange) and a finite table of rules. Each step
 *  reads the symbol under the head, looks up the rule for (state, symbol), writes, moves one cell left or right and
 *  changes state. The rule table highlights the rule about to fire. A step counter with an adjustable limit shows
 *  the halting problem in miniature: when the limit is hit you cannot tell "slow" from "never". Presets: binary
 *  increment, unary addition, palindrome checker, 2- and 3-state busy beavers, and a machine that never halts.
 *  Links: "head" (5), "state" (1), "rule" (2), "tape" (3). */
export function TuringMachineSim({ preset = "increment", input, limit: lim0 = 200, presets = true, editableInput = true, minInput = 0, title = "Turing machine", task }: TuringMachineSimProps) {
  const [name, setName] = useState<PresetName>(preset);
  const spec = TMS[name];
  const m = spec.m;
  const [tapeIn, setTapeIn] = useState(input ?? TMS[preset].input);
  const [limit, setLimit] = useState(Math.max(10, Math.min(5000, lim0)));
  const [c, setC] = useState<TMConfig>(() => tmInit(TMS[preset].m, input ?? TMS[preset].input));
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const acc = useRef(0);
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const { active, setActive } = useLesson();
  const link = (id: string) => ({ on: active === id, props: { onPointerEnter: () => setActive(id), onPointerLeave: () => setActive(null), "data-link-el": id } });
  const lHead = link("head"),
    lState = link("state"),
    lRule = link("rule"),
    lTape = link("tape");

  const gaveUp = !c.halted && c.steps >= limit;
  const ones = countSymbol(c);
  const value =
    task?.on === "ones" ? ones : task?.on === "halted" ? (c.halted ? 1 : 0) : task?.on === "accept" ? (c.halted && c.state === "accept" && tapeIn.length >= minInput ? 1 : 0) : task?.on === "gaveUp" ? (gaveUp ? 1 : 0) : c.halted ? c.steps : NaN;
  const done = useTask(task, value);

  const describe = (x: TMConfig) => (x.halted ? `Halted in state ${x.state} after ${x.steps} steps.` : x.steps >= limit ? `Gave up after ${limit} steps: still running.` : `Step ${x.steps}, state ${x.state}.`);
  const advance = (k: number) => {
    let x = c;
    for (let i = 0; i < k && !x.halted && x.steps < limit; i++) x = tmStep(m, x);
    setC(x);
    if (x.halted || x.steps >= limit) {
      setPlaying(false);
      announce(describe(x));
    }
    return x;
  };
  useRaf(playing, (dt) => {
    acc.current += dt * SPEEDS[speed];
    const k = Math.floor(acc.current);
    if (k > 0) {
      acc.current -= k;
      advance(k);
    }
  });
  const reset = (nm = name, tin = tapeIn) => {
    setPlaying(false);
    setC(tmInit(TMS[nm].m, tin));
  };
  const load = (nm: PresetName) => {
    setName(nm);
    setTapeIn(TMS[nm].input);
    reset(nm, TMS[nm].input);
  };

  // symbols & states for the rule grid
  const { states, syms } = useMemo(() => {
    const st: string[] = [m.start];
    const sy: string[] = [];
    for (const [k, [w, , nx]] of Object.entries(m.rules)) {
      const [s, r] = k.split(",");
      for (const v of [s, nx]) if (!st.includes(v)) st.push(v);
      for (const v of [r, w]) if (!sy.includes(v)) sy.push(v);
    }
    sy.sort((a, b) => (a === m.blank ? 1 : b === m.blank ? -1 : a.localeCompare(b)));
    return { states: st, syms: sy };
  }, [m]);
  const under = c.tape.get(c.head) ?? m.blank;
  const nextRule = c.halted ? null : `${c.state},${under}`;

  // tape window centred on the head
  const CELLS = 11;
  const CW = 35;
  const HX = 5 + Math.floor(CELLS / 2) * CW + (CW - 2) / 2;
  const left = c.head - Math.floor(CELLS / 2);
  const show = (s: string) => (s === "_" ? "␣" : s);

  return (
    <Frame
      title={title}
      desc={`${LABEL[name]} machine. ${describe(c)} Head on cell ${c.head} reading ${under}. ${ones} ones on the tape.`}
      controls={
        <>
          <div className="flex flex-wrap gap-2">
            <Button onClick={() => advance(1)}>step ▸</Button>
            <PlayButton
              playing={playing}
              onToggle={() => {
                if (reduced) return void advance(limit);
                if (c.halted || gaveUp) reset();
                setPlaying(!playing);
              }}
            />
            <Button onClick={() => advance(limit)}>⏭ run to limit</Button>
            <Button onClick={() => reset()}>↺ reset</Button>
          </div>
          <Slider label="speed" value={speed} min={0} max={3} onChange={setSpeed} format={(v) => `${SPEEDS[v]}/s`} />
          <Slider label="step limit" value={limit} min={10} max={1000} step={10} onChange={setLimit} />
          {editableInput && (
            <label className="flex items-center gap-2 text-sm">
              <span style={{ color: "var(--link-3)" }}>tape</span>
              <input
                value={tapeIn}
                onChange={(e) => {
                  const v = e.target.value.replace(/\s/g, "").slice(0, 24);
                  setTapeIn(v);
                  reset(name, v);
                }}
                aria-label="starting tape"
                className="w-36 rounded border border-line bg-surface px-2 py-1 font-mono"
              />
            </label>
          )}
          {presets && (
            <div className="flex flex-wrap gap-2" role="group" aria-label="machines">
              {(Object.keys(LABEL) as PresetName[]).map((k) => (
                <Button key={k} pressed={name === k} onClick={() => load(k)}>
                  {LABEL[k]}
                </Button>
              ))}
            </div>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <p className="mb-2 text-sm text-muted">{spec.note}</p>
      <svg viewBox="0 0 400 118" className="w-full" role="img" aria-label="tape and head">
        <g {...lTape.props}>
          {Array.from({ length: CELLS }, (_, i) => {
            const idx = left + i;
            const s = c.tape.get(idx) ?? m.blank;
            const at = idx === c.head;
            return (
              <g key={idx}>
                <rect x={5 + i * CW} y={52} width={CW - 2} height={34} rx={4} fill={at ? "color-mix(in srgb, var(--accent) 20%, var(--surface))" : "var(--surface)"} stroke={at ? "var(--accent)" : lTape.on ? "var(--link-3)" : "var(--line)"} strokeWidth={at ? 2.5 : 1} />
                <text x={5 + i * CW + (CW - 2) / 2} y={76} fontSize={19} textAnchor="middle" fill={s === m.blank ? "var(--muted)" : "var(--ink)"} className="font-mono">
                  {show(s)}
                </text>
                {idx % 5 === 0 && (
                  <text x={5 + i * CW + (CW - 2) / 2} y={103} fontSize={13} textAnchor="middle" fill="var(--muted)" className="font-mono">
                    {idx}
                  </text>
                )}
              </g>
            );
          })}
          
        </g>
        <g {...lHead.props}>
          <path d={`M${HX - 9},30 h18 l-9,16 Z`} fill="var(--accent)" stroke="var(--accent)" strokeWidth={lHead.on ? 3 : 1} />
        </g>
        <g {...lState.props}>
          <text x={HX} y={22} fontSize={15} textAnchor="middle" fill="var(--link-1)" fontWeight={lState.on ? 700 : 400} className="font-mono">
            {c.state}
          </text>
        </g>
        <text x={6} y={16} fontSize={14} fill="var(--ink)" className="font-mono">
          steps {c.steps}
        </text>
        <text x={6} y={34} fontSize={14} fill="var(--ink)" className="font-mono">
          1s {ones}
        </text>
        <text x={394} y={18} fontSize={14} textAnchor="end" fill={c.halted ? "var(--ok)" : gaveUp ? "var(--bad)" : "var(--muted)"} fontWeight={c.halted || gaveUp ? 700 : 400}>
          {c.halted ? `HALT (${c.state})` : gaveUp ? "gave up" : "running"}
        </text>
        {gaveUp && (
          <text x={394} y={36} fontSize={13} textAnchor="end" fill="var(--muted)">
            halts later? never?
          </text>
        )}
      </svg>
      <div className="mt-2 overflow-x-auto" tabIndex={0} aria-label="rule table" {...lRule.props}>
        <table className="mx-auto font-mono text-xs sm:text-sm">
          <thead>
            <tr className="text-muted">
              <th className="px-2 text-left font-normal">state / read</th>
              {syms.map((s) => (
                <th key={s} className="px-2 font-normal" style={{ color: "var(--link-3)" }}>
                  {show(s)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {states.map((s) => (
              <tr key={s}>
                <td className="px-2" style={{ color: s === c.state ? "var(--link-1)" : undefined, fontWeight: s === c.state ? 700 : 400 }}>
                  {s}
                  {m.halt.includes(s) ? " (halt)" : ""}
                </td>
                {syms.map((r) => {
                  const k = `${s},${r}`;
                  const rule = m.rules[k];
                  const isNext = k === nextRule;
                  const isLast = k === c.rule;
                  return (
                    <td
                      key={r}
                      className="whitespace-nowrap px-2 text-center"
                      style={{
                        color: isNext ? "var(--accent)" : rule ? (lRule.on ? "var(--link-2)" : "var(--ink)") : "var(--muted)",
                        outline: isNext ? "2px solid var(--accent)" : isLast ? "1px dashed var(--muted)" : undefined,
                        borderRadius: 4,
                      }}
                    >
                      {rule ? `${show(rule[0])} ${rule[1]} ${rule[2]}` : "·"}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
        <p className="mt-1 text-center text-xs text-muted">cell = write · move (L/R/S) · next state — orange: rule about to fire</p>
      </div>
    </Frame>
  );
}

export const demo: TuringMachineSimProps = { preset: "bb3" };
