"use client";
// @visual view
// @height 860
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { HOUSES, SENSES, cleanCount, parseHouse, rooms, vacInit, vacStep, type AgentKind, type House, type Measure, type VacState } from "@/lib/ml/agents";
import { Pills } from "../aiKit";

export type VacuumWorldProps = {
  /** house rows ("." clean, "d" dirty, "#" furniture, "S" start, "D" dirty start) or a preset: "two", "home", "big" */
  house?: string[] | string;
  /** which agent programs race (default all five: random, reflex, model, goal, utility) */
  agents?: AgentKind[];
  /** performance measure: "clean" (+1 per clean room per tick, − battery per move) or "sucked" (+1 per dirt sucked) */
  measure?: Measure;
  /** show a switch between the two measures (default false) */
  measureSwitch?: boolean;
  /** battery cost per move (default 1) */
  moveCost?: number;
  /** chance per tick that a clean room gets dirty again (default 0.02) */
  mess?: number;
  /** show the battery / messiness sliders (default true) */
  sliders?: boolean;
  /** ticks per episode (default 60) */
  ticks?: number;
  seed?: number;
  /** tap rooms to add / remove dirt (default true) */
  editable?: boolean;
  title?: string;
  /**
   * Visual exercise. `on`: "points" (score of `agent`), "lead" (score of `agent` minus the best other racer), "dirty"
   * (dirty rooms at the start, as painted), "dumps" (times `agent` emptied its bag), "tick". Scores count only once
   * the episode has ended.
   */
  task?: TaskSpec & { on?: "points" | "lead" | "dirty" | "dumps" | "tick"; agent?: AgentKind };
};

const INFO: Record<AgentKind, { icon: string; name: string; rule: string; color: string }> = {
  random: { icon: "🎲", name: "Random", rule: "does anything", color: "var(--muted)" },
  reflex: { icon: "⚡", name: "Reflex", rule: "dirty? suck : wander", color: "var(--link-1)" },
  model: { icon: "🧠", name: "Memory", rule: "visits the room it saw longest ago", color: "var(--link-2)" },
  goal: { icon: "🎯", name: "Goal", rule: "plans a route to the nearest dirt", color: "var(--link-3)" },
  utility: { icon: "⚖️", name: "Utility", rule: "picks the plan worth the most points", color: "var(--accent)" },
};
const SENSE_TEXT = { nothing: "senses nothing", room: "senses its own room", house: "sees the whole house" };
const ARROW: Record<string, string> = { up: "↑", right: "→", down: "↓", left: "←", suck: "suck", wait: "wait", dump: "dump!" };

function houseRows(h: VacuumWorldProps["house"]) {
  return Array.isArray(h) ? h : HOUSES[h ?? "home"] ?? HOUSES.home;
}

/**
 * VacuumWorld — five robot vacuums, five agent programs, one messy house each (the same house, the same new dirt).
 * Tap rooms to drop dirt, press Play and watch them race: 🎲 random, ⚡ simple reflex ("dirty? suck, else wander"),
 * 🧠 model-based reflex (remembers when it last saw each room), 🎯 goal-based (sees the house, routes to the
 * nearest dirt) and ⚖️ utility-based (chooses the visiting order, and when to stop, that earns the most points).
 * Fog shows what each robot can NOT perceive (thinner fog = remembered recently); dotted lines are plans. The race
 * chart below plots each score over time. Break it: switch the measure to "dirt sucked" and the utility robot learns
 * to dump its bag and suck it up again. Logic lives in lib/ml/agents.ts. Links: "percept" (1 blue, what it
 * senses), "action" (5 accent, robot + last action), "score" (3 yellow), "memory" (2 green, fog/memory), "dirt" (4 pink).
 */
export function VacuumWorld({
  house: h0, agents = ["random", "reflex", "model", "goal", "utility"], measure: m0 = "clean", measureSwitch = false, moveCost: c0 = 1,
  mess: x0 = 0.02, sliders = true, ticks = 60, seed: s0 = 3, editable = true, title, task,
}: VacuumWorldProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const base = useMemo(() => parseHouse(houseRows(h0)), [h0]);
  const house: House = base.house;
  const [dirt0, setDirt0] = useState<boolean[]>(base.dirt);
  const [measure, setMeasure] = useState<Measure>(m0);
  const [moveCost, setMoveCost] = useState(c0);
  const [mess, setMess] = useState(x0);
  const [seed, setSeed] = useState(s0);
  const opts = useMemo(() => ({ measure, moveCost, mess, seed, ticks }), [measure, moveCost, mess, seed, ticks]);
  // the whole episode, precomputed (tiny), so scrubbing is free
  const episodes = useMemo(() => {
    const out: Record<string, VacState[]> = {};
    for (const a of agents) {
      let s = vacInit(house, dirt0);
      const frames = [s];
      while (s.t < ticks) {
        s = vacStep(house, s, a, opts);
        frames.push(s);
      }
      out[a] = frames;
    }
    return out;
  }, [agents, house, dirt0, opts, ticks]);
  const [t, setT] = useState(() => (reduced ? ticks : 0));
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(6);
  const acc = useRef(0);
  const [cursor, setCursor] = useState(0);
  const [focused, setFocused] = useState(false);
  const pL = useLink("percept");
  const aL = useLink("action");
  const sL = useLink("score");
  const mL = useLink("memory");
  const dL = useLink("dirt");

  const final = agents.map((a) => episodes[a][ticks].points);
  const topScore = Math.max(...final);
  useRaf(playing, (dt) => {
    acc.current += dt * speed;
    const n = Math.floor(acc.current);
    if (!n) return;
    acc.current -= n;
    const nt = Math.min(ticks, t + n);
    setT(nt);
    if (nt >= ticks) {
      setPlaying(false);
      announce(`Time's up. ` + agents.map((a) => `${INFO[a].name} ${fmt(episodes[a][ticks].points, 0)}`).join(", ") + ".");
    }
  });
  const restart = () => {
    setT(reduced ? ticks : 0);
    setPlaying(false);
  };
  const toggleDirt = (c: number) => {
    if (!editable || house.blocked[c]) return;
    const d = dirt0.slice();
    d[c] = !d[c];
    setDirt0(d);
    restart();
    announce(`${d[c] ? "Dirt dropped" : "Dirt removed"} in room ${Math.floor(c / house.cols) + 1}, ${(c % house.cols) + 1}. ${d.filter(Boolean).length} dirty rooms.`);
  };

  const on = task?.on ?? "points";
  const ag = task?.agent ?? agents[agents.length - 1];
  const others = agents.filter((a) => a !== ag).map((a) => episodes[a][ticks].points);
  const ended = t >= ticks;
  const tv =
    on === "dirty" ? dirt0.filter(Boolean).length
    : on === "tick" ? t
    : !ended || !episodes[ag] ? NaN
    : on === "points" ? episodes[ag][ticks].points
    : on === "dumps" ? episodes[ag][ticks].dumps
    : episodes[ag][ticks].points - Math.max(-Infinity, ...others);
  const done = useTask(task, tv);

  const C = 40;
  const W = house.cols * C;
  const H = house.rows * C;
  const lo = Math.min(0, ...agents.flatMap((a) => episodes[a].map((s) => s.points)));
  const hi = Math.max(1, ...agents.flatMap((a) => episodes[a].map((s) => s.points)));
  const CW = 320;
  const CHh = 110;
  const X = (i: number) => 30 + (i / ticks) * (CW - 62);
  const Y = (v: number) => CHh - 16 - ((v - lo) / (hi - lo)) * (CHh - 28);

  const desc = `Tick ${t} of ${ticks}, measure: ${measure === "clean" ? "clean rooms minus battery" : "dirt sucked"}. ` + agents.map((a) => { const s = episodes[a][t]; return `${INFO[a].name}: ${fmt(s.points, 0)} points, ${house.blocked.filter((b, i) => !b && s.dirt[i]).length} dirty rooms`; }).join("; ") + ".";

  return (
    <Frame
      title={title ?? "Five robot vacuums, five ways to think"}
      desc={desc}
      controls={
        <>
          {measureSwitch && <Pills label="Score" value={measure} options={[{ v: "clean" as Measure, label: "clean rooms − battery" }, { v: "sucked" as Measure, label: "dirt sucked up" }]} onChange={(v) => { setMeasure(v); restart(); }} />}
          <Slider label="speed" value={speed} min={1} max={30} onChange={setSpeed} format={(v) => `${v}/s`} />
          {sliders && <Slider label="battery per move" value={moveCost} min={0} max={8} step={0.5} onChange={(v) => { setMoveCost(v); restart(); }} format={(v) => fmt(v, 1)} />}
          {sliders && <Slider label="messiness" value={mess} min={0} max={0.1} step={0.01} onChange={(v) => { setMess(v); restart(); }} format={(v) => `${Math.round(v * 100)}%`} />}
          {sliders && <Button onClick={() => { setSeed((s) => s + 1); restart(); }}>🎲 new luck</Button>}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <PlayButton playing={playing} onToggle={() => { if (reduced) return setT(ticks); if (t >= ticks) setT(0); setPlaying((p) => !p); }} />
        <Button onClick={() => { setPlaying(false); setT(Math.min(ticks, t + 1)); }}>+1 tick</Button>
        <Button onClick={() => { setPlaying(false); setT(ticks); }}>⏭ end</Button>
        <Button onClick={restart}>↺</Button>
        <span className="font-mono text-xs text-muted">tick {t}/{ticks}</span>
      </div>
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
        {agents.map((a, idx) => {
          const s = episodes[a][t];
          const sense = SENSES[a];
          const win = ended && s.points === topScore;
          const rx = (s.pos % house.cols) * C + C / 2;
          const ry = Math.floor(s.pos / house.cols) * C + C / 2;
          const plan = s.plan.map((c, i) => `${i ? "L" : "M"}${(c % house.cols) * C + C / 2},${Math.floor(c / house.cols) * C + C / 2}`).join("");
          return (
            <div key={a} className="min-w-0 rounded-xl border p-1.5" style={{ borderColor: win ? "var(--accent)" : "var(--line)" }}>
              <div className="flex items-baseline justify-between gap-1">
                <span className="truncate text-sm font-bold" style={{ color: INFO[a].color === "var(--muted)" ? "var(--ink)" : INFO[a].color }}>{INFO[a].icon} {INFO[a].name}{win ? " 👑" : ""}</span>
                <span className="font-mono text-sm" style={{ color: "var(--link-3)" }} {...sL.props}>{fmt(s.points, 0)}</span>
              </div>
              <p className="text-[11px] leading-tight text-muted" {...pL.props}>{SENSE_TEXT[sense]} · {INFO[a].rule}</p>
              <div
                role="group"
                tabIndex={editable && idx === 0 ? 0 : undefined}
                aria-label={editable && idx === 0 ? `House. Arrow keys move the cursor (room ${Math.floor(cursor / house.cols) + 1}, ${(cursor % house.cols) + 1}); Enter drops or removes dirt.` : `${INFO[a].name} robot's house`}
                onFocus={() => setFocused(true)}
                onBlur={() => setFocused(false)}
                onKeyDown={editable && idx === 0 ? (e) => {
                  const d: Record<string, [number, number]> = { ArrowUp: [-1, 0], ArrowRight: [0, 1], ArrowDown: [1, 0], ArrowLeft: [0, -1] };
                  if (e.key in d) {
                    e.preventDefault();
                    const r = Math.max(0, Math.min(house.rows - 1, Math.floor(cursor / house.cols) + d[e.key][0]));
                    const c = Math.max(0, Math.min(house.cols - 1, (cursor % house.cols) + d[e.key][1]));
                    setCursor(r * house.cols + c);
                  } else if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    toggleDirt(cursor);
                  }
                } : undefined}
                className="mt-1 rounded-lg outline-offset-2"
              >
              <svg
                viewBox={`-2 -2 ${W + 4} ${H + 4}`}
                className={`block w-full select-none ${editable ? "cursor-pointer" : ""}`}
                aria-hidden
              >
                {house.blocked.map((b, c) => {
                  const x = (c % house.cols) * C;
                  const y = Math.floor(c / house.cols) * C;
                  const fog = sense === "house" ? 0 : sense === "nothing" ? 0.55 : c === s.pos ? 0 : a === "model" ? (s.seen[c] < 0 ? 0.6 : Math.min(0.6, ((s.t - s.seen[c]) / 25) * 0.6)) : 0.6;
                  return (
                    <g key={c} onClick={() => toggleDirt(c)}>
                      <rect x={x + 1} y={y + 1} width={C - 2} height={C - 2} rx={5} fill={b ? "var(--ink)" : "var(--surface-2)"} fillOpacity={b ? 0.5 : 1} stroke="var(--line)" strokeWidth={0.6} />
                      {b && <path d={`M${x + 8},${y + 26}h24v-8h-24z M${x + 8},${y + 18}v-6h4v6 M${x + 28},${y + 18}v-6h4v6`} fill="none" stroke="var(--surface)" strokeWidth={1.5} />}
                      {!b && s.dirt[c] && (
                        <g {...dL.props} fill="var(--link-4)">
                          <circle cx={x + 13} cy={y + 15} r={dL.on ? 4.5 : 3.5} />
                          <circle cx={x + 25} cy={y + 13} r={2.5} />
                          <circle cx={x + 20} cy={y + 25} r={dL.on ? 4 : 3} />
                          <circle cx={x + 29} cy={y + 27} r={2} />
                          <circle cx={x + 11} cy={y + 28} r={1.8} />
                        </g>
                      )}
                      {!b && fog > 0 && <rect {...mL.props} x={x + 1} y={y + 1} width={C - 2} height={C - 2} rx={5} fill="var(--surface)" fillOpacity={mL.on ? fog * 0.6 : fog} stroke={mL.on && a === "model" ? "var(--link-2)" : "none"} />}
                    </g>
                  );
                })}
                {plan && <path d={`M${rx},${ry}${plan.replace(/^M/, "L")}`} fill="none" stroke={INFO[a].color} strokeWidth={2} strokeDasharray="2 4" strokeLinecap="round" pointerEvents="none" />}
                {sense === "room" && <rect x={rx - C / 2 + 2} y={ry - C / 2 + 2} width={C - 4} height={C - 4} rx={5} fill="none" stroke="var(--link-1)" strokeWidth={pL.on ? 3.5 : 1.8} pointerEvents="none" />}
                <g {...aL.props} style={{ transform: `translate(${rx}px, ${ry}px)`, transition: reduced || speed > 12 ? undefined : "transform 150ms ease-out" }} pointerEvents="none">
                  <circle r={aL.on ? 13 : 11.5} fill="var(--accent)" stroke="var(--ink)" strokeWidth={1.2} />
                  <circle r={6} fill="var(--surface)" />
                  <circle cx={2} cy={-1.5} r={2} fill="var(--ink)" />
                  {s.last === "suck" && <path d="M-15,-6a16,16 0 0 1 0,12 M15,-6a16,16 0 0 0 0,12" stroke="var(--link-4)" strokeWidth={1.5} fill="none" />}
                  {s.last === "dump" && <text y={-15} fontSize={11} textAnchor="middle" fill="var(--bad)">!</text>}
                </g>
                {idx === 0 && focused && <rect x={(cursor % house.cols) * C + 3} y={Math.floor(cursor / house.cols) * C + 3} width={C - 6} height={C - 6} rx={5} fill="none" stroke="var(--ink)" strokeWidth={2} strokeDasharray="4 3" pointerEvents="none" />}
              </svg>
              </div>
              <div className="mt-0.5 flex justify-between font-mono text-[11px] text-muted">
                <span style={{ color: aL.on ? "var(--accent)" : undefined }}>{s.last ? ARROW[s.last] : "ready"}</span>
                <span>🔋{s.moves} · {Math.round((cleanCount(house, s.dirt) / rooms(house)) * 100)}% clean</span>
              </div>
            </div>
          );
        })}
      </div>
      <svg viewBox={`0 0 ${CW} ${CHh}`} className="mt-3 w-full max-w-xl" role="img" aria-label={`Score over time. At tick ${t}: ${agents.map((a) => `${INFO[a].name} ${fmt(episodes[a][t].points, 0)}`).join(", ")}.`}>
        <path d={`M30,${Y(0)}H${CW - 10}`} stroke="var(--line)" />
        <text x={4} y={12} fontSize={9} fill="var(--link-3)">score</text>
        <text x={X(ticks)} y={CHh - 3} fontSize={9} textAnchor="end" fill="var(--muted)">tick {ticks}</text>
        {agents.map((a) => {
          const pts = episodes[a].slice(0, t + 1).map((s, i) => `${i ? "L" : "M"}${X(i).toFixed(1)},${Y(s.points).toFixed(1)}`).join("");
          const last = episodes[a][t];
          return (
            <g key={a}>
              <path d={pts} fill="none" stroke={INFO[a].color} strokeWidth={a === "utility" ? 2.4 : 1.8} />
              <text x={X(t) + 3} y={Y(last.points) + 3} fontSize={10}>{INFO[a].icon}</text>
            </g>
          );
        })}
      </svg>
      <p className="mt-1 text-xs text-muted">{editable ? "Tap any room to drop or remove dirt (every house gets the same change). " : ""}Fog = what that robot can&apos;t perceive.</p>
    </Frame>
  );
}

export const demo: VacuumWorldProps = { measureSwitch: true };
