"use client";
// @visual ssr
// @height 560
import { useRef, useState } from "react";
import { Button, Frame, Slider } from "../shared";
import { SimButtons, pct } from "./parts";
import { useSim } from "./useSim";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { makeRng, montyHallGame } from "@/lib/math/probability";

export type MontyHallProps = {
  /** number of doors (3–10); the host always leaves exactly two closed */
  doors?: number;
  /** allow changing the number of doors */
  doorSlider?: boolean;
  seed?: number;
  title?: string;
  /** on: "played" = games you finished, "switchRate" = simulated switch win share, "sims" = simulated games */
  task?: TaskSpec & { on?: "played" | "switchRate" | "sims" };
};

type Phase = "pick" | "decide" | "done";
type Game = { car: number; pick: number; open: boolean[]; phase: Phase; final: number; switched: boolean };

/** Play Monty Hall: pick a door, the host opens goat doors, then stick or switch. Your own tally sits beside a
 *  seeded simulation of thousands of games (both strategies, same random stream) whose win rates settle on 1/n and
 *  (n−1)/n. Links: "stick" (1), "switch" (5). */
export function MontyHall({ doors: d0 = 3, doorSlider = false, seed = 3, title = "Monty Hall: stick or switch?", task }: MontyHallProps) {
  const [n, setN] = useState(Math.max(3, Math.min(10, d0)));
  const rng = useRef(makeRng(seed + 101));
  const newGame = (k: number): Game => ({ car: rng.current.int(k), pick: -1, open: new Array(k).fill(false), phase: "pick", final: -1, switched: false });
  // the first car position comes from its own seeded stream (refs are not read during render)
  const [g, setG] = useState<Game>(() => ({ car: makeRng(seed + 57).int(n), pick: -1, open: new Array(n).fill(false), phase: "pick", final: -1, switched: false }));
  const [tally, setTally] = useState({ stick: [0, 0], swap: [0, 0] }); // [played, won]
  const announce = useAnnounce();
  const lStick = useLink("stick");
  const lSwitch = useLink("switch");
  const sim = useSim({
    seed,
    init: () => ({ stick: 0, swap: 0 }),
    step: (s, r) => {
      if (montyHallGame(r, false, n)) s.stick++;
      if (montyHallGame(r, true, n)) s.swap++;
    },
  });
  const played = tally.stick[0] + tally.swap[0];
  const swRate = sim.count ? sim.state.swap / sim.count : NaN;
  const stRate = sim.count ? sim.state.stick / sim.count : NaN;
  const value = task?.on === "switchRate" ? swRate : task?.on === "sims" ? sim.count : played;
  const done = useTask(task, value);

  const pick = (i: number) => {
    if (g.phase !== "pick") return;
    // host leaves closed: your door and one other (the car if you missed it)
    const others = Array.from({ length: n }, (_, j) => j).filter((j) => j !== i);
    const keep = i === g.car ? others[rng.current.int(others.length)] : g.car;
    const open = Array.from({ length: n }, (_, j) => j !== i && j !== keep);
    setG({ ...g, pick: i, open, phase: "decide" });
    announce(`You picked door ${i + 1}. The host opened ${n - 2} goat door${n > 3 ? "s" : ""}. Door ${keep + 1} is still closed. Stick or switch?`);
  };
  const decide = (sw: boolean) => {
    const other = g.open.findIndex((o, j) => !o && j !== g.pick);
    const final = sw ? other : g.pick;
    const win = final === g.car;
    setG({ ...g, final, phase: "done", switched: sw });
    setTally((t) => {
      const key = sw ? "swap" : "stick";
      const [p, w] = t[key];
      return { ...t, [key]: [p + 1, w + (win ? 1 : 0)] };
    });
    announce(win ? `You ${sw ? "switched" : "stuck"} and won the car!` : `You ${sw ? "switched" : "stuck"} and got a goat. The car was behind door ${g.car + 1}.`);
  };
  const setDoors = (k: number) => {
    setN(k);
    setG(newGame(k));
    setTally({ stick: [0, 0], swap: [0, 0] });
    sim.reset();
  };

  const DW = Math.min(90, 380 / n - 8);
  const gap = (400 - n * DW) / (n + 1);
  const doorX = (i: number) => 10 + gap + i * (DW + gap);
  const msg =
    g.phase === "pick"
      ? "Pick a door."
      : g.phase === "decide"
        ? "The host opened goat doors. Stick or switch?"
        : g.final === g.car
          ? `Car! You ${g.switched ? "switched" : "stuck"}.`
          : `Goat. You ${g.switched ? "switched" : "stuck"}.`;

  const bar = (y: number, label: string, rate: number, theory: number, color: string, link: ReturnType<typeof useLink>) => (
    <g {...link.props}>
      <text x={10} y={y + 15} fontSize={14.5} fill={color}>{label}</text>
      <rect x={80} y={y} width={300} height={20} fill="none" stroke="var(--line)" />
      <rect x={80} y={y} width={300 * (Number.isFinite(rate) ? rate : 0)} height={20} fill={color} fillOpacity={link.on ? 1 : 0.7} />
      <line x1={80 + 300 * theory} x2={80 + 300 * theory} y1={y - 4} y2={y + 24} stroke="var(--ink)" strokeDasharray="3 2" />
      <text x={384} y={y + 15} fontSize={14.5} fill="var(--ink)" className="font-mono">{pct(rate, 0)}</text>
    </g>
  );

  return (
    <Frame
      title={title}
      desc={`${n} doors. ${msg} Your games: stick ${tally.stick[1]} of ${tally.stick[0]} won, switch ${tally.swap[1]} of ${tally.swap[0]} won. Simulated ${sim.count} games: stick wins ${pct(stRate)}, switch wins ${pct(swRate)}.`}
      controls={
        <>
          {g.phase === "decide" && (
            <div className="flex gap-2">
              <Button onClick={() => decide(false)}>Stick with {g.pick + 1}</Button>
              <Button onClick={() => decide(true)}>Switch</Button>
            </div>
          )}
          {g.phase === "done" && <Button onClick={() => setG(newGame(n))}>Play again</Button>}
          {doorSlider && <Slider label="doors" value={n} min={3} max={10} onChange={setDoors} />}
          <SimButtons count={sim.count} running={sim.running} onRun={sim.run} onReset={() => sim.reset()} onStop={sim.stop} noun="simulated games" steps={[10, 100, 1000, 10000]} slow={15} />
          <p className="w-full font-mono text-sm tabular-nums">
            You: <span style={{ color: "var(--link-1)" }}>stick {tally.stick[1]}/{tally.stick[0]}</span> ·{" "}
            <span style={{ color: "var(--link-5)" }}>switch {tally.swap[1]}/{tally.swap[0]}</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <p className="mb-1 text-sm" aria-live="polite">{msg}</p>
      <svg viewBox="0 0 420 300" className="w-full max-w-xl">
        {Array.from({ length: n }, (_, i) => {
          const x = doorX(i);
          const open = g.open[i] || g.phase === "done";
          const isCar = i === g.car;
          const picked = i === (g.phase === "done" ? g.final : g.pick);
          return (
            <g
              key={i}
              role="button"
              tabIndex={g.phase === "pick" ? 0 : -1}
              aria-label={`Door ${i + 1}${open ? (isCar ? ": car" : ": goat") : ""}${picked ? ", your pick" : ""}`}
              aria-disabled={g.phase !== "pick"}
              onClick={() => pick(i)}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  pick(i);
                }
              }}
              className={g.phase === "pick" ? "cursor-pointer outline-none [&:focus-visible>rect]:stroke-[var(--accent)]" : ""}
            >
              <rect x={x} y={20} width={DW} height={130} rx={4} fill={open ? "transparent" : "var(--surface)"} stroke={picked ? "var(--accent)" : "var(--ink)"} strokeWidth={picked ? 3 : 1.5} />
              {open ? (
                isCar ? (
                  <g transform={`translate(${x + DW / 2} 110)`}>
                    <rect x={-DW * 0.38} y={-14} width={DW * 0.76} height={16} rx={5} fill="var(--accent)" />
                    <rect x={-DW * 0.22} y={-26} width={DW * 0.44} height={14} rx={5} fill="var(--accent)" />
                    <circle cx={-DW * 0.22} cy={4} r={Math.max(3, DW * 0.07)} fill="var(--ink)" />
                    <circle cx={DW * 0.22} cy={4} r={Math.max(3, DW * 0.07)} fill="var(--ink)" />
                    <text y={30} fontSize={14.5} fill="var(--accent)" textAnchor="middle">car</text>
                  </g>
                ) : (
                  <text x={x + DW / 2} y={112} fontSize={Math.min(15, DW / 2.1)} fill="var(--muted)" textAnchor="middle">goat</text>
                )
              ) : (
                <>
                  <text x={x + DW / 2} y={78} fontSize={Math.min(26, DW / 2)} fill="var(--ink)" textAnchor="middle" className="font-mono">{i + 1}</text>
                  <circle cx={x + DW - 9} cy={90} r={2.5} fill="var(--muted)" />
                </>
              )}
              {picked && <text x={x + DW / 2} y={168} fontSize={14.5} fill="var(--accent)" textAnchor="middle">you</text>}
            </g>
          );
        })}
        <text x={10} y={200} fontSize={14.5} fill="var(--muted)">simulated win rate (dashed = theory {`1/${n}`} and {`${n - 1}/${n}`})</text>
        {bar(214, "stick", stRate, 1 / n, "var(--link-1)", lStick)}
        {bar(250, "switch", swRate, (n - 1) / n, "var(--link-5)", lSwitch)}
      </svg>
    </Frame>
  );
}

export const demo: MontyHallProps = { doors: 3, doorSlider: true };
