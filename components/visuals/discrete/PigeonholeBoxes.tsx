"use client";
// @visual ssr
// @height 560
import { useState } from "react";
import { Button, Frame, Slider } from "../shared";
import { SimButtons, curvePath, pct } from "../probability/parts";
import { useSim } from "../probability/useSim";
import { birthdayProb, pigeonMin } from "@/lib/math/discrete";
import { makeRng } from "@/lib/math/probability";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type PigeonholeBoxesProps = {
  /** "boxes": place pigeons into boxes yourself; "birthday": simulate groups of people and shared birthdays */
  mode?: "boxes" | "birthday";
  /** pigeons (1–16) */
  pigeons?: number;
  /** boxes (1–10) */
  boxes?: number;
  /** people in a group, birthday mode (2–80) */
  people?: number;
  /** show the sliders */
  sliders?: boolean;
  seed?: number;
  title?: string;
  /** on: "placed" = pigeons placed, "max" = most pigeons in one box (after all are placed), "people" = group size, "sims" = groups simulated */
  task?: TaskSpec & { on?: "placed" | "max" | "people" | "sims" };
};

function Pigeon({ x, y, s = 1, color = "var(--ink)" }: { x: number; y: number; s?: number; color?: string }) {
  return (
    <g transform={`translate(${x} ${y}) scale(${s})`} aria-hidden>
      <ellipse cx={0} cy={0} rx={10} ry={7} fill={color} />
      <circle cx={8} cy={-6} r={4.5} fill={color} />
      <path d="M12 -6 L16 -5 L12 -4 Z" fill="var(--accent)" />
      <path d="M-9 -2 L-16 -6 L-14 2 Z" fill={color} />
      <circle cx={9.5} cy={-7} r={1} fill="var(--surface)" />
    </g>
  );
}

/**
 * The pigeonhole principle. "boxes": tap a box to drop the next pigeon in (or Random / Spread
 * evenly). Once more pigeons than boxes have landed, some box is crowded — highlighted — and the
 * guarantee ⌈n/m⌉ is drawn as a line no arrangement can stay under. "birthday": simulate many
 * groups of k people with random birthdays; the share of groups with a shared birthday is plotted
 * against the exact curve 1 − 365·364·…/365ᵏ (50% at k = 23; certain at k = 366 by pigeonhole).
 * Props: mode, pigeons, boxes, people, sliders, seed, task { on: "placed" | "max" | "people" | "sims" }.
 * Links: "n" (1, pigeons), "m" (2, boxes), "crowd" (5, the crowded box / the guarantee).
 */
export function PigeonholeBoxes(props: PigeonholeBoxesProps) {
  return props.mode === "birthday" ? <Birthday {...props} /> : <Boxes {...props} />;
}

function Boxes({ pigeons = 5, boxes = 4, sliders = true, seed = 5, title = "Pigeons and boxes", task }: PigeonholeBoxesProps) {
  const [n, setN] = useState(Math.max(1, Math.min(16, pigeons)));
  const [m, setM] = useState(Math.max(1, Math.min(10, boxes)));
  const [inBox, setInBox] = useState<number[]>([]); // box of each placed pigeon
  const [rngSeed, setRngSeed] = useState(seed);
  const announce = useAnnounce();
  const L = { n: useLink("n"), m: useLink("m"), crowd: useLink("crowd") };

  const counts = Array.from({ length: m }, (_, b) => inBox.filter((x) => x === b).length);
  const placed = inBox.length;
  const max = Math.max(0, ...counts);
  const guarantee = pigeonMin(n, m);
  const allIn = placed === n;
  const value = task?.on === "max" ? (allIn ? max : NaN) : placed;
  const done = useTask(task, value);

  const drop = (b: number) => {
    if (placed >= n) return;
    const next = [...inBox, b];
    setInBox(next);
    const c = next.filter((x) => x === b).length;
    const left = n - next.length;
    announce(`Pigeon ${next.length} into box ${b + 1}${c > 1 ? `, which now has ${c}` : ""}. ${left ? `${left} left.` : `All placed. Fullest box has ${Math.max(...Array.from({ length: m }, (_, k) => next.filter((x) => x === k).length))}.`}`);
  };
  const random = () => {
    const r = makeRng(rngSeed);
    setRngSeed(rngSeed + 1);
    setInBox(Array.from({ length: n }, () => r.int(m)));
    announce("Pigeons dropped at random.");
  };
  const spread = () => {
    setInBox(Array.from({ length: n }, (_, i) => i % m));
    announce(`Spread as evenly as possible: the fullest box still has ${guarantee}.`);
  };

  const W = 440;
  const bw = Math.min(80, (W - 20) / m - 8);
  const gap = (W - m * bw) / (m + 1);
  const bx = (b: number) => gap + b * (bw + gap);
  const ps = Math.min(0.9, bw / 30);
  const rowH = 15 * ps + 3;
  const maxStack = Math.max(guarantee, max, 1);
  const boxH = Math.max(70, maxStack * rowH + 26);
  const top = 78;
  const H = top + boxH + 34;
  const waiting = n - placed;

  return (
    <Frame
      title={title}
      desc={`${n} pigeons, ${m} boxes. ${placed} placed; box counts ${counts.join(", ")}. ${allIn ? `Fullest box has ${max}.` : ""} Some box must get at least ${guarantee}.`}
      controls={
        <>
          {sliders && (
            <>
              <Slider label="pigeons n" value={n} min={1} max={16} onChange={(v) => { setN(v); setInBox([]); }} color="var(--link-1)" />
              <Slider label="boxes m" value={m} min={1} max={10} onChange={(v) => { setM(v); setInBox([]); }} color="var(--link-2)" />
            </>
          )}
          <Button onClick={random}>🎲 random</Button>
          {task?.on !== "max" && <Button onClick={spread}>spread evenly</Button>}
          <Button onClick={() => setInBox([])}>↺ empty boxes</Button>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <p className="mb-1 text-center text-sm">
        <span style={{ color: "var(--link-1)" }} {...L.n.props}>{n} pigeons</span> into <span style={{ color: "var(--link-2)" }} {...L.m.props}>{m} boxes</span> ⇒ some box holds at least{" "}
        <span className="font-bold text-accent" {...L.crowd.props}>⌈{n}/{m}⌉ = {guarantee}</span>
      </p>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="group" aria-label="Boxes: press one to drop the next pigeon in">
        {/* waiting pigeons */}
        {Array.from({ length: waiting }, (_, i) => (
          <Pigeon key={i} x={22 + (i % 14) * 30} y={24 + Math.floor(i / 14) * 22} s={1.1} color="var(--link-1)" />
        ))}
        {waiting === 0 && <text x={W / 2} y={30} textAnchor="middle" fontSize={16} fill="var(--muted)">all pigeons placed</text>}
        {/* guarantee line */}
        {n > m && (
          <g {...L.crowd.props}>
            <line x1={6} x2={W - 6} y1={top + boxH - 14 - (guarantee - 0.5) * rowH} y2={top + boxH - 14 - (guarantee - 0.5) * rowH} stroke="var(--accent)" strokeDasharray="5 4" strokeWidth={L.crowd.on ? 3 : 1.5} opacity={0.6} />
          </g>
        )}
        {counts.map((c, b) => {
          const crowded = c >= 2;
          const x = bx(b);
          return (
            <g
              key={b}
              role="button"
              tabIndex={0}
              aria-label={`Box ${b + 1}: ${c} pigeon${c === 1 ? "" : "s"}${waiting ? ". Press to drop a pigeon in." : ""}`}
              aria-disabled={!waiting}
              onClick={() => drop(b)}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  drop(b);
                }
              }}
              className="cursor-pointer outline-none [&:focus-visible>rect]:stroke-[var(--ink)]"
            >
              <rect x={x} y={top} width={bw} height={boxH} rx={6} fill={crowded ? "color-mix(in srgb, var(--accent) 14%, transparent)" : "transparent"} stroke={crowded ? "var(--accent)" : "var(--link-2)"} strokeWidth={crowded && L.crowd.on ? 4 : L.m.on ? 3 : 2} />
              {Array.from({ length: c }, (_, i) => (
                <Pigeon key={i} x={x + bw / 2 - 2} y={top + boxH - 14 - i * rowH} s={ps} color={crowded ? "var(--accent)" : "var(--ink)"} />
              ))}
              <text x={x + bw / 2} y={top + boxH + 18} textAnchor="middle" fontSize={16} fill="var(--muted)" className="font-mono">
                {c}
              </text>
            </g>
          );
        })}
      </svg>
      <p className={`text-center text-sm ${allIn && max >= 2 ? "text-accent" : "text-muted"}`}>
        {allIn ? (max >= 2 ? `Collision! A box has ${max} pigeons.${n > m ? ` Unavoidable: ${n} > ${m}.` : ""}` : `No collision — possible because ${n} ≤ ${m}.`) : "Tap a box to drop the next pigeon in. Can you avoid sharing?"}
      </p>
    </Frame>
  );
}

function Birthday({ people = 23, sliders = true, seed = 11, title = "Shared birthdays", task }: PigeonholeBoxesProps) {
  const [k, setK] = useState(Math.max(2, Math.min(80, people)));
  const announce = useAnnounce();
  const L = { n: useLink("n"), crowd: useLink("crowd") };
  const sim = useSim({
    seed,
    init: () => ({ hits: 0, last: [] as number[] }),
    step: (s, r) => {
      const seen = new Uint8Array(365);
      const days: number[] = [];
      let hit = false;
      for (let i = 0; i < k; i++) {
        const d = r.int(365);
        days.push(d);
        if (seen[d]) hit = true;
        seen[d] = 1;
      }
      if (hit) s.hits++;
      s.last = days;
    },
  });
  const rate = sim.count ? sim.state.hits / sim.count : NaN;
  const exact = birthdayProb(k);
  const value = task?.on === "sims" ? sim.count : k;
  const done = useTask(task, value);

  const last = sim.state.last;
  const dup = new Set(last.filter((d, i) => last.indexOf(d) !== i));
  const W = 440;
  // calendar strip: 365 days as 73 × 5 cells
  const cw = (W - 20) / 73;
  // (5 rows of 73 days)
  // plot
  const px = (x: number) => 52 + ((x - 1) / 79) * (W - 72);
  const py = (y: number) => 250 - y * 120;

  return (
    <Frame
      title={title}
      desc={`Groups of ${k} people. Exact chance of a shared birthday ${pct(exact)}. Simulated ${sim.count} groups: ${pct(rate)} had a shared birthday.`}
      controls={
        <>
          {sliders && <Slider label="people k" value={k} min={2} max={80} onChange={(v) => { setK(v); sim.reset(); announce(`${v} people: exact chance ${pct(birthdayProb(v))}.`); }} color="var(--link-1)" />}
          <SimButtons count={sim.count} running={sim.running} onRun={sim.run} onReset={() => sim.reset()} onStop={sim.stop} noun="groups" steps={[1, 10, 100, 1000]} slow={8} />
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <p className="mb-1 text-center text-sm">
        <span style={{ color: "var(--link-1)" }} {...L.n.props}>{k} people</span>: exact <span className="font-bold text-accent" {...L.crowd.props}>{pct(exact)}</span> · simulated <span className="font-mono">{pct(rate)}</span>
      </p>
      <svg viewBox={`0 0 ${W} 280`} className="w-full" role="img" aria-label={`Last group's birthdays on a 365-day calendar${dup.size ? ", with a shared day" : ""}, and the chance curve`}>
        <text x={10} y={16} fontSize={18} fill="var(--muted)">birthdays in the last group (365 days)</text>
        {Array.from({ length: 365 }, (_, d) => {
          const c = last.filter((x) => x === d).length;
          return (
            <rect key={d} x={10 + (d % 73) * cw} y={22 + Math.floor(d / 73) * (cw + 1)} width={cw - 0.6} height={cw} fill={c > 1 ? "var(--accent)" : c === 1 ? "var(--link-1)" : "var(--line)"} fillOpacity={c ? 1 : 0.5} />
          );
        })}
        <text x={10} y={22 + 5 * (cw + 1) + 22} fontSize={18} fill={dup.size ? "var(--accent)" : "var(--muted)"}>
          {last.length ? (dup.size ? `shared birthday! (${dup.size} day${dup.size > 1 ? "s" : ""})` : "no shared birthday this time") : "press +1 to meet a group"}
        </text>
        {/* chance curve */}
        <line x1={52} x2={W - 20} y1={py(0)} y2={py(0)} stroke="var(--line)" />
        <line x1={52} x2={52} y1={py(0)} y2={py(1)} stroke="var(--line)" />
        <line x1={52} x2={W - 20} y1={py(0.5)} y2={py(0.5)} stroke="var(--line)" strokeDasharray="3 3" />
        <text x={46} y={py(1) + 4} textAnchor="end" fontSize={15} fill="var(--muted)">100%</text>
        <text x={46} y={py(0.5) + 4} textAnchor="end" fontSize={15} fill="var(--muted)">50%</text>
        <text x={46} y={py(0) + 4} textAnchor="end" fontSize={15} fill="var(--muted)">0</text>
        {[1, 23, 40, 60, 80].map((x) => (
          <text key={x} x={px(x)} y={py(0) + 15} textAnchor="middle" fontSize={15} fill="var(--muted)">{x}</text>
        ))}
        <path d={curvePath((x) => birthdayProb(Math.round(x)), 1, 80, px, py, 79)} fill="none" stroke="var(--accent)" strokeWidth={2} />
        <line x1={px(k)} x2={px(k)} y1={py(0)} y2={py(exact)} stroke="var(--link-1)" strokeWidth={2} />
        <circle cx={px(k)} cy={py(exact)} r={5} fill="var(--accent)" {...L.crowd.props} />
        {Number.isFinite(rate) && <rect x={px(k) - 5} y={py(rate) - 5} width={10} height={10} fill="none" stroke="var(--ink)" strokeWidth={2} />}
      </svg>
      <p className="text-center text-xs text-muted">orange curve = exact chance · square = your simulation · dashed = 50% (k = 23)</p>
    </Frame>
  );
}

export const demo: PigeonholeBoxesProps = { mode: "boxes", pigeons: 5, boxes: 4 };
