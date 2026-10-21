"use client";
// @visual ssr
// @height 560
import { useMemo, useState } from "react";
import { Frame, fmt } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { Pills } from "../aiKit";
import { EYES, MOUTH, coalitionValue, shapleyExact, smileModel } from "@/lib/ml/adversarial";

export type CoalitionCubeProps = {
  /** the three players' names (default the smile detector's left eye, right eye, mouth) */
  players?: [string, string, string];
  /** v(S) for the 8 coalitions by bitmask (player 1 = 1, player 2 = 2, player 3 = 4). Default: smile scores in %. */
  values?: number[];
  /** unit shown after values (default "%") */
  unit?: string;
  /** starting selected player 0–2 */
  player?: number;
  title?: string;
  /** on: "phi" (Shapley value of the selected player), "player" (selected index) */
  task?: TaskSpec & { on?: "phi" | "player" };
};

const COLORS = ["var(--link-1)", "var(--link-2)", "var(--accent)"];
const NODES: { mask: number; x: number; y: number }[] = [
  { mask: 0, x: 210, y: 300 },
  { mask: 1, x: 80, y: 210 },
  { mask: 2, x: 210, y: 210 },
  { mask: 4, x: 340, y: 210 },
  { mask: 3, x: 80, y: 110 },
  { mask: 5, x: 210, y: 110 },
  { mask: 6, x: 340, y: 110 },
  { mask: 7, x: 210, y: 25 },
];
const pop = (s: number) => (s & 1) + ((s >> 1) & 1) + ((s >> 2) & 1);
const PERMS = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];

function smileValues(): number[] {
  const m = smileModel();
  const x = new Array(25).fill(0);
  for (const i of [...EYES, ...MOUTH]) x[i] = 1;
  const base = new Array(25).fill(0);
  return Array.from({ length: 8 }, (_, S) => Math.round(coalitionValue(m, x, base, [[EYES[0]], [EYES[1]], MOUTH], S) * 1000) / 10);
}

/**
 * CoalitionCube — the game behind SHAP. Three players (by default the smile detector's left eye, right eye and
 * mouth) can join a team; v(S) is the score with only team S switched on. Every edge of the cube adds one player and
 * is labelled with that player's marginal contribution. Pick a player: its four edges light up with their Shapley
 * weights (⅓, ⅙, ⅙, ⅓, i.e. the share of the 6 join-orders that use that edge), and the six orders are listed
 * below. The Shapley value is the weighted sum; the three values always add up to v(all) − v(none). Links: "v"
 * (3 yellow, coalition values), "marginal" (5 accent, the highlighted edges), "phi" (2 green, the result).
 */
export function CoalitionCube({ players = ["left eye", "right eye", "mouth"], values, unit, player: p0 = 2, title = "Sharing the credit fairly", task }: CoalitionCubeProps) {
  const v = useMemo(() => values ?? smileValues(), [values]);
  const u = unit ?? (values ? "" : "%");
  const [p, setP] = useState(p0);
  const phi = useMemo(() => shapleyExact(v, 3), [v]);
  const lV = useLink("v");
  const lM = useLink("marginal");
  const lPhi = useLink("phi");
  const value = task?.on === "player" ? p : phi[p];
  const done = useTask(task, value);
  const bit = 1 << p;
  const edges = NODES.flatMap((a) => [0, 1, 2].filter((i) => !(a.mask & (1 << i))).map((i) => ({ from: a, to: NODES.find((b) => b.mask === (a.mask | (1 << i)))!, i })));
  const weight = (s: number) => (pop(s) === 1 ? 1 / 6 : 1 / 3);
  const label = (s: number) => (s === 0 ? "nobody" : s === 7 ? "everyone" : [0, 1, 2].filter((i) => s & (1 << i)).map((i) => players[i]).join(" + "));
  return (
    <Frame
      title={title}
      desc={`Shapley values: ${players.map((n, i) => `${n} ${fmt(phi[i], 2)}${u}`).join(", ")}. They add up to ${fmt(v[7] - v[0], 2)}${u}, the gain from nobody to everyone.`}
      controls={<Pills label="Whose share?" value={p} options={players.map((n, i) => ({ v: i, label: n }))} onChange={setP} />}
    >
      <TaskBanner task={task} done={done} />
      <div className="overflow-x-auto" tabIndex={0} aria-label="Coalition cube, scrollable">
        <svg viewBox="0 0 420 340" className="mx-auto w-full min-w-[300px] max-w-[560px]" role="img" aria-label={`Cube of the 8 teams. Edges that add ${players[p]} are highlighted.`}>
          <g {...lM.props}>
            {edges.map(({ from, to, i }, k) => {
              const hot = i === p;
              const mx = (from.x + to.x) / 2;
              const my = (from.y + to.y) / 2;
              return (
                <g key={k}>
                  <line x1={from.x} y1={from.y} x2={to.x} y2={to.y} stroke={COLORS[i]} strokeOpacity={hot ? 1 : 0.25} strokeWidth={hot ? (lM.on ? 5 : 3.5) : 1.5} />
                  {hot && (
                    <g>
                      <rect x={mx - 30} y={my - 11} width={60} height={22} rx={6} fill="var(--surface)" stroke={COLORS[i]} />
                      <text x={mx} y={my + 4} fontSize={11} textAnchor="middle" fill="var(--ink)" className="font-mono">
                        {weight(from.mask) === 1 / 3 ? "⅓" : "⅙"}×{fmt(v[to.mask] - v[from.mask], 1)}
                      </text>
                    </g>
                  )}
                </g>
              );
            })}
          </g>
          <g {...lV.props}>
            {NODES.map((n) => (
              <g key={n.mask}>
                <rect x={n.x - 44} y={n.y - 17} width={88} height={34} rx={9} fill="var(--surface)" stroke={n.mask & bit ? COLORS[p] : "var(--line)"} strokeWidth={lV.on ? 2.5 : 1.2} />
                <text x={n.x} y={n.y - 3} fontSize={9.5} textAnchor="middle" fill="var(--muted)">
                  {label(n.mask).length > 18 ? [0, 1, 2].filter((i) => n.mask & (1 << i)).map((i) => players[i].split(" ").map((w) => w[0]).join("")).join("+") : label(n.mask)}
                </text>
                <text x={n.x} y={n.y + 11} fontSize={12} textAnchor="middle" fill="var(--link-3)" className="font-mono">
                  {fmt(v[n.mask], 1)}
                  {u}
                </text>
              </g>
            ))}
          </g>
        </svg>
      </div>
      <div className="mt-2 grid gap-3 sm:grid-cols-2">
        <table className="w-full text-xs">
          <caption className="mb-1 text-left text-muted">The 6 join orders: what {players[p]} adds</caption>
          <tbody>
            {PERMS.map((o) => {
              const before = o.slice(0, o.indexOf(p)).reduce((s, i) => s | (1 << i), 0);
              return (
                <tr key={o.join("")} className="border-t border-line">
                  <td className="py-0.5">{o.map((i) => players[i]).join(" → ")}</td>
                  <td className="py-0.5 text-right font-mono tabular-nums" style={{ color: COLORS[p] }}>
                    +{fmt(v[before | bit] - v[before], 1)}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
        <div {...lPhi.props} className="text-sm">
          <p>
            Average of the six: <b className="font-mono text-lg" style={{ color: "var(--link-2)" }}>φ = {fmt(phi[p], 2)}{u}</b>
          </p>
          <ul className="mt-2 space-y-0.5 font-mono text-xs tabular-nums">
            {players.map((n, i) => (
              <li key={n} style={{ color: COLORS[i] }}>
                {n}: {fmt(phi[i], 2)}
                {u}
              </li>
            ))}
            <li className="border-t border-line pt-1 text-[var(--ink)]">
              total {fmt(phi[0] + phi[1] + phi[2], 2)}
              {u} = v(everyone) − v(nobody)
            </li>
          </ul>
        </div>
      </div>
    </Frame>
  );
}

export const demo: CoalitionCubeProps = {};
