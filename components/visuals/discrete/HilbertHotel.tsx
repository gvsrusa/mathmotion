"use client";
// @visual ssr
// @height 400
import { useRef, useState } from "react";
import { Button, Frame, Slider, useRaf } from "../shared";
import { hotelMove } from "@/lib/math/discrete";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type HilbertHotelProps = {
  /** rooms drawn (6–12); the hotel itself has infinitely many */
  rooms?: number;
  /** which arrivals are offered: any of "one", "k", "bus" */
  offers?: ("one" | "k" | "bus")[];
  title?: string;
  /** on: "moves" = arrivals handled, "bus" = infinite buses handled, "newcomers" = newcomers now in the drawn rooms */
  task?: TaskSpec & { on?: "moves" | "bus" | "newcomers" };
};

type Guest = { id: string; kind: "old" | "new" | "bus" };
const CAP = 1024; // rooms tracked (the drawn prefix stays exact for many moves)

/**
 * Hilbert's Grand Hotel: every one of infinitely many rooms is full, yet there is always space.
 * "1 new guest": everyone moves from room n to n+1 and room 1 frees up. "k new guests": n → n+k.
 * "Infinite bus": n → 2n, so every odd room frees up for the bus's infinitely many passengers.
 * Guests glide to their new rooms (instantly with reduced motion) and the rule is shown as a
 * function. Props: rooms, offers, task { on: "moves" | "bus" | "newcomers" }.
 * Links: "rule" (5, the move n ↦ f(n)), "free" (2, the rooms that open up).
 */
export function HilbertHotel({ rooms = 8, offers = ["one", "k", "bus"], title = "Hilbert's Grand Hotel", task }: HilbertHotelProps) {
  const R = Math.max(6, Math.min(12, rooms));
  const [occ, setOcc] = useState<Guest[]>(() => Array.from({ length: CAP }, (_, i) => ({ id: `g${i + 1}`, kind: "old" })));
  const [prev, setPrev] = useState<Map<string, number>>(new Map());
  const [t, setT] = useState(1);
  const [k, setK] = useState(3);
  const [moves, setMoves] = useState(0);
  const [buses, setBuses] = useState(0);
  const [rule, setRule] = useState<{ tex: string; freed: number[] } | null>(null);
  const counter = useRef({ n: 0, b: 0 });
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const lRule = useLink("rule");
  const lFree = useLink("free");

  useRaf(t < 1, (dt) => setT((x) => Math.min(1, x + dt / 1.1)));

  const arrive = (kind: "one" | "k" | "bus") => {
    const next: (Guest | null)[] = new Array(CAP).fill(null);
    const before = new Map<string, number>();
    occ.forEach((g, r) => {
      before.set(g.id, r);
      const to = hotelMove(kind, r + 1, k) - 1;
      if (to < CAP) next[to] = g;
    });
    const freed: number[] = [];
    let busNo = counter.current.b;
    if (kind === "bus") busNo = ++counter.current.b;
    let p = 0;
    for (let r = 0; r < CAP; r++)
      if (!next[r]) {
        freed.push(r + 1);
        const g: Guest = kind === "bus" ? { id: `b${busNo}-${++p}`, kind: "bus" } : { id: `n${++counter.current.n}`, kind: "new" };
        next[r] = g;
        before.set(g.id, -1);
      }
    setPrev(before);
    setOcc(next as Guest[]);
    setT(reduced ? 1 : 0);
    setMoves((m) => m + 1);
    if (kind === "bus") setBuses((b) => b + 1);
    const tex = kind === "one" ? "n ↦ n + 1" : kind === "k" ? `n ↦ n + ${k}` : "n ↦ 2n";
    setRule({ tex, freed: freed.filter((r) => r <= R) });
    announce(
      kind === "one"
        ? "Everyone moved from room n to room n plus 1. Room 1 is free for the new guest."
        : kind === "k"
          ? `Everyone moved ${k} rooms up. Rooms 1 to ${k} are free.`
          : "Everyone moved from room n to room 2n. Every odd room is free, enough for infinitely many bus passengers.",
    );
  };
  const reset = () => {
    counter.current = { n: 0, b: 0 };
    setOcc(Array.from({ length: CAP }, (_, i) => ({ id: `g${i + 1}`, kind: "old" })));
    setPrev(new Map());
    setRule(null);
    setMoves(0);
    setBuses(0);
    setT(1);
  };

  const newcomers = occ.slice(0, R).filter((g) => g.kind !== "old").length;
  const value = task?.on === "bus" ? buses : task?.on === "newcomers" ? newcomers : moves;
  const done = useTask(task, value);

  const W = 440;
  const cw = (W - 50) / R;
  const rx = (r: number) => 10 + r * cw + cw / 2; // r = 0-based
  const ease = (x: number) => 1 - (1 - x) ** 3;
  const e = ease(t);
  const label = (g: Guest) => (g.kind === "old" ? g.id.startsWith("g") ? g.id.slice(1) : "·" : g.kind === "new" ? `N${g.id.slice(1)}` : `B${g.id.split("-")[1]}`);
  const fill = (g: Guest) => (g.kind === "old" ? "var(--surface)" : g.kind === "new" ? "var(--accent)" : "var(--link-2)");

  // chips: all guests that end in drawn rooms, plus guests leaving the drawn part (fade to the right)
  const chips: { g: Guest; x0: number; x1: number; y0: number }[] = [];
  occ.slice(0, R).forEach((g, r) => {
    const from = prev.get(g.id);
    const x1 = rx(r);
    const x0 = from === undefined ? x1 : from < 0 ? (g.kind === "bus" ? x1 : 0) : rx(from);
    chips.push({ g, x0, x1, y0: from !== undefined && from < 0 ? (g.kind === "bus" ? 150 : 60) : 60 });
  });
  if (t < 1)
    prev.forEach((r, id) => {
      if (r >= 0 && r < R && !occ.slice(0, R).some((g) => g.id === id)) chips.push({ g: { id, kind: id.startsWith("g") ? "old" : id.startsWith("n") ? "new" : "bus" }, x0: rx(r), x1: W + 20, y0: 60 });
    });

  return (
    <Frame
      title={title}
      desc={`Rooms 1 to ${R} of infinitely many, all full. ${rule ? `Last rule ${rule.tex}; freed rooms ${rule.freed.join(", ")}${rule.tex.includes("2n") ? " and every other odd room" : ""}.` : ""} Room guests: ${occ.slice(0, R).map(label).join(", ")}.`}
      controls={
        <>
          {offers.includes("one") && <Button onClick={() => arrive("one")}>+1 new guest</Button>}
          {offers.includes("k") && (
            <>
              <Button onClick={() => arrive("k")}>+{k} new guests</Button>
              <Slider label="k" value={k} min={1} max={5} onChange={setK} />
            </>
          )}
          {offers.includes("bus") && <Button onClick={() => arrive("bus")}>🚌 an infinite bus</Button>}
          <Button onClick={reset}>↺ reset</Button>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <p className="mb-1 min-h-7 text-center font-mono text-lg" {...lRule.props}>
        {rule ? (
          <>
            move: <span className="text-accent" style={{ textDecoration: lRule.on ? "underline" : undefined }}>{rule.tex}</span>
          </>
        ) : (
          <span className="text-sm text-muted">Every room is taken. A guest arrives…</span>
        )}
      </p>
      <svg viewBox={`0 0 ${W} ${rule?.tex.includes("2n") ? 172 : 128}`} className="w-full" role="img" aria-label={`Hotel corridor, rooms 1 to ${R}`}>
        {Array.from({ length: R }, (_, r) => {
          const freed = rule?.freed.includes(r + 1);
          return (
            <g key={r} {...(freed ? lFree.props : {})}>
              <rect x={10 + r * cw + 2} y={30} width={cw - 4} height={60} rx={4} fill="none" stroke={freed ? "var(--link-2)" : "var(--line)"} strokeWidth={freed ? (lFree.on ? 4 : 2.5) : 1.5} />
              <text x={rx(r)} y={112} textAnchor="middle" fontSize={16} fill="var(--muted)" className="font-mono">{r + 1}</text>
            </g>
          );
        })}
        <text x={W - 22} y={66} textAnchor="middle" fontSize={20} fill="var(--muted)">…</text>
        {chips.map(({ g, x0, x1, y0 }) => {
          const x = x0 + (x1 - x0) * e;
          const y = y0 + (60 - y0) * e - Math.sin(Math.PI * e) * (x1 !== x0 ? 22 : 0);
          return (
            <g key={g.id} opacity={x1 > W ? 1 - e : 1}>
              <circle cx={x} cy={y} r={Math.min(18, cw / 2 - 3)} fill={fill(g)} stroke={g.kind === "old" ? "var(--ink)" : "none"} strokeWidth={1.5} />
              <text x={x} y={y + 4} textAnchor="middle" fontSize={Math.min(16, cw / 2.8)} fill={g.kind === "old" ? "var(--ink)" : "var(--surface)"} className="font-mono">
                {label(g)}
              </text>
            </g>
          );
        })}
        {rule?.tex.includes("2n") && <text x={W / 2} y={156} textAnchor="middle" fontSize={15} fill="var(--link-2)">odd rooms 1, 3, 5, … → bus seats 1, 2, 3, …</text>}
      </svg>
      <p className="text-center text-sm text-muted">white = original guests (by first room) · orange = newcomers · green = bus passengers</p>
    </Frame>
  );
}

export const demo: HilbertHotelProps = { rooms: 8 };
