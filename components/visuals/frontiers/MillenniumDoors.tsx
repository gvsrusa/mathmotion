"use client";
// @visual view
// @height 600
import { useId, useState } from "react";
import { Frame } from "../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type MillenniumDoorsProps = {
  /** Door shown open at start: 1–7 (1 P vs NP, 2 Hodge, 3 Riemann, 4 Yang–Mills, 5 Navier–Stokes, 6 BSD, 7 Poincaré). 0 = none (default). */
  open?: number;
  title?: string;
  /** on: "opened" number of different doors looked behind (default) | "door" number of the door currently open (1–7). */
  task?: TaskSpec & { on?: "opened" | "door" };
};

type Door = { id: number; short: string; name: string; field: string; kid: string; claim: string; status: string; solved?: boolean };
const DOORS: Door[] = [
  {
    id: 1,
    short: "P vs NP",
    name: "P vs NP",
    field: "computer science",
    kid: "If an answer is quick to CHECK (like a finished sudoku), is it always quick to FIND?",
    claim: "Is every problem whose solutions can be verified in polynomial time also solvable in polynomial time?",
    status: "Open. Most experts bet P ≠ NP; internet encryption quietly relies on it (and on even stronger, unproved guesses).",
  },
  {
    id: 2,
    short: "Hodge",
    name: "Hodge conjecture",
    field: "algebraic geometry",
    kid: "Can every nice shape hiding inside a curved space be built from pieces cut out by polynomial equations?",
    claim: "On a projective complex manifold, every rational Hodge class is a rational combination of classes of algebraic subvarieties.",
    status: "Open. Known in some low dimensions (Lefschetz (1,1) theorem).",
  },
  {
    id: 3,
    short: "Riemann",
    name: "Riemann hypothesis",
    field: "number theory",
    kid: "The primes look random. Is their wobble controlled by points that all sit on one straight line?",
    claim: "Every non-trivial zero of the Riemann zeta function ζ(s) has real part 1/2.",
    status: "Open. The first 10¹³ zeros have been checked by computer: all on the line.",
  },
  {
    id: 4,
    short: "Yang–Mills",
    name: "Yang–Mills & the mass gap",
    field: "mathematical physics",
    kid: "Physicists' best theory of the strong force works brilliantly. Can anyone build it with full mathematical rigour?",
    claim: "Construct quantum Yang–Mills theory on ℝ⁴ for any compact simple gauge group, and prove it has a mass gap Δ > 0.",
    status: "Open. Supported by experiments and computer simulations, not yet by proof.",
  },
  {
    id: 5,
    short: "Navier–Stokes",
    name: "Navier–Stokes smoothness",
    field: "PDE / fluids",
    kid: "Could swirling water ever spin up infinitely fast at a single point, starting from a perfectly smooth flow?",
    claim: "Do smooth initial conditions in 3D always give smooth solutions for all time (or can they blow up)?",
    status: "Open. Settled in 2D; in 3D, weak solutions exist (Leray, 1934) but smoothness is unknown.",
  },
  {
    id: 6,
    short: "BSD",
    name: "Birch & Swinnerton-Dyer",
    field: "number theory",
    kid: "Does a curve have infinitely many fraction-points? Count its points mod each prime and the answer leaks out.",
    claim: "The rank of the group of rational points of an elliptic curve equals the order of vanishing of its L-function L(E, s) at s = 1.",
    status: "Open. The rank part is proved when L(E, s) vanishes to order 0 or 1 at s = 1 (Gross–Zagier, Kolyvagin).",
  },
  {
    id: 7,
    short: "Poincaré",
    name: "Poincaré conjecture",
    field: "topology",
    kid: "If every loop of string on a 3D shape can be pulled tight to a point, must the shape be a (3D) sphere?",
    claim: "Every simply connected, closed 3-manifold is homeomorphic to the 3-sphere S³.",
    status: "SOLVED by Grigori Perelman (2002–03) using Ricci flow with surgery. He declined the $1 000 000 prize in 2010.",
    solved: true,
  },
];

function Mini({ id, arr }: { id: number; arr: string }) {
  const s = { fill: "none", stroke: "var(--ink)", strokeWidth: 2 } as const;
  switch (id) {
    case 1:
      return (
        <g>
          {[0, 1, 2, 3].map((i) => (
            <g key={i}>
              <line x1={20 + i * 20} y1={15} x2={20 + i * 20} y2={75} stroke="var(--line)" />
              <line x1={20} y1={15 + i * 20} x2={80} y2={15 + i * 20} stroke="var(--line)" />
            </g>
          ))}
          <text x={50} y={52} textAnchor="middle" fontSize={22} fill="var(--ok)">
            ✓
          </text>
          <text x={100} y={35} fontSize={12} fill="var(--ok)">
            check: fast
          </text>
          <text x={100} y={60} fontSize={12} fill="var(--accent)">
            find: fast too?
          </text>
        </g>
      );
    case 2:
      return (
        <g>
          <ellipse cx={100} cy={45} rx={70} ry={30} {...s} />
          <path d="M75 45 Q100 58 125 45 M80 48 Q100 35 120 48" {...s} />
          <ellipse cx={100} cy={45} rx={48} ry={18} fill="none" stroke="var(--accent)" strokeWidth={2.5} strokeDasharray="5 3" />
          <text x={175} y={20} textAnchor="end" fontSize={11} fill="var(--accent)">
            algebraic?
          </text>
        </g>
      );
    case 3:
      return (
        <g>
          <rect x={60} y={8} width={60} height={76} fill="var(--surface-2)" stroke="var(--line)" />
          <line x1={90} y1={8} x2={90} y2={84} stroke="var(--accent)" strokeWidth={2.5} />
          {[14.13, 21.02, 25.01, 30.42, 32.94, 37.59].map((g) => (
            <circle key={g} cx={90} cy={84 - (g - 10) * 2.6} r={3.5} fill="var(--link-1)" />
          ))}
          <text x={126} y={30} fontSize={11} fill="var(--accent)">
            Re s = ½
          </text>
          <text x={126} y={50} fontSize={11} fill="var(--link-1)">
            zeros of ζ
          </text>
        </g>
      );
    case 4:
      return (
        <g>
          <line x1={30} y1={75} x2={170} y2={75} stroke="var(--link-1)" strokeWidth={3} />
          <line x1={30} y1={30} x2={170} y2={30} stroke="var(--link-2)" strokeWidth={3} />
          <line x1={100} y1={35} x2={100} y2={70} stroke="var(--accent)" strokeWidth={2} markerEnd={`url(#${arr})`} markerStart={`url(#${arr})`} />
          <text x={108} y={57} fontSize={12} fill="var(--accent)">
            Δ &gt; 0 ?
          </text>
          <text x={30} y={88} fontSize={10} fill="var(--muted)">
            vacuum
          </text>
          <text x={30} y={22} fontSize={10} fill="var(--muted)">
            lightest particle
          </text>
        </g>
      );
    case 5:
      return (
        <g>
          {[0, 1, 2, 3].map((k) => (
            <path key={k} d={`M10 ${20 + k * 18} C 60 ${5 + k * 18}, 90 ${40 + k * 18}, 190 ${18 + k * 18}`} fill="none" stroke="var(--link-1)" strokeWidth={1.8} />
          ))}
          <path d="M100 46 m-14 0 a14 14 0 1 0 28 0 a9 9 0 1 0 -18 0 a5 5 0 1 0 10 0" fill="none" stroke="var(--accent)" strokeWidth={2.5} />
          <text x={130} y={86} fontSize={11} fill="var(--accent)">
            blow-up?
          </text>
        </g>
      );
    case 6:
      return (
        <g>
          <path d="M60 10 C 95 30, 95 60, 60 80" {...s} />
          <path d="M60 10 C 75 18, 160 0, 190 -10 M60 80 C 75 72, 160 90, 190 100" {...s} />
          {[
            [70, 18],
            [84, 45],
            [70, 72],
            [130, 8],
          ].map(([x, y]) => (
            <circle key={`${x}${y}`} cx={x} cy={y} r={4} fill="var(--accent)" />
          ))}
          <text x={198} y={50} textAnchor="end" fontSize={10} fill="var(--accent)">
            rank = ord L(E,1)?
          </text>
        </g>
      );
    default:
      return (
        <g>
          <circle cx={100} cy={45} r={36} {...s} />
          <ellipse cx={100} cy={45} rx={36} ry={10} fill="none" stroke="var(--line)" />
          {[26, 16, 7].map((r, i) => (
            <circle key={r} cx={112} cy={38} r={r * 0.5} fill="none" stroke="var(--accent)" strokeWidth={2} opacity={1 - i * 0.25} />
          ))}
          <text x={198} y={88} textAnchor="end" fontSize={11} fill="var(--ok)">
            loop → point ✓
          </text>
        </g>
      );
  }
}

/**
 * Seven doors for the seven Clay Millennium Prize Problems (2000, $1 000 000 each). Six are locked
 * (still open problems); the Poincaré door stands open — Perelman's proof (2003). Click a door to peek
 * behind it: a kid-level question, the precise statement, a tiny picture and where things stand.
 * Links: "solved" (slot 5, the open Poincaré door), "locked" (slot 1, the six unsolved doors), "card"
 * (slot 2, the explainer card).
 */
export function MillenniumDoors({ open = 0, title, task }: MillenniumDoorsProps) {
  const [cur, setCur] = useState(open >= 1 && open <= 7 ? open : 0);
  const [seen, setSeen] = useState<Set<number>>(() => new Set(open >= 1 && open <= 7 ? [open] : []));
  const arr = useId().replace(/[^a-zA-Z0-9_-]/g, "") + "arr";
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const Ls = useLink("solved");
  const Ll = useLink("locked");
  const Lc = useLink("card");
  const door = DOORS.find((d) => d.id === cur);
  const pick = (id: number) => {
    const next = cur === id ? 0 : id;
    setCur(next);
    if (next) {
      setSeen((s) => new Set(s).add(id));
      const d = DOORS[id - 1];
      announce(`${d.name}: ${d.solved ? "solved" : "unsolved"}. ${d.kid}`);
    }
  };
  const value = task?.on === "door" ? cur : seen.size;
  const done = useTask(task, value);

  return (
    <Frame title={title ?? "Seven doors, one open"} desc={`${seen.size} of 7 doors looked behind. ${door ? `${door.name}: ${door.status}` : "No door open."}`}>
      <TaskBanner task={task} done={done} />
      <svg width="0" height="0" aria-hidden="true" className="absolute">
        <defs>
          <marker id={arr} viewBox="0 0 10 10" refX="5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" fill="var(--accent)" />
          </marker>
        </defs>
      </svg>
      <div className="grid grid-cols-4 gap-2 sm:grid-cols-7" role="group" aria-label="Millennium Prize doors">
        {DOORS.map((d) => {
          const isOpen = d.solved || cur === d.id;
          const L = d.solved ? Ls : Ll;
          return (
            <button
              key={d.id}
              type="button"
              aria-pressed={cur === d.id}
              onClick={() => pick(d.id)}
              className="group flex flex-col items-center gap-1 rounded-lg p-1 text-center outline-none focus-visible:ring-2 focus-visible:ring-accent"
              {...L.props}
            >
              <span className="relative block h-24 w-full max-w-[72px] rounded-t-[36px] border-2 bg-surface-2" style={{ borderColor: d.solved ? "var(--accent)" : cur === d.id ? "var(--link-2)" : "var(--line)", perspective: 300 }}>
                <span className="absolute inset-1 flex items-center justify-center rounded-t-[30px] text-xs text-muted">{d.solved ? "∎" : "?"}</span>
                <span
                  aria-hidden="true"
                  className="absolute inset-0 flex items-center justify-end rounded-t-[34px] pr-1.5"
                  style={{
                    background: d.solved ? "color-mix(in srgb, var(--accent) 30%, var(--surface))" : "var(--surface)",
                    border: "1px solid var(--line)",
                    transformOrigin: "left center",
                    transform: isOpen ? `rotateY(${d.solved ? -70 : -55}deg)` : "none",
                    transition: reduced ? "none" : "transform 400ms ease",
                    outline: L.on ? `2px solid ${d.solved ? "var(--accent)" : "var(--link-1)"}` : undefined,
                  }}
                >
                  <span className="h-2 w-2 rounded-full" style={{ background: d.solved ? "var(--accent)" : "var(--link-1)" }} />
                </span>
                {!d.solved && cur !== d.id && <span className="absolute bottom-1 left-1/2 -translate-x-1/2 text-xs" aria-hidden="true">🔒</span>}
              </span>
              <span className={`text-xs leading-tight ${d.solved ? "text-accent" : ""}`}>
                {d.short}
                {seen.has(d.id) && !d.solved ? " ·" : ""}
              </span>
            </button>
          );
        })}
      </div>
      <div className="mt-3 min-h-40 rounded-xl border p-3" style={{ borderColor: door ? "var(--link-2)" : "var(--line)" }} aria-live="polite" {...Lc.props}>
        {door ? (
          <div className="grid items-start gap-3 sm:grid-cols-[1fr_200px]">
            <div className="text-sm">
              <p className="font-semibold" style={{ color: door.solved ? "var(--accent)" : "var(--link-2)" }}>
                {door.name} <span className="font-normal text-muted">· {door.field}</span>
              </p>
              <p className="mt-1">{door.kid}</p>
              <p className="mt-1 text-muted">
                <span className="font-mono text-xs uppercase tracking-widest">precisely: </span>
                {door.claim}
              </p>
              <p className={`mt-1 ${door.solved ? "text-ok" : ""}`}>{door.status}</p>
            </div>
            <svg viewBox="0 0 200 92" className="w-full max-w-[220px]" aria-hidden="true">
              <Mini id={door.id} arr={arr} />
            </svg>
          </div>
        ) : (
          <p className="text-sm text-muted">Tap a door to peek behind it. Only one is unlocked for good.</p>
        )}
      </div>
    </Frame>
  );
}

export const demo: MillenniumDoorsProps = { open: 7 };
