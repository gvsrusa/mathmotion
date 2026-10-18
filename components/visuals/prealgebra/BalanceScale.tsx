"use client";
// @visual ssr
// @height 560
import { useState } from "react";
import { Button, Frame, useRaf } from "../shared";
import { solveLinear } from "@/lib/math/prealgebra";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

/** a·x + b on the left, c·x + d on the right (whole numbers). */
type Eq = { a: number; b: number; c: number; d: number };

export type BalanceScaleProps = {
  /** Equation a·x + b = c·x + d as [a, b, c, d], e.g. [3, 4, 1, 10] for 3x + 4 = x + 10. */
  eq?: [number, number, number, number];
  /** Letter for the unknown. */
  letter?: string;
  /** Show the "left side only" switch that breaks the balance. */
  allowCheat?: boolean;
  title?: string;
  /** on "solved": 1 once the letter stands alone on one side; "steps": moves made; "x": value of x shown once solved (NaN before). */
  task?: TaskSpec & { on: "solved" | "steps" | "x" };
};

const fmtSide = (k: number, m: number, L: string) => {
  const parts: string[] = [];
  if (k) parts.push(`${k === 1 ? "" : k === -1 ? "−" : String(k).replace("-", "−")}${L}`);
  if (m || !parts.length) parts.push(parts.length ? `${m < 0 ? "− " : "+ "}${Math.abs(m)}` : String(m).replace("-", "−"));
  return parts.join(" ");
};
const fmtNum = (v: number) => (Number.isInteger(v) ? String(v) : v.toFixed(3).replace(/0+$/, "")).replace("-", "−");

/**
 * Solving an equation as keeping a scale level. Blue boxes are the unknown x, yellow tiles are +1,
 * red tiles are −1. Every button does the same thing to both pans (take away 1, take away an x,
 * divide into equal groups…), so the scale stays level and the equation stays true, until x is
 * alone. With `allowCheat`, "left side only" applies moves to one pan and the scale tips — the
 * equation is broken. Zero pairs (+1 and −1) cancel automatically.
 * Links: "x" (1, blue — the unknown), "const" (3, yellow — the numbers), "eq" (5, accent — the = / balance point).
 */
export function BalanceScale({ eq = [3, 4, 1, 10], letter = "x", allowCheat = false, title = "Balance scale", task }: BalanceScaleProps) {
  const start: Eq = { a: eq[0], b: eq[1], c: eq[2], d: eq[3] };
  const truth = solveLinear(eq[0], eq[1], eq[2], eq[3]);
  const X = typeof truth === "number" ? truth : 1;
  const [s, setS] = useState<Eq>(start);
  const [hist, setHist] = useState<{ eq: Eq; note: string }[]>([]);
  const [cheat, setCheat] = useState(false);
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const lx = useLink("x");
  const lc = useLink("const");
  const le = useLink("eq");

  const leftW = s.a * X + s.b;
  const rightW = s.c * X + s.d;
  const diff = leftW - rightW;
  const target = Math.abs(diff) < 1e-9 ? 0 : Math.max(-12, Math.min(12, -diff * 3)); // degrees: heavier side goes down
  const [ang, setAng] = useState(target);
  useRaf(Math.abs(ang - target) > 0.01, (dt) => setAng((v) => (Math.abs(target - v) < 0.02 ? target : v + (target - v) * Math.min(1, dt * 6))));
  const angle = reduced ? target : ang;
  const isolated = (s.a === 1 && s.b === 0 && s.c === 0) || (s.c === 1 && s.d === 0 && s.a === 0);
  const balanced = Math.abs(diff) < 1e-9;
  const solved = isolated && balanced;
  const sol = solved ? (s.a === 1 ? s.d : s.b) : NaN;
  const done = useTask(task, task?.on === "steps" ? hist.length : task?.on === "x" ? sol : solved ? 1 : 0);

  const apply = (f: (side: [number, number]) => [number, number], note: string) => {
    const [na, nb] = f([s.a, s.b]);
    const [nc, nd] = cheat ? [s.c, s.d] : f([s.c, s.d]);
    const next = { a: na, b: nb, c: nc, d: nd };
    if ([na, nb, nc, nd].some((v) => !Number.isFinite(v))) return;
    setHist((h) => [...h, { eq: s, note: cheat ? `${note} (left only!)` : note }]);
    setS(next);
    const nl = na * X + nb;
    const nr = nc * X + nd;
    announce(
      `${note}${cheat ? " on the left only" : " on both sides"}: ${fmtSide(na, nb, letter)} = ${fmtSide(nc, nd, letter)}. ${Math.abs(nl - nr) < 1e-9 ? "Still balanced." : "The scale tips — the equation is no longer true."}`,
    );
  };
  // divide by the coefficient of x (whichever side has x and is not 1)
  const divK = s.a !== 0 && s.c === 0 ? s.a : s.c !== 0 && s.a === 0 ? s.c : 0;

  const pan = (k: number, m: number, cx: number, cy: number, side: string) => {
    const items: { kind: "x" | "-x" | "+" | "-" }[] = [
      ...Array.from({ length: Math.abs(k) }, () => ({ kind: (k > 0 ? "x" : "-x") as "x" | "-x" })),
      ...Array.from({ length: Math.min(30, Math.abs(Math.round(m))) }, () => ({ kind: (m > 0 ? "+" : "-") as "+" | "-" })),
    ];
    const fractional = !Number.isInteger(m);
    let row = 0;
    let col = 0;
    const out: React.ReactNode[] = [];
    const big = 42;
    const small = 25;
    let xCursor = cx - 114;
    // x boxes on the bottom row, tiles stack in rows above them
    items.forEach((it, i) => {
      if (it.kind === "x" || it.kind === "-x") {
        out.push(
          <g key={`${side}${i}`} {...lx.props}>
            <rect x={xCursor} y={cy - big - 2} width={big} height={big} rx={5} fill="var(--link-1)" fillOpacity={it.kind === "x" ? 0.85 : 0.15} stroke={it.kind === "x" ? "var(--link-1)" : "var(--bad)"} strokeWidth={lx.on ? 4 : 2} />
            <text x={xCursor + big / 2} y={cy - big / 2 + 5} textAnchor="middle" fontSize={20} fill={it.kind === "x" ? "var(--surface)" : "var(--bad)"} className="font-mono font-bold">
              {it.kind === "x" ? letter : `−${letter}`}
            </text>
          </g>,
        );
        xCursor += big + 4;
      }
    });
    // tiles go beside the x boxes; if fewer than 3 fit there, they stack above the boxes instead
    const besideStart = xCursor > cx - 114 ? xCursor + 4 : cx - 114;
    const above = Math.floor((cx + 116 - besideStart) / (small + 3)) < 3;
    const tileStart = above ? cx - 114 : besideStart;
    const tileBase = above && xCursor > cx - 114 ? big + 4 : 0;
    const perRow = Math.max(3, Math.floor((cx + 116 - tileStart) / (small + 3)));
    items
      .filter((it) => it.kind === "+" || it.kind === "-")
      .forEach((it, i) => {
        row = Math.floor(i / perRow);
        col = i % perRow;
        const tx = tileStart + col * (small + 3);
        const ty = cy - small - 2 - tileBase - row * (small + 3);
        out.push(
          <g key={`${side}t${i}`} {...lc.props}>
            <rect x={tx} y={ty} width={small} height={small} rx={3} fill={it.kind === "+" ? "var(--link-3)" : "var(--bad)"} fillOpacity={lc.on ? 1 : 0.85} />
            <text x={tx + small / 2} y={ty + small / 2 + 5} textAnchor="middle" fontSize={16} fill="var(--surface)" className="font-mono font-bold">
              {it.kind === "+" ? "+" : "−"}
            </text>
          </g>,
        );
      });
    if (fractional)
      out.push(
        <text key={`${side}frac`} x={cx} y={cy - 54} textAnchor="middle" fontSize={20} fill="var(--link-3)" className="font-mono">
          {fmtNum(m)}
        </text>,
      );
    return out;
  };

  const PX = 280;
  const PY = 110;
  const ARM = 150;
  const rad = (angle * Math.PI) / 180;
  const lp = [PX - ARM * Math.cos(rad), PY - ARM * Math.sin(rad)];
  const rp = [PX + ARM * Math.cos(rad), PY + ARM * Math.sin(rad)];
  const HANG = 120;

  const btns: { label: string; f: (v: [number, number]) => [number, number]; note: string; show: boolean }[] = [
    { label: "− 1", f: ([k, m]) => [k, m - 1], note: "Take away 1", show: true },
    { label: "+ 1", f: ([k, m]) => [k, m + 1], note: "Add 1", show: true },
    { label: `− ${letter}`, f: ([k, m]) => [k - 1, m], note: `Take away one ${letter}`, show: true },
    { label: `+ ${letter}`, f: ([k, m]) => [k + 1, m], note: `Add one ${letter}`, show: true },
    { label: `÷ ${divK}`, f: ([k, m]) => [k / divK, m / divK], note: `Split into ${divK} equal groups`, show: Math.abs(divK) > 1 || divK === -1 },
  ];

  return (
    <Frame
      title={title}
      desc={`${fmtSide(s.a, s.b, letter)} = ${fmtSide(s.c, s.d, letter)}. ${balanced ? "Balanced." : "Tipped."}${solved ? ` Solved: ${letter} = ${fmtNum(sol)}.` : ""}`}
      controls={
        <>
          <span className="text-sm text-muted">{cheat ? "Left pan only:" : "Both pans:"}</span>
          {btns
            .filter((b) => b.show)
            .map((b) => (
              <Button key={b.label} onClick={() => apply(b.f, b.note)}>
                {b.label}
              </Button>
            ))}
          <Button onClick={() => { if (hist.length) { setS(hist[hist.length - 1].eq); setHist((h) => h.slice(0, -1)); announce("Undone."); } }}>↶ Undo</Button>
          <Button onClick={() => { setS(start); setHist([]); announce("Reset."); }}>Reset</Button>
          {allowCheat && (
            <Button pressed={cheat} onClick={() => setCheat((c) => !c)}>
              left side only
            </Button>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <p className="mb-1 text-center font-mono text-xl sm:text-2xl">
        <Side k={s.a} m={s.b} L={letter} />
        <span style={{ color: balanced ? "var(--accent)" : "var(--bad)" }} className={`mx-3 ${le.on ? "underline" : ""}`} {...le.props}>
          {balanced ? "=" : "≠"}
        </span>
        <Side k={s.c} m={s.d} L={letter} />
      </p>
      {solved && <p className="mb-1 text-center text-sm text-ok">✓ {letter} is alone: {letter} = {fmtNum(sol)}. Check: put it back into the first equation.</p>}
      <svg viewBox="0 0 560 300" className="w-full select-none" role="img" aria-label={`Balance scale: left ${fmtSide(s.a, s.b, letter)}, right ${fmtSide(s.c, s.d, letter)}`}>
        {/* stand */}
        <path d={`M${PX},${PY} L${PX - 40},285 h80 Z`} fill="var(--line)" />
        <g {...le.props}>
          <circle cx={PX} cy={PY} r={le.on ? 10 : 7} fill={balanced ? "var(--accent)" : "var(--bad)"} />
        </g>
        <line x1={lp[0]} y1={lp[1]} x2={rp[0]} y2={rp[1]} stroke="var(--muted)" strokeWidth={6} strokeLinecap="round" />
        {[lp, rp].map((p, i) => (
          <g key={i}>
            <line x1={p[0]} y1={p[1]} x2={p[0] - 100} y2={p[1] + HANG} stroke="var(--line)" strokeWidth={1.5} />
            <line x1={p[0]} y1={p[1]} x2={p[0] + 100} y2={p[1] + HANG} stroke="var(--line)" strokeWidth={1.5} />
            <path d={`M${p[0] - 122},${p[1] + HANG} h244 l-14,14 h-216 Z`} fill="var(--muted)" fillOpacity={0.6} />
          </g>
        ))}
        {pan(s.a, s.b, lp[0], lp[1] + HANG, "L")}
        {pan(s.c, s.d, rp[0], rp[1] + HANG, "R")}
      </svg>
      {hist.length > 0 && (
        <ol className="mt-2 space-y-0.5 font-mono text-xs text-muted sm:text-sm">
          {hist.map((h, i) => (
            <li key={i}>
              {i + 1}. {fmtSide(h.eq.a, h.eq.b, letter)} = {fmtSide(h.eq.c, h.eq.d, letter)} <span className="text-ink">→ {h.note.toLowerCase()}</span>
            </li>
          ))}
        </ol>
      )}
    </Frame>
  );
}

function Side({ k, m, L }: { k: number; m: number; L: string }) {
  const lx = useLink("x");
  const lc = useLink("const");
  const kStr = k === 1 ? "" : k === -1 ? "−" : fmtNum(k);
  return (
    <span>
      {k !== 0 && (
        <span style={{ color: "var(--link-1)" }} {...lx.props} className={lx.on ? "underline" : ""}>
          {kStr}
          {L}
        </span>
      )}
      {(m !== 0 || k === 0) && (
        <span style={{ color: "var(--link-3)" }} {...lc.props} className={lc.on ? "underline" : ""}>
          {k !== 0 ? (m < 0 ? " − " : " + ") + fmtNum(Math.abs(m)) : fmtNum(m)}
        </span>
      )}
    </span>
  );
}

export const demo: BalanceScaleProps = { eq: [3, 4, 1, 10], allowCheat: true };
