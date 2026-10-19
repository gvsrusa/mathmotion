"use client";
// @visual ssr
// @height 600
import { useState } from "react";
import { Button, Frame, PlayButton, Slider, useRaf } from "../shared";
import { gcd, mod, timesTable } from "@/lib/math/numbertheory";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type ModClockProps = {
  /** "add": a + b as hops round the clock · "mul": a × b as b hops of size a · "table": chords i → k·i mod n (star polygons, cardioids) */
  mode?: "add" | "mul" | "table";
  /** modulus — the number of hours on the clock (2–24 for add/mul, up to 300 for table) */
  n?: number;
  a?: number;
  b?: number;
  /** multiplier for "table" */
  k?: number;
  /** let the learner change n */
  nSlider?: boolean;
  title?: string;
  /** on: "result" (the answer on the clock) · "n" · "k" · "a" · "b" */
  task?: TaskSpec & { on?: "result" | "n" | "k" | "a" | "b" };
};

const S = 320;
const C = S / 2;
const RC = 128;

/**
 * Clock arithmetic. In "add" mode the orange hand starts at a and makes b one-hour hops (negative b hops backwards);
 * the answer is where it lands: (a + b) mod n. "mul" makes b hops of a hours each, so it lands on (a·b) mod n; when
 * gcd(a, n) = 1 the hops eventually visit every hour, otherwise only multiples of gcd(a, n). "table" joins every
 * hour i to k·i mod n: k = 2 draws a cardioid as n grows, k = 3 a nephroid, and for small n the chords form star
 * polygons. Links: "a" first number (1), "b" hops (2), "n" the modulus / clock (3), "r" the result (5).
 */
export function ModClock({ mode = "add", n: n0 = 12, a: a0 = 9, b: b0 = 5, k: k0 = 2, nSlider = true, title, task }: ModClockProps) {
  const [n, setN] = useState(n0);
  const [a, setA] = useState(a0);
  const [b, setB] = useState(b0);
  const [k, setK] = useState(k0);
  const [prog, setProg] = useState(1); // 0..1 through the hops
  const [playing, setPlaying] = useState(false);
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const la = useLink("a");
  const lb = useLink("b");
  const ln = useLink("n");
  const lr = useLink("r");

  const result = mode === "mul" ? mod(a * b, n) : mod(a + b, n);
  const hopSize = mode === "mul" ? a : Math.sign(b) || 1;
  const hops = Math.abs(b);
  const startAt = mode === "mul" ? 0 : a;
  const value = task?.on === "n" ? n : task?.on === "k" ? k : task?.on === "a" ? a : task?.on === "b" ? b : result;
  const done = useTask(task, value);

  useRaf(playing, (dt) => {
    setProg((p) => {
      const np = Math.min(1, p + dt / Math.max(1.2, hops * 0.35));
      if (np >= 1) setPlaying(false);
      return np;
    });
  });
  const go = () => {
    if (reduced) setProg(1);
    else {
      setProg(0);
      setPlaying(true);
    }
  };
  const say = (na: number, nb: number, nn: number) => {
    const r = mode === "mul" ? mod(na * nb, nn) : mod(na + nb, nn);
    announce(mode === "mul" ? `${na} times ${nb} is ${na * nb}, which is ${r} on a ${nn}-hour clock.` : `${na} plus ${nb} is ${na + nb}, which is ${r} on a ${nn}-hour clock.`);
  };

  const ang = (h: number) => -Math.PI / 2 + (2 * Math.PI * mod(h, n)) / n;
  // rounded so server and browser render identical attributes (no hydration mismatch from last-digit trig noise)
  const r2 = (v: number) => Math.round(v * 100) / 100;
  const pt = (h: number, r = RC) => [r2(C + r * Math.cos(ang(h))), r2(C + r * Math.sin(ang(h)))] as const;
  const showLabels = n <= 30;

  // hops so far (animated)
  const shown = Math.floor(prog * hops + 1e-9);
  const frac = prog * hops - shown;
  const arcs: React.ReactNode[] = [];
  let pos = startAt;
  for (let i = 0; i < Math.min(shown, hops); i++) {
    const from = pos;
    pos = pos + hopSize;
    const [x0, y0] = pt(from, RC - 16 - (i % 3) * 7);
    const [x1, y1] = pt(pos, RC - 16 - (i % 3) * 7);
    const big = Math.abs(hopSize) % n > n / 2 ? 1 : 0;
    const sweep = hopSize > 0 ? 1 : 0;
    const rr = RC - 16 - (i % 3) * 7;
    arcs.push(<path key={i} d={`M${x0},${y0} A${rr},${rr} 0 ${big} ${sweep} ${x1},${y1}`} fill="none" stroke="var(--link-2)" strokeWidth={lb.on ? 4 : 2.5} strokeOpacity={0.8} />);
  }
  // hours the hops have landed on so far (mul mode marks them, so "which hours get visited" is visible)
  const landed = Array.from({ length: Math.min(shown, hops) }, (_, i) => mod(startAt + hopSize * (i + 1), n));
  const handH = shown >= hops ? mode === "mul" ? a * b : a + b : pos + hopSize * frac;
  const [hx, hy] = pt(handH, RC - 30);

  // equation text
  const raw = mode === "mul" ? a * b : a + b;
  const eq =
    mode === "mul"
      ? `${a} × ${b} = ${raw} ≡ ${result} (mod ${n})`
      : `${a} ${b < 0 ? "−" : "+"} ${Math.abs(b)} = ${raw} ≡ ${result} (mod ${n})`;

  let body: React.ReactNode;
  if (mode === "table") {
    const chords = timesTable(n, k);
    const g = gcd(k, n);
    body = (
      <svg viewBox={`0 0 ${S} ${S}`} className="mx-auto w-full max-w-md" role="img" aria-label={`Times-${k} table modulo ${n}: each point i is joined to ${k}·i mod ${n}.`}>
        <circle cx={C} cy={C} r={RC} fill="none" stroke="var(--link-3)" strokeWidth={ln.on ? 3 : 1.5} {...ln.props} />
        <g {...lr.props}>
          {chords.map(([i, j]) =>
            i === j ? null : <line key={i} x1={pt(i)[0]} y1={pt(i)[1]} x2={pt(j)[0]} y2={pt(j)[1]} stroke="var(--accent)" strokeOpacity={n > 80 ? 0.55 : 0.85} strokeWidth={lr.on ? 2 : n > 80 ? 0.8 : 1.4} />,
          )}
        </g>
        {Array.from({ length: n }, (_, i) => (
          <circle key={i} cx={pt(i)[0]} cy={pt(i)[1]} r={n > 80 ? 1.2 : 2.5} fill="var(--ink)" />
        ))}
        {showLabels &&
          Array.from({ length: n }, (_, i) => (
            <text key={i} x={pt(i, RC + 14)[0]} y={pt(i, RC + 14)[1] + 4} fontSize={11} textAnchor="middle" fill="var(--muted)">
              {i}
            </text>
          ))}
        <text x={6} y={S - 6} fontSize={11} fill="var(--muted)">
          gcd({k}, {n}) = {g}
        </text>
      </svg>
    );
  } else {
    body = (
      <svg viewBox={`0 0 ${S} ${S}`} className="mx-auto w-full max-w-md" role="img" aria-label={`${n}-hour clock. ${eq}.`}>
        <circle cx={C} cy={C} r={RC} fill="none" stroke="var(--link-3)" strokeWidth={ln.on ? 4 : 2} {...ln.props} />
        {Array.from({ length: n }, (_, h) => {
          const [x, y] = pt(h, RC);
          const [tx, ty] = pt(h, RC + 15);
          const isA = h === mod(startAt, n) && mode === "add";
          const isR = h === result && prog >= 1;
          return (
            <g key={h}>
              <line x1={x} y1={y} x2={pt(h, RC - 8)[0]} y2={pt(h, RC - 8)[1]} stroke="var(--ink)" strokeWidth={2} />
              {showLabels && (
                <text x={tx} y={ty + 4} fontSize={n > 16 ? 11 : 13} textAnchor="middle" fill={isR ? "var(--accent)" : isA ? "var(--link-1)" : "var(--ink)"} fontWeight={isR || isA ? 700 : 400}>
                  {h}
                </text>
              )}
            </g>
          );
        })}
        <g {...lb.props}>{arcs}</g>
        {mode === "mul" && landed.map((h, i) => <circle key={i} cx={pt(h, RC)[0]} cy={pt(h, RC)[1]} r={5} fill="var(--link-2)" />)}
        {mode === "add" && <circle cx={pt(a, RC)[0]} cy={pt(a, RC)[1]} r={la.on ? 9 : 7} fill="var(--link-1)" {...la.props} />}
        <line x1={C} y1={C} x2={hx} y2={hy} stroke="var(--accent)" strokeWidth={4} strokeLinecap="round" />
        <circle cx={C} cy={C} r={5} fill="var(--accent)" />
        {prog >= 1 && <circle cx={pt(result, RC)[0]} cy={pt(result, RC)[1]} r={lr.on ? 11 : 9} fill="none" stroke="var(--accent)" strokeWidth={3} {...lr.props} />}
      </svg>
    );
  }

  return (
    <Frame
      title={title ?? (mode === "table" ? "Times tables on a circle" : "Clock arithmetic")}
      desc={mode === "table" ? `n = ${n}, k = ${k}: chords from i to ${k}·i mod ${n}.` : `${eq}.`}
      controls={
        <>
          {nSlider && (
            <Slider
              label="n (hours)"
              value={n}
              min={2}
              max={mode === "table" ? 300 : 24}
              color="var(--link-3)"
              onChange={(v) => {
                setN(v);
                setProg(1);
                if (mode !== "table") say(a, b, v);
              }}
            />
          )}
          {mode === "table" ? (
            <Slider label="k (times)" value={k} min={2} max={Math.max(3, Math.min(60, n))} color="var(--accent)" onChange={setK} />
          ) : (
            <>
              <Slider
                label={mode === "mul" ? "a (hop size)" : "a (start)"}
                value={a}
                min={0}
                max={mode === "mul" ? 24 : 30}
                color="var(--link-1)"
                onChange={(v) => {
                  setA(v);
                  setProg(1);
                  say(v, b, n);
                }}
              />
              <Slider
                label={mode === "mul" ? "b (hops)" : "b (add)"}
                value={b}
                min={mode === "mul" ? 0 : -30}
                max={30}
                color="var(--link-2)"
                onChange={(v) => {
                  setB(v);
                  setProg(1);
                  say(a, v, n);
                }}
              />
              <PlayButton playing={playing} onToggle={() => (playing ? setPlaying(false) : go())} />
              <Button onClick={() => setProg(0)}>↺ start</Button>
            </>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {mode !== "table" && (
        <p className="mb-1 text-center font-mono text-lg tabular-nums" aria-live="polite">
          <span style={{ color: "var(--link-1)" }}>{a}</span> {mode === "mul" ? "×" : b < 0 ? "−" : "+"} <span style={{ color: "var(--link-2)" }}>{Math.abs(b)}</span> = {raw} ≡{" "}
          <span style={{ color: "var(--accent)" }}>{result}</span> <span style={{ color: "var(--link-3)" }}>(mod {n})</span>
        </p>
      )}
      {body}
      {mode === "mul" && hops > 0 && (
        <p className="mt-1 text-center font-mono text-sm tabular-nums text-muted">
          hops land on: {landed.slice(0, 24).join(" → ")}
          {landed.length > 24 ? " → …" : ""}
        </p>
      )}
    </Frame>
  );
}

export const demo: ModClockProps = { mode: "add", n: 12, a: 9, b: 5 };
