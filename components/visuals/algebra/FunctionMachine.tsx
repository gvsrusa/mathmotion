"use client";
// @visual view
// @height 460
import { useMemo, useState } from "react";
import { Button, Frame, Slider, fmt, useRaf } from "../shared";
import { useExprModule } from "@/lib/math/useExpr";
import { runChain } from "@/lib/math/algebra";
import type { Fn } from "@/lib/math/calculus";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type Machine = { rule: string; name?: string; label?: string; hidden?: boolean };

export type FunctionMachineProps = {
  /** Machines in order, left to right. rule is a mathjs expression in x, e.g. "2*x+1". hidden shows "?". */
  machines?: Machine[];
  /** Starting input and the input slider range. */
  x?: number;
  min?: number;
  max?: number;
  step?: number;
  /** Show a "swap order" button (2 machines): g(f(x)) vs f(g(x)). */
  swappable?: boolean;
  title?: string;
  /** on: "input" | "output" (final output) | "tested" (how many different inputs were fed). */
  task?: TaskSpec & { on: "input" | "output" | "tested" };
};

const pretty = (r: string) => r.replace(/\*/g, "·").replace(/\s+/g, "").replace(/([+\-])/g, " $1 ").replace(/^ - /, "−").replace(/-/g, "−");
const show = (v: number) => (Number.isFinite(v) ? fmt(v, 3) : "✗");

/**
 * A function as a machine: an input ball rolls in, the machine applies its rule, a new ball rolls
 * out. Several machines in a row are composition — the output of one is the input of the next;
 * "swap order" shows g∘f ≠ f∘g. Hidden machines ("?") turn it into a guess-the-rule game. Inputs
 * with no output (e.g. √ of a negative) come out as ✗. A table keeps every input → output pair.
 * Links: "input" (slot 1), "output" (slot 2), "rule" (slot 5, the machines), "f"/"g"/… (a machine by name, slot 5).
 */
export function FunctionMachine({
  machines: ms = [{ rule: "2*x+1", name: "f" }],
  x: x0 = 3,
  min = -10,
  max = 10,
  step = 1,
  swappable = false,
  title = "Function machine",
  task,
}: FunctionMachineProps) {
  const [x, setX] = useState(x0);
  const [order, setOrder] = useState(ms.map((_, i) => i));
  const [t, setT] = useState(ms.length + 1); // ball position: 0 = at input, ms.length + 1 = done
  const [playing, setPlaying] = useState(false);
  const [log, setLog] = useState<[number, number][]>([]);
  const [fed, setFed] = useState(false); // has the current input been fed through? (output shows only then)
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const ex = useExprModule();
  const chain = useMemo(() => order.map((i) => ms[i]), [order, ms]);
  const fns = useMemo<Fn[]>(() => chain.map((m) => (ex ? (ex.toFn(m.rule) ?? (() => NaN)) : () => NaN)), [ex, chain]);
  const vals = runChain(fns, x);
  const out = vals[vals.length - 1];
  const tested = new Set(log.map((r) => r[0])).size;
  const done = useTask(task, task?.on === "input" ? x : task?.on === "tested" ? tested : fed ? out : NaN);
  const li = useLink("input");
  const lo = useLink("output");
  const lr = useLink("rule");

  const finish = () => {
    setPlaying(false);
    setT(chain.length + 1);
    setFed(true);
    setLog((l) => [[x, out] as [number, number], ...l.filter((r) => r[0] !== x)].slice(0, 8));
    announce(`Input ${fmt(x)} gives output ${Number.isFinite(out) ? fmt(out, 3) : "none — not allowed"}.`);
  };
  const feed = () => {
    if (!ex) return;
    if (reduced) return finish();
    setT(0);
    setPlaying(true);
  };
  useRaf(playing, (dt) => {
    const nt = t + dt * 1.6;
    if (nt >= chain.length + 1) finish();
    else setT(nt);
  });

  // layout
  const n = chain.length;
  const W = 200 * (n + 1);
  const gap = W / (n + 1);
  const cx = (i: number) => gap * (i + 0.5); // ball stations: 0 = input, n = output
  const ballX = gap * (Math.min(t, n) + 0.5);
  const stage = Math.min(n, Math.floor(t + 0.5)); // which value the ball carries
  const atRest = t >= n + 1;
  // a chain of machines is drawn wider and shrinks more on a phone: use bigger type so it stays ≥ ~11 px
  const big = n > 1;
  const fs = { small: big ? 22 : 15, ball: big ? 22 : 18, ballLong: big ? 16 : 14, name: big ? 26 : 20 };
  const labelSize = (len: number) => (len > 9 ? 16 : len > 6 ? (big ? 21 : 18) : big ? 26 : 20);

  return (
    <Frame
      title={title}
      desc={`${chain.map((m) => (m.hidden ? "a mystery machine" : `${m.name ?? "f"}(x) = ${pretty(m.rule)}`)).join(", then ")}. Input ${fmt(x)} gives ${show(out)}.`}
      controls={
        <>
          <Slider label="input x" value={x} min={min} max={max} step={step} onChange={(v) => { setX(v); setPlaying(false); setT(n + 1); setFed(false); }} color="var(--link-1)" />
          <Button onClick={feed}>▶ Feed it in</Button>
          {swappable && n > 1 && (
            <Button onClick={() => { setOrder((o) => [...o].reverse()); setLog([]); setPlaying(false); setT(n + 1); setFed(false); }}>⇄ Swap order</Button>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox={`0 0 ${W} 170`} className={`mx-auto w-full ${n === 1 ? "max-w-md" : "max-w-2xl"}`} role="img" aria-label={`Ball carrying ${show(vals[stage])}`}>
        {/* conveyor */}
        <line x1={10} x2={W - 10} y1={120} y2={120} stroke="var(--line)" strokeWidth={3} strokeDasharray="10 6" />
        {chain.map((m, i) => {
          const mx = gap * (i + 1);
          return (
            <g key={`${order.join()}-${i}`} {...(m.name ? { "data-link-el": m.name } : {})} {...lr.props}>
              <rect x={mx - 62} y={44} width={124} height={92} rx={14} fill="var(--surface)" stroke="var(--link-5)" strokeWidth={lr.on ? 4 : 2.5} />
              <rect x={mx - 74} y={96} width={18} height={30} rx={4} fill="var(--line)" />
              <rect x={mx + 56} y={96} width={18} height={30} rx={4} fill="var(--line)" />
              <text x={mx} y={36} textAnchor="middle" fontSize={fs.name} className="font-mono" fill="var(--link-5)" fontWeight={700}>{m.name ?? "f"}</text>
              <text x={mx} y={88} textAnchor="middle" fontSize={m.hidden ? 34 : labelSize((m.label ?? pretty(m.rule)).length)} className="font-mono" fill="var(--ink)">
                {m.hidden ? "?" : (m.label ?? pretty(m.rule))}
              </text>
            </g>
          );
        })}
        {/* input & output stations */}
        <g {...li.props}>
          <text x={cx(0)} y={164} textAnchor="middle" fontSize={fs.small} fill="var(--link-1)">in</text>
        </g>
        <g {...lo.props}>
          <text x={cx(n)} y={164} textAnchor="middle" fontSize={fs.small} fill="var(--link-2)">out</text>
          {atRest && fed ? (
            <g>
              <circle cx={cx(n)} cy={96} r={lo.on ? 29 : 26} fill="var(--link-2)" />
              <text x={cx(n)} y={96} dy="0.35em" textAnchor="middle" fontSize={show(out).length > 4 ? fs.ballLong : fs.ball} fontWeight={700} fill="var(--surface)" className="font-mono">{show(out)}</text>
            </g>
          ) : atRest ? (
            <g>
              <circle cx={cx(n)} cy={96} r={26} fill="none" stroke="var(--link-2)" strokeWidth={2} strokeDasharray="5 4" />
              <text x={cx(n)} y={96} dy="0.35em" textAnchor="middle" fontSize={fs.ball} fontWeight={700} fill="var(--link-2)" className="font-mono">?</text>
            </g>
          ) : null}
        </g>
        <g>
          <circle cx={atRest ? cx(0) : ballX} cy={96} r={li.on && atRest ? 29 : 26} fill={stage === 0 || atRest ? "var(--link-1)" : Number.isFinite(vals[stage]) ? "var(--link-3)" : "var(--bad)"} opacity={!atRest && Math.abs(t - Math.round(t)) > 0.38 && t > 0.5 ? 0.25 : 1} />
          <text x={atRest ? cx(0) : ballX} y={96} dy="0.35em" textAnchor="middle" fontSize={show(atRest ? x : vals[stage]).length > 4 ? fs.ballLong : fs.ball} fontWeight={700} fill="var(--surface)" className="font-mono">
            {show(atRest ? x : vals[stage])}
          </text>
        </g>
      </svg>
      {log.length > 0 && (
        <table className="mt-2 w-full max-w-xs font-mono text-sm tabular-nums">
          <thead>
            <tr className="text-muted">
              <th className="text-left font-normal">in</th>
              <th className="text-left font-normal">out</th>
            </tr>
          </thead>
          <tbody>
            {log.map(([i, o]) => (
              <tr key={i}>
                <td style={{ color: "var(--link-1)" }}>{fmt(i, 3)}</td>
                <td style={{ color: Number.isFinite(o) ? "var(--link-2)" : "var(--bad)" }}>{Number.isFinite(o) ? fmt(o, 3) : "no output"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </Frame>
  );
}

export const demo: FunctionMachineProps = { machines: [{ rule: "x+1", name: "f" }, { rule: "2*x", name: "g" }], swappable: true };
