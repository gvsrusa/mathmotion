"use client";
// @visual view
// @height 560
import { useMemo, useState } from "react";
import { Frame, Button, PlayButton, useRaf } from "../shared";
import { Choice } from "../numbertheory2/svgkit";
import { ord, ordAdd, ordCmp, ordinalSticks, ordToString, vonNeumann, type Ord } from "@/lib/math/foundations2";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type OrdinalStaircaseProps = {
  /** "stairs" = build α = ω²·a + ω·b + c as matchsticks; "count" = ω + 1 vs ω (ordinal vs cardinal); "nest" = von Neumann sets. */
  mode?: "stairs" | "count" | "nest";
  a?: number;
  b?: number;
  c?: number;
  /** nest mode: starting n (0–5). */
  n?: number;
  title?: string;
  /** on: "code" 100a + 10b + c | "a" | "b" | "c" | "n" (nest) | "paired" 1 once the ω + 1 → ω bijection is shown (count). */
  task?: TaskSpec & { on?: "code" | "a" | "b" | "c" | "n" | "paired" };
};

const VW = 400;
const VH = 220;

/**
 * Ordinals as matchsticks. Each ordinal β < α is a stick; ω-many sticks shrink geometrically so they
 * fit before the next limit ordinal (orange: ω, ω·2, ω², …, which have no predecessor). Build
 * α = ω²·a + ω·b + c with steppers. "count" mode compares ω + 1 with ω: as ordered sets they differ
 * (ω + 1 has a last stick), but the bijection ω ↦ 0, n ↦ n + 1 shows they have the same cardinality
 * ℵ₀; and 1 + ω = ω. "nest" mode draws von Neumann naturals 0 = ∅, n + 1 = n ∪ {n} as nested boxes.
 * Links: "limit" (slot 5, limit sticks), "succ" (slot 1, successor sticks), "card" (slot 2, the pairing arrows),
 * "set" (slot 3, boxes in nest mode).
 */
export function OrdinalStaircase({ mode = "stairs", a: a0 = 0, b: b0 = 1, c: c0 = 3, n: n0 = 3, title, task }: OrdinalStaircaseProps) {
  const [m, setM] = useState(mode);
  const [A, setA] = useState(a0);
  const [B, setB] = useState(b0);
  const [Cc, setC] = useState(c0);
  const [n, setN] = useState(n0);
  const [pair, setPair] = useState(0); // 0..1 animation of the bijection
  const [front, setFront] = useState(false); // 1 + ω instead of ω + 1
  const [playing, setPlaying] = useState(false);
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const Llim = useLink("limit");
  const Lsucc = useLink("succ");
  const Lcard = useLink("card");
  const Lset = useLink("set");
  const alpha: Ord = ord(A, B, Cc);
  const sticks = useMemo(() => ordinalSticks(alpha, 0.0012, 3000), [A, B, Cc]); // eslint-disable-line react-hooks/exhaustive-deps

  useRaf(playing, (dt) => {
    const q = Math.min(1, pair + dt / 1.6);
    setPair(q);
    if (q >= 1) setPlaying(false);
  });
  const t = reduced && playing ? 1 : pair;

  const value =
    task?.on === "a" ? A : task?.on === "b" ? B : task?.on === "c" ? Cc : task?.on === "n" ? n : task?.on === "paired" ? (pair >= 1 ? 1 : 0) : 100 * A + 10 * B + Cc;
  const done = useTask(task, value);

  const X = (x: number) => 16 + x * (VW - 32);
  const base = VH - 40;
  const H = 150;
  const stepper = (label: string, v: number, set: (v: number) => void, max: number) => (
    <div role="group" aria-label={`coefficient ${label}`} className="flex items-center gap-1.5 font-mono text-sm">
      <span className="text-muted">{label}</span>
      <Button onClick={() => set(Math.max(0, v - 1))}>−</Button>
      <output className="w-5 text-center">{v}</output>
      <Button onClick={() => set(Math.min(max, v + 1))}>+</Button>
    </div>
  );
  const labelFor = (o: Ord) => ordToString(o);
  const labelled: typeof sticks = [];
  for (const [i, s] of sticks.entries()) {
    if (!(s.limit || (i < 3 && !s.o.slice(1).some(Boolean)) || s.h >= 0.99)) continue;
    const last = labelled[labelled.length - 1];
    const need = 6 + 4.3 * (ordToString(s.o).length + (last ? ordToString(last.o).length : 0));
    if (!last || X(s.x) - X(last.x) > need) labelled.push(s);
    else if (s.limit && !last.limit) labelled[labelled.length - 1] = s;
  }

  const stairs = (
    <svg viewBox={`0 0 ${VW} ${VH}`} className="mx-auto w-full max-w-xl select-none" role="img" aria-label={`Matchsticks for every ordinal below ${ordToString(alpha)}`}>
      <line x1={10} x2={VW - 10} y1={base} y2={base} stroke="var(--line)" />
      {sticks.map((s, i) => {
        const L = s.limit ? Llim : Lsucc;
        return (
          <line
            key={i}
            x1={X(s.x)}
            x2={X(s.x)}
            y1={base}
            y2={base - Math.max(1.5, s.h * H)}
            stroke={s.limit ? "var(--accent)" : "var(--link-1)"}
            strokeWidth={Math.max(0.6, Math.min(3, s.h * 4)) * (L.on ? 1.8 : 1)}
            strokeLinecap="round"
            {...L.props}
          />
        );
      })}
      {labelled.map((s, i) => (
        <text key={i} x={X(s.x)} y={base + 18} textAnchor="middle" fontSize={14} fill={s.limit ? "var(--accent)" : "var(--muted)"} className="font-mono">
          {labelFor(s.o)}
        </text>
      ))}
      <text x={VW - 12} y={22} textAnchor="end" fontSize={15} fill="var(--ink)" className="font-mono">
        all ordinals &lt; {ordToString(alpha)}
      </text>
    </svg>
  );

  // count mode: ω + 1 (or 1 + ω) drawn as sticks 0, 1, 2, … then the extra stick
  const N = 14;
  const count = (() => {
    const xs = Array.from({ length: N }, (_, k) => 1 - 2 ** -k);
    const sx = (x: number) => 70 + x * 280;
    const extraX = front ? -0.12 : 1.08;
    const rows = { top: 84, bottom: 170 };
    const pos = (k: number) => sx(xs[k]);
    const ordinalEqual = front ? ordCmp(ordAdd(ord(1), ord(1, 0)), ord(1, 0)) === 0 : false;
    return (
      <svg viewBox={`0 0 ${VW} ${VH + 20}`} className="mx-auto w-full max-w-xl select-none" role="img" aria-label={front ? "1 + ω compared with ω" : "ω + 1 compared with ω"}>
        <text x={4} y={rows.top - 10} fontSize={15} fill="var(--ink)" className="font-mono">
          {front ? "1+ω" : "ω+1"}
        </text>
        <text x={4} y={rows.bottom + 20} fontSize={15} fill="var(--ink)" className="font-mono">
          ω
        </text>
        {/* top row: the ordinal with one extra stick */}
        {xs.map((x, k) => (
          <line key={`t${k}`} x1={sx(x)} x2={sx(x)} y1={rows.top} y2={rows.top - 40 * 2 ** -k * 1.4 - 4} stroke="var(--link-1)" strokeWidth={Math.max(0.8, 2.5 * 2 ** (-k / 2))} {...Lsucc.props} />
        ))}
        <line x1={sx(extraX)} x2={sx(extraX)} y1={rows.top} y2={rows.top - 52} stroke="var(--accent)" strokeWidth={3} {...Llim.props} />
        <text x={sx(extraX)} y={rows.top + 16} textAnchor="middle" fontSize={14} fill="var(--accent)" className="font-mono">
          {front ? "new 0" : "ω"}
        </text>
        {/* bottom row: ω */}
        {xs.map((x, k) => (
          <g key={`b${k}`}>
            <line x1={sx(x)} x2={sx(x)} y1={rows.bottom + 30} y2={rows.bottom + 30 - 40 * 2 ** -k * 1.4 - 4} stroke="var(--link-1)" strokeWidth={Math.max(0.8, 2.5 * 2 ** (-k / 2))} />
            {k < 4 && (
              <text x={sx(x)} y={rows.bottom + 46} textAnchor="middle" fontSize={14} fill="var(--muted)" className="font-mono">
                {k}
              </text>
            )}
          </g>
        ))}
        {/* pairing arrows: extra ↦ 0, k ↦ k + 1 */}
        <g opacity={t} {...Lcard.props}>
          <line x1={sx(extraX)} y1={rows.top + 20} x2={pos(0)} y2={rows.bottom - 16} stroke="var(--link-2)" strokeWidth={Lcard.on ? 3 : 2} />
          {xs.slice(0, N - 1).map((x, k) => (
            <line key={k} x1={sx(x)} y1={rows.top + 4} x2={pos(k + 1)} y2={rows.bottom - 16} stroke="var(--link-2)" strokeWidth={Lcard.on ? 2.5 : 1.4} />
          ))}
        </g>
        <text x={VW - 8} y={VH + 12} textAnchor="end" fontSize={14} fill="var(--muted)" className="font-mono">
          {front ? (ordinalEqual ? "1 + ω = ω: same order type" : "") : "ω + 1 ≠ ω as orders, but |ω + 1| = |ω| = ℵ₀"}
        </text>
      </svg>
    );
  })();

  const nest = (() => {
    const box = (k: number, x: number, y: number, w: number, h: number, depth: number): React.ReactNode[] => {
      // draw the set k = {0, …, k−1} as a box containing boxes for each element
      if (k === 0)
        return [
          <text key={`e${x}-${y}`} x={x + w / 2} y={y + h / 2 + 5} textAnchor="middle" fontSize={Math.max(10, Math.min(18, w * 0.3))} fill="var(--muted)" className="font-mono">
            ∅
          </text>,
        ];
      const out: React.ReactNode[] = [
        <rect key={`${k}-${x}-${y}`} x={x} y={y} width={w} height={h} rx={6} fill="none" stroke={depth === 0 ? "var(--link-3)" : "var(--line)"} strokeWidth={depth === 0 && Lset.on ? 3.5 : 2} {...(depth === 0 ? Lset.props : {})} />,
      ];
      if (k === 0) {
        out.push(
          <text key={`e${x}-${y}`} x={x + w / 2} y={y + h / 2 + 5} textAnchor="middle" fontSize={Math.max(9, Math.min(15, h * 0.5))} fill="var(--muted)" className="font-mono">
            ∅
          </text>,
        );
        return out;
      }
      const pad = 4;
      const cw = (w - pad * (k + 1)) / k;
      for (let j = 0; j < k; j++) out.push(...box(j, x + pad + j * (cw + pad), y + pad + 14, cw, h - pad * 2 - 14, depth + 1));
      out.push(
        <text key={`l${x}-${y}`} x={x + 5} y={y + 13} fontSize={Math.min(14, Math.max(10, w * 0.25))} fill="var(--muted)" className="font-mono">
          {k}
        </text>,
      );
      return out;
    };
    return (
      <svg viewBox={`0 0 ${VW} ${VH}`} className="mx-auto w-full max-w-xl select-none" role="img" aria-label={`Von Neumann ${n} = ${vonNeumann(n)}`}>
        {box(n, 8, 8, VW - 16, VH - 16, 0)}
      </svg>
    );
  })();

  return (
    <Frame
      title={title ?? (m === "stairs" ? "The ordinal staircase" : m === "count" ? "Ordinal vs cardinal" : "Numbers built from nothing")}
      desc={
        m === "stairs"
          ? `α = ${ordToString(alpha)}: ${sticks.filter((s) => s.limit).length} limit sticks drawn.`
          : m === "count"
            ? front
              ? "1 + ω: adding a stick at the front gives ω again."
              : "ω + 1 has a last element; pairing shows it has the same size as ω."
            : `${n} = ${vonNeumann(n)}`
      }
      controls={
        <>
          <Choice
            label="view"
            value={m}
            options={[
              { id: "stairs", label: "staircase" },
              { id: "count", label: "ω + 1 vs ω" },
              { id: "nest", label: "{ } nesting" },
            ]}
            onChange={setM}
          />
          {m === "stairs" && (
            <>
              {stepper("ω² ×", A, (v) => (setA(v), announce(ordToString(ord(v, B, Cc)))), 3)}
              {stepper("ω ×", B, (v) => (setB(v), announce(ordToString(ord(A, v, Cc)))), 4)}
              {stepper("+", Cc, (v) => (setC(v), announce(ordToString(ord(A, B, v)))), 5)}
              <p className="w-full font-mono text-lg">
                α = <span className="text-accent">{ordToString(alpha)}</span>
              </p>
            </>
          )}
          {m === "count" && (
            <>
              <Button pressed={front} onClick={() => (setFront((v) => !v), setPair(0))}>
                {front ? "show ω + 1" : "show 1 + ω"}
              </Button>
              <PlayButton
                playing={playing}
                onToggle={() => {
                  if (pair >= 1) setPair(0);
                  setPlaying((v) => !v);
                  announce("Pair the extra stick with 0 and each n with n + 1.");
                }}
              />
              <Button onClick={() => setPair(1)}>Pair them</Button>
            </>
          )}
          {m === "nest" && (
            <>
              <Choice label="n" value={n} options={[0, 1, 2, 3, 4].map((k) => ({ id: k, label: String(k) }))} onChange={(k) => (setN(k), announce(`${k} = ${vonNeumann(k)}`))} />
              <p className="w-full break-all font-mono text-sm">
                <span style={{ color: "var(--link-3)" }}>{n}</span> = {vonNeumann(n)}
              </p>
            </>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {m === "stairs" ? stairs : m === "count" ? count : nest}
    </Frame>
  );
}

export const demo: OrdinalStaircaseProps = { a: 0, b: 2, c: 2 };
