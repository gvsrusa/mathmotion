"use client";
// @visual ssr
// @height 640
import { useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, useRaf } from "../shared";
import { diophantine, egcd, euclidSquares, euclidSteps } from "@/lib/math/numbertheory";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type EuclidRectanglesProps = {
  /** rectangle width and height (1–80) */
  a?: number;
  b?: number;
  /** "gcd": cut squares; "extended": also the table r = a·s + b·t and solving a·x + b·y = c */
  mode?: "gcd" | "extended";
  /** right-hand side c for a·x + b·y = c (extended mode) */
  c?: number;
  title?: string;
  /** on: "gcd" (gcd, once every square is cut) · "squares" (squares cut so far) · "a" · "b" · "solvable" (1 when a·x + b·y = c has integer solutions) · "cvalue" (the c slider) */
  task?: TaskSpec & { on?: "gcd" | "squares" | "a" | "b" | "solvable" | "cvalue" };
};

const COLORS = ["var(--link-1)", "var(--link-2)", "var(--link-3)", "var(--link-4)"];

/**
 * Euclid's algorithm as geometry. An a × b rectangle loses the biggest square that fits, again and again; each
 * colour band is one division step a = q·b + r (q squares of side b). The last square tiles what is left exactly:
 * its side is gcd(a, b) (orange). "extended" adds the table in which every remainder is written as a·s + b·t, ending
 * with Bézout's identity g = a·x + b·y, and solves a·x + b·y = c whenever g divides c.
 * Links: "a" width (1), "b" height (2), "g" the gcd square (5), "q" quotients / division steps (3).
 */
export function EuclidRectangles({ a: a0 = 21, b: b0 = 8, mode = "gcd", c: c0 = 3, title, task }: EuclidRectanglesProps) {
  const [a, setA] = useState(a0);
  const [b, setB] = useState(b0);
  const [c, setC] = useState(c0);
  const sq = useMemo(() => euclidSquares(a, b), [a, b]);
  const steps = useMemo(() => euclidSteps(a, b), [a, b]);
  const ext = useMemo(() => egcd(a, b), [a, b]);
  const [shown, setShown] = useState(sq.length);
  const [playing, setPlaying] = useState(false);
  const [acc, setAcc] = useState(0);
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const la = useLink("a");
  const lb = useLink("b");
  const lg = useLink("g");
  const lq = useLink("q");
  const g = ext.g;
  const dio = diophantine(a, b, c);
  const cur = Math.min(shown, sq.length);

  useRaf(playing, (dt) => {
    const t = acc + dt;
    if (t > Math.max(0.12, 1.6 / sq.length)) {
      setAcc(0);
      setShown((s) => {
        if (s + 1 >= sq.length) setPlaying(false);
        return Math.min(sq.length, s + 1);
      });
    } else setAcc(t);
  });

  const value = task?.on === "squares" ? cur : task?.on === "a" ? a : task?.on === "b" ? b : task?.on === "solvable" ? (dio ? 1 : 0) : task?.on === "cvalue" ? c : cur === sq.length ? g : NaN;
  const done = useTask(task, value);

  const change = (na: number, nb: number) => {
    setA(na);
    setB(nb);
    setShown(euclidSquares(na, nb).length);
    setPlaying(false);
    const ee = egcd(na, nb);
    announce(`${na} by ${nb}: gcd is ${ee.g}.`);
  };

  // scale rectangle into the box
  const BW = 380;
  // leave a margin on the left for the "b = …" label and on top for "a = …"
  const s = Math.min((BW - 110) / a, 250 / b);
  const BH = b * s + 32;
  const ox = Math.max(56, (BW - a * s) / 2);
  const oy = 24;
  const lastStep = steps.length;
  const lastSq = sq[sq.length - 1]?.step; // the final band: squares of side gcd
  const currentStep = cur ? sq[cur - 1].step : 0;

  return (
    <Frame
      title={title ?? "Cut the biggest square, repeat"}
      desc={`Rectangle ${a} by ${b}. ${cur} of ${sq.length} squares cut. gcd(${a}, ${b}) = ${g}.`}
      controls={
        <>
          <Slider label="a (width)" value={a} min={1} max={80} color="var(--link-1)" onChange={(v) => change(v, b)} />
          <Slider label="b (height)" value={b} min={1} max={80} color="var(--link-2)" onChange={(v) => change(a, v)} />
          <div className="flex flex-wrap gap-2">
            <Button
              onClick={() => {
                setPlaying(false);
                setShown((x) => Math.max(0, x - 1));
              }}
            >◀ undo</Button>
            <PlayButton
              playing={playing}
              onToggle={() => {
                if (reduced) return setShown(sq.length);
                if (!playing && cur >= sq.length) setShown(0);
                setPlaying((p) => !p);
              }}
            />
            <Button
              onClick={() => {
                setPlaying(false);
                setShown((x) => Math.min(sq.length, x + 1));
              }}
            >cut ▶</Button>
            <Button
              onClick={() => {
                setPlaying(false);
                setShown(0);
              }}
            >↺</Button>
          </div>
          {mode === "extended" && <Slider label="c" value={c} min={1} max={60} color="var(--accent)" onChange={setC} />}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox={`0 0 ${BW} ${BH}`} className="w-full" role="img" aria-label={`A ${a} by ${b} rectangle cut into ${sq.length} squares; the smallest has side ${g}.`}>
        <rect x={ox} y={oy} width={a * s} height={b * s} fill="none" stroke="var(--ink)" strokeWidth={1.5} />
        {sq.slice(0, cur).map((q, i) => {
          const isLast = q.step === lastSq;
          const fill = isLast ? "var(--accent)" : COLORS[(q.step - 1) % COLORS.length];
          return (
            <g key={i} {...(isLast ? lg.props : lq.props)}>
              <rect
                x={ox + q.x * s + 1}
                y={oy + q.y * s + 1}
                width={Math.max(0.5, q.size * s - 2)}
                height={Math.max(0.5, q.size * s - 2)}
                fill={fill}
                fillOpacity={(isLast && lg.on) || (!isLast && lq.on) ? 0.85 : 0.45}
                stroke={fill}
                strokeWidth={1.5}
              />
              {q.size * s > 18 && (
                <text x={ox + (q.x + q.size / 2) * s} y={oy + (q.y + q.size / 2) * s + 4} fontSize={Math.min(14, q.size * s * 0.4)} textAnchor="middle" fill="var(--ink)">
                  {q.size}
                </text>
              )}
            </g>
          );
        })}
        <text x={ox + (a * s) / 2} y={oy - 6} fontSize={15} textAnchor="middle" fill="var(--link-1)" fontWeight={la.on ? 700 : 400} {...la.props}>
          a = {a}
        </text>
        <text x={ox - 6} y={oy + (b * s) / 2 + 5} fontSize={15} textAnchor="end" fill="var(--link-2)" fontWeight={lb.on ? 700 : 400} {...lb.props}>
          b = {b}
        </text>
      </svg>
      <ol className="mt-2 grid gap-0.5 font-mono text-sm tabular-nums" aria-label="Division steps" {...lq.props}>
        {steps.map((r, i) => (
          <li key={i} style={{ opacity: i < currentStep || cur === sq.length ? 1 : 0.3, color: i === lastStep - 1 ? "var(--accent)" : COLORS[i % COLORS.length] }}>
            {r.a} = <b>{r.q}</b>·{r.b} + {r.r}
            {r.r === 0 ? `  → gcd = ${r.b}` : ""}
          </li>
        ))}
      </ol>
      {mode === "extended" && (
        <div className="mt-3 overflow-x-auto" tabIndex={0} aria-label="Extended Euclid table">
          <table className="border-collapse font-mono text-sm tabular-nums">
            <thead>
              <tr className="text-muted">
                <th className="px-2 text-right font-normal">r</th>
                <th className="px-2 text-right font-normal">q</th>
                <th className="px-2 text-right font-normal">s</th>
                <th className="px-2 text-right font-normal">t</th>
                <th className="px-2 text-left font-normal">check: r = a·s + b·t</th>
              </tr>
            </thead>
            <tbody>
              {ext.rows.map((row, i) => (
                <tr key={i} style={{ color: row.r === g && i === ext.rows.length - 2 ? "var(--accent)" : undefined }}>
                  <td className="px-2 text-right">{row.r}</td>
                  <td className="px-2 text-right text-muted">{row.q ?? ""}</td>
                  <td className="px-2 text-right">{row.s}</td>
                  <td className="px-2 text-right">{row.t}</td>
                  <td className="px-2">
                    {row.r} = {a}·({row.s}) + {b}·({row.t})
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-2 font-mono text-sm">
            <span style={{ color: "var(--accent)" }}>{g}</span> = {a}·({ext.x}) + {b}·({ext.y})
          </p>
          <p className="mt-1 font-mono text-sm" aria-live="polite">
            {a}x + {b}y = {c}:{" "}
            {dio ? (
              <>
                x = {dio.x0} + {dio.dx}k, y = {dio.y0} − {Math.abs(dio.dy)}k
              </>
            ) : (
              <span style={{ color: "var(--bad)" }}>
                no integer solutions ({g} does not divide {c})
              </span>
            )}
          </p>
        </div>
      )}
    </Frame>
  );
}

export const demo: EuclidRectanglesProps = { a: 21, b: 8, mode: "extended", c: 3 };
