"use client";
// @visual view
// @height 640
import { useMemo, useState } from "react";
import { Frame, Slider, Button, PlayButton, useRaf, fmt } from "../shared";
import { Grid, scale } from "../limits/plot";
import { Handle, Choice } from "./svgkit";
import { ecAddDetail, ecAddMod, ecDiscriminant, ecMultiplesMod, ecPointsMod, ecRhs, ecSmoothMod, marchingSquares, mod, type ECPoint } from "@/lib/math/algebraicgeo";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type EllipticAddProps = {
  /** Curve y² = x³ + a x + b. */
  a?: number;
  b?: number;
  /** "real" = chord-and-tangent picture over ℝ; "finite" = the same equation over 𝔽_p; "both" = toggle. */
  mode?: "real" | "finite" | "both";
  /** Starting x-coordinates of P and Q (upper branch); Q = P for doubling. */
  px?: number;
  qx?: number;
  double?: boolean;
  /** Prime for the finite mode (5…97). */
  p?: number;
  title?: string;
  /**
   * on: "sumx" x of P + Q (real) | "count" #E(𝔽_p) incl. O | "order" order of the picked point in 𝔽_p |
   * "multiple" k in kP (real, after "add P again") | "p" the prime.
   */
  task?: TaskSpec & { on?: "sumx" | "count" | "order" | "multiple" | "p" };
};

const PRIMES = [5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97];
const VW = 400;
const VH = 400;
type Pt = { x: number; s: 1 | -1 };
const sub = (n: number) => String(n).replace(/\d/g, (d) => "₀₁₂₃₄₅₆₇₈₉"[Number(d)]);
/** Dark outline behind point labels so they stay readable where they cross the curve. */
const halo = { stroke: "var(--surface)", strokeWidth: 4, paintOrder: "stroke" } as const;

/**
 * The group law on an elliptic curve y² = x³ + ax + b. Real mode: drag P and Q along the curve; the
 * line through them (the tangent when P = Q) meets the curve a third time at R*, and P + Q is R*
 * reflected in the x-axis. If the line is vertical, P + Q = O, the point at infinity. "Add P again"
 * walks P, 2P, 3P, … Finite mode: the solutions over 𝔽_p as a scatter of dots, the count #E (with O)
 * against Hasse's bound |#E − (p+1)| ≤ 2√p; tap a dot to see its multiples and order.
 * Links: "P" (slot 1), "Q" (slot 2), "line" (slot 3), "third" (slot 4, R*), "sum" (slot 5, P + Q).
 */
export function EllipticAdd({ a: a0 = -1, b: b0 = 1, mode = "both", px = -1, qx = 0.3, double = false, p: p0 = 29, title, task }: EllipticAddProps) {
  const [view, setView] = useState<"real" | "finite">(mode === "finite" ? "finite" : "real");
  const [a, setA] = useState(a0);
  const [b, setB] = useState(b0);
  const [pi, setPi] = useState(Math.max(0, PRIMES.indexOf(p0)));
  const p = PRIMES[pi];
  const [P, setP] = useState<Pt>({ x: px, s: 1 });
  const [Q, setQ] = useState<Pt>({ x: qx, s: 1 });
  const [dbl, setDbl] = useState(double);
  const [stage, setStage] = useState(3);
  const [playing, setPlaying] = useState(false);
  const [acc, setAcc] = useState(0);
  const [k, setK] = useState(1);
  const [pick, setPick] = useState<[number, number] | null>(null);
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const LP = useLink("P");
  const LQ = useLink("Q");
  const Ll = useLink("line");
  const Lt = useLink("third");
  const Ls = useLink("sum");

  const box = {
    x: [-3, 3] as [number, number],
    y: [-4, 4] as [number, number],
  };
  const s = scale(box, VW, VH);
  const curvePath = useMemo(
    () =>
      marchingSquares((x, y) => y * y - ecRhs(a, b, x), { xmin: -3, xmax: 3, ymin: -4, ymax: 4 }, 120)
        .map(([x1, y1, x2, y2]) => `M${s.sx(x1).toFixed(1)},${s.sy(y1).toFixed(1)}L${s.sx(x2).toFixed(1)},${s.sy(y2).toFixed(1)}`)
        .join(""),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [a, b],
  );
  const disc = ecDiscriminant(a, b);
  const singular = Math.abs(disc) < 1e-6;

  // a curve point from (x, branch); snap x into the curve's domain
  const valid = (x: number) => ecRhs(a, b, x) >= 0;
  const snap = (pt: Pt): Pt => {
    if (valid(pt.x)) return pt;
    for (let d = 0.01; d < 6; d += 0.01) {
      if (valid(pt.x + d) && pt.x + d <= 3) return { ...pt, x: pt.x + d };
      if (valid(pt.x - d) && pt.x - d >= -3) return { ...pt, x: pt.x - d };
    }
    return pt;
  };
  const toPoint = (pt: Pt): ECPoint => {
    const q = snap(pt);
    return [q.x, q.s * Math.sqrt(Math.max(0, ecRhs(a, b, q.x)))];
  };
  const PP = toPoint(P);
  const QQ = dbl ? PP : toPoint(Q);
  const det = ecAddDetail(a, PP, QQ);
  // multiples k·P
  const multiples = useMemo(() => {
    const out: ECPoint[] = [PP];
    for (let i = 1; i < k; i++) out.push(ecAddDetail(a, out[i - 1], PP).sum);
    return out;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [k, a, b, PP?.[0], PP?.[1]]);

  const nearest = ([vx, vy]: [number, number]): Pt => {
    const x0 = box.x[0] + (vx / VW) * 6;
    const y0 = box.y[0] + ((VH - vy) / VH) * 8;
    let best: Pt = { x: x0, s: y0 >= 0 ? 1 : -1 };
    let bd = Infinity;
    for (let x = -3; x <= 3; x += 0.005) {
      const r = ecRhs(a, b, x);
      if (r < 0) continue;
      const y = Math.sqrt(r);
      for (const sg of [1, -1] as const) {
        const d = (x - x0) ** 2 + (sg * y - y0) ** 2;
        if (d < bd) {
          bd = d;
          best = { x, s: sg };
        }
      }
    }
    return best;
  };
  const keyMove = (pt: Pt, [dx, dy]: [number, number], big: boolean): Pt => {
    if (dy) return { ...pt, s: (dy > 0 ? 1 : -1) as 1 | -1 };
    let x = pt.x + dx * (big ? 0.25 : 0.05);
    for (let i = 0; i < 200 && !valid(x); i++) x += dx * 0.05;
    return valid(x) && Math.abs(x) <= 3 ? { ...pt, x } : pt;
  };

  useRaf(playing, (dt) => {
    const t = acc + dt;
    if (t > 1) {
      setAcc(0);
      setStage((st) => (st + 1) % 4);
    } else setAcc(t);
  });
  const st = reduced ? 3 : stage;

  // finite field data
  const ai = Math.round(a);
  const bi = Math.round(b);
  const pts = useMemo(() => ecPointsMod(ai, bi, p), [ai, bi, p]);
  const smoothP = ecSmoothMod(ai, bi, p);
  const count = pts.length + 1;
  const pickOk = pick && pts.some(([x, y]) => x === pick[0] && y === pick[1]) ? pick : null;
  const mult = useMemo(() => (pickOk && smoothP ? ecMultiplesMod(ai, p, pickOk) : []), [pickOk, ai, p, smoothP]);
  const order = pickOk ? mult.length : NaN;

  const value = task?.on === "count" ? count : task?.on === "order" ? order : task?.on === "multiple" ? k : task?.on === "p" ? p : det.sum ? det.sum[0] : NaN;
  const done = useTask(task, value);

  const ptStr = (X: ECPoint) => (X ? `(${fmt(X[0])}, ${fmt(X[1])})` : "O");
  const lineEnds = () => {
    if (det.slope === null) {
      const x = PP![0];
      return { x1: s.sx(x), y1: 0, x2: s.sx(x), y2: VH };
    }
    const m = det.slope;
    const c = PP![1] - m * PP![0];
    return {
      x1: s.sx(-3),
      y1: s.sy(m * -3 + c),
      x2: s.sx(3),
      y2: s.sy(m * 3 + c),
    };
  };

  const real = (
    <>
      <svg viewBox={`0 0 ${VW} ${VH}`} className="mx-auto w-full max-w-md touch-none select-none" role="group" aria-label="Elliptic curve over the real numbers">
        <defs>
          <clipPath id="ec-clip">
            <rect width={VW} height={VH} />
          </clipPath>
        </defs>
        <Grid s={s} />
        <path d={curvePath} fill="none" stroke="var(--ink)" strokeWidth={3} strokeLinecap="round" />
        <g clipPath="url(#ec-clip)">
          {k > 1 &&
            multiples.map((M, i) =>
              M ? (
                <g key={i}>
                  <circle cx={s.sx(M[0])} cy={s.sy(M[1])} r={4} fill="var(--link-5)" fillOpacity={0.6} />
                  <text x={s.sx(M[0]) + 6} y={s.sy(M[1]) - 6} fontSize={13} fill="var(--accent)" className="font-mono" {...halo}>
                    {i + 1}P
                  </text>
                </g>
              ) : null,
            )}
          {st >= 1 && PP && <line {...lineEnds()} stroke="var(--link-3)" strokeWidth={Ll.on ? 4 : 2.5} strokeDasharray={det.slope === null ? "6 5" : undefined} {...Ll.props} />}
          {st >= 2 && det.third && (
            <g {...Lt.props}>
              <circle cx={s.sx(det.third[0])} cy={s.sy(det.third[1])} r={Lt.on ? 9 : 7} fill="none" stroke="var(--link-4)" strokeWidth={3} />
              <text x={s.sx(det.third[0]) + 10} y={s.sy(det.third[1]) - 10} fontSize={15} fill="var(--link-4)" className="font-mono" aria-hidden {...halo}>
                R*
              </text>
            </g>
          )}
          {st >= 3 && det.sum && det.third && (
            <>
              <line x1={s.sx(det.third[0])} y1={s.sy(det.third[1])} x2={s.sx(det.sum[0])} y2={s.sy(det.sum[1])} stroke="var(--link-4)" strokeDasharray="4 4" strokeWidth={2} />
              <circle cx={s.sx(det.sum[0])} cy={s.sy(det.sum[1])} r={Ls.on ? 10 : 8} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} {...Ls.props} />
              <text x={s.sx(det.sum[0]) + 10} y={s.sy(det.sum[1]) + 18} fontSize={15} fill="var(--accent)" className="font-mono" {...halo}>
                {dbl ? "2P" : "P+Q"}
              </text>
            </>
          )}
          {st >= 3 && !det.sum && (
            <g {...Ls.props}>
              <text x={PP ? Math.min(VW - 70, s.sx(PP[0]) + 8) : 200} y={22} fontSize={16} fill="var(--accent)" className="font-mono">
                ↑ O at ∞
              </text>
            </g>
          )}
        </g>
        {PP && (
          <Handle
            x={s.sx(PP[0])}
            y={s.sy(PP[1])}
            color="var(--link-1)"
            label="Point P on the curve (left/right move, up/down switch branch)"
            valueNow={PP[0]}
            valueText={`P = ${ptStr(PP)}`}
            VW={VW}
            VH={VH}
            strong={LP.on}
            linkProps={LP.props}
            onDrag={(v) => setP(nearest(v))}
            onKey={(d, big) => setP((o) => keyMove(snap(o), d, big))}
          />
        )}
        {!dbl && QQ && (
          <Handle
            x={s.sx(QQ[0])}
            y={s.sy(QQ[1])}
            color="var(--link-2)"
            label="Point Q on the curve (left/right move, up/down switch branch)"
            valueNow={QQ[0]}
            valueText={`Q = ${ptStr(QQ)}`}
            VW={VW}
            VH={VH}
            strong={LQ.on}
            linkProps={LQ.props}
            onDrag={(v) => setQ(nearest(v))}
            onKey={(d, big) => setQ((o) => keyMove(snap(o), d, big))}
          />
        )}
        <text x={VW - 8} y={VH - 30} textAnchor="end" fontSize={14} fill="var(--muted)" className="font-mono" aria-hidden>
          {singular ? "Δ = 0: singular, not elliptic!" : `Δ = ${fmt(disc, 1)}`}
        </text>
      </svg>
    </>
  );

  const C = 360 / p;
  const finite = (
    <svg viewBox={`0 0 ${VW} ${VW}`} className="mx-auto w-full max-w-md select-none" role="group" aria-label={`Points of the curve over the field with ${p} elements`}>
      <rect x={20} y={20} width={p * C} height={p * C} fill="none" stroke="var(--line)" />
      {[0, Math.floor(p / 2), p - 1].map((t) => (
        <g key={t} aria-hidden fontSize={14} fill="var(--muted)" className="font-mono">
          <text x={20 + (t + 0.5) * C} y={20 + p * C + 14} textAnchor="middle">
            {t}
          </text>
          <text x={14} y={20 + (p - t - 0.5) * C + 4} textAnchor="end">
            {t}
          </text>
        </g>
      ))}
      <line x1={20} x2={20 + p * C} y1={20 + (p / 2) * C} y2={20 + (p / 2) * C} stroke="var(--line)" strokeDasharray="3 4" aria-hidden />
      {mult.length > 1 &&
        mult.slice(0, -1).map((M, i) => {
          const N2 = mult[i + 1];
          if (!M || !N2) return null;
          return (
            <line
              key={i}
              x1={20 + (M[0] + 0.5) * C}
              y1={20 + (p - M[1] - 0.5) * C}
              x2={20 + (N2[0] + 0.5) * C}
              y2={20 + (p - N2[1] - 0.5) * C}
              stroke="var(--accent)"
              strokeOpacity={0.35}
              strokeWidth={1.5}
            />
          );
        })}
      {pts.map(([x, y]) => {
        const isPick = pickOk && pickOk[0] === x && pickOk[1] === y;
        const inOrbit = mult.some((M) => M && M[0] === x && M[1] === y);
        return (
          <circle
            key={`${x},${y}`}
            cx={20 + (x + 0.5) * C}
            cy={20 + (p - y - 0.5) * C}
            r={isPick ? Math.min(14, C * 0.48 + 2) : Math.max(2.5, Math.min(9, C * 0.34))}
            fill={isPick ? "var(--link-1)" : inOrbit ? "var(--accent)" : "var(--ink)"}
            role="button"
            tabIndex={-1}
            aria-label={`point (${x}, ${y})`}
            className="cursor-pointer"
            onClick={() => {
              setPick([x, y]);
              const m = ecMultiplesMod(ai, p, [x, y]);
              announce(`P = (${x}, ${y}) has order ${m.length}.`);
            }}
          />
        );
      })}
    </svg>
  );

  return (
    <Frame
      title={title ?? (view === "real" ? "Chord-and-tangent addition" : `The same curve over 𝔽${sub(p)}`)}
      desc={
        view === "real"
          ? `y² = x³ + ${fmt(a)}x + ${fmt(b)}. P = ${ptStr(PP)}, Q = ${ptStr(QQ)}, P + Q = ${ptStr(det.sum)}.`
          : `Over F${p}: ${pts.length} points plus O, so #E = ${count}.${pickOk ? ` Picked (${pickOk[0]}, ${pickOk[1]}), order ${order}.` : ""}`
      }
      controls={
        <>
          {mode === "both" && (
            <Choice
              label="numbers"
              value={view}
              options={[
                { id: "real", label: "ℝ (real)" },
                { id: "finite", label: "𝔽ₚ (clock)" },
              ]}
              onChange={setView}
            />
          )}
          {/* a "count" task is about one fixed curve: changing a, b would let #E be hit with another curve */}
          {task?.on !== "count" && (
            <>
              <Slider label="a" value={a} min={-4} max={4} step={view === "real" ? 0.1 : 1} onChange={(v) => setA(view === "real" ? v : Math.round(v))} format={(v) => fmt(v, 1)} />
              <Slider label="b" value={b} min={-4} max={4} step={view === "real" ? 0.1 : 1} onChange={(v) => setB(view === "real" ? v : Math.round(v))} format={(v) => fmt(v, 1)} />
            </>
          )}
          {view === "real" ? (
            <>
              <Button pressed={dbl} onClick={() => setDbl((d) => !d)}>
                Q = P (double)
              </Button>
              <PlayButton playing={playing} onToggle={() => setPlaying((v) => !v)} />
              <Button onClick={() => setStage((x) => (x + 1) % 4)}>Step {st}/3</Button>
              <Button
                onClick={() => {
                  const nk = k >= 8 ? 1 : k + 1;
                  setK(nk);
                  announce(nk === 1 ? "Multiples cleared" : `${nk}P = ${ptStr(ecAddDetail(a, multiples[multiples.length - 1], PP).sum)}`);
                }}
              >
                {k >= 8 ? "Clear multiples" : `Add P again (${k + 1}P)`}
              </Button>
              <p className="w-full font-mono text-sm">
                <span style={{ color: "var(--link-1)" }}>P {ptStr(PP)}</span> + <span style={{ color: "var(--link-2)" }}>Q {ptStr(QQ)}</span> ={" "}
                <span className="text-accent">{ptStr(det.sum)}</span>
                <span className="block text-muted">
                  {det.slope === null ? "vertical line: the third point is O, at infinity" : `slope ${fmt(det.slope)} · third point R* = ${ptStr(det.third)} · flip it ↕`}
                </span>
              </p>
            </>
          ) : (
            <>
              <Slider label="p" value={pi} min={0} max={PRIMES.length - 1} onChange={(v) => setPi(v)} format={(v) => String(PRIMES[v])} />
              <p className="w-full font-mono text-sm">
                {!smoothP ? (
                  <span className="text-bad">4a³ + 27b² ≡ 0 (mod {p}): singular, pick other a, b</span>
                ) : (
                  <>
                    <span className="text-accent">
                      #E = {pts.length} + 1 (for O) = {count}
                    </span>
                    <span className="text-muted">
                      {" "}
                      · p + 1 = {p + 1} · Hasse: |{count} − {p + 1}| = {Math.abs(count - p - 1)} ≤ 2√{p} ≈ {fmt(2 * Math.sqrt(p), 1)}
                    </span>
                    <span className="block text-muted">
                      y² ≡ x³ {mod(ai, p) ? `+ ${mod(ai, p) === 1 ? "" : mod(ai, p)}x ` : ""}+ {mod(bi, p)} (mod {p}).{" "}
                      {pickOk ? (
                        <>
                          P = ({pickOk[0]}, {pickOk[1]}) has <span className="text-accent">order {order}</span> (which divides {count}).
                        </>
                      ) : (
                        "Tap a dot to see P, 2P, 3P, …"
                      )}
                    </span>
                  </>
                )}
              </p>
              {pts.length > 0 && (
                <Button
                  onClick={() => {
                    const i = pickOk ? pts.findIndex(([x, y]) => x === pickOk[0] && y === pickOk[1]) : -1;
                    const nx = pts[(i + 1) % pts.length];
                    setPick(nx);
                    announce(`P = (${nx[0]}, ${nx[1]}) has order ${ecMultiplesMod(ai, p, nx).length}.`);
                  }}
                >
                  Next point
                </Button>
              )}
              {pickOk && smoothP && (
                <span className="font-mono text-sm text-muted">
                  P + P ={" "}
                  {(() => {
                    const D = ecAddMod(ai, p, pickOk, pickOk);
                    return D ? `(${D[0]}, ${D[1]})` : "O";
                  })()}
                </span>
              )}
            </>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {view === "real" ? real : finite}
    </Frame>
  );
}

export const demo: EllipticAddProps = { a: -1, b: 1, mode: "both" };
