"use client";
// @visual ssr
// @height 620
import { useMemo, useState } from "react";
import { Button, Frame, useRaf } from "../shared";
import { Check, Choice } from "./kit";
import { cycleString, followRoots, GALOIS_PRESETS, galoisGroup, identityPerm, lasso, preservesRelations, QUINTIC_BRANCH, type C, type Perm } from "@/lib/math/groups";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type RootShuffleProps = {
  /** Polynomial id: "x2-2", "x3-3x+1", "x3-2", "x4-2", "cyclo5", "x5-x-1". */
  poly?: string;
  /** Which polynomials the switch offers (default all). */
  polys?: string[];
  /** Show the solvability chain. */
  chain?: boolean;
  title?: string;
  /** on: "found" (distinct allowed shuffles discovered), "order" (size of the Galois group), "loops" (coefficient loops run, quintic only). */
  task?: TaskSpec & { on?: "found" | "order" | "loops" };
};

const LABEL: Record<string, string> = { "x2-2": "x²−2", "x3-3x+1": "x³−3x+1", "x3-2": "x³−2", "x4-2": "x⁴−2", cyclo5: "x⁴+x³+x²+x+1", "x5-x-1": "x⁵−x−1" };
const CHAIN: Record<string, { steps: string[]; note: string }> = {
  "x2-2": { steps: ["C₂", "1"], note: "one square root: solvable" },
  "x3-3x+1": { steps: ["C₃", "1"], note: "abelian: solvable" },
  "x3-2": { steps: ["S₃", "A₃", "1"], note: "quotients C₂, C₃ are abelian: solvable (Cardano)" },
  "x4-2": { steps: ["D₄", "C₄", "1"], note: "quotients C₂, C₄: solvable" },
  cyclo5: { steps: ["C₄", "1"], note: "abelian: solvable" },
  "x5-x-1": { steps: ["S₅", "A₅", "?"], note: "A₅ is simple and not abelian: the chain gets stuck — no formula in radicals" },
};
const COL = ["var(--link-1)", "var(--link-2)", "var(--link-3)", "var(--link-4)", "var(--accent)"];

/**
 * RootShuffle — Galois theory as shuffling roots. The roots of a polynomial sit in the complex plane with
 * numbered labels. Tap two labels to swap them; the list of **relations** with rational coefficients
 * (e.g. r₁ + r₃ = 0, r₁² − 2 = r₂) is re-checked after every shuffle. Shuffles that keep every relation true
 * form the Galois group (x³−2: all 6 = S₃; x³−3x+1: only the 3 rotations; x⁴−2: 8 of 24 = D₄; 5th roots of
 * unity: 4 = C₄). For x⁵−x−1, "loop the coefficient" drags the constant term once round a branch point and
 * the roots trade places continuously — four such loops generate all 120 shuffles: S₅, which is not solvable.
 * Links: "roots" (slot 1, the root dots), "sigma" (slot 5, the current shuffle), "rel" (slot 2, relations).
 */
export function RootShuffle({ poly = "x3-2", polys, chain = true, title = "Shuffle the roots", task }: RootShuffleProps) {
  const options = (polys ?? GALOIS_PRESETS.map((p) => p.id)).filter((id) => GALOIS_PRESETS.some((p) => p.id === id));
  const [id, setId] = useState(poly);
  const pre = GALOIS_PRESETS.find((p) => p.id === id) ?? GALOIS_PRESETS[2];
  const n = pre.roots.length;
  const [sigma, setSigma] = useState<Perm>(() => identityPerm(n));
  const [pick, setPick] = useState<number | null>(null);
  const [found, setFound] = useState<Set<string>>(() => new Set([identityPerm(n).join()]));
  const [loops, setLoops] = useState(0);
  const [anim, setAnim] = useState<{ paths: C[][]; perm: Perm; t: number; cs: C[] } | null>(null);
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const L = { roots: useLink("roots"), sigma: useLink("sigma"), rel: useLink("rel") };
  const G = useMemo(() => galoisGroup(pre), [pre]);
  const sig = sigma.length === n ? sigma : identityPerm(n);
  const ok = preservesRelations(pre, sig);

  const commit = (next: Perm, how: string) => {
    setSigma(next);
    const good = preservesRelations(pre, next);
    if (good) setFound((f) => new Set(f).add(next.join()));
    announce(`${how}. Shuffle ${cycleString(next)} ${good ? "keeps every relation: it is in the Galois group" : "breaks a relation"}.`);
  };
  const tap = (label: number) => {
    if (anim) return;
    if (pick === null) return setPick(label);
    if (pick === label) return setPick(null);
    // swap where labels `pick` and `label` sit
    const next = sig.slice();
    [next[pick], next[label]] = [next[label], next[pick]];
    setPick(null);
    commit(next, `Swapped ${pick + 1} and ${label + 1}`);
  };

  useRaf(!!anim, (dt) => {
    if (!anim) return;
    const t = anim.t + dt * 0.45;
    if (t >= 1) {
      setAnim(null);
      setLoops((k) => k + 1);
      commit(
        sig.map((j) => anim.perm[j]),
        "Coefficient loop finished",
      );
    } else setAnim({ ...anim, t });
  });
  const runLoop = (k: number) => {
    const cs = lasso(QUINTIC_BRANCH[k]);
    const res = followRoots([1, 0, 0, 0, -1, -1], cs);
    if (reduced) {
      setLoops((x) => x + 1);
      commit(
        sig.map((j) => res.perm[j]),
        "Coefficient loop finished",
      );
    } else setAnim({ ...res, cs, t: 0 });
  };

  // positions: root j is at pre.roots[j]; during a loop animation roots move along their paths
  const frame = anim ? anim.paths[Math.min(anim.paths.length - 1, Math.floor(anim.t * (anim.paths.length - 1)))] : null;
  const rootAt = (j: number): C => (frame ? frame[j] : pre.roots[j]);
  const scale = 1.25 * Math.max(...pre.roots.map((r) => Math.hypot(r[0], r[1])));
  const S = 100 / scale;
  const X = (z: C) => z[0] * S;
  const Y = (z: C) => -z[1] * S;
  const moved = sig.map((j) => pre.roots[j]);
  const relOk = pre.relations.map((r) => {
    const v = r.f(moved);
    return Math.hypot(v[0], v[1]) < 1e-6;
  });
  const value = task?.on === "order" ? G.length : task?.on === "loops" ? loops : found.size;
  const done = useTask(task, value);
  const quintic = pre.id === "x5-x-1";
  const chainInfo = CHAIN[pre.id];

  const change = (v: string) => {
    const p = GALOIS_PRESETS.find((x) => x.id === v)!;
    setId(v);
    setSigma(identityPerm(p.roots.length));
    setFound(new Set([identityPerm(p.roots.length).join()]));
    setPick(null);
    setAnim(null);
    announce(`${LABEL[v]}: ${p.roots.length} roots.`);
  };

  return (
    <Frame
      title={title}
      desc={`Roots of ${LABEL[pre.id]}. Current shuffle ${cycleString(sig)} ${ok ? "preserves" : "breaks"} the relations. ${found.size} of ${G.length} Galois-group shuffles found.`}
      controls={
        <>
          {options.length > 1 && <Choice label="Polynomial" value={id} onChange={change} options={options.map((o) => ({ id: o, label: LABEL[o] }))} />}
          <Button onClick={() => commit(identityPerm(n), "Reset")}>Reset labels</Button>
          {quintic && (
            <div role="group" aria-label="Loop the coefficient" className="flex flex-wrap items-center gap-1.5">
              <span className="text-sm text-muted">loop c round</span>
              {QUINTIC_BRANCH.map((_, k) => (
                <Button key={k} onClick={() => !anim && runLoop(k)}>
                  {`b${k + 1}`}
                </Button>
              ))}
            </div>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="grid items-start gap-4 md:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <div>
          <svg viewBox="-125 -125 250 250" className="mx-auto w-full max-w-sm" role="group" aria-label={`Complex plane with the roots of ${LABEL[pre.id]}`}>
            <line x1={-120} x2={120} y1={0} y2={0} stroke="var(--line)" />
            <line y1={-120} y2={120} x1={0} x2={0} stroke="var(--line)" />
            <text x={118} y={30} textAnchor="end" fontSize={10} fill="var(--muted)">
              Re
            </text>
            <text x={5} y={-112} fontSize={10} fill="var(--muted)">
              Im
            </text>
            {anim &&
              anim.paths[0].map((_, j) => (
                <polyline
                  key={j}
                  points={anim.paths.map((f) => `${X(f[j]).toFixed(1)},${Y(f[j]).toFixed(1)}`).join(" ")}
                  fill="none"
                  stroke="var(--muted)"
                  strokeWidth={1}
                  strokeDasharray="2 3"
                />
              ))}
            {pre.roots.map((_, j) => (
              <circle key={j} cx={X(rootAt(j))} cy={Y(rootAt(j))} r={L.roots.on ? 7 : 5} fill="var(--link-1)" {...L.roots.props} />
            ))}
            {sig.map((j, label) => {
              const z = rootAt(j);
              const off = 17;
              const ang = Math.atan2(-Y(pre.roots[j]) || 0.0001, X(pre.roots[j]) || 0.0001);
              const x = X(z) + off * Math.cos(ang) * (Math.hypot(X(z), Y(z)) < 10 ? 0 : 1);
              const y = Y(z) - off * Math.sin(ang) * (Math.hypot(X(z), Y(z)) < 10 ? 0 : 1) - (Math.hypot(X(z), Y(z)) < 10 ? 17 : 0);
              return (
                <g
                  key={label}
                  role="button"
                  tabIndex={0}
                  aria-pressed={pick === label}
                  aria-label={`Label ${label + 1}${pick === label ? ", selected" : ""}`}
                  onClick={() => tap(label)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      tap(label);
                    }
                  }}
                  className="cursor-pointer focus-visible:outline-none focus-visible:[&>circle]:stroke-[var(--accent)]"
                  {...L.sigma.props}
                >
                  <circle
                    cx={x}
                    cy={y}
                    r={pick === label ? 14 : 12}
                    fill="var(--surface)"
                    stroke={pick === label ? "var(--accent)" : COL[label % 5]}
                    strokeWidth={pick === label || L.sigma.on ? 4 : 2.5}
                  />
                  <text x={x} y={y} dy="0.36em" textAnchor="middle" fontSize={13} fontWeight={700} fill="var(--ink)">
                    {label + 1}
                  </text>
                </g>
              );
            })}
          </svg>
          {quintic && (
            <svg viewBox="-60 -40 120 80" className="mx-auto mt-1 w-40" role="img" aria-label="Coefficient plane: c starts at −1 and loops round a branch point">
              <line x1={-58} x2={58} y1={0} y2={0} stroke="var(--line)" />
              <line y1={-38} y2={38} x1={0} x2={0} stroke="var(--line)" />
              {QUINTIC_BRANCH.map((b, k) => (
                <g key={k}>
                  <circle cx={b[0] * 30} cy={-b[1] * 30} r={2.5} fill="var(--link-4)" />
                  <text x={b[0] * 30 + 4} y={-b[1] * 30 - 4} fontSize={9.5} fill="var(--link-4)">{`b${k + 1}`}</text>
                </g>
              ))}
              <circle cx={-30} cy={0} r={2.5} fill="var(--ink)" />
              <text x={-34} y={11} fontSize={9.5} textAnchor="middle" fill="var(--ink)">
                c=−1
              </text>
              {anim && (
                <>
                  <polyline points={anim.cs.map((c) => `${(c[0] * 30).toFixed(1)},${(-c[1] * 30).toFixed(1)}`).join(" ")} fill="none" stroke="var(--accent)" strokeWidth={1} />
                  {(() => {
                    const c = anim.cs[Math.min(anim.cs.length - 1, Math.floor(anim.t * (anim.cs.length - 1)))];
                    return <circle cx={c[0] * 30} cy={-c[1] * 30} r={3} fill="var(--accent)" />;
                  })()}
                </>
              )}
            </svg>
          )}
        </div>
        <div className="space-y-2 text-sm">
          <p className="font-mono text-base">
            σ ={" "}
            <span style={{ color: "var(--accent)" }} className={L.sigma.on ? "underline" : ""}>
              {cycleString(sig)}
            </span>
            {pick !== null && <span className="text-muted"> · tap another label to swap with {pick + 1}</span>}
          </p>
          <ul className="space-y-1" {...L.rel.props}>
            {pre.relations.map((r, i) => (
              <li key={i} className={`font-mono ${L.rel.on ? "underline" : ""}`}>
                <Check ok={relOk[i]}>{r.label}</Check>
              </li>
            ))}
          </ul>
          <p className={ok ? "text-ok" : "text-bad"} aria-live="polite">
            {ok ? "✓ every relation survives — this shuffle is in the Galois group" : "✗ a relation broke — not allowed"}
          </p>
          <p>
            found <span className="font-mono">{found.size}</span> of <span className="font-mono">{G.length}</span> allowed shuffles (out of {factorial(n)}) · Gal ={" "}
            <span className="font-mono">{pre.group}</span>
          </p>
          {chain && chainInfo && (
            <p className="rounded-lg border border-line p-2">
              <span className="font-mono">{chainInfo.steps.join(" ▷ ")}</span>
              <br />
              <span className={pre.solvable ? "text-ok" : "text-bad"}>{chainInfo.note}</span>
            </p>
          )}
        </div>
      </div>
    </Frame>
  );
}

const factorial = (k: number): number => (k <= 1 ? 1 : k * factorial(k - 1));

export const demo: RootShuffleProps = { poly: "x3-2" };
