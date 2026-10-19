"use client";
// @visual view
// @height 560
import { useState } from "react";
import { Line, MovablePoint, Polygon, Text } from "mafs";
import { Button, Frame, Slider, fmt } from "../shared";
import { Plane } from "../Plane";
import { congruentSSS, scaleAbout, similarityRatio, triAngles, triArea, triSides, type Pt } from "@/lib/math/algebra";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type TriangleLabProps = {
  /** "angles": drag the corners, angles always add to 180° (with the parallel-line proof).
   *  "congruence": match a ghost triangle's three sides (SSS). "similar": scale a copy by k. */
  mode?: "angles" | "congruence" | "similar";
  /** Starting corners A, B, C (snap to halves). */
  A?: Pt;
  B?: Pt;
  C?: Pt;
  /** congruence mode: the ghost triangle to match (any position/orientation). */
  ghost?: [Pt, Pt, Pt];
  /** similar mode: starting scale factor. */
  k?: number;
  title?: string;
  /** on: "sum" | "A" | "B" | "C" (angles in °) | "congruent" (1 when SSS holds) | "k" | "area" (scaled area, similar mode) | "ratio" (copy area ÷ original area). */
  task?: TaskSpec & { on: "sum" | "A" | "B" | "C" | "congruent" | "k" | "area" | "ratio" };
};

const snap = (v: number) => Math.round(v * 2) / 2;
const clampP = ([x, y]: Pt): Pt => [Math.max(-6.5, Math.min(6.5, snap(x))), Math.max(-4.5, Math.min(4.5, snap(y)))];
const COLORS = ["var(--link-1)", "var(--link-2)", "var(--link-3)"];

function sector(V: Pt, P: Pt, Q: Pt, r: number): Pt[] {
  const a0 = Math.atan2(P[1] - V[1], P[0] - V[0]);
  let d = Math.atan2(Q[1] - V[1], Q[0] - V[0]) - a0;
  while (d > Math.PI) d -= 2 * Math.PI;
  while (d < -Math.PI) d += 2 * Math.PI;
  const pts: Pt[] = [V];
  for (let i = 0; i <= 24; i++) {
    const t = a0 + (d * i) / 24;
    pts.push([V[0] + r * Math.cos(t), V[1] + r * Math.sin(t)]);
  }
  return pts;
}
const mid = (P: Pt, Q: Pt): Pt => [(P[0] + Q[0]) / 2, (P[1] + Q[1]) / 2];
/** Wedge radius: big enough to see past the drag handle, small enough to stay inside the triangle. */
const wedgeR = (V: Pt, P: Pt, Q: Pt) => Math.max(0.6, Math.min(1.6, 0.4 * Math.min(Math.hypot(P[0] - V[0], P[1] - V[1]), Math.hypot(Q[0] - V[0], Q[1] - V[1]))));
const unit = (P: Pt, Q: Pt): Pt => { const l = Math.hypot(Q[0] - P[0], Q[1] - P[1]) || 1; return [(Q[0] - P[0]) / l, (Q[1] - P[1]) / l]; };

/**
 * A triangle lab. Drag the three corners (Mafs points: keyboard arrows work too).
 * angles: coloured angle wedges at A (blue), B (green), C (yellow) and their live sum, always 180°;
 *   "Show proof" draws the line through C parallel to AB and copies A and B there as alternate angles.
 * congruence: a dashed ghost triangle; move the corners until your three sides equal its three (SSS ✓).
 * similar: an orange copy scaled by k about A — angles stay, sides ×k, area ×k².
 * Links: "A"/"B"/"C" (slots 1/2/3, the angles), "sum" (slot 5), "sides" (slot 4), "k" (slot 5, the scaled copy).
 */
export function TriangleLab({ mode = "angles", A: A0 = [-3, -2], B: B0 = [3, -2], C: C0 = [0.5, 2.5], ghost = [[1, 1], [5, 1], [1, 4]], k: k0 = 2, title, task }: TriangleLabProps) {
  const [P, setP] = useState<[Pt, Pt, Pt]>([A0, B0, C0]);
  const [proof, setProof] = useState(false);
  const [k, setK] = useState(k0);
  const announce = useAnnounce();
  const [A, B, C] = P;
  const ang = triAngles(A, B, C);
  const sides = triSides(A, B, C);
  const area = triArea(A, B, C);
  const gSides = triSides(...ghost);
  const cong = congruentSSS(sides, gSides, 0.01);
  const sim = !cong && mode === "congruence" ? similarityRatio(gSides, sides, 0.01) : NaN;
  const degenerate = area < 1e-9;
  const value = task
    ? { sum: ang[0] + ang[1] + ang[2], A: ang[0], B: ang[1], C: ang[2], congruent: cong ? 1 : 0, k, area: area * k * k, ratio: k * k }[task.on]
    : 0;
  const done = useTask(task, value);
  const links = [useLink("A"), useLink("B"), useLink("C")];
  const lsum = useLink("sum");
  const lsd = useLink("sides");
  const lk = useLink("k");

  const move = (i: number, v: Pt) => {
    const nv = clampP(v);
    if (nv[0] === P[i][0] && nv[1] === P[i][1]) return;
    const np = P.map((q, j) => (j === i ? nv : q)) as [Pt, Pt, Pt];
    setP(np);
    const a = triAngles(...np).map((x) => Math.round(x));
    if (mode === "congruence") {
      const ok = congruentSSS(triSides(...np), gSides, 0.01);
      announce(ok ? "All three sides match: congruent by SSS." : `Sides ${triSides(...np).map((s) => fmt(s, 2)).join(", ")}.`);
    } else announce(`Angles ${a.join(", ")} degrees; they add to 180.`);
  };

  const heading = title ?? (mode === "congruence" ? "Congruence: match the ghost" : mode === "similar" ? "Similar triangles: scale by k" : "Angles in a triangle");
  const S = mode === "similar" ? ([A, scaleAbout(B, A, k), scaleAbout(C, A, k)] as [Pt, Pt, Pt]) : null;
  const names = ["A", "B", "C"];
  // proof: line through C parallel to AB; copies of angle A and B at C
  const u = unit(A, B);

  return (
    <Frame
      title={heading}
      desc={
        mode === "congruence"
          ? `Your triangle has sides ${sides.map((s) => fmt(s, 2)).join(", ")}; the ghost has ${gSides.map((s) => fmt(s, 2)).join(", ")}. ${cong ? "Congruent (SSS)." : "Not yet congruent."}`
          : mode === "similar"
            ? `Copy scaled by ${fmt(k)} about A: sides ×${fmt(k)}, angles unchanged, area ${fmt(area, 2)} → ${fmt(area * k * k, 2)}.`
            : `Angles A ${fmt(ang[0], 1)}°, B ${fmt(ang[1], 1)}°, C ${fmt(ang[2], 1)}°, sum 180°.`
      }
      controls={
        <>
          {mode === "angles" && <Button onClick={() => setProof((p) => !p)} pressed={proof}>{proof ? "Hide proof" : "Show proof (parallel line)"}</Button>}
          {mode === "similar" && <Slider label="scale k" value={k} min={0.25} max={2} step={0.25} onChange={(v) => { setK(v); announce(`Scale ${v}: sides times ${v}, area times ${fmt(v * v, 4)}.`); }} format={(v) => fmt(v)} color="var(--link-5)" />}
          <p className="w-full font-mono text-sm tabular-nums sm:text-base">
            {mode !== "congruence" &&
              ang.map((x, i) => (
                <span key={i} style={{ color: COLORS[i] }} className={links[i].on ? "underline" : ""}>
                  {names[i]} {fmt(x, 1)}°{i < 2 ? " + " : ""}
                </span>
              ))}
            {mode !== "congruence" && (
              <span style={{ color: "var(--link-5)" }} className={lsum.on ? "underline" : ""}> = {degenerate ? "—" : fmt(ang[0] + ang[1] + ang[2], 1)}°</span>
            )}
            {mode === "congruence" && (
              <span style={{ color: "var(--link-4)" }} className={lsd.on ? "underline" : ""}>
                your sides {[...sides].sort((p, q) => p - q).map((s) => fmt(s, 2)).join(", ")} · ghost {[...gSides].sort((p, q) => p - q).map((s) => fmt(s, 2)).join(", ")}
              </span>
            )}
          </p>
          {mode === "congruence" && (
            <p className={`w-full text-sm ${cong ? "text-ok" : "text-muted"}`}>
              {cong ? "✓ Congruent by SSS — same shape, same size." : Number.isFinite(sim) ? `Same shape, scaled ×${fmt(sim, 2)}: similar, not congruent.` : "Not congruent yet."}
            </p>
          )}
          {mode === "similar" && (
            <p className="w-full text-sm text-muted">
              sides ×{fmt(k)} · angles unchanged · area {fmt(area, 2)} → <span style={{ color: "var(--link-5)" }}>{fmt(area * k * k, 2)}</span> (×{fmt(k * k, 4)})
            </p>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <Plane view={{ x: [-7, 7], y: [-5, 5] }} height={340} square>
        {mode === "congruence" && <Polygon points={ghost} color="var(--muted)" fillOpacity={0.08} strokeStyle="dashed" />}
        {S && (
          <g {...lk.props}>
            <Polygon points={S} color="var(--link-5)" fillOpacity={lk.on ? 0.3 : 0.12} weight={lk.on ? 4 : 2} />
          </g>
        )}
        <g {...lsd.props}>
          <Polygon points={P} color={mode === "congruence" && cong ? "var(--ok)" : "var(--ink)"} fillOpacity={0.06} weight={lsd.on ? 4 : 2.5} />
        </g>
        {mode !== "congruence" &&
          !degenerate &&
          P.map((V, i) => (
            <g key={i} {...links[i].props}>
              <Polygon points={sector(V, P[(i + 1) % 3], P[(i + 2) % 3], wedgeR(V, P[(i + 1) % 3], P[(i + 2) % 3]))} color={COLORS[i]} fillOpacity={links[i].on ? 0.85 : 0.5} weight={0} />
            </g>
          ))}
        {mode === "congruence" &&
          [0, 1, 2].map((i) => {
            const m = mid(P[(i + 1) % 3], P[(i + 2) % 3]);
            return (
              <Text key={i} x={m[0]} y={m[1]} size={13} color="var(--link-4)" attach="n" attachDistance={8}>
                {fmt(sides[i], 2)}
              </Text>
            );
          })}
        {mode === "angles" && proof && !degenerate && (
          <>
            <Line.ThroughPoints point1={C} point2={[C[0] + u[0], C[1] + u[1]]} color="var(--link-5)" style="dashed" />
            <g {...links[0].props}>
              <Polygon points={sector(C, [C[0] - u[0], C[1] - u[1]], A, wedgeR(C, A, B))} color={COLORS[0]} fillOpacity={0.8} weight={0} />
            </g>
            <g {...links[1].props}>
              <Polygon points={sector(C, [C[0] + u[0], C[1] + u[1]], B, wedgeR(C, A, B))} color={COLORS[1]} fillOpacity={0.8} weight={0} />
            </g>
          </>
        )}
        {P.map((V, i) => {
          const c = mid(mid(P[0], P[1]), P[2]);
          const off = unit([c[0] * 0.66 + V[0] * 0.34, c[1] * 0.66 + V[1] * 0.34], V);
          return (
            <Text key={`n${i}`} x={V[0] + off[0] * 0.9} y={V[1] + off[1] * 0.9} size={15} color="var(--ink)">
              {names[i]}
            </Text>
          );
        })}
        {P.map((V, i) => (
          <MovablePoint key={i} point={V} color="var(--accent)" constrain={(v) => clampP(v as Pt)} onMove={(v) => move(i, v)} />
        ))}
      </Plane>
    </Frame>
  );
}

export const demo: TriangleLabProps = { mode: "angles" };
