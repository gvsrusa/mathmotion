"use client";
// @visual view
// @height 600
import { useMemo, useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { coverMembers, gapLength, greedySubcover, uncovered, type CoverKind, type Interval } from "@/lib/math/analysis";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { useMinFont } from "./useMinFont";

const W = 600;
const LO = -0.12;
const HI = 1.16;
const X = (v: number) => 20 + ((W - 40) * (v - LO)) / (HI - LO);

export type OpenCoverProps = {
  /** "shrink": U_n = (1/(n+1), 1.1); "local": every x > 0 gets (x/2, 3x/2). */
  cover?: CoverKind;
  /** true = the closed interval [0, 1] (a cover must then also contain 0: U₀ = (−ε, ε)); false = the open interval (0, 1). */
  closed?: boolean;
  /** Radius ε of the extra set around 0 (closed case). */
  eps?: number;
  /** How many members of the cover are kept at the start. */
  keep?: number;
  /** Show the [0,1] / (0,1) and cover switches (default true). */
  switchable?: boolean;
  title?: string;
  /** `on`: "kept" (members kept), "gap" (uncovered length), "covered" (1 if the kept members cover the set, else 0), "subcover" (size of the greedy finite subcover, NaN if none). */
  task?: TaskSpec & { on?: "kept" | "gap" | "covered" | "subcover" };
};

/**
 * Heine–Borel: closed and bounded ⇒ every open cover has a finite subcover. The set ([0, 1] or
 * (0, 1)) sits on the number line; above it, members of an infinite open cover are stacked as
 * bars (open ends drawn hollow). The "keep" slider keeps only the first N members: uncovered
 * points are marked red with their total length. "Greedy subcover" runs the proof's march — from
 * 0, always take a member that contains the frontier and reaches farthest right. On [0, 1] it
 * stops after finitely many sets; on (0, 1) nothing contains 0, the gap near 0 shrinks forever
 * but never closes.
 * Links: "cover" (1) the members, "gap" (4) uncovered points, "sub" (5) the greedy subcover,
 * "set" (3) the interval being covered.
 */
export function OpenCover({ cover: cover0 = "shrink", closed: closed0 = false, eps: eps0 = 0.08, keep: keep0 = 6, switchable = true, title = "Open covers and finite subcovers", task }: OpenCoverProps) {
  const [kind, setKind] = useState<CoverKind>(cover0);
  const [closed, setClosed] = useState(closed0);
  const [eps, setEps] = useState(eps0);
  const [keep, setKeep] = useState(keep0);
  const [greedy, setGreedy] = useState(false);
  const announce = useAnnounce();
  const lk = { cover: useLink("cover"), gap: useLink("gap"), sub: useLink("sub"), set: useLink("set") };
  const [svgRef, fs] = useMinFont(W, 17);

  const members = useMemo(() => coverMembers(kind, keep, closed, eps), [kind, keep, closed, eps]);
  const gaps = useMemo(() => uncovered(members, 0, 1, closed), [members, closed]);
  const gl = gapLength(gaps);
  const covered = gaps.length === 0;
  const sub = useMemo(() => greedySubcover(kind, closed, eps, closed ? 60 : 9), [kind, closed, eps]);
  const value = task?.on === "gap" ? gl : task?.on === "covered" ? (covered ? 1 : 0) : task?.on === "subcover" ? (greedy && sub.covers ? sub.chosen.length : NaN) : keep;
  const done = useTask(task, value);

  const shown = greedy ? sub.chosen : members;
  const rows = shown.length;
  const rowH = Math.max(4, Math.min(14, 190 / Math.max(1, rows)));
  const H = 110 + rows * rowH + 40;
  const baseY = H - 50;

  const bar = ([a, b]: Interval, i: number, color: string, on: boolean) => {
    const y = 40 + i * rowH;
    const x1 = X(Math.max(LO, a));
    const x2 = X(Math.min(HI, b));
    return (
      <g key={i}>
        <line x1={x1} x2={x2} y1={y} y2={y} stroke={color} strokeWidth={on ? Math.min(8, rowH - 1) : Math.max(2, Math.min(6, rowH - 2))} strokeLinecap="butt" />
        {rowH >= 6 && a >= LO && <circle cx={x1} cy={y} r={Math.min(4, rowH / 2)} fill="var(--surface)" stroke={color} strokeWidth={1.5} />}
        {rowH >= 6 && b <= HI && <circle cx={x2} cy={y} r={Math.min(4, rowH / 2)} fill="var(--surface)" stroke={color} strokeWidth={1.5} />}
      </g>
    );
  };

  const toggleGreedy = () => {
    setGreedy(!greedy);
    if (!greedy) announce(sub.covers ? `Finite subcover found: ${sub.chosen.length} sets cover [0, 1].` : `After ${sub.chosen.length} sets a gap (0, ${fmt(gapLength(uncovered(sub.chosen, 0, 1, false)), 4)}] is still uncovered — it never closes.`);
  };

  return (
    <Frame
      title={title}
      desc={`${closed ? "[0, 1]" : "(0, 1)"} with the ${kind === "shrink" ? "cover U_n = (1/(n+1), 1.1)" : "cover (x/2, 3x/2)"}${closed ? ` plus (−${eps}, ${eps})` : ""}. ${greedy ? (sub.covers ? `Greedy subcover: ${sub.chosen.length} sets.` : `Greedy march: ${sub.chosen.length} sets and still a gap near 0.`) : `Keeping ${keep} members; ${covered ? "they cover the set" : `uncovered length ${fmt(gl, 4)}`}.`}`}
      controls={
        <>
          {switchable && (
            <div className="flex w-full flex-wrap gap-2">
              <Button onClick={() => setClosed(false)} pressed={!closed}>open (0, 1)</Button>
              <Button onClick={() => setClosed(true)} pressed={closed}>closed [0, 1]</Button>
              <Button onClick={() => setKind(kind === "shrink" ? "local" : "shrink")}>{kind === "shrink" ? "Cover: (x/2, 3x/2)" : "Cover: (1/(n+1), 1.1)"}</Button>
            </div>
          )}
          <Slider label="keep" value={keep} min={1} max={40} onChange={(v) => { setKeep(v); setGreedy(false); }} color="var(--link-1)" />
          {closed && <Slider label="ε at 0" value={eps} min={0.01} max={0.3} step={0.01} onChange={setEps} format={(v) => fmt(v, 2)} color="var(--link-1)" />}
          <Button onClick={toggleGreedy} pressed={greedy}>Greedy subcover</Button>
          <p className="w-full text-sm" aria-live="polite">
            {greedy ? (
              sub.covers ? (
                <span className="text-ok" {...lk.sub.props}>✓ Finite subcover: {sub.chosen.length} open sets cover [0, 1].</span>
              ) : (
                <span className="text-bad" {...lk.sub.props}>
                  After {sub.chosen.length} sets the gap (0, {fmt(gapLength(uncovered(sub.chosen, 0, 1, false)), 5)}] remains — every step shrinks it, none closes it.
                </span>
              )
            ) : covered ? (
              <span className="text-ok">✓ These {keep} sets cover {closed ? "[0, 1]" : "(0, 1)"}.</span>
            ) : (
              <span style={{ color: "var(--link-4)" }} {...lk.gap.props}>
                Uncovered: {gaps.slice(0, 3).map(([a, b]) => (a === b ? `{${fmt(a, 4)}}` : `${!closed && a === 0 ? "(" : "["}${fmt(a, 4)}, ${fmt(b, 4)}]`)).join(" ∪ ")}
                {gaps.length > 3 ? " ∪ …" : ""} · length {fmt(gl, 4)}
              </span>
            )}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg ref={svgRef} viewBox={`0 0 ${W} ${H}`} className="w-full rounded-xl border border-line" role="img" aria-label={`${rows} open intervals stacked above the ${closed ? "closed" : "open"} unit interval`}>
        <text x={20} y={22} fontSize={fs} fill="var(--muted)">
          {greedy ? "greedy subcover (left to right)" : `first ${keep} members of the cover`}
        </text>
        <g {...(greedy ? lk.sub.props : lk.cover.props)}>{shown.map((iv, i) => bar(iv, i, greedy ? "var(--accent)" : "var(--link-1)", greedy ? lk.sub.on : lk.cover.on))}</g>
        {/* the set */}
        <g {...lk.set.props}>
          <line x1={X(0)} x2={X(1)} y1={baseY} y2={baseY} stroke="var(--link-3)" strokeWidth={lk.set.on ? 7 : 5} />
          <circle cx={X(0)} cy={baseY} r={6} fill={closed ? "var(--link-3)" : "var(--surface)"} stroke="var(--link-3)" strokeWidth={2.5} />
          <circle cx={X(1)} cy={baseY} r={6} fill={closed ? "var(--link-3)" : "var(--surface)"} stroke="var(--link-3)" strokeWidth={2.5} />
        </g>
        {!greedy &&
          gaps.map(([a, b], i) => (
            <g key={i} {...lk.gap.props}>
              <line x1={X(a)} x2={Math.max(X(a) + 2, X(b))} y1={baseY} y2={baseY} stroke="var(--bad)" strokeWidth={lk.gap.on ? 9 : 7} />
              {b - a < 0.01 && <circle cx={X(a)} cy={baseY} r={5} fill="var(--bad)" />}
            </g>
          ))}
        {[0, 0.25, 0.5, 0.75, 1].map((v) => (
          <text key={v} x={X(v)} y={baseY + 8 + fs} fontSize={fs} textAnchor="middle" fill="var(--muted)" className="font-mono">{fmt(v, 2)}</text>
        ))}
      </svg>
    </Frame>
  );
}

export const demo: OpenCoverProps = {};
