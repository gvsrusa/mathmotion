"use client";
// @visual ssr
// @height 560
import { useId, useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { pct } from "./parts";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { posterior } from "@/lib/math/probability";

export type BayesAreaProps = {
  /** P(H): share of the square in the left strip */
  prior?: number;
  /** P(E | H): sensitivity, share of the left strip that tests positive */
  sens?: number;
  /** P(E | not H): false-positive rate, share of the right strip that tests positive */
  falsePos?: number;
  /** names for H and E */
  hName?: string;
  eName?: string;
  title?: string;
  /** on: "posterior" = P(H | E), "prior", "sens", "falsePos" */
  task?: TaskSpec & { on?: "posterior" | "prior" | "sens" | "falsePos" };
};

const PRESETS = [
  { label: "Medical test", prior: 0.01, sens: 0.9, falsePos: 0.09 },
  { label: "Rare + great test", prior: 0.001, sens: 0.99, falsePos: 0.01 },
  { label: "Spam filter", prior: 0.5, sens: 0.95, falsePos: 0.05 },
];

const X = 40;
const Y = 34;
const S = 250;

/** Bayes' rule as areas. The unit square is split left/right by the prior P(H); inside each strip the part where
 *  the evidence E shows up is shaded (P(E|H) on the left, P(E|¬H) on the right). Knowing E happened keeps only the
 *  shaded pieces — the bar on the right rescales them, and P(H|E) is the orange share. Also shows counts out of
 *  1000 people. Links: "prior" (1, the H strip), "tp" (5, true positives P(E|H)P(H)), "fp" (4, false positives
 *  P(E|¬H)P(¬H)), "post" (3, the rescaled posterior bar). */
export function BayesArea({ prior: p0 = 0.01, sens: s0 = 0.9, falsePos: f0 = 0.09, hName = "sick", eName = "test +", title = "Bayes' rule as area", task }: BayesAreaProps) {
  const [prior, setPrior] = useState(p0);
  const [sens, setSens] = useState(s0);
  const [fp, setFp] = useState(f0);
  const announce = useAnnounce();
  const arrowId = `bayes-arrow-${useId().replace(/[^a-zA-Z0-9_-]/g, "")}`;
  const lPrior = useLink("prior");
  const lTp = useLink("tp");
  const lFp = useLink("fp");
  const lPost = useLink("post");
  const post = posterior(prior, sens, fp);
  const tp = prior * sens;
  const fpA = (1 - prior) * fp;
  const value = task?.on === "prior" ? prior : task?.on === "sens" ? sens : task?.on === "falsePos" ? fp : post;
  const done = useTask(task, value);
  const say = (pr: number, se: number, f: number) => announce(`Posterior: ${pct(posterior(pr, se, f))} of the ${eName} results are really ${hName}.`);

  const w = Math.max(S * prior, 1.5);
  const hTp = S * sens;
  const hFp = S * fp;
  const people = (v: number) => (v * 1000 < 10 ? fmt(v * 1000, 1) : String(Math.round(v * 1000)));
  // positives-only bar
  const BX = 330;
  const BW = 52;
  const tot = tp + fpA;
  const hPost = tot > 0 ? S * (tp / tot) : 0;

  return (
    <Frame
      title={title}
      desc={`P(${hName}) ${pct(prior, 1)}, P(${eName} given ${hName}) ${pct(sens, 0)}, P(${eName} given not ${hName}) ${pct(fp, 0)}. Posterior P(${hName} given ${eName}) = ${pct(post)}.`}
      controls={
        <>
          <Slider label={`P(${hName})`} value={prior} min={0.001} max={0.6} step={0.001} format={(v) => pct(v, v < 0.1 ? 1 : 0)} color="var(--link-1)" onChange={(v) => { setPrior(v); say(v, sens, fp); }} />
          <Slider label={`P(${eName} | ${hName})`} value={sens} min={0} max={1} step={0.01} format={(v) => pct(v, 0)} color="var(--link-5)" onChange={(v) => { setSens(v); say(prior, v, fp); }} />
          <Slider label={`P(${eName} | not)`} value={fp} min={0} max={0.6} step={0.01} format={(v) => pct(v, 0)} color="var(--link-4)" onChange={(v) => { setFp(v); say(prior, sens, v); }} />
          <div className="flex flex-wrap gap-2">
            {PRESETS.map((p) => (
              <Button key={p.label} onClick={() => { setPrior(p.prior); setSens(p.sens); setFp(p.falsePos); say(p.prior, p.sens, p.falsePos); }}>{p.label}</Button>
            ))}
          </div>
          <p className="w-full font-mono text-sm tabular-nums">
            Out of 1000 people: <span style={{ color: "var(--link-5)" }}>{people(tp)} {hName} &amp; {eName}</span>,{" "}
            <span style={{ color: "var(--link-4)" }}>{people(fpA)} not {hName} &amp; {eName}</span>. P({hName} | {eName}) ={" "}
            <b style={{ color: "var(--link-3)" }}>{pct(post)}</b>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox="0 0 410 320" className="w-full max-w-xl">
        {/* the whole square = everyone */}
        <rect x={X} y={Y} width={S} height={S} fill="none" stroke="var(--line)" strokeWidth={1.5} />
        {/* H strip */}
        <g {...lPrior.props}>
          <rect x={X} y={Y} width={w} height={S} fill="var(--link-1)" fillOpacity={0.12} stroke="var(--link-1)" strokeWidth={lPrior.on ? 4 : 2} />
        </g>
        <g {...lTp.props}>
          <rect x={X} y={Y} width={w} height={hTp} fill="var(--link-5)" fillOpacity={lTp.on ? 1 : 0.8} />
        </g>
        <g {...lFp.props}>
          <rect x={X + w} y={Y} width={S - w} height={hFp} fill="var(--link-4)" fillOpacity={lFp.on ? 0.9 : 0.6} />
        </g>
        {/* dashed lines: "evidence" row */}
        <line x1={X + w} x2={X + S} y1={Y + hFp} y2={Y + hFp} stroke="var(--link-4)" strokeDasharray="3 3" />
        <text x={X} y={Y - 10} fontSize={14.5} fill="var(--link-1)">{hName} ← {pct(prior, prior < 0.1 ? 1 : 0)}</text>
        <text x={X + S} y={Y - 10} fontSize={14.5} fill="var(--muted)" textAnchor="end">not {hName}</text>
        <text x={X + S + 6} y={Y + Math.min(hFp, S - 6) / 2 + 4} fontSize={14} fill="var(--link-4)" transform={`rotate(90 ${X + S + 6} ${Y + Math.min(hFp, S - 6) / 2 + 4})`} textAnchor="middle">
          {eName}
        </text>
        <text x={X + S / 2} y={Y + S + 18} fontSize={14.5} fill="var(--muted)" textAnchor="middle">area = probability · whole square = 1</text>
        {/* zoom callout for a thin strip */}
        {prior < 0.08 && (
          <g>
            <line x1={X + w} y1={Y + Math.min(hTp, S) / 2} x2={X + 40} y2={Y + S - 40} stroke="var(--link-5)" strokeWidth={1} />
            <text x={X + 44} y={Y + S - 36} fontSize={14} fill="var(--link-5)">the {hName} &amp; {eName} sliver</text>
          </g>
        )}
        {/* positives only, rescaled */}
        <g {...lPost.props}>
          <text x={BX + BW / 2} y={Y - 10} fontSize={14.5} fill="var(--muted)" textAnchor="middle">only {eName}</text>
          <rect x={BX} y={Y} width={BW} height={S} fill="none" stroke="var(--link-3)" strokeWidth={lPost.on ? 3.5 : 1.5} />
          <rect x={BX} y={Y} width={BW} height={S - hPost} fill="var(--link-4)" fillOpacity={0.6} />
          <rect x={BX} y={Y + S - hPost} width={BW} height={hPost} fill="var(--link-5)" fillOpacity={0.85} />
          <text x={BX + BW / 2} y={Y + S + 18} fontSize={14.5} fill="var(--link-3)" textAnchor="middle" className="font-mono font-bold">{pct(post)}</text>
        </g>
        <path d={`M${X + S + 14},${Y + S / 2} L${BX - 6},${Y + S / 2}`} stroke="var(--muted)" markerEnd={`url(#${arrowId})`} />
        <defs>
          <marker id={arrowId} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
            <path d="M0,0 L10,5 L0,10 Z" fill="var(--muted)" />
          </marker>
        </defs>
      </svg>
    </Frame>
  );
}

export const demo: BayesAreaProps = { prior: 0.01, sens: 0.9, falsePos: 0.09 };
