"use client";
// @visual ssr
// @height 520
import { useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { Grid, pathOf, scale, type Box } from "./plot";
import { PEN_CASES, limitAt, sampleSegments, type Discontinuity } from "@/lib/math/limits";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

const BOX: Box = { x: [-2, 4], y: [-3, 3] };
const W = 600;
const H = 300;
const S = scale(BOX, W, H);
const KINDS = PEN_CASES.map((c) => c.kind);

const LIFT_TEXT: Record<Discontinuity, string> = {
  continuous: "No lift needed: the pen glides straight through x = 1.",
  removable: "Lift! Hop over the hole to the stray dot f(1), then hop back — 2 lifts.",
  jump: "Lift! The graph jumps from −1 up to 1. The pen has to leap.",
  infinite: "Lift! The graph dives down to −∞ and comes back from +∞.",
  oscillating: "Stuck: infinitely many wiggles before x = 1. The pen can never get there.",
};
const CANT_FIX: Record<Discontinuity, string> = {
  continuous: "Nothing to fix: already continuous.",
  removable: "",
  jump: "Moving one point can't fix a jump: the two sides head to different heights.",
  infinite: "Moving one point can't fix a blow-up: there is no height to aim for.",
  oscillating: "Moving one point can't fix endless wiggling: the values never settle.",
};

export type ContinuityPenProps = {
  /** Initially selected graph. */
  kind?: Discontinuity;
  /** Which graphs to offer (default: all five). */
  kinds?: Discontinuity[];
  /** Label the gallery buttons "Graph A, B, …" and reveal the name only once the pen reaches x = 1. */
  hideNames?: boolean;
  autoplay?: boolean;
  title?: string;
  task?: TaskSpec & { on?: "progress" | "lifts" | "kind" | "repaired" };
};

/**
 * "Draw it without lifting the pen." A pen traces a graph left to right across x = 1 (play or
 * drag the slider). Gallery: continuous, removable (hole + stray dot), jump, infinite and
 * oscillating sin(1/(x−1)). The pen counts lifts at x = 1; "Patch the hole" moves f(1) onto the
 * hole, which only works for the removable case. Task `on`: "progress" (0–1 of the way across),
 * "lifts" (lifts so far), "kind" (selected graph: 0 continuous, 1 removable, 2 jump, 3 infinite,
 * 4 oscillating), "repaired" (1 once the hole is patched). Links: limit(5) open circles at the
 * one-sided limits, fa(2) the dot f(1), a(3) the line x = 1.
 */
export function ContinuityPen({ kind = "removable", kinds = KINDS, hideNames = false, autoplay = false, title = "Draw without lifting the pen", task }: ContinuityPenProps) {
  const shown = PEN_CASES.filter((c) => kinds.includes(c.kind));
  const [k, setK] = useState<Discontinuity>(kinds.includes(kind) ? kind : shown[0].kind);
  const [p, setP] = useState(0);
  const [playing, setPlaying] = useState(autoplay);
  const [repaired, setRepaired] = useState(false);
  const [note, setNote] = useState("");
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const lk = { limit: useLink("limit"), fa: useLink("fa"), a: useLink("a") };

  const c = PEN_CASES.find((q) => q.kind === k)!;
  const lim = useMemo(() => limitAt(c.f, c.a), [c]);
  const segs = useMemo(() => sampleSegments(c.f, BOX.x[0], BOX.x[1], 1500, 1.2, BOX.y[0], BOX.y[1]), [c]);
  const fixed = repaired && k === "removable";
  const fa = fixed ? lim.value : c.fa;
  const penX = BOX.x[0] + (BOX.x[1] - BOX.x[0]) * p;
  const passed = penX >= c.a;
  const lifts = passed ? (fixed ? 0 : c.lifts) : 0;
  const drawn = useMemo(() => segs.map((s) => s.filter(([x]) => x <= penX)).filter((s) => s.length > 1), [segs, penX]);
  const idx = KINDS.indexOf(k);
  const name = (q: (typeof PEN_CASES)[number]) => (hideNames ? `Graph ${String.fromCharCode(65 + shown.indexOf(q))}` : q.label);
  const reveal = !hideNames || passed;

  const done = useTask(task, task?.on === "progress" ? p : task?.on === "lifts" ? lifts : task?.on === "kind" ? idx : fixed ? 1 : 0);

  useRaf(playing, (dt) => {
    const np = Math.min(1, p + dt / 5);
    if (p < (c.a - BOX.x[0]) / 6 && np >= (c.a - BOX.x[0]) / 6) announce(fixed ? "Patched: no lifts." : LIFT_TEXT[k]);
    setP(np);
    if (np >= 1) setPlaying(false);
  });

  const pick = (q: Discontinuity) => {
    setK(q);
    setP(0);
    setRepaired(false);
    setNote("");
    setPlaying(false);
  };
  const repair = () => {
    if (k === "removable") {
      setRepaired(true);
      setNote(`Patched: f(1) moved from 1.8 to the hole at ${fmt(lim.value, 3)}. Now no lift is needed.`);
      announce("Hole patched. The function is now continuous at 1.");
    } else setNote(CANT_FIX[k]);
  };

  const ty = (y: number) => Math.min(H - 6, Math.max(6, S.sy(y)));
  const penY = c.f(penX);
  const py = Number.isFinite(penY) ? ty(penY) : H / 2;
  const status = !passed ? `Pen at x = ${fmt(penX, 2)}. Lifts so far: 0.` : fixed ? "Patched: the pen glides through with no lift." : LIFT_TEXT[k];

  return (
    <Frame
      title={title}
      desc={`${reveal ? c.label : name(c)} graph. The pen has drawn up to x = ${fmt(penX, 2)}; pen lifts so far: ${lifts}.`}
      controls={
        <>
          <div className="flex flex-wrap gap-2" role="group" aria-label="Choose a graph">
            {shown.map((q) => (
              <Button key={q.kind} pressed={q.kind === k} onClick={() => pick(q.kind)}>
                {name(q)}
              </Button>
            ))}
          </div>
          <PlayButton
            playing={playing}
            onToggle={() => {
              if (reduced) return setP(p >= 1 ? 0 : 1);
              if (p >= 1) setP(0);
              setPlaying((v) => !v);
            }}
          />
          <Slider label="pen" value={Number(p.toFixed(3))} min={0} max={1} step={0.005} onChange={(v) => { setPlaying(false); setP(v); }} format={(v) => `${Math.round(v * 100)}%`} color="var(--accent)" />
          <Button onClick={repair} pressed={fixed}>
            Patch the hole
          </Button>
          <p className="w-full text-sm" aria-live="polite">
            <span className="font-mono tabular-nums text-accent">lifts: {lifts}</span>
            <span className="text-muted"> · </span>
            {status}
            {reveal && passed && hideNames && <strong> ({c.label})</strong>}
          </p>
          {note && <p className="w-full text-sm text-muted">{note}</p>}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full rounded-xl border border-line" role="img" aria-label={`Graph ${reveal ? c.label : ""} with a pen at x = ${fmt(penX, 2)}`}>
        <Grid s={S} fontSize={22} />
        <line x1={S.sx(c.a)} x2={S.sx(c.a)} y1={0} y2={H} stroke="var(--link-3)" strokeDasharray="5 4" strokeWidth={lk.a.on ? 4 : 1.5} {...lk.a.props} />
        <path d={pathOf(segs, S)} fill="none" stroke="var(--muted)" strokeOpacity={0.6} strokeWidth={2.5} strokeDasharray="3 5" />
        <path d={pathOf(drawn, S)} fill="none" stroke="var(--ink)" strokeWidth={3} strokeLinejoin="round" />
        <g {...lk.limit.props}>
          {[lim.left, lim.right]
            .filter((v, i, arr) => Number.isFinite(v) && (i === 0 || !Number.isFinite(arr[0]) || Math.abs(v - arr[0]) > 1e-9))
            .map((v) => (fixed ? null : <circle key={v} cx={S.sx(c.a)} cy={S.sy(v)} r={lk.limit.on ? 8 : 6} fill="var(--surface)" stroke="var(--accent)" strokeWidth={2.5} />))}
        </g>
        {Number.isFinite(fa) && (
          <circle
            cx={S.sx(c.a)}
            cy={0}
            r={lk.fa.on ? 8 : 6}
            fill="var(--link-2)"
            style={{ transform: `translateY(${S.sy(fa)}px)`, transition: reduced ? undefined : "transform 0.6s ease" }}
            {...lk.fa.props}
          />
        )}
        {passed && lifts > 0 && (
          <text x={S.sx(c.a) + 10} y={26} fontSize={26} fill="var(--bad)" className="font-mono">
            {k === "oscillating" ? "stuck!" : "lift!"}
          </text>
        )}
        {/* the pen */}
        <g transform={`translate(${S.sx(penX)},${py})`} aria-hidden>
          <line x1={0} y1={0} x2={14} y2={-26} stroke="var(--accent)" strokeWidth={5} strokeLinecap="round" />
          <circle r={5} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} />
        </g>
      </svg>
    </Frame>
  );
}

export const demo: ContinuityPenProps = { kind: "jump" };
