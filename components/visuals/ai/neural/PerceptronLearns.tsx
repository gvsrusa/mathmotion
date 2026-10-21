"use client";
// @visual view
// @height 760
import { useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import type { Pt } from "@/lib/ml/nn";
import { halfPlanePoly, isMistake, lerpPerc, lineInBox, mistakes, nextMistake, percData, percUpdate, pm, type Perc, type PercData } from "@/lib/ml/neural";
import { CLASS_NAMES, PX, PY, PlaneGrid, PlanePoints, Pills, type EditMode } from "../aiKit";

export type PerceptronLearnsProps = {
  /** dataset: "apart" (separable, clear gap), "close" (separable, tiny gap), "xor" (impossible for one line). Default "apart". */
  data?: PercData;
  /** datasets offered as pills (default all three; [] hides the picker) */
  datasets?: PercData[];
  /** explicit points (overrides `data`) */
  points?: Pt[];
  n?: number;
  seed?: number;
  /** learning rate η (default 0.2) and starting weights [w₁, w₂, b] (default [−0.8, 0.3, 0.4]) */
  eta?: number;
  start?: [number, number, number];
  /** draw the weight vector w and each update's nudge η·y·x (default false) */
  vectors?: boolean;
  /** start learning on mount (default false; never under reduced motion) */
  autoplay?: boolean;
  /** let the learner add/erase points (default true) */
  editable?: boolean;
  title?: string;
  /**
   * Visual exercise. `on`: "mistakes" (points on the wrong side now), "updates" (rule applications so far),
   * "converged" (1 when a full pass makes no mistake), "best" (fewest mistakes any line so far had), "points".
   */
  task?: TaskSpec & { on?: "mistakes" | "updates" | "converged" | "best" | "points" };
};

const LABELS: Record<PercData, string> = { apart: "easy", close: "tight squeeze", xor: "XOR (opposite corners)" };
const SHOW = 0.35; // seconds the culprit pulses before the line moves
const MOVE = 0.45; // seconds the line takes to swing

/**
 * PerceptronLearns — Rosenblatt's perceptron learning live. A line (the fence) splits the plane: orange side = "class 1",
 * blue side = "class 0". Play scans the points in order; whenever one sits on the wrong side it pulses, and the rule
 * w ← w + η·y·x, b ← b + η·y swings the fence toward it (animated). Mistakes have a red ring. On separable data the
 * fence settles (Novikoff's theorem); on XOR it never does: the pass counter keeps climbing and the best line still
 * gets some points wrong (the "Break it" moment). Click the plane to add points (Tool and Class pills), Step for one
 * update, Reset for the starting fence, `vectors` to show the weight arrow w and the nudge η·y·x. Reduced motion:
 * Play jumps 50 updates ahead. Links: "w" (2 green, the weight arrow and the fence), "x" (1 blue, the culprit point
 * and its nudge), "eta" (3 yellow, the η slider), "y" (5 accent, the orange side/label).
 */
export function PerceptronLearns(props: PerceptronLearnsProps) {
  const {
    data: data0 = "apart", datasets = ["apart", "close", "xor"], points: given, n = 24, seed = 1, eta: eta0 = 0.2, start = [-0.8, 0.3, 0.4],
    vectors: vec0 = false, autoplay = false, editable = true, title = "A perceptron learning to sort", task,
  } = props;
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const init: Perc = useMemo(() => ({ w: [start[0], start[1]], b: start[2] }), [start]);
  const [kind, setKind] = useState<PercData | null>(given ? null : data0);
  const [pts, setPts] = useState<Pt[]>(() => given ?? percData(data0, n, seed));
  const [m, setM] = useState<Perc>(init);
  const [eta, setEta] = useState(eta0);
  const [vectors, setVectors] = useState(vec0);
  const [cursor, setCursor] = useState(0);
  const [updates, setUpdates] = useState(0);
  const [passes, setPasses] = useState(0);
  const [cleanRun, setCleanRun] = useState(0); // points checked in a row without a mistake
  const [best, setBest] = useState(() => mistakes(init, given ?? percData(data0, n, seed)));
  const [ghosts, setGhosts] = useState<Perc[]>([]);
  const [playing, setPlaying] = useState(autoplay && !reduced);
  const [mode, setMode] = useState<EditMode>("add");
  const [cls, setCls] = useState(1);
  // animation: culprit index + phase clock
  const [anim, setAnim] = useState<Anim | null>(null);
  const wL = useLink("w");
  const xL = useLink("x");
  const eL = useLink("eta");
  const yL = useLink("y");

  const wrong = mistakes(m, pts);
  const converged = pts.length > 0 && wrong === 0;

  const reset = (p = pts) => {
    setAnim(null);
    setM(init);
    setCursor(0);
    setUpdates(0);
    setPasses(0);
    setCleanRun(0);
    setGhosts([]);
    setBest(mistakes(init, p));
  };

  /** Find the next mistake from the cursor; returns false when everything is sorted. */
  const begin = (cur: Perc): boolean => {
    const i = nextMistake(cur, pts, cursor);
    if (i < 0) return false;
    const to = percUpdate(cur, pts[i], eta);
    // passes = how many times the scan wrapped around
    if (i < cursor) setPasses((p) => p + 1);
    setAnim({ i, t: 0, from: cur, to });
    return true;
  };
  const commit = (a: Anim) => {
    setM(a.to);
    setGhosts((g) => [...g.slice(-5), a.from]);
    setUpdates((u) => u + 1);
    setCursor((a.i + 1) % pts.length);
    setBest((b) => Math.min(b, mistakes(a.to, pts)));
    setCleanRun(0);
    setAnim(null);
  };
  const finish = () => {
    setPlaying(false);
    setCleanRun(pts.length);
    announce(`Every point is on its own side after ${updates} updates. The perceptron has converged.`);
  };

  /** Instant updates (Step under reduced motion, or the reduced-motion Play jump). */
  const jump = (k: number) => {
    let cur = m;
    let c = cursor;
    let u = updates;
    let ps = passes;
    let bst = best;
    const gh: Perc[] = [...ghosts];
    for (let s = 0; s < k; s++) {
      const i = nextMistake(cur, pts, c);
      if (i < 0) break;
      if (i < c) ps++;
      gh.push(cur);
      cur = percUpdate(cur, pts[i], eta);
      c = (i + 1) % pts.length;
      u++;
      bst = Math.min(bst, mistakes(cur, pts));
    }
    setAnim(null);
    setM(cur);
    setCursor(c);
    setUpdates(u);
    setPasses(ps);
    setBest(bst);
    setGhosts(gh.slice(-6));
    const left = mistakes(cur, pts);
    announce(left ? `${u} updates, ${left} points still on the wrong side.` : `Converged after ${u} updates.`);
  };

  useRaf(playing, (dt) => {
    if (!anim) {
      if (!begin(m)) finish();
      return;
    }
    const t = anim.t + dt;
    if (t >= SHOW + MOVE) commit(anim);
    else setAnim({ ...anim, t });
  });

  const step = () => {
    setPlaying(false);
    if (anim) commit(anim);
    else jump(1);
  };
  const toggle = () => {
    if (playing) return setPlaying(false);
    if (converged) return announce("Already sorted. Add a point or press Reset.");
    if (reduced) return jump(50);
    setPlaying(true);
  };

  // the line shown: mid-swing during an animation
  const a = anim;
  const shown = a && a.t > SHOW ? lerpPerc(a.from, a.to, ease(Math.min(1, (a.t - SHOW) / MOVE))) : m;
  const seg = lineInBox(shown, 1.05);
  const orange = halfPlanePoly(shown, 1.05);
  const culprit = a ? pts[a.i] : null;
  const pulse = a ? 1 + 0.5 * Math.sin(Math.min(1, a.t / SHOW) * Math.PI) : 1;
  const stuck = !converged && passes >= 3;

  const tv: Record<string, number> = { mistakes: wrong, updates, converged: converged ? 1 : 0, best, points: pts.length };
  const done = useTask(task, tv[task?.on ?? "mistakes"]);

  // weight arrow from the origin (drawn at true scale, clipped to the box)
  const wv = shown.w;
  const wLen = Math.hypot(wv[0], wv[1]);
  const wScale = wLen > 0.95 ? 0.95 / wLen : 1;
  const nudge = culprit ? [eta * pm(culprit.label) * culprit.x * wScale, eta * pm(culprit.label) * culprit.y * wScale] : null;
  const poly = (ps: [number, number][]) => ps.map(([x, y]) => `${PX(x).toFixed(1)},${PY(y).toFixed(1)}`).join(" ");

  const status = converged
    ? `✓ all ${pts.length} points sorted after ${updates} update${updates === 1 ? "" : "s"}`
    : stuck
      ? `${passes} passes and still ${wrong} wrong. Best line so far: ${best} wrong.`
      : `${wrong} on the wrong side · ${updates} updates`;

  return (
    <Frame
      title={title}
      desc={`Perceptron with weights ${fmt(m.w[0])}, ${fmt(m.w[1])} and bias ${fmt(m.b)}, learning rate ${fmt(eta)}. ${pts.length} points, ${wrong} on the wrong side, ${updates} updates, ${passes} full passes.${converged ? " Converged." : ""}${stuck ? " It keeps cycling: no straight line separates these points." : ""}`}
      controls={
        <>
          {datasets.length > 0 && (
            <Pills
              label="Data"
              value={kind ?? ("" as PercData)}
              options={datasets.map((v) => ({ v, label: LABELS[v] }))}
              onChange={(v) => {
                const p = percData(v, n, seed);
                setKind(v);
                setPts(p);
                reset(p);
                setPlaying(false);
                announce(`${LABELS[v]} data. ${v === "xor" ? "Can one straight line do it?" : ""}`);
              }}
            />
          )}
          <span {...eL.props} className="flex min-w-0 flex-1 basis-48">
            <Slider label="learning rate η" value={eta} min={0.05} max={1} step={0.05} onChange={setEta} format={(v) => fmt(v, 2)} color="var(--link-3)" />
          </span>
          <Button pressed={vectors} onClick={() => setVectors((v) => !v)}>Show arrows</Button>
          {editable && (
            <>
              <Pills label="Tool" value={mode} options={[{ v: "add", label: "＋ Add" }, { v: "erase", label: "✕ Erase" }]} onChange={setMode} />
              <Pills label="Class" value={cls} options={[0, 1].map((c) => ({ v: c, label: CLASS_NAMES[c] }))} onChange={setCls} />
            </>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <PlayButton playing={playing} onToggle={toggle} />
        <Button onClick={step}>Step</Button>
        <Button onClick={() => { setPlaying(false); reset(); announce("Fence back at the start."); }}>↺ Reset</Button>
        <p className="font-mono text-sm tabular-nums" aria-live="polite" style={{ color: converged ? "var(--ok)" : stuck ? "var(--bad)" : "var(--ink)" }}>
          {status}
        </p>
      </div>
      <div className="relative mx-auto aspect-square w-full max-w-md overflow-hidden rounded-xl border border-line bg-surface-2">
        <PlanePoints
          points={pts}
          editable={editable}
          mode={mode}
          activeClass={cls}
          classes={2}
          onChange={(p) => { setPts(p); setKind(null); setBest(mistakes(m, p)); setCleanRun(0); setAnim(null); }}
          onClass={setCls}
          label="Points to sort"
          r={7}
        >
          {/* orange half-plane + faint blue elsewhere */}
          <rect x={0} y={0} width={400} height={400} fill="var(--link-1)" fillOpacity={0.1} />
          {orange.length > 2 && <polygon points={poly(orange)} fill="var(--accent)" fillOpacity={yL.on ? 0.3 : 0.16} {...yL.props} />}
          <PlaneGrid />
          {ghosts.map((g, k) => {
            const s = lineInBox(g, 1.05);
            return s ? <line key={k} x1={PX(s[0][0])} y1={PY(s[0][1])} x2={PX(s[1][0])} y2={PY(s[1][1])} stroke="var(--ink)" strokeOpacity={0.05 + 0.05 * k} strokeWidth={2} /> : null;
          })}
        </PlanePoints>
        {/* overlay: fence, mistake rings, culprit, arrows (no pointer events, so clicks reach the points layer) */}
        <svg viewBox="0 0 400 400" className="pointer-events-none absolute inset-0 h-full w-full" aria-hidden>
          {seg && (
            <line x1={PX(seg[0][0])} y1={PY(seg[0][1])} x2={PX(seg[1][0])} y2={PY(seg[1][1])} stroke={wL.on ? "var(--link-2)" : "var(--ink)"} strokeWidth={wL.on ? 6 : 4} strokeLinecap="round" />
          )}
          {pts.map((p, i) => (isMistake(m, p) ? <circle key={i} cx={PX(p.x)} cy={PY(p.y)} r={12} fill="none" stroke="var(--bad)" strokeWidth={2} strokeDasharray="3 2" /> : null))}
          {culprit && (
            <circle cx={PX(culprit.x)} cy={PY(culprit.y)} r={14 * pulse} fill="none" stroke={xL.on ? "var(--link-1)" : "var(--ink)"} strokeWidth={3} />
          )}
          {vectors && (
            <g>
              <defs>
                <marker id="perc-arrow" viewBox="0 0 10 10" refX={8} refY={5} markerWidth={6} markerHeight={6} orient="auto-start-reverse">
                  <path d="M0,0L10,5L0,10z" fill="context-stroke" />
                </marker>
              </defs>
              <line x1={PX(0)} y1={PY(0)} x2={PX(wv[0] * wScale)} y2={PY(wv[1] * wScale)} stroke="var(--link-2)" strokeWidth={wL.on ? 5 : 3.5} markerEnd="url(#perc-arrow)" />
              <text x={PX(wv[0] * wScale) + 8} y={PY(wv[1] * wScale) - 6} fill="var(--link-2)" fontSize={16} className="font-mono">w</text>
              {nudge && (
                <line x1={PX(wv[0] * wScale)} y1={PY(wv[1] * wScale)} x2={PX(wv[0] * wScale + nudge[0])} y2={PY(wv[1] * wScale + nudge[1])} stroke="var(--link-1)" strokeWidth={xL.on ? 5 : 3} strokeDasharray="5 3" markerEnd="url(#perc-arrow)" />
              )}
            </g>
          )}
        </svg>
        {converged && <p className="absolute inset-x-3 bottom-3 rounded-lg border border-ok bg-surface px-3 py-1.5 text-center text-sm text-ok">Sorted! Every point is on its own side.</p>}
        {stuck && <p className="absolute inset-x-3 bottom-3 rounded-lg border border-bad bg-surface px-3 py-1.5 text-center text-sm text-bad">It keeps swinging. No straight line can do this.</p>}
      </div>
      <dl className="mx-auto mt-3 grid max-w-md grid-cols-3 gap-2 text-center font-mono text-xs">
        <div className="rounded-lg border border-line px-2 py-1">
          <dt className="text-muted">w₁, w₂</dt>
          <dd className="tabular-nums" style={{ color: "var(--link-2)" }}>{fmt(m.w[0])}, {fmt(m.w[1])}</dd>
        </div>
        <div className="rounded-lg border border-line px-2 py-1">
          <dt className="text-muted">bias b</dt>
          <dd className="tabular-nums" style={{ color: "var(--link-2)" }}>{fmt(m.b)}</dd>
        </div>
        <div className="rounded-lg border border-line px-2 py-1">
          <dt className="text-muted">passes</dt>
          <dd className="tabular-nums">{passes}{cleanRun ? " ✓" : ""}</dd>
        </div>
      </dl>
    </Frame>
  );
}

const ease = (t: number) => 1 - (1 - t) ** 3;
type Anim = { i: number; t: number; from: Perc; to: Perc };

export const demo: PerceptronLearnsProps = { data: "apart", vectors: true };
