"use client";
// @visual view
// @height 720
import { useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { SURFACES, newState, optStep, type OptName, type OptState, type Pt, type SurfName } from "@/lib/ml/optim";
import { Contours, makeView, svgPoint } from "./parts";

type Racer = "sgd" | "momentum" | "adagrad" | "rmsprop" | "adam";
export type OptimizerRaceProps = {
  /** "rosenbrock" (banana valley), "beale", "saddle", "ravine", "tilted" (the ravine turned 45°). Default "rosenbrock". */
  surface?: SurfName;
  /** Show the surface picker (default true). */
  picker?: boolean;
  /** Which balls race (default all five: sgd, momentum, adagrad, rmsprop, adam). */
  racers?: Racer[];
  /** Start point (default: the surface's). */
  start?: [number, number];
  /** Start racing on load (default false). */
  autoplay?: boolean;
  title?: string;
  /** on: a racer's name → its current loss; "steps" → steps taken; "arrived" → how many balls reached the minimum */
  task?: TaskSpec & { on?: Racer | "steps" | "arrived" };
};

const ALL: Racer[] = ["sgd", "momentum", "adagrad", "rmsprop", "adam"];
const INFO: Record<Racer, { label: string; c: number }> = {
  sgd: { label: "SGD", c: 1 },
  momentum: { label: "Momentum", c: 2 },
  adagrad: { label: "AdaGrad", c: 3 },
  rmsprop: { label: "RMSProp", c: 4 },
  adam: { label: "Adam", c: 5 },
};
const MAX = 1500;
const W = 400;
const H = 300;

type Ball = { p: Pt; s: OptState; path: Pt[]; out: boolean; at: number };
type Race = { balls: Record<Racer, Ball>; step: number };
const fresh = (p: Pt): Race => ({ balls: Object.fromEntries(ALL.map((r) => [r, { p, s: newState(2), path: [p], out: false, at: -1 }])) as Record<Racer, Ball>, step: 0 });

/**
 * OptimizerRace — five optimizers race downhill as coloured balls on classic test surfaces: SGD (1 blue), momentum
 * (2 green), AdaGrad (3 yellow), RMSProp (4 pink), Adam (5 accent). Each uses a learning rate tuned for the surface,
 * times a shared "learning-rate ×" slider. Pick the surface, click/tap the map (or use the start buttons) to move the
 * start, Play / Step / Reset. The board ranks balls by loss and shows the step each one arrived (loss within 0.001 of
 * the minimum). "Tilted ravine" is the ravine turned 45°: per-coordinate methods lose their edge.
 * Links: the racer names "sgd", "momentum", "adagrad", "rmsprop", "adam" (their slots) highlight a ball and its trail.
 */
export function OptimizerRace({ surface: s0 = "rosenbrock", picker = true, racers = ALL, start, autoplay = false, title = "The optimizer race", task }: OptimizerRaceProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [name, setName] = useState<SurfName>(s0);
  const S = SURFACES[name];
  const view = makeView(S.xr, S.yr, W, H);
  const [mult, setMult] = useState(0);
  const [on, setOn] = useState<Racer[]>(racers);
  const [p0, setP0] = useState<Pt>(start ?? S.start);
  const [speed, setSpeed] = useState(4);
  const [playing, setPlaying] = useState(autoplay && !reduced);
  const step = (r: Race, n: number, surf = S, m = mult): Race => {
    const balls = { ...r.balls };
    let st = r.step;
    for (let k = 0; k < n && st < MAX; k++) {
      st += 1;
      for (const id of ALL) {
        const b = balls[id];
        if (b.out) continue;
        const s = { t: b.s.t, m: b.s.m.slice(), v: b.s.v.slice() };
        const g = surf.grad(b.p[0], b.p[1]);
        const q = optStep(id as OptName, b.p, g, s, { lr: surf.lr[id] * 2 ** m, beta: 0.9, rho: 0.9 }) as Pt;
        const out = !Number.isFinite(q[0]) || !Number.isFinite(q[1]) || Math.abs(q[0]) > 50 || Math.abs(q[1]) > 50;
        const arrived = b.at < 0 && !out && surf.f(q[0], q[1]) - surf.fmin < 1e-3 ? st : b.at;
        balls[id] = { p: out ? b.p : q, s, path: out ? b.path : [...b.path, q], out, at: arrived };
      }
    }
    return { balls, step: st };
  };
  const [race, setRace] = useState<Race>(() => (reduced ? step(fresh(start ?? S.start), 400) : fresh(start ?? S.start)));
  const links: Record<Racer, ReturnType<typeof useLink>> = { sgd: useLink("sgd"), momentum: useLink("momentum"), adagrad: useLink("adagrad"), rmsprop: useLink("rmsprop"), adam: useLink("adam") };

  useRaf(playing && race.step < MAX, () => {
    setRace((r) => step(r, speed));
  });
  const restart = (p: Pt, surf = S, m = mult) => {
    setRace(reduced ? step(fresh(p), 400, surf, m) : fresh(p));
    setPlaying(!reduced);
  };
  const pick = (n: SurfName) => {
    setName(n);
    setP0(SURFACES[n].start);
    restart(SURFACES[n].start, SURFACES[n]);
    announce(`${SURFACES[n].label}. ${SURFACES[n].note}`);
  };
  const loss = (id: Racer) => S.f(race.balls[id].p[0], race.balls[id].p[1]);
  const board = on.slice().sort((a, b) => loss(a) - loss(b));
  const arrived = on.filter((id) => race.balls[id].at >= 0).length;
  const value = task?.on === "steps" ? race.step : task?.on === "arrived" ? arrived : task?.on ? loss(task.on) : arrived;
  const done = useTask(task, value);
  const pathD = (pts: Pt[]) => {
    const stride = Math.max(1, Math.floor(pts.length / 500));
    let d = "";
    for (let i = 0; i < pts.length; i += stride) d += `${i ? "L" : "M"}${view.sx(pts[i][0]).toFixed(1)} ${view.sy(pts[i][1]).toFixed(1)}`;
    const e = pts.at(-1)!;
    return `${d}L${view.sx(e[0]).toFixed(1)} ${view.sy(e[1]).toFixed(1)}`;
  };
  const fmax = Math.max(S.f(S.xr[0], S.yr[0]), S.f(S.xr[1], S.yr[1]), S.f(S.xr[0], S.yr[1]), S.f(S.xr[1], S.yr[0]));

  return (
    <Frame
      title={`${title} — ${S.label.toLowerCase()}`}
      desc={`${S.label}. Step ${race.step}. ${board.map((id) => `${INFO[id].label}: loss ${fmt(loss(id), 4)}${race.balls[id].at >= 0 ? `, arrived at step ${race.balls[id].at}` : race.balls[id].out ? ", flew off" : ""}`).join("; ")}.`}
      controls={
        <>
          {picker && (
            <div className="flex flex-wrap gap-2" role="group" aria-label="Surface">
              {(Object.keys(SURFACES) as SurfName[]).map((n) => (
                <Button key={n} pressed={name === n} onClick={() => pick(n)}>
                  {SURFACES[n].label}
                </Button>
              ))}
            </div>
          )}
          <div className="flex flex-wrap gap-2">
            <PlayButton playing={playing && race.step < MAX} onToggle={() => (race.step >= MAX ? restart(p0) : setPlaying(!playing))} />
            <Button onClick={() => { setPlaying(false); setRace((r) => step(r, 1)); }}>Step</Button>
            <Button onClick={() => { setPlaying(false); setRace((r) => step(r, 50)); }}>+50</Button>
            <Button onClick={() => restart(p0)}>Reset</Button>
            <Button onClick={() => { setP0(S.start); restart(S.start); }}>Usual start</Button>
          </div>
          <div className="flex flex-wrap gap-2" role="group" aria-label="Racers">
            {ALL.map((id) => (
              <Button key={id} pressed={on.includes(id)} onClick={() => setOn(on.includes(id) ? on.filter((x) => x !== id) : [...on, id])}>
                <span style={{ color: `var(--link-${INFO[id].c})` }}>●</span> {INFO[id].label}
              </Button>
            ))}
          </div>
          <Slider label="learning rate ×" value={mult} min={-3} max={3} step={1} onChange={(m) => { setMult(m); restart(p0, S, m); }} format={(m) => (m >= 0 ? `×${2 ** m}` : `×1/${2 ** -m}`)} />
          <Slider label="speed" value={speed} min={1} max={20} onChange={setSpeed} format={(v) => `${v}/frame`} />
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <p className="mb-2 text-sm text-muted">{S.note}</p>
      <div className="flex flex-wrap items-start gap-3">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="w-full max-w-[34rem] flex-[2] basis-72 touch-none select-none"
          role="group"
          aria-label={`Contour map of the ${S.label}. Click to move the start point.`}
          onPointerDown={(e) => {
            const q = view.inv(...svgPoint(e, W, H));
            setP0(q);
            restart(q);
          }}
        >
          <rect width={W} height={H} fill="transparent" />
          <Contours f={S.f} view={view} id={name} fmin={S.fmin} fmax={fmax} n={16} res={90} />
          {S.minima.map((m, i) => (
            <g key={i} aria-hidden="true">
              <line x1={view.sx(m[0]) - 6} x2={view.sx(m[0]) + 6} y1={view.sy(m[1])} y2={view.sy(m[1])} stroke="var(--ink)" strokeWidth={2} />
              <line x1={view.sx(m[0])} x2={view.sx(m[0])} y1={view.sy(m[1]) - 6} y2={view.sy(m[1]) + 6} stroke="var(--ink)" strokeWidth={2} />
            </g>
          ))}
          <circle cx={view.sx(p0[0])} cy={view.sy(p0[1])} r={5} fill="none" stroke="var(--ink)" strokeDasharray="2 2" />
          {on.map((id) => {
            const b = race.balls[id];
            const l = links[id];
            const col = `var(--link-${INFO[id].c})`;
            return (
              <g key={id} {...l.props}>
                <path d={pathD(b.path)} fill="none" stroke={col} strokeWidth={l.on ? 3.5 : 1.8} strokeOpacity={0.85} strokeLinejoin="round" />
                <circle cx={view.sx(b.p[0])} cy={view.sy(b.p[1])} r={l.on ? 9 : 7} fill={col} stroke="var(--surface)" strokeWidth={2} />
              </g>
            );
          })}
        </svg>
        <ol className="min-w-[11rem] flex-1 space-y-1 font-mono text-sm tabular-nums" aria-label="Leaderboard">
          <li className="text-xs text-muted">step {race.step} / {MAX}</li>
          {board.map((id, i) => {
            const b = race.balls[id];
            return (
              <li key={id} style={{ color: `var(--link-${INFO[id].c})` }}>
                {i + 1}. {INFO[id].label} {b.out ? "flew off" : fmt(loss(id), 4)}
                {b.at >= 0 && <span className="text-ok"> ✓{b.at}</span>}
              </li>
            );
          })}
        </ol>
      </div>
    </Frame>
  );
}

export const demo: OptimizerRaceProps = { surface: "rosenbrock" };
