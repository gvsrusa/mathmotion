"use client";
// @visual view
// @height 760
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, Slider, fmt } from "../../shared";
import { Mascot } from "../../Mascot";
import { useLink } from "@/components/lesson/LessonContext";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { makeRng, randn, type Pt } from "@/lib/ml/nn";
import { gram, modelFrom, smoInit, smoStep, svmDecision, svmMargin, svmWeights, trainSvm, type SmoState, type SvmModel } from "@/lib/ml/kernels";
import { PX, PY, PlaneGrid, PlanePoints, Pills, type EditMode } from "../aiKit";
import { BOX, Readout, clipHalf, lineInBox } from "./parts";

export type MarginStreetProps = {
  /** explicit training points in [−1, 1]² (label 0 blue, 1 orange); default: two seeded clouds */
  points?: Pt[];
  /** number of default points (default 18) and their seed */
  n?: number;
  seed?: number;
  /** how far apart the default clouds are (default 0.45; small values overlap) */
  spread?: number;
  /** penalty C for points inside the street (default 1; slider is log-scale 0.01–100) */
  C?: number;
  /** show the C slider, tools and readouts (default true) */
  knobs?: boolean;
  title?: string;
  /** on: "margin" (street width 2/‖w‖), "sv" (support vectors), "violations" (points with y·f < 1), "errors" (wrong side), "C" */
  task?: TaskSpec & { on?: "margin" | "sv" | "violations" | "errors" | "C" };
};

function defaultPoints(n: number, seed: number, spread: number): Pt[] {
  const r = makeRng(seed);
  return Array.from({ length: n }, (_, i) => {
    const c = i % 2;
    const s = c ? 1 : -1;
    const x = Math.max(-0.95, Math.min(0.95, s * spread + 0.2 * randn(r)));
    const y = Math.max(-0.95, Math.min(0.95, s * spread * 0.5 + 0.28 * randn(r)));
    return { x, y, label: c };
  });
}

const toP = ([x, y]: [number, number]) => `${PX(x).toFixed(1)},${PY(y).toFixed(1)}`;

/**
 * MarginStreet — a support vector machine as the widest street between two teams. Drag, add or erase points
 * (blue / orange); a soft-margin linear SVM is re-solved by SMO on every change. The asphalt is the margin
 * |w·x + b| < 1 with its kerbs at ±1, the dashed centre line is the decision boundary f(x) = 0, the green
 * arrow is w (its length to the kerb is 1/‖w‖), support vectors glow, and pink lines show each point's slack
 * ξ = max(0, 1 − y·f). The C slider (log scale) prices slack: small C = wide forgiving street, large C =
 * narrow strict one. "Watch SMO" replays the solver pair by pair from α = 0 with its KKT gap.
 * Links: "boundary" (3 yellow, centre line), "sv" (3 yellow, glow), "w" and "margin" (2 green), "slack" and "C" (4 pink).
 */
export function MarginStreet({ points: given, n = 18, seed = 4, spread = 0.45, C: C0 = 1, knobs = true, title = "The widest street", task }: MarginStreetProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const initial = useMemo(() => given ?? defaultPoints(n, seed, spread), [given, n, seed, spread]);
  const [pts, setPts] = useState<Pt[]>(initial);
  const [logC, setLogC] = useState(Math.log10(C0));
  const [mode, setMode] = useState<EditMode>("move");
  const [cls, setCls] = useState(1);
  const C = 10 ** logC;
  const X = useMemo(() => pts.map((p) => [p.x, p.y]), [pts]);
  const y = useMemo(() => pts.map((p) => (p.label ? 1 : -1)), [pts]);
  const solved = useMemo(() => trainSvm(X, y, C, { kind: "linear" }, { tol: 1e-4 }), [X, y, C]);

  // SMO replay
  const [replay, setReplay] = useState<{ s: SmoState; m: SvmModel } | null>(null);
  const K = useMemo(() => gram(X, { kind: "linear" }), [X]);
  const timer = useRef<ReturnType<typeof setInterval> | null>(null);
  const stopReplay = () => {
    if (timer.current) clearInterval(timer.current);
    timer.current = null;
    setReplay(null);
  };
  useEffect(() => () => {
    if (timer.current) clearInterval(timer.current);
  }, []);
  const startReplay = () => {
    if (timer.current) clearInterval(timer.current);
    const s = smoInit(y);
    if (reduced) {
      while (!s.done && s.iter < 50_000) smoStep(s, K, y, C, 1e-4);
      announce(`SMO finished in ${s.iter} pair updates.`);
      setReplay(null);
      return;
    }
    setReplay({ s, m: modelFrom(s, X, y, C, { kind: "linear" }) });
    timer.current = setInterval(() => {
      smoStep(s, K, y, C, 1e-4);
      setReplay({ s, m: modelFrom(s, X, y, C, { kind: "linear" }) });
      if (s.done) {
        if (timer.current) clearInterval(timer.current);
        timer.current = null;
        announce(`SMO finished in ${s.iter} pair updates.`);
        setTimeout(() => setReplay(null), 1600);
      }
    }, 260);
  };

  const m = replay?.m ?? solved;
  const w = svmWeights(m);
  const wn = Math.hypot(w[0], w[1]);
  const margin = wn > 1e-9 ? svmMargin(m) : Infinity;
  const f = pts.map((p) => svmDecision(m, [p.x, p.y]));
  const yf = f.map((v, i) => y[i] * v);
  const violations = yf.filter((v) => v < 1 - 1e-3).length;
  const errors = yf.filter((v) => v < 0).length;
  const sv = m.sv;
  const value = task?.on === "sv" ? sv.length : task?.on === "violations" ? violations : task?.on === "errors" ? errors : task?.on === "C" ? C : margin;
  const done = useTask(task, value);

  const lB = useLink("boundary");
  const lSv = useLink("sv");
  const lW = useLink("w");
  const lM = useLink("margin");
  const lS = useLink("slack");
  const lC = useLink("C");

  const centre = lineInBox(w, m.b, 0);
  const kerbs = [lineInBox(w, m.b, 1), lineInBox(w, m.b, -1)];
  const street = wn > 1e-9 ? clipHalf(clipHalf(BOX, w[0], w[1], m.b + 1), -w[0], -w[1], 1 - m.b) : [];
  // arrow from the boundary point nearest the centre of the box to the +1 kerb
  const foot: [number, number] = wn > 1e-9 ? [(-m.b * w[0]) / wn ** 2, (-m.b * w[1]) / wn ** 2] : [0, 0];
  const tip: [number, number] = [foot[0] + w[0] / wn ** 2, foot[1] + w[1] / wn ** 2];
  const showArrow = wn > 1e-9 && Math.abs(foot[0]) < 1 && Math.abs(foot[1]) < 1;

  const dot =
    replay
      ? { pose: "think" as const, say: `SMO step ${replay.s.iter}: it tunes two α's at a time. KKT gap ${Number.isFinite(replay.s.gap) ? fmt(replay.s.gap, 3) : "…"}.` }
      : errors > 0 && C > 10
        ? { pose: "oops" as const, say: "Big C hates fines, so the street squeezes thin, and it still can't keep everyone off it." }
        : errors > 0
          ? { pose: "think" as const, say: `${errors} point${errors > 1 ? "s are" : " is"} on the wrong side. Small C says: pay a small fine, keep a wide street.` }
          : violations > 0
            ? { pose: "point" as const, say: "Pink lines are fines (slack): points standing inside the street." }
            : { pose: "cheer" as const, say: `Street ${fmt(margin, 2)} wide, held up by just ${sv.length} glowing points. Move any other point: nothing changes!` };

  const desc = `Linear SVM with C = ${fmt(C, 2)}. Street width ${Number.isFinite(margin) ? fmt(margin, 3) : "infinite"}, ${sv.length} support vectors, ${violations} points inside the street, ${errors} on the wrong side, ${pts.length} points.`;

  return (
    <Frame
      title={title}
      desc={desc}
      controls={
        knobs ? (
          <>
            <span {...lC.props} className="contents">
              <Slider label="C (fine)" value={logC} min={-2} max={2} step={0.05} onChange={(v) => { stopReplay(); setLogC(v); }} format={(v) => fmt(10 ** v, 10 ** v < 0.1 ? 3 : 2)} color="var(--link-4)" />
            </span>
            <Pills
              label="Tool"
              value={mode === "add" ? `add${cls}` : mode}
              options={[
                { v: "move", label: "Drag" },
                { v: "add0", label: "+ blue" },
                { v: "add1", label: "+ orange" },
                { v: "erase", label: "Erase" },
              ]}
              onChange={(v) => {
                if (v === "add0" || v === "add1") {
                  setMode("add");
                  setCls(v === "add0" ? 0 : 1);
                } else setMode(v as EditMode);
              }}
            />
            <Button onClick={startReplay}>▶ Watch SMO solve it</Button>
            <Button onClick={() => { stopReplay(); setPts(initial); }}>Reset</Button>
          </>
        ) : (
          <Button onClick={startReplay}>▶ Watch SMO solve it</Button>
        )
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mx-auto w-full max-w-[460px]">
        <div className="relative aspect-square w-full overflow-hidden rounded-lg border border-line">
          <PlanePoints
            points={pts}
            editable
            mode={mode}
            activeClass={cls}
            onChange={(p) => {
              stopReplay();
              setPts(p);
            }}
            onClass={setCls}
            label="Training points for the SVM"
            r={8}
          >
            <PlaneGrid />
            {street.length > 2 && <polygon points={street.map(toP).join(" ")} fill="var(--ink)" opacity={lM.on ? 0.2 : 0.11} />}
            {kerbs.map((k, i) =>
              k ? <line key={i} x1={PX(k[0][0])} y1={PY(k[0][1])} x2={PX(k[1][0])} y2={PY(k[1][1])} stroke="var(--link-2)" strokeWidth={lM.on ? 4 : 2.5} {...lM.props} /> : null,
            )}
            {centre && (
              <line
                x1={PX(centre[0][0])}
                y1={PY(centre[0][1])}
                x2={PX(centre[1][0])}
                y2={PY(centre[1][1])}
                stroke="var(--link-3)"
                strokeWidth={lB.on ? 5 : 3}
                strokeDasharray="14 10"
                {...lB.props}
              />
            )}
            {/* slack: from a violating point straight to its own kerb */}
            {wn > 1e-9 &&
              pts.map((p, i) => {
                if (yf[i] >= 1 - 1e-3) return null;
                const d = (1 - yf[i]) / wn; // distance to own kerb
                const ux = (y[i] * w[0]) / wn;
                const uy = (y[i] * w[1]) / wn;
                return <line key={`s${i}`} x1={PX(p.x)} y1={PY(p.y)} x2={PX(p.x + ux * d)} y2={PY(p.y + uy * d)} stroke="var(--link-4)" strokeWidth={lS.on ? 4 : 2.5} strokeLinecap="round" {...lS.props} />;
              })}
            {sv.map((i) => (
              <circle key={`g${i}`} cx={PX(pts[i].x)} cy={PY(pts[i].y)} r={15} fill="var(--link-3)" opacity={lSv.on ? 0.6 : 0.35} {...lSv.props}>
                {!reduced && <animate attributeName="r" values="12;18;12" dur="1.6s" repeatCount="indefinite" />}
              </circle>
            ))}
            {replay?.s.last && (
              <line
                x1={PX(pts[replay.s.last[0]].x)}
                y1={PY(pts[replay.s.last[0]].y)}
                x2={PX(pts[replay.s.last[1]].x)}
                y2={PY(pts[replay.s.last[1]].y)}
                stroke="var(--ink)"
                strokeWidth={2}
                strokeDasharray="3 4"
              />
            )}
            {showArrow && (
              <g {...lW.props}>
                <line x1={PX(foot[0])} y1={PY(foot[1])} x2={PX(tip[0])} y2={PY(tip[1])} stroke="var(--link-2)" strokeWidth={lW.on ? 5 : 3} />
                <circle cx={PX(tip[0])} cy={PY(tip[1])} r={5} fill="var(--link-2)" />
              </g>
            )}
          </PlanePoints>
        </div>
      </div>
      {knobs && (
        <div className="mt-3 grid grid-cols-2 gap-1.5 text-sm sm:grid-cols-4">
          <Readout label="street width 2/‖w‖" value={Number.isFinite(margin) ? fmt(margin, 3) : "∞"} color="var(--link-2)" linkProps={lM.props} on={lM.on} />
          <Readout label="support vectors" value={String(sv.length)} color="var(--link-3)" linkProps={lSv.props} on={lSv.on} />
          <Readout label="inside street (ξ > 0)" value={String(violations)} color="var(--link-4)" linkProps={lS.props} on={lS.on} />
          <Readout label="wrong side" value={String(errors)} color={errors ? "var(--bad)" : "var(--ok)"} />
        </div>
      )}
      <div className="mt-2">
        <Mascot pose={dot.pose} say={dot.say} size={48} />
      </div>
    </Frame>
  );
}

export const demo: MarginStreetProps = { C: 1 };
