"use client";
// @visual view
// @height 640
import { useId, useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { pathAction, phasorSum, samplePaths } from "@/lib/math/fields";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type PathSumProps = {
  title?: string;
  /** Planck's constant in the picture's units (0.01–3, default 0.3). Smaller ħ = more classical. */
  hbar?: number;
  /** Number of sampled paths (5–101, default 41). */
  count?: number;
  /** "free" (default): straight line from x=0 to x=1; "throw": a ball thrown up and caught at the same height (gravity). */
  scene?: "free" | "throw";
  /** Add random extra wiggles to every path (default false). */
  wiggle?: boolean;
  /** Show the ħ slider (default true). */
  hbarControl?: boolean;
  /**
   * on: "hbar" (current ħ) | "length" (|Σ e^{iS/ħ}| / count, 0–1) | "count" (number of paths) |
   * "pick" (|S − S_cl| of the highlighted path).
   */
  task?: TaskSpec & { on?: "hbar" | "length" | "count" | "pick" };
};

const T = 1;

/**
 * Feynman's sum over paths. Left: many paths from A (t=0) to B (t=T); each path i is the classical
 * path plus α_i·sin(πt/T) (plus optional random wiggles). Each path gets an arrow e^{i(S−S_cl)/ħ} of
 * length 1/count, where S = Σ m(Δx)²/2Δt − V Δt is its discretised action. Right: the arrows added
 * head-to-tail. Paths near the classical one have almost the same action, so their arrows line up
 * (stationary phase); far paths spin and cancel — a Cornu spiral. Shrink ħ and only a thin bundle
 * around the classical path survives. Play builds the sum one arrow at a time; the "path #" slider
 * highlights one path and its arrow. Links: "path" (slot 1 blue, sampled paths & their arrows),
 * "classical" (slot 5 accent, stationary path), "sum" (slot 2 green, resultant amplitude), "hbar" (slot 3 yellow).
 */
export function PathSum({ title, hbar: h0 = 0.3, count: c0 = 41, scene: scene0 = "free", wiggle: w0 = false, hbarControl = true, task }: PathSumProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [logH, setLogH] = useState(Math.log10(Math.max(0.01, Math.min(3, h0))));
  const [count, setCount] = useState(Math.max(5, Math.min(101, Math.round(c0) | 1)));
  const [scene, setScene] = useState(scene0);
  const [wiggle, setWiggle] = useState(w0);
  const [pick, setPick] = useState(Math.floor(count / 2));
  const [shown, setShown] = useState(count);
  const [playing, setPlaying] = useState(false);
  const hbar = 10 ** logH;
  const g = scene === "throw" ? 8 : 0;
  const xa = 0, xb = scene === "throw" ? 0 : 1;

  const { paths, S, Scl } = useMemo(() => {
    const { paths } = samplePaths({ xa, xb, T, g, count, spread: 0.9, wiggle: wiggle ? 0.35 : 0, seed: 11, steps: 40 });
    const S = paths.map((p) => pathAction(p, T, 1, g));
    const cl = samplePaths({ xa, xb, T, g, count: 1, spread: 0, steps: 40 }).paths[0];
    return { paths, S, Scl: pathAction(cl, T, 1, g) };
  }, [xa, xb, g, count, wiggle]);
  const { partial, phases } = useMemo(() => phasorSum(S, hbar, Scl), [S, hbar, Scl]);
  const k = Math.min(shown, count);
  const end = partial[count];
  const len = Math.hypot(end[0], end[1]);

  useRaf(playing, () => {
    setShown((s) => {
      if (s >= count) {
        setPlaying(false);
        return count;
      }
      return s + 1;
    });
  });

  const pk = Math.min(pick, count - 1);
  const value = task?.on === "hbar" ? hbar : task?.on === "count" ? count : task?.on === "pick" ? Math.abs(S[pk] - Scl) : len;
  const done = useTask(task, value);
  const pathL = useLink("path"), clL = useLink("classical"), sumL = useLink("sum"), hL = useLink("hbar");

  // left panel: t → x, x → y
  const PW = 220, PH = 180;
  const xmin = scene === "throw" ? -1.2 : -1.1, xmax = scene === "throw" ? 2.4 : 2.1;
  const px = (j: number, n: number) => 20 + (j / n) * (PW - 40);
  const py = (x: number) => PH - 16 - ((x - xmin) / (xmax - xmin)) * (PH - 32);
  const line = (p: number[]) => p.map((x, j) => `${j ? "L" : "M"}${px(j, p.length - 1).toFixed(1)},${py(x).toFixed(1)}`).join("");
  const mid = (count - 1) / 2;
  const clPath = paths[Math.round(mid)];

  // right panel: autoscale the phasor chain (always include the full chain so the view is stable while playing)
  const xsP = partial.map((p) => p[0]), ysP = partial.map((p) => p[1]);
  const bx0 = Math.min(...xsP), bx1 = Math.max(...xsP), by0 = Math.min(...ysP), by1 = Math.max(...ysP);
  const span = Math.max(bx1 - bx0, by1 - by0, 0.25) * 1.15;
  const cx = (bx0 + bx1) / 2, cy = (by0 + by1) / 2;
  const sc = (PW - 30) / span;
  const qx = (x: number) => PW / 2 + (x - cx) * sc, qy = (y: number) => PH / 2 - (y - cy) * sc;

  const near = Math.round(count * 0.2);
  const desc = `${count} paths, ħ = ${fmt(hbar, 3)}. Arrows added head to tail give a total of length ${fmt(len, 3)} (1 would mean all arrows agree). Highlighted path ${pk + 1} has action ${fmt(S[pk] - Scl, 3)} more than the classical path.`;
  const head = `ps-head-${useId().replace(/[^a-zA-Z0-9]/g, "")}`;

  return (
    <Frame
      title={title ?? "Add up every path"}
      desc={desc}
      controls={
        <>
          {hbarControl && (
            <Slider label="ħ" color="var(--link-3)" value={Number(logH.toFixed(2))} min={-2} max={Math.log10(3)} step={0.01} onChange={(v) => { setLogH(v); setShown(count); }} format={(v) => fmt(10 ** v, 3)} />
          )}
          <Slider label="paths" value={count} min={5} max={101} step={2} onChange={(v) => { setCount(v); setShown(v); setPick(Math.floor(v / 2)); }} />
          <Slider label="path #" value={pk + 1} min={1} max={count} step={1} onChange={(v) => setPick(v - 1)} />
          <PlayButton playing={playing} onToggle={() => { if (reduced) { setShown(count); return; } if (!playing) setShown(0); setPlaying((x) => !x); }} />
          <div className="flex flex-wrap gap-2" role="group" aria-label="Scene">
            <Button pressed={scene === "free"} onClick={() => setScene("free")}>free particle</Button>
            <Button pressed={scene === "throw"} onClick={() => setScene("throw")}>thrown ball</Button>
            <Button pressed={wiggle} onClick={() => { setWiggle((w) => !w); announce(wiggle ? "Smooth paths" : "Wiggly paths"); }}>wiggly paths</Button>
          </div>
          <p className="w-full font-mono text-sm" aria-live="polite">
            <span style={{ color: "var(--link-2)" }} {...(sumL.props as React.HTMLAttributes<HTMLSpanElement>)}>|total| = {fmt(len, 3)}</span>
            <span className="text-muted"> · path {pk + 1}: S − S_cl = {fmt(S[pk] - Scl, 3)}, turn {fmt(phases[pk], 2)} rad</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="grid gap-3 md:grid-cols-2">
        <figure>
          <svg viewBox={`0 0 ${PW} ${PH}`} className="block w-full" role="img" aria-label={`${count} paths from A to B; the orange one is the classical path.`}>
            <line x1={20} x2={PW - 20} y1={PH - 8} y2={PH - 8} stroke="var(--line)" />
            <text x={PW - 20} y={PH - 12} textAnchor="end" fontSize={9} fill="var(--muted)" className="font-mono">time →</text>
            <g {...(pathL.props as React.SVGProps<SVGGElement>)} data-link-el="path">
              {paths.map((p, i) => {
                const w = Math.abs(i - mid) <= near / 2;
                return <path key={i} d={line(p)} fill="none" stroke="var(--link-1)" strokeWidth={pathL.on ? 1.6 : 1} strokeOpacity={i < k ? (w ? 0.75 : 0.3) : 0.08} />;
              })}
            </g>
            <path d={line(paths[pk])} fill="none" stroke="var(--ink)" strokeWidth={2} strokeDasharray="4 3" />
            <path d={line(clPath)} fill="none" stroke="var(--accent)" strokeWidth={clL.on ? 4.5 : 3} {...(clL.props as React.SVGProps<SVGPathElement>)} data-link-el="classical" />
            <circle cx={px(0, 1)} cy={py(xa)} r={5} fill="var(--ink)" />
            <circle cx={px(1, 1)} cy={py(xb)} r={5} fill="var(--ink)" />
            <text x={px(0, 1) - 4} y={py(xa) + 16} fontSize={11} fill="var(--ink)" className="font-mono">A</text>
            <text x={px(1, 1) - 4} y={py(xb) + 16} fontSize={11} fill="var(--ink)" className="font-mono">B</text>
          </svg>
          <figcaption className="text-center font-mono text-xs text-muted">paths (orange = least action)</figcaption>
        </figure>
        <figure>
          <svg viewBox={`0 0 ${PW} ${PH}`} className="block w-full" role="img" aria-label={`Arrows added head to tail; total length ${fmt(len, 3)}.`}>
            <line x1={qx(0)} y1={8} x2={qx(0)} y2={PH - 8} stroke="var(--line)" strokeDasharray="2 4" />
            <line x1={8} y1={qy(0)} x2={PW - 8} y2={qy(0)} stroke="var(--line)" strokeDasharray="2 4" />
            <g {...(pathL.props as React.SVGProps<SVGGElement>)} data-link-el="path">
              {partial.slice(0, k).map((p, i) => {
                const q = partial[i + 1];
                const isPick = i === pk, isCl = i === Math.round(mid);
                return (
                  <line
                    key={i}
                    x1={qx(p[0])}
                    y1={qy(p[1])}
                    x2={qx(q[0])}
                    y2={qy(q[1])}
                    stroke={isCl ? "var(--accent)" : isPick ? "var(--ink)" : "var(--link-1)"}
                    strokeWidth={isCl || isPick ? 3 : pathL.on ? 2.4 : 1.6}
                    strokeLinecap="round"
                  />
                );
              })}
            </g>
            {k === count && (
              <g {...(sumL.props as React.SVGProps<SVGGElement>)} data-link-el="sum">
                <line x1={qx(0)} y1={qy(0)} x2={qx(end[0])} y2={qy(end[1])} stroke="var(--link-2)" strokeWidth={sumL.on ? 4 : 2.5} markerEnd={`url(#${head})`} />
              </g>
            )}
            <defs>
              <marker id={head} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
                <path d="M0,0 L10,5 L0,10 z" fill="var(--link-2)" />
              </marker>
            </defs>
            <circle cx={qx(0)} cy={qy(0)} r={3} fill="var(--ink)" />
          </svg>
          <figcaption className="text-center font-mono text-xs text-muted">
            arrows <span style={{ color: "var(--link-3)" }} {...(hL.props as React.HTMLAttributes<HTMLSpanElement>)}>e^(iS/ħ)</span> head to tail · green = total
          </figcaption>
        </figure>
      </div>
    </Frame>
  );
}

export const demo: PathSumProps = { hbar: 0.3, count: 41 };
