"use client";
// @visual view
import { useMemo, useRef, useState } from "react";
import { Circle, Plot, Point, Text, Vector } from "mafs";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "./shared";
import { Plane } from "./Plane";
import { c, expI } from "@/lib/math/complex";
import { expPartialSums, expTerms, maclaurin } from "@/lib/math/series";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type SeriesBuilderProps =
  | { mode: "complex"; theta?: number; terms?: number; autoplay?: boolean; title?: string; task?: TaskSpec }
  | { mode: "real"; fn?: "sin" | "cos" | "exp"; degree?: number; title?: string; task?: TaskSpec & { on?: "degree" | "error"; fn?: "sin" | "cos" | "exp" } };

export function SeriesBuilder(props: SeriesBuilderProps) {
  return props.mode === "complex" ? <ComplexSeries {...props} /> : <RealSeries {...props} />;
}

const STEP_COLORS = ["var(--link-1)", "var(--link-2)", "var(--link-4)", "var(--link-3)"];

/** Σ (iθ)ⁿ/n! drawn as arrows laid tip-to-tail; they spiral in to e^{iθ}. Links: "terms", "sum", "target". */
function ComplexSeries({ theta: theta0 = Math.PI, terms: n0 = 1, autoplay = false, title = "Building e^{iθ} term by term", task }: Extract<SeriesBuilderProps, { mode: "complex" }>) {
  const [theta, setTheta] = useState(theta0);
  const [n, setN] = useState(n0);
  const [playing, setPlaying] = useState(autoplay);
  const acc = useRef(0);
  const announce = useAnnounce();
  const done = useTask(task, n);
  const termsL = useLink("terms");
  const sumL = useLink("sum");
  const targetL = useLink("target");

  useRaf(playing, (dt) => {
    acc.current += dt;
    if (acc.current < 0.7) return;
    acc.current = 0;
    if (n >= 14) setPlaying(false);
    else setN(n + 1);
  });

  const z = c(0, theta);
  const terms = useMemo(() => expTerms(z, n), [theta, n]); // eslint-disable-line react-hooks/exhaustive-deps
  const sums = useMemo(() => expPartialSums(z, n), [theta, n]); // eslint-disable-line react-hooks/exhaustive-deps
  const S = sums[sums.length - 1];
  const target = expI(theta);
  const setTerms = (k: number) => {
    setN(k);
    const s = expPartialSums(z, k).at(-1)!;
    announce(`${k} terms. Partial sum ${fmt(s.re, 3)} plus ${fmt(s.im, 3)} i.`);
  };
  const R = Math.max(1.6, theta * 1.15);

  return (
    <Frame
      title={title}
      desc={`Each arrow is the next term (iθ)^n / n!. Laid tip to tail they curl around and land on e^{iθ} = ${fmt(target.re)} + ${fmt(target.im)}i.`}
      controls={
        <>
          <PlayButton
            playing={playing}
            onToggle={() => {
              if (!playing && n >= 14) setN(1); // finished: play again from the first term
              setPlaying((p) => !p);
            }}
          />
          <Button onClick={() => setTerms(Math.min(20, n + 1))}>+1 term</Button>
          <Button onClick={() => setTerms(1)}>Reset</Button>
          <Slider label="terms" value={n} min={1} max={20} onChange={setTerms} />
          <Slider label="θ" value={Number(theta.toFixed(2))} min={0} max={6.28} step={0.01} onChange={setTheta} format={(v) => `${fmt(v / Math.PI)}π`} />
          <p className="font-mono text-sm tabular-nums">
            <span style={{ color: "var(--accent)" }}>
              S = {fmt(S.re, 4)} {S.im < 0 ? "−" : "+"} {fmt(Math.abs(S.im), 4)}i
            </span>
            <span className="text-muted"> · target {fmt(target.re, 4)} {target.im < 0 ? "−" : "+"} {fmt(Math.abs(target.im), 4)}i</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <Plane view={{ x: [-R - 0.5, R + 0.5], y: [-R * 0.8, R * 1.1] }} height={360} square>
        <Circle center={[0, 0]} radius={1} color="var(--muted)" fillOpacity={0} strokeStyle="dashed" />
        {terms.map((t, i) => {
          const tail = i === 0 ? c(0) : sums[i - 1];
          return (
            <Vector
              key={i}
              tail={[tail.re, tail.im]}
              tip={[tail.re + t.re, tail.im + t.im]}
              color={STEP_COLORS[i % 4]}
              weight={termsL.on ? 4 : 2.5}
              svgLineProps={termsL.props as React.SVGProps<SVGLineElement>}
            />
          );
        })}
        <g {...(targetL.props as React.SVGProps<SVGGElement>)}>
          <Point x={target.re} y={target.im} color="var(--ink)" />
          <Text x={target.re} y={target.im} attach="nw" size={14} color="var(--ink)">
            {theta.toFixed(2) === Math.PI.toFixed(2) ? "−1" : "e^(iθ)"}
          </Text>
        </g>
        <g {...(sumL.props as React.SVGProps<SVGGElement>)}>
          <Point x={S.re} y={S.im} color="var(--accent)" />
        </g>
      </Plane>
    </Frame>
  );
}

/** Maclaurin polynomials hugging sin / cos / eˣ. Links: "f", "poly". */
function RealSeries({ fn: fn0 = "sin", degree: d0 = 1, title = "Polynomials hugging a curve", task }: Extract<SeriesBuilderProps, { mode: "real" }>) {
  const [fn, setFn] = useState(fn0);
  const [deg, setDeg] = useState(d0);
  const exact = fn === "sin" ? Math.sin : fn === "cos" ? Math.cos : Math.exp;
  // task value: degree, or |poly(2) − f(2)|; NaN (never solved) while on the wrong function
  const done = useTask(task, task?.fn && task.fn !== fn ? NaN : task?.on === "error" ? Math.abs(maclaurin(fn, deg, 2) - exact(2)) : deg);
  const fL = useLink("f");
  const pL = useLink("poly");
  return (
    <Frame
      title={title}
      desc={`The degree-${deg} Maclaurin polynomial of ${fn} drawn over the true curve.`}
      controls={
        <>
          <div className="flex gap-2" role="group" aria-label="Function">
            {(["sin", "cos", "exp"] as const).map((k) => (
              <Button key={k} pressed={fn === k} onClick={() => setFn(k)}>
                {k === "exp" ? "eˣ" : `${k} x`}
              </Button>
            ))}
          </div>
          <Slider label="degree" value={deg} min={0} max={21} onChange={setDeg} />
          <p className="font-mono text-sm tabular-nums text-muted">at x = 2: poly {fmt(maclaurin(fn, deg, 2), 4)} vs {fmt(exact(2), 4)} · gap {fmt(Math.abs(maclaurin(fn, deg, 2) - exact(2)), 4)}</p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <Plane view={fn === "exp" ? { x: [-4, 4], y: [-2, 8] } : { x: [-9, 9], y: [-3, 3] }}>
        <Plot.OfX y={exact} color="var(--link-1)" weight={fL.on ? 6 : 4} svgPathProps={fL.props as React.SVGProps<SVGPathElement>} />
        <Plot.OfX y={(x) => maclaurin(fn, deg, x)} color="var(--accent)" weight={pL.on ? 5 : 2.5} svgPathProps={pL.props as React.SVGProps<SVGPathElement>} />
      </Plane>
    </Frame>
  );
}

export const demo: SeriesBuilderProps = { mode: "complex", terms: 6 };
