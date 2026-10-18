"use client";
// @visual view
// @height 640
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { Arrow, Handle, InfiniteLine, Label, MatrixChip, Poly, Pt, Stage, type P2 } from "./kit";
import { apply2, det, eig2, identity, inverse, lerpMat, matMul, nullSpace, rank, trace, type Mat } from "@/lib/math/linalg";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import dynamic from "next/dynamic";

// three.js is only downloaded when a lesson asks for dim={3}
const MatrixTransform3D = dynamic(() => import("./MatrixTransform3D").then((m) => m.MatrixTransform3D), {
  ssr: false,
  loading: () => <div style={{ height: 560 }} />,
});

export type Preset2 = "identity" | "rotation" | "rotation30" | "shear" | "scale" | "stretch" | "reflection" | "projection" | "singular";
const PRESETS2: Record<Preset2, { label: string; m: Mat }> = {
  identity: { label: "Identity", m: [[1, 0], [0, 1]] },
  rotation: { label: "Rotate 90°", m: [[0, -1], [1, 0]] },
  rotation30: { label: "Rotate 30°", m: [[Math.cos(Math.PI / 6), -0.5], [0.5, Math.cos(Math.PI / 6)]] },
  shear: { label: "Shear", m: [[1, 1], [0, 1]] },
  scale: { label: "Scale ×2", m: [[2, 0], [0, 2]] },
  stretch: { label: "Stretch", m: [[2, 0], [0, 0.5]] },
  reflection: { label: "Reflect", m: [[0, 1], [1, 0]] },
  projection: { label: "Project", m: [[1, 0], [0, 0]] },
  singular: { label: "Squash", m: [[1, 2], [0.5, 1]] },
};

export type TaskOn = "det" | "a" | "b" | "c" | "d" | "trace" | "rank" | "lambda1" | "lambda2" | "vx" | "vy";

export type MatrixTransformProps = {
  title?: string;
  /** Target matrix A as rows: [[a, b], [c, d]]. Columns are where î and ĵ land. 3×3 when dim = 3. */
  matrix?: number[][];
  /** 2 (default) = grid deformation in the plane; 3 = unit cube → parallelepiped in 3D (volume = det). */
  dim?: 2 | 3;
  /** Entry sliders + draggable î/ĵ tips (default true). Set false for a fixed demonstration. */
  editable?: boolean;
  /** Preset buttons: true = all, false = none, or a list of preset names. */
  presets?: boolean | Preset2[];
  /** Animate identity → A when first shown (default true; reduced motion shows the final frame). */
  autoplay?: boolean;
  /** Shade the unit square (image of the unit square) and show det A (default true). */
  showArea?: boolean;
  /** Draw eigenvector lines; the eigen-arrows stay on their span and only stretch by λ. */
  showEigen?: boolean;
  /** Adds a "grid: standard / eigen" toggle; the eigen grid only stretches (diagonalisation view). */
  eigenGrid?: boolean;
  /** Extra vectors (and their images A·v). c = colour slot 1–5 (default 1). */
  vectors?: { v: number[]; label?: string; c?: number }[];
  /** Matrix B for composition: step 1 applies B, step 2 applies A on top, giving A·B. */
  compose?: number[][];
  /** Adds an "undo with A⁻¹" button (explains when no inverse exists). */
  showInverse?: boolean;
  /** When A is singular: show the null space (crushed to 0) and the image line (column space). */
  showKernel?: boolean;
  /** Half-width of the view in grid units (default 4). */
  range?: number;
  /**
   * on: det | trace | rank | a b c d (entries) | lambda1 lambda2 (real eigenvalues, λ1 ≥ λ2; NaN if
   * complex) | vx vy (coordinates of the image of the first extra vector).
   */
  task?: TaskSpec & { on: TaskOn };
};

const I2 = identity(2);
const easeInOut = (x: number) => (x < 0.5 ? 2 * x * x : 1 - (-2 * x + 2) ** 2 / 2);

/**
 * 3Blue1Brown-style linear map. The grid, the basis arrows î (link "i", slot 2 green) and ĵ (link
 * "j", slot 4 pink) and the unit square (link "det", slot 5 accent; drawn blue when det < 0 to show
 * the orientation flip) deform smoothly from the identity to A. Drag the arrow tips or use the
 * a b c d sliders. Optional layers: eigen lines (link "eig", slot 3 yellow), extra vectors (link
 * "v", default slot 1 blue), composition A·B (step buttons), inverse/undo, null space (link
 * "kernel", --bad) and column space (link "image", slot 3). `dim={3}` switches to a react-three-fiber
 * cube whose volume is det A. Reused by later lessons (Markov chains, quantum gates).
 */
export function MatrixTransform(props: MatrixTransformProps) {
  if (props.dim === 3) return <MatrixTransform3D {...props} />;
  return <MatrixTransform2D {...props} />;
}

function MatrixTransform2D({
  title = "A matrix moves the whole grid",
  matrix = [[1, 1], [0, 1]],
  editable = true,
  presets = true,
  autoplay = true,
  showArea = true,
  showEigen = false,
  eigenGrid = false,
  vectors = [],
  compose,
  showInverse = false,
  showKernel = false,
  range = 4,
  task,
}: MatrixTransformProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [A, setA] = useState<Mat>(matrix.map((r) => [...r]));
  // t: 0 = identity … 1 = A (… 2 = A·B in compose mode, where 1 = B)
  const maxT = compose ? 2 : 1;
  const [t, setT] = useState(autoplay && !reduced ? 0 : maxT);
  const [goal, setGoal] = useState(autoplay && !reduced ? maxT : maxT);
  const [playing, setPlaying] = useState(autoplay && !reduced);
  const [gridMode, setGridMode] = useState<"standard" | "eigen">(eigenGrid ? "eigen" : "standard");
  const [undo, setUndo] = useState(false);
  const shown = reduced ? goal : t;

  useRaf(playing, (dt) => {
    setT((x) => {
      const dir = Math.sign(goal - x);
      const nx = x + dir * dt * 0.8;
      if (dir === 0 || (dir > 0 ? nx >= goal : nx <= goal)) {
        setPlaying(false);
        return goal;
      }
      return nx;
    });
  });

  const go = (g: number) => {
    setGoal(g);
    if (reduced) setT(g);
    else setPlaying(true);
  };

  const B = compose;
  // displayed matrix M(t)
  const M: Mat = useMemo(() => {
    if (B) {
      return shown <= 1 ? lerpMat(I2, B, easeInOut(shown)) : matMul(lerpMat(I2, A, easeInOut(shown - 1)), B);
    }
    return lerpMat(I2, A, easeInOut(shown));
  }, [A, B, shown]);

  const final = B ? matMul(A, B) : A;
  const dA = det(A);
  const dM = det(M);
  const rk = rank(A, 1e-6);
  const eig = useMemo(() => eig2(A), [A]);
  // distinct eigen-directions only (a shear has one, λI has "all", drawn as two)
  const eigDirs = eig.real ? (Math.abs(eig.vectors[0][0] * eig.vectors[1][1] - eig.vectors[0][1] * eig.vectors[1][0]) < 1e-6 ? [eig.vectors[0]] : eig.vectors) : [];
  const eigVals = eig.real ? eig.values : [NaN, NaN];
  // A = λI: every direction is an eigen-direction (we still draw two representative lines)
  const scalar = eig.real && Math.abs(A[0][1]) < 1e-9 && Math.abs(A[1][0]) < 1e-9 && Math.abs(A[0][0] - A[1][1]) < 1e-9;
  // eigen-arrows start at length L and end at |λ|·L: keep the stretched tip inside the stage
  const eigLen = Math.min(1.5, (range - 0.6) / Math.max(1e-9, ...eigVals.map((x) => (Number.isFinite(x) ? Math.abs(x) : 0))));
  const img0 = vectors[0] ? apply2(final, vectors[0].v as P2) : ([NaN, NaN] as P2);

  const taskValue = !task
    ? NaN
    : ({
        det: det(final),
        trace: trace(A),
        rank: rk,
        a: A[0][0],
        b: A[0][1],
        c: A[1][0],
        d: A[1][1],
        lambda1: eigVals[0],
        lambda2: eigVals[1],
        vx: img0[0],
        vy: img0[1],
      } as Record<TaskOn, number>)[task.on];
  const done = useTask(task, taskValue);

  // narrate determinant after edits settle
  const first = useRef(true);
  useEffect(() => {
    if (first.current) {
      first.current = false;
      return;
    }
    const id = setTimeout(() => {
      const d = det(final);
      announce(
        Math.abs(d) < 1e-9
          ? "Determinant 0: the plane is squashed onto a line or a point."
          : `Determinant ${fmt(d)}: areas are multiplied by ${fmt(Math.abs(d))}${d < 0 ? " and orientation flips" : ""}.`,
      );
    }, 500);
    return () => clearTimeout(id);
  }, [A, announce]); // eslint-disable-line react-hooks/exhaustive-deps

  const setEntry = (i: number, j: number, v: number) => {
    setA((m) => m.map((r, ri) => r.map((x, ci) => (ri === i && ci === j ? v : x))));
    setPlaying(false);
    setUndo(false);
    setT(maxT);
    setGoal(maxT);
  };
  const setCol = (j: number, p: P2) => {
    setA((m) => [
      [j === 0 ? p[0] : m[0][0], j === 1 ? p[0] : m[0][1]],
      [j === 0 ? p[1] : m[1][0], j === 1 ? p[1] : m[1][1]],
    ]);
    setPlaying(false);
    setUndo(false);
    setT(maxT);
    setGoal(maxT);
  };
  const choose = (m: Mat) => {
    setA(m.map((r) => [...r]));
    setUndo(false);
    setT(0);
    go(maxT);
  };

  const presetList: Preset2[] = presets === true ? (Object.keys(PRESETS2) as Preset2[]) : presets === false ? [] : presets;

  // grid lines of the deformed lattice
  const R = range;
  const N = Math.ceil(R * 3);
  const iHat: P2 = [M[0][0], M[1][0]];
  const jHat: P2 = [M[0][1], M[1][1]];
  const lines: { p: P2; d: P2 }[] = [];
  const eigBasis = eig.real && Math.abs(eig.vectors[0][0] * eig.vectors[1][1] - eig.vectors[0][1] * eig.vectors[1][0]) > 0.05 ? eig.vectors : null;
  const useEigGrid = eigenGrid && gridMode === "eigen" && eigBasis;
  const g1: P2 = useEigGrid ? eigBasis[0] : [1, 0];
  const g2: P2 = useEigGrid ? eigBasis[1] : [0, 1];
  const Mg1 = apply2(M, g1);
  const Mg2 = apply2(M, g2);
  for (let k = -N; k <= N; k++) {
    lines.push({ p: [Mg1[0] * k, Mg1[1] * k], d: Mg2 });
    lines.push({ p: [Mg2[0] * k, Mg2[1] * k], d: Mg1 });
  }
  const square: P2[] = [[0, 0], iHat, [iHat[0] + jHat[0], iHat[1] + jHat[1]], jHat];
  const areaColor = dM < -1e-9 ? "var(--link-1)" : "var(--accent)";
  const centroid: P2 = [(iHat[0] + jHat[0]) / 2, (iHat[1] + jHat[1]) / 2];

  const singular = Math.abs(dA) < 1e-6;
  const k0 = showKernel && singular && rk === 1 ? (nullSpace(A, 1e-6)[0] as P2 | undefined) : undefined;
  const kernel: P2 | undefined = k0 ? [k0[0] / Math.hypot(...k0), k0[1] / Math.hypot(...k0)] : undefined;
  const imageDir: P2 | null = showKernel && rk === 1 ? (Math.hypot(A[0][0], A[1][0]) > 1e-6 ? [A[0][0], A[1][0]] : [A[0][1], A[1][1]]) : null;
  const inv = inverse(A, 1e-6);

  const stageLabel = compose ? (shown <= 1 ? "Applying B" : "Applying A after B") : undo ? "Undoing A with its inverse" : "Applying A";
  const desc = `Grid transformed by the matrix with columns (${fmt(final[0][0])}, ${fmt(final[1][0])}) and (${fmt(final[0][1])}, ${fmt(final[1][1])}). Determinant ${fmt(det(final))}.${
    showEigen ? (eig.real ? ` Eigenvalues ${fmt(eig.values[0])} and ${fmt(eig.values[1])}.` : " No real eigenvectors.") : ""
  }`;

  return (
    <Frame
      title={title}
      desc={desc}
      controls={
        <>
          <div className="flex w-full flex-wrap items-center gap-2">
            <PlayButton
              playing={playing}
              onToggle={() => {
                if (playing) return setPlaying(false);
                setUndo(false);
                if (t >= maxT - 1e-6) {
                  setT(0);
                  go(maxT);
                } else go(maxT);
              }}
            />
            {compose && (
              <>
                <Button onClick={() => { setT(0); setGoal(0); setPlaying(false); }} pressed={shown === 0}>I</Button>
                <Button onClick={() => go(1)} pressed={shown === 1}>1 · apply B</Button>
                <Button onClick={() => { if (t < 1) setT(1); go(2); }} pressed={shown === 2}>2 · then A</Button>
              </>
            )}
            {showInverse && (
              <Button
                onClick={() => {
                  if (!inv) {
                    setUndo(true);
                    announce("No inverse: the plane was squashed, so different points landed on the same spot.");
                    return;
                  }
                  setUndo(true);
                  go(0);
                }}
                pressed={undo}
              >
                ↶ undo with A⁻¹
              </Button>
            )}
            {eigenGrid && (
              <div role="group" aria-label="Grid" className="flex gap-2">
                <Button pressed={gridMode === "standard" || !eigBasis} onClick={() => setGridMode("standard")}>standard grid</Button>
                {eigBasis ? (
                  <Button pressed={gridMode === "eigen"} onClick={() => setGridMode("eigen")}>eigen grid</Button>
                ) : (
                  <span className="self-center text-sm text-muted">no eigen grid: fewer than two eigen-directions</span>
                )}
              </div>
            )}
          </div>
          {presetList.length > 0 && (
            <div className="flex w-full flex-wrap gap-2" role="group" aria-label="Preset matrices">
              {presetList.map((p) => (
                <Button key={p} onClick={() => choose(PRESETS2[p].m)}>
                  {PRESETS2[p].label}
                </Button>
              ))}
            </div>
          )}
          {editable && (
            <div className="grid w-full grid-cols-1 gap-x-6 gap-y-2 sm:grid-cols-2">
              <Slider label="a" value={A[0][0]} min={-3} max={3} step={0.1} onChange={(v) => setEntry(0, 0, v)} format={fmt} color="var(--link-2)" />
              <Slider label="b" value={A[0][1]} min={-3} max={3} step={0.1} onChange={(v) => setEntry(0, 1, v)} format={fmt} color="var(--link-4)" />
              <Slider label="c" value={A[1][0]} min={-3} max={3} step={0.1} onChange={(v) => setEntry(1, 0, v)} format={fmt} color="var(--link-2)" />
              <Slider label="d" value={A[1][1]} min={-3} max={3} step={0.1} onChange={(v) => setEntry(1, 1, v)} format={fmt} color="var(--link-4)" />
            </div>
          )}
          <div className="flex w-full flex-wrap items-center gap-x-5 gap-y-2 text-sm" aria-live="polite">
            <MatrixChip m={A} name="A" />
            {compose && <MatrixChip m={compose} name="B" colors={["var(--ink)", "var(--ink)"]} />}
            {compose && <MatrixChip m={final} name="AB" colors={["var(--ink)", "var(--ink)"]} />}
            {showArea && (
              <span className="font-mono tabular-nums" style={{ color: det(final) < -1e-9 ? "var(--link-1)" : "var(--accent)" }}>
                det = {fmt(det(final))}
                {det(final) < -1e-9 ? " (flipped)" : ""}
              </span>
            )}
            {showKernel && <span className="font-mono">rank = {rk}</span>}
            {showInverse && undo && inv && <MatrixChip m={inv} name="A⁻¹" colors={["var(--ink)", "var(--ink)"]} />}
            {showEigen &&
              (eig.real ? (
                <span className="font-mono tabular-nums" style={{ color: "var(--link-3)" }}>
                  λ₁ = {fmt(eig.values[0])}, λ₂ = {fmt(eig.values[1])}
                  {scalar ? " (every direction only stretches)" : ""}
                </span>
              ) : (
                <span className="font-mono text-muted">λ complex: every arrow turns</span>
              ))}
          </div>
          {undo && !inv && (
            <p className="w-full text-sm text-bad">
              No inverse: det A = 0, so the plane was flattened. Many points share one landing spot — nothing can tell them apart again.
            </p>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <Stage R={R} label={desc}>
        {/* deformed grid */}
        <g>
          {lines.map((l, i) => (
            <InfiniteLine key={i} p={l.p} d={l.d} color={useEigGrid ? "var(--link-3)" : "var(--link-1)"} width={1.2} opacity={0.55} />
          ))}
          <InfiniteLine p={[0, 0]} d={Mg1} color="var(--ink)" width={1.6} opacity={0.7} />
          <InfiniteLine p={[0, 0]} d={Mg2} color="var(--ink)" width={1.6} opacity={0.7} />
        </g>
        {showArea && <Poly pts={square} fill={areaColor} opacity={0.3} link="det" />}
        {showArea && Math.abs(dM) > 0.15 && (
          <Label at={centroid} color={areaColor} size={15} dy={5}>
            {fmt(dM)}
          </Label>
        )}
        {kernel && (
          <>
            <InfiniteLine p={[0, 0]} d={kernel} color="var(--bad)" width={2} dash="6 5" opacity={0.6} link="kernel" />
            {[-3, -2, -1, 1, 2, 3].map((k) => (
              <Pt key={k} at={apply2(M, [kernel[0] * k * 0.9, kernel[1] * k * 0.9])} color="var(--bad)" />
            ))}
            <Label at={[kernel[0] * 2.6, kernel[1] * 2.6]} color="var(--bad)" size={14}>null space</Label>
          </>
        )}
        {imageDir && shown >= 0.99 && <InfiniteLine p={[0, 0]} d={imageDir} color="var(--link-3)" width={3} opacity={0.8} link="image" />}
        {showEigen && eig.real && (
          <>
            {eigDirs.map((v, i) => (
              <InfiniteLine key={i} p={[0, 0]} d={v} color="var(--link-3)" width={2} dash="8 6" opacity={0.9} link="eig" />
            ))}
            {eigDirs.map((v, i) => {
              const Mv = apply2(M, [v[0] * eigLen, v[1] * eigLen]);
              return <Arrow key={i} to={Mv} color="var(--link-3)" width={3.5} label={eigDirs.length === 1 ? "λ" : `λ${i ? "₂" : "₁"}`} link="eig" />;
            })}
          </>
        )}
        {vectors.map((x, i) => {
          const v = x.v as P2;
          const col = `var(--link-${x.c ?? 1})`;
          return (
            <g key={i}>
              <Arrow to={v} color={col} width={2} dash="5 5" opacity={0.45} />
              <Arrow to={apply2(M, v)} color={col} width={3.5} label={x.label ?? "v"} link="v" />
            </g>
          );
        })}
        <Arrow to={iHat} color="var(--link-2)" width={4} label="î" link="i" />
        <Arrow to={jHat} color="var(--link-4)" width={4} label="ĵ" link="j" />
        {editable && !compose && shown >= maxT - 1e-6 && !undo && (
          <>
            <Handle at={[A[0][0], A[1][0]]} onMove={(p) => setCol(0, p)} label="Tip of î (first column of A)" color="var(--link-2)" />
            <Handle at={[A[0][1], A[1][1]]} onMove={(p) => setCol(1, p)} label="Tip of ĵ (second column of A)" color="var(--link-4)" />
          </>
        )}
        <Label at={[-R + 0.15, R - 0.4]} anchor="start" color="var(--muted)" size={12}>
          {stageLabel} · t = {fmt(Math.min(1, shown > 1 ? shown - 1 : shown), 2)}
        </Label>
      </Stage>
    </Frame>
  );
}

export const demo: MatrixTransformProps = { matrix: [[1, 1], [0, 1]], showEigen: true, vectors: [{ v: [1, 2], label: "v" }] };
