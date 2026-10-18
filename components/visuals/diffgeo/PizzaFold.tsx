"use client";
// @visual view
// @height 700
import { useMemo, useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { Curve3, SphereWire, facePath, proj, useOrbit, type Cam } from "./proj";
import { cross, len3, sub3, unit3, type V3 } from "@/lib/math/diffgeo";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

const L = 2; // slice length (tip at y = 0, crust at y = L)
const HALF = Math.tan((22 * Math.PI) / 180); // half-width per unit length
const NY = 16, NX = 10;
const DROOP = 0.65; // curvature of a floppy, unfolded slice under gravity

export type PizzaFoldProps = {
  title?: string;
  /** Initial crust fold k₁ (curvature across the slice, 0–2.5). */
  fold?: number;
  /** "gravity" (default): the slice droops by itself, less the more you fold; "force": set the droop k₂ yourself. */
  mode?: "gravity" | "force";
  /** Show the mode buttons (default true). */
  modes?: boolean;
  /** Show the Gauss-map panel (normals plotted on a unit sphere; default true). */
  gaussMap?: boolean;
  /** on: "tip" (tip height; negative = drooping) | "fold" (k₁) | "droop" (k₂) | "K" (k₁k₂) | "strain" (max stretch, %). */
  task?: TaskSpec & { on?: "tip" | "fold" | "droop" | "K" | "strain" };
};

/** Place the flat point (x, y) after folding across (k1) and drooping along (k2) the slice. */
function place(x: number, y: number, k1: number, k2: number): V3 {
  // fold: an exact cylinder around the slice's centre line
  const Xf = Math.abs(k1) < 1e-6 ? x : Math.sin(k1 * x) / k1;
  const Zf = Math.abs(k1) < 1e-6 ? 0 : (1 - Math.cos(k1 * x)) / k1;
  // droop: bend the centre line downward from the crust (d = distance from the crust)
  const d = L - y;
  const cy = Math.abs(k2) < 1e-6 ? L - d : L - Math.sin(k2 * d) / k2;
  const cz = Math.abs(k2) < 1e-6 ? 0 : -(1 - Math.cos(k2 * d)) / k2;
  const ny = -Math.sin(k2 * d), nz = Math.cos(k2 * d);
  return [Xf, cy + Zf * ny, cz + Zf * nz];
}

/**
 * Theorema Egregium with a pizza slice. A flat slice (Gaussian curvature K = 0) held at the crust
 * flops down under gravity. Fold the crust into a U (curvature k₁ across) and the slice goes rigid:
 * K = k₁k₂ must stay 0 without stretching, so the droop k₂ along it is forced to vanish. "Force"
 * mode lets you set both; the cheese then turns red where it would have to stretch or tear. The
 * Gauss-map panel plots every unit normal on a sphere: a bent-one-way sheet maps to a curve (zero
 * area, K = 0); a doubly curved one covers a patch whose area ≈ ∫K dA. Drag or arrow keys turn the view.
 * Links: "fold" (slot 1 blue, k₁ and the crust), "droop" (slot 2 green, k₂ and the centre line),
 * "K" (slot 5 accent, K = k₁k₂ and the Gauss image), "strain" (--bad, stretch colouring).
 */
export function PizzaFold({ title = "The pizza fold", fold = 0, mode: mode0 = "gravity", modes = true, gaussMap = true, task }: PizzaFoldProps) {
  const announce = useAnnounce();
  const [k1, setK1] = useState(fold);
  const [mode, setMode] = useState(mode0);
  const [k2f, setK2f] = useState(0.6);
  const k2 = mode === "gravity" ? DROOP / (1 + 30 * k1 * k1) : k2f;
  const orbit = useOrbit(-0.55, 0.38, "Pizza slice");
  // keep the slice's middle (0, 1, −0.35) at the centre of the picture whatever the view
  const cam0: Cam = { yaw: orbit.yaw, pitch: orbit.pitch, s: 110, cx: 0, cy: 0 };
  const mid = proj(cam0, [0, L / 2, -0.35]);
  const cam: Cam = { ...cam0, cx: 200 - mid[0], cy: 150 - mid[1] };
  const fL = useLink("fold"), dL = useLink("droop"), kL = useLink("K"), sL = useLink("strain");

  const geo = useMemo(() => {
    const grid: V3[][] = [];
    const strain: number[][] = [];
    for (let j = 0; j <= NY; j++) {
      const y = 0.04 + ((L - 0.04) * j) / NY;
      const row: V3[] = [], srow: number[] = [];
      for (let i = 0; i <= NX; i++) {
        const x = (2 * i / NX - 1) * HALF * y;
        row.push(place(x, y, k1, k2));
        // stretch along the slice: |dP/dy| − 1 (zero when either bend is zero)
        const h = 1e-3;
        srow.push(Math.abs(len3(sub3(place(x, y + h, k1, k2), place(x, y - h, k1, k2))) / (2 * h) - 1));
      }
      grid.push(row);
      strain.push(srow);
    }
    // unit normals on the grid → Gauss map; spherical area of their image
    const nor: V3[][] = grid.map((row, j) =>
      row.map((_, i) => {
        const a = grid[Math.min(NY, j + 1)][i], b = grid[Math.max(0, j - 1)][i], c = row[Math.min(NX, i + 1)], d = row[Math.max(0, i - 1)];
        const n = unit3(cross(sub3(c, d), sub3(a, b)));
        return n[2] < 0 ? ([-n[0], -n[1], -n[2]] as V3) : n;
      }),
    );
    let gArea = 0, sArea = 0;
    for (let j = 0; j < NY; j++)
      for (let i = 0; i < NX; i++) {
        const tri = (p: V3, q: V3, r: V3) => len3(cross(sub3(q, p), sub3(r, p))) / 2;
        gArea += tri(nor[j][i], nor[j][i + 1], nor[j + 1][i + 1]) + tri(nor[j][i], nor[j + 1][i + 1], nor[j + 1][i]);
        sArea += tri(grid[j][i], grid[j][i + 1], grid[j + 1][i + 1]) + tri(grid[j][i], grid[j + 1][i + 1], grid[j + 1][i]);
      }
    return { grid, strain, nor, gArea, sArea, maxStrain: Math.max(...strain.flat()) };
  }, [k1, k2]);

  const tip = geo.grid[0][NX / 2];
  const K = k1 * k2;
  const value = task?.on === "fold" ? k1 : task?.on === "droop" ? k2 : task?.on === "K" ? K : task?.on === "strain" ? geo.maxStrain * 100 : tip[2];
  const done = useTask(task, value);
  const rigid = k2 < 0.05;
  const desc = `Fold ${fmt(k1)}, droop ${fmt(k2, 3)}. Tip height ${fmt(tip[2])}. ${mode === "force" && geo.maxStrain > 0.01 ? `The cheese must stretch by up to ${fmt(geo.maxStrain * 100, 1)}%.` : rigid ? "The slice is rigid: it no longer droops." : "The slice flops down."}`;

  const faces: { d: string; z: number; s: number; crust: boolean }[] = [];
  for (let j = 0; j < NY; j++)
    for (let i = 0; i < NX; i++) {
      const pts = [geo.grid[j][i], geo.grid[j][i + 1], geo.grid[j + 1][i + 1], geo.grid[j + 1][i]];
      faces.push({ d: facePath(cam, pts), z: pts.reduce((s, p) => s + proj(cam, p)[2], 0) / 4, s: (geo.strain[j][i] + geo.strain[j + 1][i + 1]) / 2, crust: j === NY - 1 });
    }
  faces.sort((a, b) => a.z - b.z);
  const centre = geo.grid.map((r) => r[NX / 2]);
  const crust = geo.grid[NY];
  const pepperoni: [number, number][] = [[0, 0.6], [-0.18, 1.15], [0.22, 1.3], [0, 1.65], [-0.35, 1.7], [0.4, 1.75]];
  const gcam: Cam = { yaw: orbit.yaw, pitch: orbit.pitch, s: 62, cx: 80, cy: 80 };
  const ex = (x: number) => Math.min(1, x / 0.08);

  return (
    <Frame
      title={title}
      desc={desc}
      controls={
        <>
          {modes && (
            <div className="flex flex-wrap gap-2" role="group" aria-label="Mode">
              <Button pressed={mode === "gravity"} onClick={() => { setMode("gravity"); announce("Gravity mode: the slice droops by itself"); }}>Gravity</Button>
              <Button pressed={mode === "force"} onClick={() => { setMode("force"); announce("Force mode: set both bends"); }}>Force both bends</Button>
            </div>
          )}
          <Slider label="fold k₁" color="var(--link-1)" value={k1} min={0} max={2.5} step={0.05} onChange={(v) => { setK1(v); if (mode === "gravity" && v > 0.5 && k1 <= 0.5) announce("Folded: the tip stops drooping"); }} />
          {mode === "force" && <Slider label="droop k₂" color="var(--link-2)" value={k2f} min={0} max={1.2} step={0.05} onChange={setK2f} />}
          <p className="w-full font-mono text-sm" aria-live="polite">
            <span style={{ color: "var(--link-1)" }} {...(fL.props as React.HTMLAttributes<HTMLSpanElement>)}>k₁ = {fmt(k1)}</span>
            <span className="text-muted"> · </span>
            <span style={{ color: "var(--link-2)" }} {...(dL.props as React.HTMLAttributes<HTMLSpanElement>)}>k₂ = {fmt(k2, 3)}</span>
            <span className="text-muted"> · </span>
            <span style={{ color: "var(--accent)" }} {...(kL.props as React.HTMLAttributes<HTMLSpanElement>)}>K = k₁k₂ = {fmt(K, 3)}</span>
            <span className="text-muted"> · tip height {fmt(tip[2])}</span>
            {mode === "force" && geo.maxStrain > 0.005 && (
              <span className="text-bad" {...(sL.props as React.HTMLAttributes<HTMLSpanElement>)}> · stretch {fmt(geo.maxStrain * 100, 1)}%: the cheese tears!</span>
            )}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className={gaussMap ? "grid items-center gap-3 sm:grid-cols-[3fr_1.2fr]" : ""}>
        <svg viewBox="0 0 400 300" className="mx-auto block w-full max-w-xl cursor-grab select-none outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]" {...orbit.bind}>
          {/* hand / table reference: the crust is held still */}
          {faces.map((f, i) => (
            <path
              key={i}
              d={f.d}
              fill={f.crust ? "var(--accent)" : "var(--link-3)"}
              fillOpacity={f.crust ? 0.85 : 0.55}
              stroke="var(--surface)"
              strokeOpacity={0.5}
              strokeWidth={0.6}
            />
          ))}
          {faces.map((f, i) => (f.s > 0.002 ? <path key={`s${i}`} d={f.d} fill="var(--bad)" fillOpacity={0.85 * ex(f.s)} pointerEvents="none" /> : null))}
          {pepperoni.map(([x, y], i) => {
            const q = proj(cam, place(x * (y / L) * 1.0, y, k1, k2));
            return <circle key={i} cx={q[0]} cy={q[1]} r={7} fill="var(--bad)" fillOpacity={0.75} />;
          })}
          <Curve3 c={cam} pts={centre} color="var(--link-2)" width={dL.on ? 5 : 2.5} link="droop" />
          <Curve3 c={cam} pts={crust} color="var(--link-1)" width={fL.on ? 6 : 3.5} link="fold" />
          <text x={proj(cam, tip)[0]} y={proj(cam, tip)[1] + 20} textAnchor="middle" fontSize={13} fill="var(--ink)" className="font-mono" stroke="var(--surface)" strokeWidth={3} paintOrder="stroke">tip</text>
        </svg>
        {gaussMap && (
          <figure className="text-center">
            <svg viewBox="0 0 160 160" className="mx-auto block w-40" role="img" aria-label={`Gauss map: the normals cover an area of about ${fmt(geo.gArea, 3)} on the unit sphere`}>
              <SphereWire c={gcam} lats={3} lons={4} />
              {geo.nor.flatMap((row, j) =>
                row.map((n, i) => {
                  const q = proj(gcam, n);
                  return <circle key={`${j}-${i}`} cx={q[0]} cy={q[1]} r={kL.on ? 2.6 : 1.8} fill="var(--accent)" {...(kL.props as React.SVGProps<SVGCircleElement>)} />;
                }),
              )}
            </svg>
            <figcaption className="font-mono text-xs text-muted">
              Gauss map · area ≈ {fmt(geo.gArea, 3)}
              <br />
              ∫K dA ≈ {fmt(K * geo.sArea, 3)}
            </figcaption>
          </figure>
        )}
      </div>
    </Frame>
  );
}

export const demo: PizzaFoldProps = { fold: 0 };
