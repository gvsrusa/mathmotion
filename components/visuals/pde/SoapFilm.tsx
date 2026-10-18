"use client";
// @visual view
// @height 760
import { useEffect, useMemo, useRef, useState } from "react";
import { Canvas } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { Choice, polyD, svgXY, tempRGB } from "../fourier/kit";
import { useWebGL, HEX } from "../multivar/common";
import { contourSegments } from "@/lib/math/multivar";
import { frameGrid, laplacianResidual, relaxSweep } from "@/lib/math/pde";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

type FrameId = "saddle" | "ramp" | "bump" | "twist";
/** Control heights in order: bottom-left, mid-bottom, bottom-right, mid-right, top-right, mid-top, top-left, mid-left. */
type Heights = [number, number, number, number, number, number, number, number];
const FRAMES: Record<FrameId, Heights> = {
  saddle: [0, -1, 0, 1, 0, -1, 0, 1],
  ramp: [-1, -1, -1, 0, 1, 1, 1, 0],
  bump: [0, 0, 0, 0, 0, 1, 0, 0],
  twist: [1, 0, -1, 0, 1, 0, -1, 0],
};
const HANDLE_NAMES = ["bottom-left corner", "bottom middle", "bottom-right corner", "right middle", "top-right corner", "top middle", "top-left corner", "left middle"];
const N = 33;

export type SoapFilmProps = {
  /** Wire-frame preset: "saddle" | "ramp" | "bump" | "twist" (default "saddle"). */
  frame?: FrameId;
  /** Custom control heights (8 numbers in [−1, 1]: corners and mid-edges, counter-clockwise from bottom-left). Overrides `frame`. */
  heights?: number[];
  /** Over-relaxation factor ω (1 = Gauss–Seidel; default 1.5). */
  omega?: number;
  /** Show the 3D surface next to the map when WebGL works (default true). */
  show3d?: boolean;
  /** Start with the film already settled (default false: it starts flat inside the wire). */
  relaxed?: boolean;
  /** Start relaxing (default false). */
  autoplay?: boolean;
  title?: string;
  /** on: "iter" (sweeps done), "change" (largest change in the last sweep), "residual" (max |∇²u| on the grid), "center" (height at the centre), "gap" (|probe − average of its 4 neighbours|). */
  task?: TaskSpec & { on?: "iter" | "change" | "residual" | "center" | "gap" };
};

const smooth = (x: number) => (1 - Math.cos(Math.PI * x)) / 2;
function edgeFn(h: Heights) {
  // side 0 bottom (BL→BR), 1 right (BR→TR), 2 top (TL→TR), 3 left (BL→TL)
  const spans: [number, number, number][] = [
    [h[0], h[1], h[2]],
    [h[2], h[3], h[4]],
    [h[6], h[5], h[4]],
    [h[0], h[7], h[6]],
  ];
  return (side: number, s: number) => {
    const [a, m, b] = spans[side];
    return s < 0.5 ? a + (m - a) * smooth(2 * s) : m + (b - m) * smooth(2 * s - 1);
  };
}
/** Grid position (i, j) of control handle k. */
const HANDLE_AT: [number, number][] = [
  [0, 0],
  [(N - 1) / 2, 0],
  [N - 1, 0],
  [N - 1, (N - 1) / 2],
  [N - 1, N - 1],
  [(N - 1) / 2, N - 1],
  [0, N - 1],
  [0, (N - 1) / 2],
];

/**
 * SoapFilm — Laplace's equation ∇²u = 0 as a soap film on a bent wire. Set the wire's height with
 * the 8 handles round the frame (drag up/down, or ↑/↓ on each), then relax: every sweep replaces
 * each interior point by the average of its four neighbours (Gauss–Seidel, with over-relaxation ω),
 * and the surface settles to the harmonic one — the smoothest film the wire allows. Heat-map view
 * with contour lines, optional 3D surface (WebGL), a convergence chart, and a probe (hover, or focus
 * it and use arrows) comparing a point with the average of its neighbours.
 * Links: "wire" (5 accent, boundary heights), "film" (1 blue, the interior surface),
 * "avg" (2 green, probe neighbours/average), "change" (3 yellow, convergence chart).
 */
export function SoapFilm({ frame = "saddle", heights, omega: omega0 = 1.5, show3d = true, relaxed = false, autoplay = false, title = "A soap film on a bent wire", task }: SoapFilmProps) {
  const announce = useAnnounce();
  const gl = useWebGL();
  const [fid, setFid] = useState<FrameId | "custom">(heights ? "custom" : frame);
  const [h, setH] = useState<Heights>((heights?.slice(0, 8) as Heights) ?? FRAMES[frame]);
  const [omega, setOmega] = useState(omega0);
  const [playing, setPlaying] = useState(autoplay);
  const [iter, setIter] = useState(0);
  const [hist, setHist] = useState<number[]>([]);
  const [probe, setProbe] = useState<[number, number]>([Math.round(N * 0.3), Math.round(N * 0.6)]);
  const [three, setThree] = useState(show3d);
  const [film, setFilm] = useState(() => {
    const g = frameGrid(N, edgeFn(h));
    if (relaxed) for (let k = 0; k < 400; k++) relaxSweep(g.u, N, N, g.fixed, 1.85);
    return g;
  });
  const svg = useRef<SVGSVGElement>(null);
  const drag = useRef<number | null>(null);
  const lWire = useLink("wire");
  const lFilm = useLink("film");
  const lAvg = useLink("avg");
  const lCh = useLink("change");

  // when the wire changes, rewrite the boundary but keep the interior (so you see it re-relax)
  const applyWire = (nh: Heights) => {
    setH(nh);
    setFilm((f) => {
      const fresh = frameGrid(N, edgeFn(nh));
      const u = Float64Array.from(f.u);
      for (let k = 0; k < u.length; k++) if (f.fixed[k]) u[k] = fresh.u[k];
      return { u, fixed: f.fixed };
    });
  };

  const sweep = (count: number) => {
    const u = Float64Array.from(film.u);
    let d = 0;
    const out: number[] = [];
    for (let k = 0; k < count; k++) {
      d = relaxSweep(u, N, N, film.fixed, omega);
      out.push(d);
    }
    setFilm({ u, fixed: film.fixed });
    setIter((v) => v + count);
    setHist((hh) => [...hh, ...out].slice(-300));
    return d;
  };
  useRaf(playing, () => {
    const d = sweep(1);
    if (d < 1e-6) {
      setPlaying(false);
      announce("Settled: every point now equals the average of its neighbours.");
    }
  });

  const flatten = (mode: "flat" | "crumple") => {
    const u = Float64Array.from(film.u);
    let s = 3;
    for (let k = 0; k < u.length; k++) if (!film.fixed[k]) u[k] = mode === "flat" ? 0 : (((s = (s * 16807) % 2147483647) / 2147483647) * 2 - 1) * 0.9;
    setFilm({ u, fixed: film.fixed });
    setIter(0);
    setHist([]);
  };

  // heat-map image
  const img = useMemo(() => {
    if (typeof document === "undefined") return "";
    const c = document.createElement("canvas");
    c.width = N;
    c.height = N;
    const ctx = c.getContext("2d");
    if (!ctx) return "";
    const im = ctx.createImageData(N, N);
    const { u } = film;
    for (let j = 0; j < N; j++)
      for (let i = 0; i < N; i++) {
        const [r, g, b] = tempRGB(u[j * N + i]);
        const o = 4 * ((N - 1 - j) * N + i);
        im.data[o] = r;
        im.data[o + 1] = g;
        im.data[o + 2] = b;
        im.data[o + 3] = 255;
      }
    ctx.putImageData(im, 0, 0);
    return c.toDataURL();
  }, [film]);
  const contours = useMemo(() => {
    const g = { values: film.u, n: N - 1 };
    return [-0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75].flatMap((lv) => contourSegments(g, [0, N - 1], [0, N - 1], lv).map((s) => ({ s, lv })));
  }, [film]);

  const { u, fixed } = film;
  const residual = useMemo(() => laplacianResidual(u, N, N, fixed), [u, fixed]);
  const [pi, pj] = probe;
  const pv = u[pj * N + pi];
  const avg = (u[pj * N + pi - 1] + u[pj * N + pi + 1] + u[(pj - 1) * N + pi] + u[(pj + 1) * N + pi]) / 4;
  const centre = u[((N - 1) / 2) * N + (N - 1) / 2];
  const last = hist.length ? hist[hist.length - 1] : NaN;

  const value = !task ? NaN : task.on === "change" ? (Number.isFinite(last) ? last : 1) : task.on === "residual" ? residual : task.on === "center" ? centre : task.on === "gap" ? Math.abs(pv - avg) : iter;
  const done = useTask(task, value);
  const status = `${iter} sweeps. Last sweep changed the film by at most ${Number.isFinite(last) ? fmt(last, 4) : "—"}. Centre height ${fmt(centre)}. Probe ${fmt(pv)} vs neighbour average ${fmt(avg)}.`;

  // map coords: cell (i, j) → (i, N−1−j)
  const MX = (i: number) => i;
  const MY = (j: number) => N - 1 - j;
  const setHeight = (k: number, v: number) => {
    const nh = [...h] as Heights;
    nh[k] = Math.max(-1, Math.min(1, Math.round(v * 20) / 20));
    // corners are shared by two sides — that is automatic since each corner is one control
    applyWire(nh);
    setFid("custom");
  };

  const onDown = (e: React.PointerEvent) => {
    const [x, y] = svgXY(svg.current!, e);
    // nearest handle within 3 cells? else move the probe
    let best = -1;
    let bd = 3.2;
    HANDLE_AT.forEach(([i, j], k) => {
      const d = Math.hypot(x - MX(i), y - MY(j));
      if (d < bd) {
        bd = d;
        best = k;
      }
    });
    if (best >= 0) {
      drag.current = best;
      (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
      return;
    }
    moveProbe(x, y);
  };
  const lastY = useRef<number | null>(null);
  const onMove = (e: React.PointerEvent) => {
    const [x, y] = svgXY(svg.current!, e);
    if (drag.current !== null) {
      if (lastY.current !== null) setHeight(drag.current, h[drag.current] + (lastY.current - y) / 12);
      lastY.current = y;
      return;
    }
    if (e.pointerType === "mouse") moveProbe(x, y);
  };
  const onUp = () => {
    if (drag.current !== null) announce(`${HANDLE_NAMES[drag.current]} at height ${fmt(h[drag.current])}. Press relax to let the film settle.`);
    drag.current = null;
    lastY.current = null;
  };
  const moveProbe = (x: number, y: number) => {
    const i = Math.max(1, Math.min(N - 2, Math.round(x)));
    const j = Math.max(1, Math.min(N - 2, Math.round(N - 1 - y)));
    setProbe([i, j]);
  };

  // convergence chart (log10 of max change)
  const CW = 300;
  const CH = 90;
  const chart = polyD(hist.map((d, k) => [10 + (k / Math.max(1, 299)) * (CW - 20), 10 + ((Math.max(-7, Math.log10(Math.max(1e-12, d))) - 0) / -7) * (CH - 20)] as const));

  return (
    <Frame
      title={title}
      desc={status}
      controls={
        <>
          <Choice
            label="Wire"
            value={fid}
            options={[
              { id: "saddle", label: "Saddle" },
              { id: "ramp", label: "Ramp" },
              { id: "bump", label: "One bump" },
              { id: "twist", label: "Twist" },
            ]}
            onChange={(f) => {
              setFid(f);
              applyWire(FRAMES[f as FrameId]);
            }}
          />
          <PlayButton playing={playing} onToggle={() => setPlaying(!playing)} />
          <Button onClick={() => sweep(1)}>Relax ×1</Button>
          <Button onClick={() => sweep(25)}>×25</Button>
          <Button onClick={() => flatten("flat")}>Flatten</Button>
          <Button onClick={() => flatten("crumple")}>Crumple</Button>
          {gl && <Button pressed={three} onClick={() => setThree(!three)}>3D</Button>}
          <Slider label="ω (over-relax)" value={omega} min={1} max={1.95} step={0.05} onChange={setOmega} format={(v) => fmt(v)} />
          <p className="w-full font-mono text-sm tabular-nums" aria-live="off">
            sweeps {iter}
            <span style={{ color: "var(--link-3)" }}>{"  "}last change {Number.isFinite(last) ? last.toExponential(1) : "—"}</span>
            <span style={{ color: "var(--link-2)" }}>
              {"  "}probe {fmt(pv, 3)} vs avg of 4 neighbours {fmt(avg, 3)}
            </span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className={`grid grid-cols-1 gap-3 ${three && gl ? "sm:grid-cols-2" : ""}`}>
        <svg
          ref={svg}
          viewBox={`-3.5 -3.5 ${N + 6} ${N + 6}`}
          className="mx-auto w-full touch-none select-none"
          style={{ maxHeight: 420, maxWidth: 460 }}
          role="group"
          aria-label="Top view of the film: colour is height. Drag the handles on the frame up or down."
          onPointerDown={onDown}
          onPointerMove={onMove}
          onPointerUp={onUp}
          onPointerCancel={onUp}
        >
          {img && <image href={img} x={-0.5} y={-0.5} width={N} height={N} preserveAspectRatio="none" {...lFilm.props} opacity={lFilm.on ? 1 : 0.95} />}
          {contours.map(({ s: [x1, y1, x2, y2], lv }, k) => (
            <line key={k} x1={x1} y1={N - 1 - y1} x2={x2} y2={N - 1 - y2} stroke={lv === 0 ? "var(--ink)" : "var(--ink)"} strokeOpacity={lv === 0 ? 0.55 : 0.25} strokeWidth={0.12} />
          ))}
          <rect x={-0.5} y={-0.5} width={N} height={N} fill="none" stroke="var(--accent)" strokeWidth={lWire.on ? 0.6 : 0.3} {...lWire.props} />
          {/* probe + its 4 neighbours */}
          <g {...lAvg.props}>
            {[
              [-1, 0],
              [1, 0],
              [0, -1],
              [0, 1],
            ].map(([di, dj], k) => (
              <rect key={k} x={MX(pi + di) - 0.5} y={MY(pj + dj) - 0.5} width={1} height={1} fill="none" stroke="var(--link-2)" strokeWidth={lAvg.on ? 0.3 : 0.18} />
            ))}
          </g>
          <g
            role="slider"
            tabIndex={0}
            aria-label="Probe point (arrow keys move it)"
            aria-valuemin={-1}
            aria-valuemax={1}
            aria-valuenow={Number(pv.toFixed(3))}
            aria-valuetext={`height ${fmt(pv, 3)}, neighbour average ${fmt(avg, 3)}`}
            onKeyDown={(e) => {
              const mv: Record<string, [number, number]> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] };
              const d = mv[e.key];
              if (!d) return;
              e.preventDefault();
              setProbe(([i, j]) => [Math.max(1, Math.min(N - 2, i + d[0])), Math.max(1, Math.min(N - 2, j + d[1]))]);
            }}
            className="outline-none [&:focus-visible>rect]:stroke-[var(--accent)]"
          >
            <rect x={MX(pi) - 0.5} y={MY(pj) - 0.5} width={1} height={1} fill="none" stroke="var(--ink)" strokeWidth={0.25} />
          </g>
          {/* wire handles */}
          {HANDLE_AT.map(([i, j], k) => {
            const x = MX(i) + (i === 0 ? -1.6 : i === N - 1 ? 1.6 : 0);
            const y = MY(j) + (j === 0 ? 1.6 : j === N - 1 ? -1.6 : 0);
            return (
              <g
                key={k}
                role="slider"
                tabIndex={0}
                aria-label={`Wire height at the ${HANDLE_NAMES[k]}`}
                aria-valuemin={-1}
                aria-valuemax={1}
                aria-valuenow={h[k]}
                aria-valuetext={fmt(h[k])}
                onKeyDown={(e) => {
                  if (e.key !== "ArrowUp" && e.key !== "ArrowDown" && e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
                  e.preventDefault();
                  setHeight(k, h[k] + (e.key === "ArrowUp" || e.key === "ArrowRight" ? 0.1 : -0.1));
                }}
                className="cursor-ns-resize outline-none [&:focus-visible>circle]:stroke-[var(--ink)]"
                {...lWire.props}
              >
                <circle cx={x} cy={y} r={1.25} fill={`rgb(${tempRGB(h[k]).map((c) => c | 0).join(",")})`} stroke="var(--accent)" strokeWidth={0.3} />
              </g>
            );
          })}
        </svg>
        {three && gl && (
          <div className="h-72 w-full overflow-hidden rounded-xl bg-black sm:h-auto sm:min-h-72">
            <Canvas camera={{ position: [2.9, 2.6, 1.6], fov: 40 }} dpr={[1, 2]} aria-hidden>
              <ambientLight intensity={0.7} />
              <directionalLight position={[3, 5, 2]} intensity={1.1} />
              <Film u={u} />
              <OrbitControls makeDefault enableZoom={false} enablePan={false} />
            </Canvas>
          </div>
        )}
      </div>
      <svg viewBox={`0 0 ${CW} ${CH}`} className="mx-auto mt-2 w-full" style={{ maxWidth: 520 }} role="img" aria-label={`Convergence: biggest change per sweep, log scale. Latest ${Number.isFinite(last) ? last.toExponential(1) : "none yet"}.`} {...lCh.props}>
        <rect x={10} y={10} width={CW - 20} height={CH - 20} fill="none" stroke="var(--line)" />
        {[0, -3, -6].map((e) => (
          <text key={e} x={14} y={10 + (e / -7) * (CH - 20) + 9} fontSize={10} fill="var(--muted)">
            {e === 0 ? "1" : e === -3 ? "0.001" : "0.000001"}
          </text>
        ))}
        <text x={CW - 12} y={CH - 2} fontSize={10} textAnchor="end" fill="var(--muted)">
          sweeps → (biggest change per sweep)
        </text>
        <path d={chart} fill="none" stroke="var(--link-3)" strokeWidth={lCh.on ? 2.5 : 1.4} />
      </svg>
    </Frame>
  );
}

/** Film surface for the 3D panel: an N×N mesh whose heights are rewritten in place on every sweep. */
function Film({ u }: { u: Float64Array }) {
  const geo = useMemo(() => {
    const g = new THREE.BufferGeometry();
    const pos = new Float32Array(N * N * 3);
    const col = new Float32Array(N * N * 3);
    const idx: number[] = [];
    for (let j = 0; j < N - 1; j++)
      for (let i = 0; i < N - 1; i++) {
        const a = j * N + i;
        idx.push(a, a + N, a + 1, a + 1, a + N, a + N + 1);
      }
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("color", new THREE.BufferAttribute(col, 3));
    g.setIndex(idx);
    return g;
  }, []);
  const wire = useMemo(() => new THREE.BufferGeometry(), []);
  const wireObj = useMemo(() => new THREE.Line(wire, new THREE.LineBasicMaterial({ color: HEX[5] })), [wire]);
  useEffect(() => {
    const pos = geo.getAttribute("position") as THREE.BufferAttribute;
    const col = geo.getAttribute("color") as THREE.BufferAttribute;
    for (let j = 0; j < N; j++)
      for (let i = 0; i < N; i++) {
        const k = j * N + i;
        pos.setXYZ(k, (i / (N - 1)) * 2 - 1, u[k] * 0.7, -((j / (N - 1)) * 2 - 1));
        const [r, g, b] = tempRGB(u[k]);
        col.setXYZ(k, r / 255, g / 255, b / 255);
      }
    pos.needsUpdate = true;
    col.needsUpdate = true;
    geo.computeVertexNormals();
    const ring: number[] = [];
    const push = (i: number, j: number) => ring.push((i / (N - 1)) * 2 - 1, u[j * N + i] * 0.7, -((j / (N - 1)) * 2 - 1));
    for (let i = 0; i < N; i++) push(i, 0);
    for (let j = 0; j < N; j++) push(N - 1, j);
    for (let i = N - 1; i >= 0; i--) push(i, N - 1);
    for (let j = N - 1; j >= 0; j--) push(0, j);
    wire.setAttribute("position", new THREE.BufferAttribute(new Float32Array(ring), 3));
  }, [u, geo, wire]);
  useEffect(
    () => () => {
      geo.dispose();
      wire.dispose();
      (wireObj.material as THREE.Material).dispose();
    },
    [geo, wire, wireObj],
  );
  return (
    <group>
      <mesh geometry={geo}>
        <meshStandardMaterial vertexColors side={THREE.DoubleSide} roughness={0.6} metalness={0.05} transparent opacity={0.92} />
      </mesh>
      <primitive object={wireObj} />
    </group>
  );
}

export const demo: SoapFilmProps = { frame: "saddle" };
