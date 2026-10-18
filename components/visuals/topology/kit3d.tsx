"use client";
// Shared 3D helpers for the topology visuals (not a visual itself: no @visual marker).
import { useCallback, useLayoutEffect, useMemo, useRef, useState } from "react";
import { useThree } from "@react-three/fiber";
import * as THREE from "three";
import { project, sampleSurface, type P3, type Surface } from "@/lib/math/topology";

const FULL: [number, number] = [0, Math.PI * 2];

/** A parametric surface as a mesh whose vertex positions update in place when `S` changes. */
export function SurfaceMesh({
  S,
  nu,
  nv,
  color,
  opacity = 1,
  wire = false,
  vr = FULL,
}: {
  S: Surface;
  nu: number;
  nv: number;
  /** v range (default [0, 2π]). */
  vr?: [number, number];
  /** RGB in 0..1 for grid vertex (i along u, j along v). */
  color: (i: number, j: number) => [number, number, number];
  opacity?: number;
  wire?: boolean;
}) {
  const geo = useMemo(() => {
    const g = new THREE.BufferGeometry();
    const N = (nu + 1) * (nv + 1);
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(N * 3), 3));
    const col = new Float32Array(N * 3);
    for (let i = 0; i <= nu; i++)
      for (let j = 0; j <= nv; j++) {
        const [r, gg, b] = color(i, j);
        col.set([r, gg, b], (i * (nv + 1) + j) * 3);
      }
    g.setAttribute("color", new THREE.BufferAttribute(col, 3));
    const idx: number[] = [];
    for (let i = 0; i < nu; i++)
      for (let j = 0; j < nv; j++) {
        const a = i * (nv + 1) + j;
        const b = a + nv + 1;
        idx.push(a, b, a + 1, b, b + 1, a + 1);
      }
    g.setIndex(idx);
    return g;
    // colour is fixed per mount
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [nu, nv]);
  const invalidate = useThree((st) => st.invalidate);
  useLayoutEffect(() => {
    const pos = geo.getAttribute("position") as THREE.BufferAttribute;
    const grid = sampleSurface(S, nu, nv, 0, Math.PI * 2, vr[0], vr[1]);
    for (let i = 0; i <= nu; i++) for (let j = 0; j <= nv; j++) pos.setXYZ(i * (nv + 1) + j, ...grid[i][j]);
    pos.needsUpdate = true;
    geo.computeVertexNormals();
    geo.computeBoundingSphere();
    invalidate();
  }, [S, geo, nu, nv, vr, invalidate]);
  useLayoutEffect(() => () => geo.dispose(), [geo]);
  return (
    <mesh geometry={geo}>
      <meshStandardMaterial
        vertexColors
        side={THREE.DoubleSide}
        roughness={0.55}
        metalness={0.05}
        transparent={opacity < 1}
        opacity={opacity}
        depthWrite={opacity >= 1}
        wireframe={wire}
      />
    </mesh>
  );
}

export const hexRgb = (h: string): [number, number, number] => {
  const n = parseInt(h.slice(1), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
};

/**
 * Software-rendered fallback: depth-sorted, flat-shaded quads of a surface grid as SVG polygons.
 * Used when WebGL is missing (and for reduced-motion static views).
 */
export function SurfaceSVG({
  S,
  nu,
  nv,
  yaw,
  pitch,
  scale = 70,
  fill,
  extra,
  label,
  vr = FULL,
}: {
  vr?: [number, number];
  S: Surface;
  nu: number;
  nv: number;
  yaw: number;
  pitch: number;
  scale?: number;
  /** CSS colour for quad (i, j). */
  fill: (i: number, j: number) => string;
  extra?: (proj: (p: P3) => [number, number, number]) => React.ReactNode;
  label: string;
}) {
  const ref = useRef<SVGSVGElement>(null);
  const quads = useMemo(() => {
    const grid = sampleSurface(S, nu, nv, 0, Math.PI * 2, vr[0], vr[1]);
    const P = grid.map((row) => row.map((p) => project(p, yaw, pitch)));
    const out: { pts: string; z: number; shade: number; i: number; j: number }[] = [];
    for (let i = 0; i < nu; i++)
      for (let j = 0; j < nv; j++) {
        const a = grid[i][j];
        const b = grid[i + 1][j];
        const c = grid[i][j + 1];
        const u: P3 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        const v: P3 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        const nrm = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        const nl = Math.hypot(...nrm) || 1;
        const pn = project(nrm.map((x) => x / nl) as P3, yaw, pitch);
        const shade = 0.25 + 0.75 * Math.abs(pn[2] * 0.8 + pn[1] * 0.3);
        const q = [P[i][j], P[i + 1][j], P[i + 1][j + 1], P[i][j + 1]];
        out.push({
          pts: q.map((p) => `${(p[0] * scale).toFixed(1)},${(-p[1] * scale).toFixed(1)}`).join(" "),
          z: q.reduce((s, p) => s + p[2], 0) / 4,
          shade: Math.min(1, shade),
          i,
          j,
        });
      }
    return out.sort((x, y) => x.z - y.z);
  }, [S, nu, nv, yaw, pitch, scale, vr]);
  const proj = (p: P3) => {
    const q = project(p, yaw, pitch);
    return [q[0] * scale, -q[1] * scale, q[2]] as [number, number, number];
  };
  return (
    <svg ref={ref} viewBox="-150 -125 300 250" className="mx-auto w-full max-w-lg" role="img" aria-label={label}>
      {quads.map((q, k) => (
        <polygon key={k} points={q.pts} fill={fill(q.i, q.j)} fillOpacity={q.shade} stroke="var(--bg)" strokeWidth={0.3} strokeOpacity={0.5} />
      ))}
      {extra?.(proj)}
    </svg>
  );
}

/** True while the element is (nearly) on screen — used to pause animations that are scrolled away. Returns a callback ref. */
export function useOnScreen<T extends Element>(): [(el: T | null) => void, boolean] {
  const [on, setOn] = useState(false);
  const io = useRef<IntersectionObserver | null>(null);
  const ref = useCallback((el: T | null) => {
    io.current?.disconnect();
    io.current = null;
    if (!el) return;
    if (typeof IntersectionObserver === "undefined") return setOn(true);
    io.current = new IntersectionObserver((es) => setOn(es.some((e) => e.isIntersecting)), { rootMargin: "100px" });
    io.current.observe(el);
  }, []);
  return [ref, on];
}
