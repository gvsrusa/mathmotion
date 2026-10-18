"use client";
// @visual ssr
// @height 520
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, useRaf } from "../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { faceNormal, lerpV, rotate3, schlegel, solid, SOLID_NAMES, type SolidName, type V2 } from "@/lib/math/geometry";

type Show = "V" | "E" | "F" | null;
export type Polyhedron3DProps = {
  solid?: SolidName;
  solids?: SolidName[];
  flat?: number;
  show?: "V" | "E" | "F";
  autoplay?: boolean;
  title?: string;
  task?: TaskSpec & { on?: "V" | "E" | "F" | "flat" };
};

const SZ = 300;
const SC = 108;

/**
 * A solid you can spin, count and flatten. Pick a `solid` (tetrahedron, cube, octahedron,
 * dodecahedron, icosahedron, triangular prism, square pyramid, pentagonal prism, hexagonal prism;
 * `solids` limits the menu). "Count" highlights and numbers vertices, edges or faces (`show`).
 * "Flatten" (`flat` 0–1) pushes the solid flat through its front face (a Schlegel diagram):
 * the front face becomes the outside, so V, E and F are unchanged and V − E + F = 2.
 * When flat, "Erase a line" removes a map line that separates two regions (E and F both drop by
 * one) until only a tree is left (E = V − 1, F = 1); press again to restore.
 * Drag or use the turn/tilt sliders to rotate. Task `on`: "V", "E", "F" (counts of the chosen
 * solid) or "flat". Links: V (slot 1, vertices), E (slot 5, edges), F (slot 2, faces).
 */
export function Polyhedron3D({ solid: s0 = "cube", solids = SOLID_NAMES, flat: f0 = 0, show: show0, autoplay = true, title = "Spin, count, flatten", task }: Polyhedron3DProps) {
  const [name, setName] = useState<SolidName>(s0);
  const [yaw, setYaw] = useState(0.6);
  const [pitch, setPitch] = useState(0.45);
  const [spin, setSpin] = useState(autoplay);
  const [t, setTRaw] = useState(f0);
  const setT: typeof setTRaw = (v) => {
    setErased([]);
    setTRaw(v);
  };
  const [dir, setDir] = useState(0);
  const [show, setShow] = useState<Show>(show0 ?? null);
  const [erased, setErased] = useState<number[]>([]);
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const L = { V: useLink("V"), E: useLink("E"), F: useLink("F") };
  const poly = useMemo(() => solid(name), [name]);
  const [V, E, F] = [poly.verts.length, poly.edges.length, poly.faces.length];
  const done = useTask(task, { V, E, F, flat: t }[task?.on ?? "V"]);
  const drag = useRef<{ x: number; y: number } | null>(null);

  useRaf(spin && t === 0 && dir === 0, (dt) => setYaw((y) => y + dt * 0.5));
  useRaf(dir !== 0, (dt) => {
    setTRaw((v) => {
      const next = Math.min(1, Math.max(0, v + dir * dt * 0.6));
      if (next === 0 || next === 1) {
        setDir(0);
        announce(next === 1 ? `Flattened: still ${V} vertices, ${E} edges and ${F} faces, counting the outside.` : "Back to 3D.");
      }
      return next;
    });
  });

  const flatten = () => {
    setSpin(false);
    setErased([]);
    const to = t < 0.5 ? 1 : -1;
    if (reduced) {
      setT(to === 1 ? 1 : 0);
      announce(to === 1 ? `Flattened: ${V} − ${E} + ${F} = 2.` : "Back to 3D.");
    } else setDir(to);
  };

  const geo = useMemo(() => {
    const R = poly.verts.map((v) => rotate3(v, yaw, pitch));
    const rp = { ...poly, verts: R };
    const normals = poly.faces.map((f) => faceNormal(rp, f));
    const front = normals.map((n) => n[2] > 1e-6);
    const fi = normals.reduce((best, n, i) => (n[2] > normals[best][2] ? i : best), 0);
    const flat = schlegel(rp, fi, [1, 0, 0]);
    const p3: V2[] = R.map(([x, y, z]) => {
      const f = 3.4 / (3.4 - z);
      return [x * f, y * f];
    });
    const edgeFaces = poly.edges.map(([a, b]) => poly.faces.filter((f) => f.includes(a) && f.includes(b)).map((f) => poly.faces.indexOf(f)));
    const depth = poly.faces.map((f) => f.reduce((s, i) => s + R[i][2], 0) / f.length);
    return { R, normals, front, fi, flat, p3, edgeFaces, depth };
  }, [poly, yaw, pitch]);

  // ---- erasing map lines (flat only): each erased line merges the two regions it separated ----
  const er = t > 0.99 ? erased : [];
  const root = poly.faces.map((_, i) => i);
  const find = (i: number): number => (root[i] === i ? i : (root[i] = find(root[i])));
  for (const ei of er) {
    const [f1, f2] = geo.edgeFaces[ei].map(find);
    root[Math.max(f1, f2)] = Math.min(f1, f2);
  }
  const outerRoot = find(geo.fi);
  const erasable = poly.edges.map((_, i) => i).filter((i) => !er.includes(i) && find(geo.edgeFaces[i][0]) !== find(geo.edgeFaces[i][1]));
  // peel from the outside in: prefer a line on the outside region's border
  const nextErase = erasable.find((i) => geo.edgeFaces[i].some((f) => find(f) === outerRoot)) ?? erasable[0];
  const [Eshow, Fshow] = [E - er.length, F - er.length];
  const eraseLine = () => {
    if (nextErase === undefined) {
      setErased([]);
      announce(`Lines restored: ${V} − ${E} + ${F} = 2.`);
      return;
    }
    const ne = [...er, nextErase];
    setErased(ne);
    const [e2, f2] = [E - ne.length, F - ne.length];
    announce(
      e2 === V - 1
        ? `No loops left: a tree with ${V} dots, ${e2} lines and 1 region. ${V} − ${e2} + 1 = 2.`
        : `Erased a line: two regions merged. ${V} − ${e2} + ${f2} = 2.`,
    );
  };

  const pos = geo.p3.map((p, i) => lerpV(p, [geo.flat[i][0] * 1.2, geo.flat[i][1] * 1.2], t));
  const px = ([x, y]: V2) => [SZ / 2 + x * SC, SZ / 2 - y * SC] as const;
  const P = pos.map(px);
  const flatish = t > 0.5;
  const visibleFace = (fi: number) => flatish || geo.front[fi];
  const order = poly.faces.map((_, i) => i).sort((a, b) => geo.depth[a] - geo.depth[b]);
  const centroid = (f: number[]) => {
    const c = f.reduce((s, i) => [s[0] + P[i][0] / f.length, s[1] + P[i][1] / f.length], [0, 0]);
    return c;
  };

  const onDown = (e: React.PointerEvent) => {
    if (t > 0) return;
    drag.current = { x: e.clientX, y: e.clientY };
    (e.target as Element).setPointerCapture?.(e.pointerId);
    setSpin(false);
  };
  const onMove = (e: React.PointerEvent) => {
    if (!drag.current) return;
    const dx = e.clientX - drag.current.x;
    const dy = e.clientY - drag.current.y;
    drag.current = { x: e.clientX, y: e.clientY };
    setYaw((v) => v + dx * 0.01);
    setPitch((v) => Math.max(-1.4, Math.min(1.4, v + dy * 0.01)));
  };

  const count = (s: Show) => {
    setShow((cur) => (cur === s ? null : s));
    if (s) announce(s === "V" ? `${V} vertices (corners).` : s === "E" ? `${E} edges.` : `${F} faces.`);
  };

  return (
    <Frame
      title={title}
      desc={`${name}: ${V} vertices, ${Eshow} edges, ${Fshow} faces. V − E + F = ${V - Eshow + Fshow}. ${t > 0.99 ? "Flattened into a map; the front face is now the outside." : "Shown in 3D."}`}
      controls={
        <>
          <label className="flex items-center gap-2 text-sm">
            <span>solid</span>
            <select
              value={name}
              onChange={(e) => {
                const v = e.target.value as SolidName;
                setName(v);
                setT(0);
                setDir(0);
                const p = solid(v);
                announce(`${v}: ${p.verts.length} vertices, ${p.edges.length} edges, ${p.faces.length} faces.`);
              }}
              className="rounded-lg border border-line bg-surface px-2 py-1.5 text-sm"
            >
              {solids.map((s) => (
                <option key={s} value={s}>{s}</option>
              ))}
            </select>
          </label>
          <PlayButton playing={spin} onToggle={() => { setSpin((v) => !v); setT(0); setDir(0); }} />
          <Button onClick={flatten} pressed={t > 0.5}>{t > 0.5 ? "↑ Back to 3D" : "↓ Flatten"}</Button>
          {t > 0.99 && <Button onClick={eraseLine}>{nextErase === undefined ? "↺ Restore lines" : "✂ Erase a line"}</Button>}
          <div className="flex flex-wrap gap-2" role="group" aria-label="Count">
            <Button pressed={show === "V"} onClick={() => count("V")}>Count V</Button>
            <Button pressed={show === "E"} onClick={() => count("E")}>Count E</Button>
            <Button pressed={show === "F"} onClick={() => count("F")}>Count F</Button>
          </div>
          <Slider label="turn" value={Number((((yaw % 6.28) + 6.28) % 6.28).toFixed(2))} min={0} max={6.28} step={0.05} onChange={(v) => { setSpin(false); setT(0); setDir(0); setYaw(v); }} format={(v) => `${Math.round((v * 180) / Math.PI)}°`} />
          <Slider label="tilt" value={Number(pitch.toFixed(2))} min={-1.4} max={1.4} step={0.05} onChange={(v) => { setT(0); setDir(0); setPitch(v); }} format={(v) => `${Math.round((v * 180) / Math.PI)}°`} />
          <p className="font-mono text-base tabular-nums">
            <span style={{ color: "var(--link-1)" }}>V {V}</span> − <span style={{ color: "var(--link-5)" }}>E {Eshow}</span> +{" "}
            <span style={{ color: "var(--link-2)" }}>F {Fshow}</span> = <span className="text-ink">{V - Eshow + Fshow}</span>
            {er.length > 0 && <span className="text-muted"> · {er.length} line{er.length > 1 ? "s" : ""} erased{nextErase === undefined ? " — a tree" : ""}</span>}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg
        viewBox={`0 0 ${SZ} ${SZ}`}
        className="mx-auto w-full max-w-md touch-none select-none"
        role="img"
        aria-label={`${name}; drag to rotate`}
        onPointerDown={onDown}
        onPointerMove={onMove}
        onPointerUp={() => (drag.current = null)}
        onPointerCancel={() => (drag.current = null)}
        style={{ cursor: t > 0 ? "default" : "grab" }}
      >
        {/* faces */}
        <g {...L.F.props}>
          {order.map((fi) => {
            const f = poly.faces[fi];
            const isOuter = flatish && find(fi) === outerRoot;
            const lit = show === "F" || L.F.on;
            return (
              <polygon
                key={fi}
                points={f.map((i) => P[i].map((v) => v.toFixed(1)).join(",")).join(" ")}
                fill={isOuter ? "none" : "var(--link-2)"}
                fillOpacity={visibleFace(fi) ? (lit ? 0.35 : 0.12 + 0.18 * Math.max(0, geo.normals[fi][2]) * (1 - t)) : 0.03}
                stroke="none"
              />
            );
          })}
        </g>
        {/* edges */}
        <g {...L.E.props}>
          {poly.edges.map(([a, b], i) => {
            if (er.includes(i)) return null;
            const hidden = !flatish && geo.edgeFaces[i].every((fi) => !geo.front[fi]);
            const lit = show === "E" || L.E.on;
            return (
              <line
                key={i}
                x1={P[a][0]}
                y1={P[a][1]}
                x2={P[b][0]}
                y2={P[b][1]}
                stroke={lit ? "var(--link-5)" : "var(--ink)"}
                strokeWidth={lit ? 3.5 : 1.8}
                strokeOpacity={hidden ? 0.25 : 0.95}
                strokeDasharray={hidden ? "4 4" : undefined}
              />
            );
          })}
        </g>
        {/* vertices */}
        <g {...L.V.props}>
          {P.map(([x, y], i) => {
            const hidden = !flatish && poly.faces.every((f, fi) => !f.includes(i) || !geo.front[fi]);
            const lit = show === "V" || L.V.on;
            return <circle key={i} cx={x} cy={y} r={lit ? 5 : 3} fill={lit ? "var(--link-1)" : "var(--ink)"} fillOpacity={hidden ? 0.3 : 1} />;
          })}
        </g>
        {/* numbering */}
        {show === "V" &&
          P.map(([x, y], i) => (
            <text key={i} x={x + 6} y={y - 6} fontSize={10} fill="var(--link-1)">{i + 1}</text>
          ))}
        {show === "E" &&
          poly.edges.map(([a, b], i) => er.includes(i) ? null : (
            <text key={i} x={(P[a][0] + P[b][0]) / 2} y={(P[a][1] + P[b][1]) / 2} fontSize={9} textAnchor="middle" fill="var(--link-5)" stroke="var(--surface)" strokeWidth={2.5} paintOrder="stroke">{i + 1}</text>
          ))}
        {show === "F" &&
          poly.faces.map((f, fi) => {
            if (!visibleFace(fi)) return null;
            const outer = flatish && fi === geo.fi;
            if (!outer && (find(fi) !== fi || find(fi) === outerRoot)) return null; // merged away
            const [x, y] = outer ? [SZ - 30, 16] : centroid(f);
            return (
              <text key={fi} x={x} y={y + 4} fontSize={outer ? 11 : 12} textAnchor="middle" fill="var(--link-2)" stroke="var(--surface)" strokeWidth={2.5} paintOrder="stroke">
                {outer ? `${fi + 1}: outside` : fi + 1}
              </text>
            );
          })}
      </svg>
      {t > 0.99 && <p className="mt-1 text-center text-xs text-muted">The front face got stretched around everything — it is now the outside region.</p>}
    </Frame>
  );
}

export const demo: Polyhedron3DProps = { solid: "cube", autoplay: false };
