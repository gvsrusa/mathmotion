"use client";
// @visual view
// @height 680
import { useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { Arrow3, Curve3, Label3, SphereWire, proj, useOrbit, viewDir, type Cam } from "./proj";
import {
  add3, centralAngle, dot3, fromLatLon, haversineKm, latitudeLoop, lune, scale3, signedAngle, slerp, toLatLon, transport, unit3,
  type V3,
} from "@/lib/math/diffgeo";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

type Mode = "latitude" | "triangle" | "flight";
const CITIES = {
  london: { name: "London", lat: 51.51, lon: -0.13 },
  newyork: { name: "New York", lat: 40.71, lon: -74.01 },
  tokyo: { name: "Tokyo", lat: 35.68, lon: 139.69 },
  sydney: { name: "Sydney", lat: -33.87, lon: 151.21 },
  saopaulo: { name: "São Paulo", lat: -23.55, lon: -46.63 },
};
type City = keyof typeof CITIES;
const ROUTES: [City, City][] = [["newyork", "london"], ["london", "tokyo"], ["saopaulo", "sydney"]];

export type ParallelTransportProps = {
  title?: string;
  /** "latitude" (default): carry an arrow round a circle of latitude; "triangle": a geodesic triangle with angle α at the pole; "flight": great circle vs straight-on-the-map route. */
  mode?: Mode;
  /** Show the mode buttons (default true). */
  modes?: boolean;
  /** Colatitude of the loop in degrees (latitude mode; 90 = equator). */
  colat?: number;
  /** Angle α at the north pole in degrees (triangle mode). */
  alpha?: number;
  /** Route index 0–2 (flight mode): New York→London, London→Tokyo, São Paulo→Sydney. */
  route?: number;
  /** Start with the trip already finished (progress 1; default false). */
  finished?: boolean;
  /**
   * on: "angle" (how far the arrow has turned so far, degrees, unsigned) | "holonomy" (turn after a full loop, degrees) |
   * "colat" | "alpha" (degrees) | "progress" (0–1) | "saved" (km saved by the great circle, flight mode).
   */
  task?: TaskSpec & { on?: "angle" | "holonomy" | "colat" | "alpha" | "progress" | "saved" };
};

const deg = (r: number) => (r * 180) / Math.PI;
/** Camera (yaw, pitch) that faces the interesting part of each scene. viewDir longitude = yaw − π/2. */
function viewFor(m: Mode, route: number): [number, number] {
  if (m === "latitude") return [Math.PI / 2 - 0.35, 0.4];
  if (m === "triangle") return [Math.PI / 2 + Math.PI / 4, 0.55];
  const [a, b] = ROUTES[route];
  const r = Math.PI / 180;
  const pa = fromLatLon(CITIES[a].lat * r, CITIES[a].lon * r), pb = fromLatLon(CITIES[b].lat * r, CITIES[b].lon * r);
  const mid = toLatLon(unit3(add3(pa, pb)));
  return [mid[1] + Math.PI / 2, Math.max(-1.2, Math.min(1.2, mid[0]))];
}

/**
 * Parallel transport on the unit sphere (Levi-Civita connection): the arrow is carried along without
 * ever turning *within* the surface. Latitude mode: after one lap round the circle at colatitude θ₀
 * the arrow comes back rotated by the enclosed cap area 2π(1 − cos θ₀) — zero only on the equator, a
 * geodesic. Triangle mode: N → equator → equator → N with angle α at the pole; angle sum π + α,
 * holonomy = area = α (Gauss–Bonnet). Flight mode: a great circle (geodesic) vs the line that looks
 * straight on a flat lat/long map, with lengths. Play / progress slider; drag or arrow keys turn the
 * globe. Links: "path" (slot 1 blue, the loop/route), "v" (slot 5 accent, the transported arrow),
 * "v0" (slot 4 pink, the starting arrow), "area" (slot 3 yellow, enclosed region & holonomy),
 * "geodesic" (slot 2 green, great circle in flight mode).
 */
export function ParallelTransport({ title, mode: mode0 = "latitude", modes = true, colat: colat0 = 50, alpha: alpha0 = 90, route: route0 = 0, finished = false, task }: ParallelTransportProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [mode, setMode] = useState<Mode>(mode0);
  const [colat, setColat] = useState(colat0);
  const [alpha, setAlpha] = useState(alpha0);
  const [route, setRoute] = useState(route0);
  const [s, setS] = useState(finished || reduced ? 1 : 0);
  const [playing, setPlaying] = useState(false);
  const view0 = viewFor(mode0, route0);
  const orbit = useOrbit(view0[0], view0[1], "Globe");
  const face = (m: Mode, rt: number) => { const v = viewFor(m, rt); orbit.setYaw(v[0]); orbit.setPitch(v[1]); };
  const cam: Cam = { yaw: orbit.yaw, pitch: orbit.pitch, s: 110, cx: 200, cy: 150 };
  const vd = viewDir(cam);
  useRaf(playing, (dt) => {
    setS((x) => {
      const nx = x + dt * 0.18;
      if (nx >= 1) {
        setPlaying(false);
        return 1;
      }
      return nx;
    });
  });

  const r = Math.PI / 180;
  const [A, B] = ROUTES[route];
  const geo = useMemo(() => {
    if (mode === "latitude") {
      const path = latitudeLoop(colat * r, 720).map((p) => [p[0], p[1], p[2]] as V3);
      const north: V3 = [-Math.cos(colat * r), 0, Math.sin(colat * r)]; // points towards N
      return { path, v0: north, area: 2 * Math.PI * (1 - Math.cos(colat * r)) };
    }
    if (mode === "triangle") {
      const path = lune(alpha * r, 240);
      const v0: V3 = [0, 1, 0]; // at N, pointing along the first leg's left
      return { path, v0, area: alpha * r };
    }
    const a = fromLatLon(CITIES[A].lat * r, CITIES[A].lon * r), b = fromLatLon(CITIES[B].lat * r, CITIES[B].lon * r);
    const path = Array.from({ length: 241 }, (_, i) => slerp(a, b, i / 240));
    // "straight on the map": interpolate latitude & longitude linearly (shortest longitude way)
    let dl = CITIES[B].lon - CITIES[A].lon;
    if (dl > 180) dl -= 360;
    if (dl < -180) dl += 360;
    const map = Array.from({ length: 241 }, (_, i) => fromLatLon((CITIES[A].lat + (CITIES[B].lat - CITIES[A].lat) * (i / 240)) * r, (CITIES[A].lon + dl * (i / 240)) * r));
    const v0 = unit3(add3(path[1], scale3(path[0], -1)));
    return { path, v0, area: 0, map, dl };
  }, [mode, colat, alpha, A, B, r]);

  const vs = useMemo(() => transport(geo.path, geo.v0), [geo]);
  const k = Math.round(s * (geo.path.length - 1));
  const p = geo.path[k], v = vs[k];
  // after a closed loop the arrow is back at its starting point: compare it with where it began
  const closedLoop = mode !== "flight" && k === geo.path.length - 1;
  const turned = closedLoop ? signedAngle(geo.v0, v, p) : NaN;
  const holo = mode === "latitude" ? geo.area : mode === "triangle" ? geo.area : 0;
  const dist = mode === "flight" ? haversineKm(CITIES[A].lat, CITIES[A].lon, CITIES[B].lat, CITIES[B].lon) : 0;
  const mapLen = mode === "flight" && geo.map ? geo.map.slice(1).reduce((acc, q, i) => acc + centralAngle(geo.map![i], q), 0) * 6371 : 0;
  const value =
    task?.on === "holonomy" ? deg(holo) : task?.on === "colat" ? colat : task?.on === "alpha" ? alpha : task?.on === "progress" ? s : task?.on === "saved" ? mapLen - dist : Math.abs(deg(turned));
  const done = useTask(task, value);

  const pathL = useLink("path"), aL = useLink("area"), gL = useLink("geodesic");
  const front = (q: V3) => dot3(q, vd) > -0.05;
  const ghosts = mode === "flight" ? [] : Array.from({ length: 9 }, (_, i) => Math.round((i / 8) * k)).filter((g, i, arr) => arr.indexOf(g) === i && g < k);
  const tip = (q: V3, w: V3, L = 0.38): V3 => add3(q, scale3(w, L));

  const desc =
    mode === "latitude"
      ? `Circle at colatitude ${colat}°, ${fmt(s * 100, 0)}% of the lap.${closedLoop ? ` Back at the start the arrow is turned by ${fmt(Math.abs(deg(turned)), 1)}°.` : ""} The enclosed cap has area ${fmt(geo.area, 3)}, which is ${fmt(deg(geo.area), 1)}° of turning.`
      : mode === "triangle"
        ? `Geodesic triangle with angle ${alpha}° at the pole. Angle sum ${180 + alpha}°; after the full loop the arrow is turned by ${alpha}°.`
        : `${CITIES[A].name} to ${CITIES[B].name}: great circle ${fmt(dist, 0)} km; the map's straight line is ${fmt(mapLen, 0)} km.`;

  // equirectangular map panel (flight)
  const MW = 360, MH = 180;
  const mx = (lon: number) => ((lon + 180) / 360) * MW, my = (lat: number) => ((90 - lat) / 180) * MH;
  const mapPath = (pts: V3[]) => {
    let d = "", prev: number | null = null;
    pts.forEach((q) => {
      const [la, lo] = toLatLon(q).map(deg);
      const jump = prev !== null && Math.abs(lo - prev) > 180;
      d += `${d && !jump ? "L" : "M"}${mx(lo).toFixed(1)},${my(la).toFixed(1)}`;
      prev = lo;
    });
    return d;
  };

  const modeTitle = mode === "latitude" ? "Carry an arrow round a circle of latitude" : mode === "triangle" ? "A triangle on the globe" : "Flight routes: globe vs map";
  return (
    <Frame
      title={title ?? modeTitle}
      desc={desc}
      controls={
        <>
          {modes && (
            <div className="flex flex-wrap gap-2" role="group" aria-label="Mode">
              {(["latitude", "triangle", "flight"] as Mode[]).map((m) => (
                <Button key={m} pressed={mode === m} onClick={() => { setMode(m); face(m, route); setS(reduced ? 1 : 0); setPlaying(false); }}>
                  {m === "latitude" ? "Latitude loop" : m === "triangle" ? "Triangle" : "Flight"}
                </Button>
              ))}
            </div>
          )}
          {mode !== "flight" && <PlayButton playing={playing} onToggle={() => { if (s >= 1) setS(0); setPlaying((x) => !x); }} />}
          <Slider label={mode === "flight" ? "trip" : "progress"} value={Number(s.toFixed(3))} min={0} max={1} step={0.005} onChange={(x) => { setPlaying(false); setS(x); if (x === 1 && mode !== "flight") announce(desc); }} format={(x) => `${Math.round(x * 100)}%`} />
          {mode === "latitude" && <Slider label="colatitude θ₀" value={colat} min={10} max={170} step={1} onChange={setColat} format={(x) => `${x}°`} />}
          {mode === "triangle" && <Slider label="angle α" value={alpha} min={10} max={180} step={1} onChange={setAlpha} format={(x) => `${x}°`} />}
          {mode === "flight" && (
            <div className="flex flex-wrap gap-2" role="group" aria-label="Route">
              {ROUTES.map(([a, b], i) => (
                <Button key={i} pressed={route === i} onClick={() => { setRoute(i); face("flight", i); }}>{CITIES[a].name} → {CITIES[b].name}</Button>
              ))}
            </div>
          )}
          <p className="w-full font-mono text-sm" aria-live="polite">
            {mode === "latitude" && (
              <>
                <span style={{ color: "var(--accent)" }}>{closedLoop ? `back home: arrow turned ${fmt(Math.abs(deg(turned)), 1)}°` : "finish the lap to compare arrows"}</span>
                <span className="text-muted"> · </span>
                <span style={{ color: "var(--link-3)" }} {...(aL.props as React.HTMLAttributes<HTMLSpanElement>)}>full lap: area 2π(1 − cos θ₀) = {fmt(deg(geo.area), 1)}°</span>
              </>
            )}
            {mode === "triangle" && (
              <>
                <span className="text-muted">angles 90° + 90° + {alpha}° = {180 + alpha}° · </span>
                <span style={{ color: "var(--link-3)" }} {...(aL.props as React.HTMLAttributes<HTMLSpanElement>)}>excess = area = {alpha}°</span>
                {closedLoop && <span style={{ color: "var(--accent)" }}> · arrow turned {fmt(Math.abs(deg(turned)), 1)}°</span>}
              </>
            )}
            {mode === "flight" && (
              <>
                <span style={{ color: "var(--link-2)" }}>great circle {fmt(dist, 0)} km</span>
                <span className="text-muted"> · </span>
                <span style={{ color: "var(--link-4)" }}>straight on the map {fmt(mapLen, 0)} km</span>
                <span className="text-muted"> · saves {fmt(mapLen - dist, 0)} km</span>
              </>
            )}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className={mode === "flight" ? "grid items-center gap-3 md:grid-cols-[1fr_1fr]" : ""}>
        <svg viewBox="0 0 400 300" className="mx-auto block w-full max-w-xl cursor-grab select-none outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]" {...orbit.bind}>
          <SphereWire c={cam} lats={5} lons={6} />
          {mode === "latitude" && (
            <g {...(aL.props as React.SVGProps<SVGGElement>)} data-link-el="area">
              <path
                d={geo.path.map((q, i) => { const a = proj(cam, q); return `${i ? "L" : "M"}${a[0].toFixed(1)},${a[1].toFixed(1)}`; }).join("") + "Z"}
                fill="var(--link-3)"
                fillOpacity={aL.on ? 0.3 : 0.12}
                stroke="none"
              />
            </g>
          )}
          {mode === "triangle" && (
            <path
              d={geo.path.map((q, i) => { const a = proj(cam, q); return `${i ? "L" : "M"}${a[0].toFixed(1)},${a[1].toFixed(1)}`; }).join("") + "Z"}
              fill="var(--link-3)"
              fillOpacity={aL.on ? 0.3 : 0.12}
              {...(aL.props as React.SVGProps<SVGPathElement>)}
              data-link-el="area"
            />
          )}
          {mode === "flight" && geo.map && <Curve3 c={cam} pts={geo.map} color="var(--link-4)" width={2.5} dash="6 4" occluder={1} />}
          <Curve3 c={cam} pts={geo.path} color={mode === "flight" ? "var(--link-2)" : "var(--link-1)"} width={pathL.on || gL.on ? 5 : 3} occluder={1} link={mode === "flight" ? "geodesic" : "path"} />
          {ghosts.map((g) => (
            <Arrow3 key={g} c={cam} from={geo.path[g]} to={tip(geo.path[g], vs[g])} color="var(--accent)" width={1.8} opacity={front(geo.path[g]) ? 0.4 : 0.12} />
          ))}
          {mode !== "flight" && <Arrow3 c={cam} from={geo.path[0]} to={tip(geo.path[0], geo.v0)} color="var(--link-4)" width={2.5} link="v0" opacity={front(geo.path[0]) ? 0.9 : 0.3} />}
          <Arrow3 c={cam} from={p} to={tip(p, v)} color="var(--accent)" width={3.5} link="v" opacity={front(p) ? 1 : 0.35} />
          <circle cx={proj(cam, p)[0]} cy={proj(cam, p)[1]} r={5} fill="var(--accent)" opacity={front(p) ? 1 : 0.35} />
          {mode === "flight" && (
            <>
              <Label3 c={cam} at={geo.path[0]} dy={-10}>{CITIES[A].name}</Label3>
              <Label3 c={cam} at={geo.path[geo.path.length - 1]} dy={-10}>{CITIES[B].name}</Label3>
            </>
          )}
          {mode === "triangle" && <Label3 c={cam} at={[0, 0, 1.12]} color="var(--muted)">N</Label3>}
        </svg>
        {mode === "flight" && geo.map && (
          <figure>
            <svg viewBox={`0 0 ${MW} ${MH}`} className="mx-auto block w-full max-w-md" role="img" aria-label={`Flat map: the great circle bends towards the pole; the straight map line is longer (${fmt(mapLen, 0)} km vs ${fmt(dist, 0)} km).`}>
              <rect width={MW} height={MH} fill="var(--ink)" fillOpacity={0.04} stroke="var(--line)" />
              {[-60, -30, 0, 30, 60].map((la) => <line key={la} x1={0} x2={MW} y1={my(la)} y2={my(la)} stroke="var(--line)" />)}
              {[-120, -60, 0, 60, 120].map((lo) => <line key={lo} y1={0} y2={MH} x1={mx(lo)} x2={mx(lo)} stroke="var(--line)" />)}
              <path d={mapPath(geo.map)} fill="none" stroke="var(--link-4)" strokeWidth={2.2} strokeDasharray="6 4" />
              <path d={mapPath(geo.path)} fill="none" stroke="var(--link-2)" strokeWidth={gL.on ? 4.5 : 2.5} />
              {(() => { const [la, lo] = toLatLon(p).map(deg); return <circle cx={mx(lo)} cy={my(la)} r={4.5} fill="var(--accent)" />; })()}
              {[A, B].map((c) => <circle key={c} cx={mx(CITIES[c].lon)} cy={my(CITIES[c].lat)} r={3.5} fill="var(--ink)" />)}
            </svg>
            <figcaption className="mt-1 text-center font-mono text-xs text-muted">flat map: green = great circle, pink dashed = &ldquo;straight&rdquo;</figcaption>
          </figure>
        )}
      </div>
    </Frame>
  );
}

export const demo: ParallelTransportProps = { mode: "latitude", colat: 60 };
