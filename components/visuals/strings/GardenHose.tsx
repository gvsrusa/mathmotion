"use client";
// @visual ssr
// @height 620
import { useState } from "react";
import { Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { kkMass, visibleModes } from "@/lib/math/strings";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type GardenHoseProps = {
  /** Radius of the hidden circle (0.1–2). */
  R?: number;
  /** Zoom 0 (far away: a line) … 1 (close up: a tube). */
  zoom?: number;
  /** Energy budget E of your "collider" (0.5–10). */
  E?: number;
  /** Show the Kaluza–Klein ladder panel. */
  ladder?: boolean;
  title?: string;
  /** on: "zoom" (0–1), "R" (radius), "visible" (number of KK modes with mass ≤ E, counting ±n), "spacing" (1/R). */
  task?: TaskSpec & { on?: "zoom" | "R" | "visible" | "spacing" };
};

const W = 400;
const EMAX = 10;

/**
 * GardenHose — the Kaluza–Klein idea. From far away a garden hose looks like a 1-D line; zoom in and a
 * small circle appears at every point, and an ant (Dot) can walk around it. **Ladder panel:** a particle
 * moving round a circle of radius R has quantised momentum, so it shows up as a tower of masses
 * m = |n|/R with spacing 1/R. Only modes with m ≤ E (your collider's energy) are visible: shrink R and
 * the ladder shoots up until only n = 0 is left — the extra dimension hides. Sliders: zoom, R, E.
 * Links: "R" (slot 5, the circle), "n" (slot 1, the rungs), "spacing" (slot 2, the gap 1/R), "E" (slot 3, the energy line).
 */
export function GardenHose({ R: R0 = 0.6, zoom: z0 = 0, E: E0 = 4, ladder = true, title = "A garden hose from far away", task }: GardenHoseProps) {
  const [R, setR] = useState(R0);
  const [z, setZ] = useState(z0);
  const [E, setE] = useState(E0);
  const [phi, setPhi] = useState(0.6);
  const [playing, setPlaying] = useState(true);
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const L = { R: useLink("R"), n: useLink("n"), sp: useLink("spacing"), E: useLink("E") };
  useRaf(playing, (dt) => setPhi((p) => (p + dt * 1.6) % (2 * Math.PI)));

  // apparent radius in px: tiny when far away, ~40R px when close
  const r = Math.min(70, R * 60 * 10 ** (2.4 * (z - 1)));
  const mag = Math.round(10 ** (2.4 * z));
  const tube = r >= 1.5;
  const cy = 78;
  const vis = visibleModes(R, E);
  const value = task?.on === "zoom" ? z : task?.on === "R" ? R : task?.on === "spacing" ? 1 / R : vis;
  const done = useTask(task, value);
  const ex = 70; // where the cut end sits
  const rx = r * 0.35;
  // ant on the circle at the cut end (seen end-on as an ellipse)
  const ant = { x: ex + rx * Math.cos(phi), y: cy - r * Math.sin(phi) };
  const yOf = (m: number) => 186 - (m / EMAX) * 170;
  const rungs: number[] = [];
  for (let n = 0; kkMass(n, R) <= EMAX && n < 60; n++) rungs.push(n);

  return (
    <Frame
      title={title}
      desc={`Zoom ×${mag}: the hose ${tube ? `is a tube of apparent radius ${fmt(r, 0)} pixels` : "looks like a thin line"}. Circle radius R = ${fmt(R)}; Kaluza–Klein masses are multiples of 1/R = ${fmt(1 / R)}; ${vis} modes lie below E = ${fmt(E, 1)}.`}
      controls={
        <>
          <Slider
            label="zoom"
            value={z}
            min={0}
            max={1}
            step={0.01}
            onChange={(v) => {
              setZ(v);
              const rr = Math.min(70, R * 60 * 10 ** (2.4 * (v - 1)));
              if ((rr >= 1.5) !== tube) announce(rr >= 1.5 ? "Zoomed in: the line is really a tube." : "Zoomed out: the tube looks like a line.");
            }}
            format={() => `×${mag}`}
          />
          <Slider label="radius R" value={R} min={0.1} max={2} step={0.05} onChange={(v) => (setR(v), announce(`R = ${fmt(v)}; ${visibleModes(v, E)} modes visible.`))} format={(v) => fmt(v)} color="var(--accent)" />
          {ladder && <Slider label="energy E" value={E} min={0.5} max={10} step={0.5} onChange={(v) => (setE(v), announce(`E = ${fmt(v, 1)}; ${visibleModes(R, v)} modes visible.`))} format={(v) => fmt(v, 1)} color="var(--link-3)" />}
          {!reduced && <PlayButton playing={playing} onToggle={() => setPlaying((p) => !p)} />}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox={`0 0 ${W} 160`} className="w-full" role="img" aria-label={tube ? "Close-up: a tube with a circle at every point; Dot walks around it" : "Far away: the hose looks like a line"}>
        {tube ? (
          <>
            <rect x={ex} y={cy - r} width={W - ex - 10} height={2 * r} fill="var(--accent)" fillOpacity={0.08} />
            {/* rings along the tube show the hidden circle at every point */}
            {r > 4 &&
              Array.from({ length: Math.max(0, Math.floor((W - ex - 20) / Math.max(10, r * 1.2))) }, (_, k) => {
                const x = ex + (k + 1) * Math.max(10, r * 1.2);
                return <path key={k} d={`M ${x} ${cy - r} A ${rx} ${r} 0 0 1 ${x} ${cy + r}`} fill="none" stroke="var(--line)" strokeWidth={1} />;
              })}
            <line x1={ex} y1={cy - r} x2={W - 10} y2={cy - r} stroke="var(--ink)" strokeWidth={2} />
            <line x1={ex} y1={cy + r} x2={W - 10} y2={cy + r} stroke="var(--ink)" strokeWidth={2} />
            <ellipse cx={ex} cy={cy} rx={rx} ry={r} fill="var(--surface)" stroke="var(--accent)" strokeWidth={L.R.on ? 4 : 2.5} {...L.R.props} />
            {r > 8 && (
              <>
                <line x1={ex} y1={cy} x2={ex} y2={cy - r} stroke="var(--accent)" strokeWidth={1.5} strokeDasharray="3 2" />
                <text x={ex + 5} y={cy - r / 2} fontSize={13} fill="var(--accent)">
                  R
                </text>
                <circle cx={ant.x} cy={ant.y} r={Math.min(7, 2 + r / 10)} fill="var(--accent)" />
                <text x={ex + rx + 10} y={cy - r - 8} fontSize={13} fill="var(--muted)">
                  Dot can walk around the circle
                </text>
              </>
            )}
          </>
        ) : (
          <>
            <line x1={ex} y1={cy} x2={W - 10} y2={cy} stroke="var(--ink)" strokeWidth={2} />
            <circle cx={ex + ((phi / (2 * Math.PI)) * (W - ex - 20))} cy={cy} r={4} fill="var(--accent)" />
            <text x={ex} y={cy - 14} fontSize={13} fill="var(--muted)">
              looks like a line: Dot can only go left or right
            </text>
          </>
        )}
        <text x={10} y={154} fontSize={13} fill="var(--muted)" className="font-mono">
          zoom ×{mag} · R = {fmt(R)}
        </text>
      </svg>
      {ladder && (
        <div className="mt-2 grid items-center gap-3 sm:grid-cols-[3fr_2fr]">
          <svg viewBox="0 0 300 200" className="w-full" role="img" aria-label={`Kaluza–Klein ladder: rungs at multiples of ${fmt(1 / R)}; ${vis} modes below the energy line`}>
            <line x1={40} y1={16} x2={40} y2={186} stroke="var(--line)" />
            <text x={6} y={14} fontSize={11} fill="var(--muted)">
              mass
            </text>
            {rungs.map((n) => {
              const m = kkMass(n, R);
              const below = m <= E;
              return (
                <g key={n} {...L.n.props}>
                  <line x1={60} y1={yOf(m)} x2={200} y2={yOf(m)} stroke={below ? "var(--link-1)" : "var(--muted)"} strokeOpacity={below ? 1 : 0.5} strokeWidth={L.n.on ? 4 : 2.5} />
                  {rungs.length < 22 && (
                    <text x={206} y={yOf(m) + 4} fontSize={11} fill={below ? "var(--link-1)" : "var(--muted)"}>
                      n = ±{n}
                    </text>
                  )}
                </g>
              );
            })}
            {rungs.length > 1 && (
              <g {...L.sp.props}>
                <line x1={50} y1={yOf(0)} x2={50} y2={yOf(kkMass(1, R))} stroke="var(--link-2)" strokeWidth={L.sp.on ? 4 : 2} />
                <text x={4} y={(yOf(0) + yOf(kkMass(1, R))) / 2 + 4} fontSize={11} fill="var(--link-2)">
                  1/R
                </text>
              </g>
            )}
            <g {...L.E.props}>
              <line x1={40} y1={yOf(E)} x2={290} y2={yOf(E)} stroke="var(--link-3)" strokeWidth={L.E.on ? 3 : 1.5} strokeDasharray="5 3" />
              <text x={250} y={yOf(E) - 4} fontSize={11} fill="var(--link-3)">
                E
              </text>
            </g>
          </svg>
          <div className="space-y-1 text-sm">
            <p>
              rung spacing <span style={{ color: "var(--link-2)" }}>1/R = {fmt(1 / R)}</span>
            </p>
            <p>
              modes below <span style={{ color: "var(--link-3)" }}>E</span>: <strong className="font-mono">{vis}</strong>
            </p>
            <p className="text-muted" aria-live="polite">
              {vis === 1 ? "Only n = 0 is light: the circle is invisible to this experiment." : "Some circle-modes are light enough to see: the extra dimension shows up as heavy copies."}
            </p>
          </div>
        </div>
      )}
    </Frame>
  );
}

export const demo: GardenHoseProps = { R: 0.6, zoom: 0.8 };
