"use client";
// @visual ssr
// @height 640
import { useMemo, useState } from "react";
import { Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { stringLevel, stringSpectrum } from "@/lib/math/strings";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type TDualityProps = {
  /** Circle radius R (0.25–4). */
  R?: number;
  /** Momentum number n (0–3) and winding number w (0–3) of the highlighted string. */
  n?: number;
  w?: number;
  title?: string;
  /** on: "R" (radius), "E" (M² of the chosen mode at R), "n", "w". */
  task?: TaskSpec & { on?: "R" | "E" | "n" | "w" };
};

const EMAX = 20;

/** A closed string on a circle of radius rp px: winds w times, carries n ripples; w = 0 → a little loop that travels. */
function stringPath(cx: number, cy: number, rp: number, n: number, w: number, t: number) {
  const pts: string[] = [];
  if (w === 0) {
    const a = -Math.PI / 2 + t * (n === 0 ? 0 : 0.6 * n);
    const px = cx + rp * Math.cos(a);
    const py = cy + rp * Math.sin(a);
    for (let k = 0; k <= 60; k++) {
      const th = (k / 60) * 2 * Math.PI;
      const rr = 7 + (n ? 1.5 * Math.sin(n * th + 3 * t) : 0);
      pts.push(`${(px + rr * Math.cos(th)).toFixed(1)},${(py + rr * Math.sin(th)).toFixed(1)}`);
    }
  } else {
    const N = 90 * w;
    for (let k = 0; k <= N; k++) {
      const th = (k / N) * 2 * Math.PI * w;
      const rr = rp + 6 + 4 * (th / (2 * Math.PI) - (w - 1) / 2) * (w > 1 ? 1 : 0) + (n ? 4 * Math.sin(n * th - 3 * t) : 0);
      pts.push(`${(cx + rr * Math.cos(th)).toFixed(1)},${(cy + rr * Math.sin(th)).toFixed(1)}`);
    }
  }
  return pts.join(" ");
}

/**
 * TDuality — a closed string on a circle can **move** round it (momentum n, energy n²/R²) or **wrap** round it
 * (winding w, energy w²R²). Left: radius R with (n, w). Right: radius 1/R with n and w swapped. The stacked
 * bars and the full spectrum (all |n|, |w| ≤ 2) match level for level: a big circle and a small circle give
 * the same physics. R = 1 is self-dual. Sliders: R (log scale), n, w.
 * Links: "n" (slot 1, momentum part), "w" (slot 2, winding part), "R" (slot 5, the circles), "E" (slot 3, total M²).
 */
export function TDuality({ R: R0 = 2, n: n0 = 1, w: w0 = 1, title = "T-duality: R and 1/R", task }: TDualityProps) {
  const [u, setU] = useState(Math.log2(R0));
  const [n, setN] = useState(n0);
  const [w, setW] = useState(w0);
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(false);
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const L = { n: useLink("n"), w: useLink("w"), R: useLink("R"), E: useLink("E") };
  useRaf(playing, (dt) => setT((x) => x + dt));
  const R = 2 ** u;
  const E = stringLevel(n, w, R);
  const value = task?.on === "R" ? R : task?.on === "n" ? n : task?.on === "w" ? w : E;
  const done = useTask(task, value);
  const levels = useMemo(() => {
    const at = (r: number) => {
      const m = new Map<string, number>();
      for (const l of stringSpectrum(r, 2)) if (l.E <= EMAX) m.set(l.E.toFixed(6), (m.get(l.E.toFixed(6)) ?? 0) + 1);
      return [...m].map(([e, k]) => ({ E: Number(e), k }));
    };
    return { a: at(R), b: at(1 / R) };
  }, [R]);
  const same = levels.a.length === levels.b.length && levels.a.every((l, i) => Math.abs(l.E - levels.b[i].E) < 1e-6 && l.k === levels.b[i].k);
  const px = (r: number) => 10 + 28 * Math.min(2, Math.max(0.25, Math.sqrt(r)));
  const yOf = (e: number) => 190 - (Math.min(e, EMAX) / EMAX) * 175;
  const mom = (n * n) / (R * R);
  const wind = w * w * R * R;

  const panel = (cx: number, r: number, nn: number, ww: number, label: string) => (
    <g>
      <circle cx={cx} cy={100} r={px(r)} fill="none" stroke="var(--accent)" strokeWidth={L.R.on ? 3.5 : 2} strokeDasharray="4 3" {...L.R.props} />
      <polyline points={stringPath(cx, 100, px(r), nn, ww, reduced ? 0 : t)} fill="none" stroke="var(--ink)" strokeWidth={2.2} strokeLinejoin="round" />
      <text x={cx} y={186} textAnchor="middle" fontSize={15} fill="var(--accent)">
        {label}
      </text>
      <text x={cx} y={207} textAnchor="middle" fontSize={14} fill="var(--muted)">
        <tspan fill="var(--link-1)">n = {nn}</tspan> · <tspan fill="var(--link-2)">w = {ww}</tspan>
      </text>
    </g>
  );
  const bar = (x: number, blue: number, green: number) => {
    const y0 = yOf(0);
    const y1 = yOf(blue);
    const y2 = yOf(blue + green);
    return (
      <g>
        <rect x={x} y={y1} width={26} height={Math.max(0, y0 - y1)} fill="var(--link-1)" fillOpacity={L.n.on ? 1 : 0.8} {...L.n.props} />
        <rect x={x} y={y2} width={26} height={Math.max(0, y1 - y2)} fill="var(--link-2)" fillOpacity={L.w.on ? 1 : 0.8} {...L.w.props} />
      </g>
    );
  };

  return (
    <Frame
      title={title}
      desc={`R = ${fmt(R)}, string with momentum ${n} and winding ${w}: M² = ${fmt(mom)} + ${fmt(wind)} = ${fmt(E)}. On the circle of radius 1/R = ${fmt(1 / R)} with momentum ${w} and winding ${n}, M² is the same. ${same ? "The spectra match." : ""}`}
      controls={
        <>
          <Slider label="radius R" value={u} min={-2} max={2} step={0.05} onChange={(v) => (setU(v), announce(`R = ${fmt(2 ** v)}, dual radius ${fmt(2 ** -v)}.`))} format={(v) => fmt(2 ** v)} color="var(--accent)" />
          <Slider label="momentum n" value={n} min={0} max={3} onChange={(v) => (setN(v), announce(`n = ${v}: M² = ${fmt(stringLevel(v, w, R))}.`))} color="var(--link-1)" />
          <Slider label="winding w" value={w} min={0} max={3} onChange={(v) => (setW(v), announce(`w = ${v}: M² = ${fmt(stringLevel(n, v, R))}.`))} color="var(--link-2)" />
          {!reduced && <PlayButton playing={playing} onToggle={() => setPlaying((p) => !p)} />}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox="0 0 400 215" className="w-full" role="img" aria-label={`Two circles: radius ${fmt(R)} with n = ${n}, w = ${w}; radius ${fmt(1 / R)} with n = ${w}, w = ${n}`}>
        {panel(100, R, n, w, `radius R = ${fmt(R)}`)}
        <text x={200} y={104} textAnchor="middle" fontSize={18} fill="var(--muted)">
          ⇄
        </text>
        {panel(300, 1 / R, w, n, `radius 1/R = ${fmt(1 / R)}`)}
      </svg>
      <div className="mt-2 grid items-center gap-3 sm:grid-cols-[3fr_2fr]">
        <svg viewBox="0 0 300 200" className="w-full" role="img" aria-label={`Spectra up to M² = ${EMAX}: ${levels.a.length} levels at R and ${levels.b.length} at 1/R, ${same ? "identical" : "different"}`}>
          <line x1={30} y1={15} x2={30} y2={190} stroke="var(--line)" />
          <text x={2} y={12} fontSize={10} fill="var(--muted)">
            M²
          </text>
          {bar(44, mom, wind)}
          {bar(82, wind, mom)}
          <text x={57} y={199} fontSize={9} textAnchor="middle" fill="var(--muted)">
            R
          </text>
          <text x={95} y={199} fontSize={9} textAnchor="middle" fill="var(--muted)">
            1/R
          </text>
          {E <= EMAX && <line x1={40} x2={112} y1={yOf(E)} y2={yOf(E)} stroke="var(--link-3)" strokeWidth={L.E.on ? 3 : 1.5} {...L.E.props} />}
          {(["a", "b"] as const).map((k, c) =>
            levels[k].map((l) => (
              <g key={`${k}${l.E}`}>
                <line x1={140 + c * 80} x2={200 + c * 80} y1={yOf(l.E)} y2={yOf(l.E)} stroke={Math.abs(l.E - E) < 1e-6 ? "var(--link-3)" : "var(--ink)"} strokeWidth={Math.abs(l.E - E) < 1e-6 ? 3 : 1.5} />
              </g>
            )),
          )}
          <text x={170} y={199} fontSize={9} textAnchor="middle" fill="var(--muted)">
            all levels, R
          </text>
          <text x={250} y={199} fontSize={9} textAnchor="middle" fill="var(--muted)">
            all levels, 1/R
          </text>
        </svg>
        <div className="space-y-1 text-sm">
          <p>
            <span style={{ color: "var(--link-1)" }}>n²/R² = {fmt(mom)}</span> + <span style={{ color: "var(--link-2)" }}>w²R² = {fmt(wind)}</span>
          </p>
          <p>
            <span style={{ color: "var(--link-3)" }}>M² = {fmt(E)}</span> on both sides
          </p>
          <p className={same ? "text-ok" : "text-bad"} aria-live="polite">
            {same ? "✓ every level matches" : "levels differ"}
            {Math.abs(R - 1) < 0.03 ? " · R = 1 is self-dual" : ""}
          </p>
        </div>
      </div>
    </Frame>
  );
}

export const demo: TDualityProps = { R: 2, n: 1, w: 1 };
