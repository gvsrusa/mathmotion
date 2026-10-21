"use client";
// Shared pieces for the L15 RL visuals (not a visual itself): Dot in several poses, a confetti burst, a small
// gridworld renderer with value heat and policy arrows, and a smoothing helper.
import type { MDP, Cell } from "@/lib/ml/rl";
export { LineChart, type Series } from "../training/parts";

export type Pose = "idle" | "cheer" | "sit" | "jump" | "spin" | "wave" | "oops" | "think";

/** Dot, the orange stick figure, centred at (0, 0) with the head at y ≈ −15·s. */
export function DotFigure({ pose = "idle", s = 1, on = false, color = "var(--accent)" }: { pose?: Pose; s?: number; on?: boolean; color?: string }) {
  const k = { stroke: color, strokeWidth: (on ? 4 : 3) / s, strokeLinecap: "round" as const, strokeLinejoin: "round" as const, fill: "none" };
  const limbs: Record<Pose, string> = {
    idle: "M0,-9V6M0,-4L-8,2M0,-4L8,2M0,6L-6,16M0,6L6,16",
    cheer: "M0,-9V6M0,-4L-9,-14M0,-4L9,-14M0,6L-7,16M0,6L7,16",
    sit: "M0,-3V9M0,1L-8,6M0,1L8,6M0,9L9,9L9,17M0,9L-9,9L-9,17",
    jump: "M0,-9V6M0,-4L-9,-10M0,-4L9,-10M0,6L-8,11L-5,16M0,6L8,11L5,16",
    spin: "M0,-9V6M0,-4L-11,-4M0,-4L11,-4M0,6L-6,16M0,6L6,16",
    wave: "M0,-9V6M0,-4L-8,2M0,-4L8,-8L12,-16M0,6L-6,16M0,6L6,16",
    oops: "M0,-9V6M0,-4L-10,-1M0,-4L10,-1M0,6L-9,14M0,6L5,16",
    think: "M0,-9V6M0,-4L-8,2M0,-4L5,-2L3,-11M0,6L-6,16M0,6L6,16",
  };
  const headY = pose === "sit" ? -9 : -15;
  return (
    <g transform={`scale(${s})`}>
      <circle cx={0} cy={headY} r={6} fill={color} />
      <path d={limbs[pose]} {...k} />
    </g>
  );
}

const CONFETTI_COLORS = ["var(--accent)", "var(--link-2)", "var(--link-3)", "var(--link-4)", "var(--link-1)"];
/**
 * Confetti burst at (x, y). Re-keys on `burst` so each new number fires again. `n` pieces fly out and fall.
 * Renders nothing when `reduced` (the caller shows a static badge instead).
 */
export function Confetti({ burst, x, y, n = 18, spread = 70, reduced }: { burst: number; x: number; y: number; n?: number; spread?: number; reduced: boolean }) {
  if (reduced || burst <= 0) return null;
  return (
    <g key={burst} transform={`translate(${x} ${y})`} aria-hidden pointerEvents="none">
      <style>{`@keyframes rlConfetti{0%{transform:translate(0,0) rotate(0);opacity:1}70%{opacity:1}100%{transform:translate(var(--dx),var(--dy)) rotate(var(--rot));opacity:0}}`}</style>
      {Array.from({ length: n }, (_, i) => {
        // deterministic pseudo-random spread per piece and burst
        const h = Math.sin((i + 1) * 12.9898 + burst * 78.233) * 43758.5453;
        const u = h - Math.floor(h);
        const ang = (i / n) * Math.PI * 2 + u;
        const r = spread * (0.5 + 0.5 * u);
        const style = {
          "--dx": `${(Math.cos(ang) * r).toFixed(1)}px`,
          "--dy": `${(Math.sin(ang) * r * 0.7 + 30).toFixed(1)}px`,
          "--rot": `${Math.round(u * 540)}deg`,
          animation: `rlConfetti ${800 + Math.round(u * 500)}ms cubic-bezier(.2,.7,.4,1) forwards`,
          transformBox: "fill-box",
        } as React.CSSProperties;
        return i % 3 === 0 ? (
          <circle key={i} r={3} fill={CONFETTI_COLORS[i % 5]} style={style} />
        ) : (
          <rect key={i} x={-2.5} y={-4} width={5} height={8} rx={1} fill={CONFETTI_COLORS[i % 5]} style={style} />
        );
      })}
    </g>
  );
}

export function starPath(cx: number, cy: number, R: number, r: number) {
  return (
    Array.from({ length: 10 }, (_, i) => {
      const a = -Math.PI / 2 + (i * Math.PI) / 5;
      const q = i % 2 ? r : R;
      return `${i ? "L" : "M"}${(cx + q * Math.cos(a)).toFixed(1)},${(cy + q * Math.sin(a)).toFixed(1)}`;
    }).join("") + "Z"
  );
}

/** Glyph for one cell of size C at (x, y). */
export function CellArt({ cell, x, y, C }: { cell: Cell; x: number; y: number; C: number }) {
  const cx = x + C / 2;
  const cy = y + C / 2;
  const k = C / 60;
  switch (cell) {
    case "#":
      return <rect x={x + 1} y={y + 1} width={C - 2} height={C - 2} rx={5 * k} fill="var(--muted)" fillOpacity={0.55} />;
    case "G":
      return <path d={starPath(cx, cy, 17 * k, 7.5 * k)} fill="var(--link-2)" />;
    case "X":
      return (
        <g>
          <circle cx={cx} cy={cy} r={16 * k} fill="var(--link-4)" />
          <path d={`M${cx - 6 * k},${cy - 6 * k}L${cx + 6 * k},${cy + 6 * k}M${cx + 6 * k},${cy - 6 * k}L${cx - 6 * k},${cy + 6 * k}`} stroke="var(--surface)" strokeWidth={3.5 * k} strokeLinecap="round" />
        </g>
      );
    case "C":
      return (
        <g>
          <rect x={x + 1} y={y + 1} width={C - 2} height={C - 2} rx={5 * k} fill="var(--link-4)" fillOpacity={0.28} />
          <path d={`M${x + 0.2 * C},${y + C - 4}L${x + 0.45 * C},${y + 4}M${x + 0.55 * C},${y + C - 4}L${x + 0.8 * C},${y + 4}`} stroke="var(--link-4)" strokeWidth={2 * k} />
        </g>
      );
    case "*":
      return <circle cx={cx} cy={cy} r={8 * k} fill="var(--link-3)" />;
    case "S":
      return <circle cx={cx} cy={cy} r={19 * k} fill="none" stroke="var(--muted)" strokeWidth={1.5} strokeDasharray="4 4" />;
    default:
      return null;
  }
}

/** Policy arrow for action a (0 up, 1 right, 2 down, 3 left) centred at (x, y). */
export function PolicyArrow({ x, y, a, k = 1, strong = false, color = "var(--link-2)" }: { x: number; y: number; a: number; k?: number; strong?: boolean; color?: string }) {
  return (
    <path
      d="M0,-14L0,10M-6,-7L0,-14L6,-7"
      transform={`translate(${x} ${y}) rotate(${a * 90}) scale(${k})`}
      fill="none"
      stroke={color}
      strokeWidth={(strong ? 3.4 : 2.2) / k}
      strokeOpacity={strong ? 1 : 0.6}
      strokeLinecap="round"
      strokeLinejoin="round"
    />
  );
}

/**
 * Grid background: floor tiles, value heat (orange good / blue bad, scaled by maxAbs) and glyphs.
 * `heatProps` (from useLink) is spread on each heat tile.
 */
export function GridTiles({ m, C, V, maxAbs, heatProps, heatOn, onCell }: { m: MDP; C: number; V?: ArrayLike<number> | null; maxAbs?: number; heatProps?: object; heatOn?: boolean; onCell?: (i: number) => void }) {
  const mx = maxAbs ?? Math.max(1e-9, ...Array.from(V ?? [0], Math.abs));
  return (
    <g>
      {m.cells.map((cell, i) => {
        const x = (i % m.cols) * C;
        const y = Math.floor(i / m.cols) * C;
        const v = V ? V[i] : 0;
        return (
          <g key={i} onClick={onCell ? () => onCell(i) : undefined} className={onCell ? "cursor-pointer" : undefined}>
            <rect x={x + 1} y={y + 1} width={C - 2} height={C - 2} rx={5 * (C / 60)} fill="var(--surface-2)" />
            {V && v !== 0 && cell !== "#" && cell !== "G" && cell !== "X" && (
              <rect {...heatProps} x={x + 1} y={y + 1} width={C - 2} height={C - 2} rx={5 * (C / 60)} fill={v > 0 ? "var(--accent)" : "var(--link-1)"} fillOpacity={Math.min(0.85, (Math.abs(v) / mx) * (heatOn ? 0.95 : 0.65))} />
            )}
            <CellArt cell={cell} x={x} y={y} C={C} />
          </g>
        );
      })}
    </g>
  );
}

/** Centre of cell i. */
export const cellXY = (m: { cols: number }, i: number, C: number): [number, number] => [(i % m.cols) * C + C / 2, Math.floor(i / m.cols) * C + C / 2];

/** Trailing moving average (window w) for noisy per-episode curves. */
export function smooth(xs: readonly number[], w = 10): number[] {
  const out: number[] = [];
  let s = 0;
  for (let i = 0; i < xs.length; i++) {
    s += xs[i];
    if (i >= w) s -= xs[i - w];
    out.push(s / Math.min(i + 1, w));
  }
  return out;
}
