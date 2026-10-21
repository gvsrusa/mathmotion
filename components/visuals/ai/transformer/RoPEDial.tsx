"use client";
// @visual view
// @height 980
// Positions for a transformer: sinusoid bands (Vaswani et al. 2017) read like a clock with many
// hands, and rotary embeddings (Su et al. 2021) that turn q and k by their positions so the score
// only sees the gap m − n. Maths: lib/ml/transformer.ts (sinusoidal, ropeRotate, ropeScore).
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { Choice } from "../../fourier/kit";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { useThemeRGB } from "../../chaos/fractalCanvas";
import { dotv, pairFreq, ropeRotate, ropeScore, sinusoidal, wavelength } from "@/lib/ml/transformer";
import { Arrow, PlaneGrid, useInView } from "./kit";

export type RoPEDialProps = {
  /** Which panels: "all" (default), "bands" (sinusoids + clock hands), "rope" (rotation + gap). */
  view?: "all" | "bands" | "rope";
  /** Starting position for the bands / clock (default 5). */
  pos?: number;
  /** RoPE query and key positions m, n (defaults 7 and 4). */
  m?: number;
  n?: number;
  /** "rope" (rotate q and k, default) or "add" (add sinusoids to the vectors, 2017 style). */
  method?: "rope" | "add";
  title?: string;
  /**
   * on: "pos" (band position), "gap" (m − n), "score" (q·k score at m, n, 2 dp), "m", "n",
   * "method" (1 = rope, 0 = add).
   */
  task?: TaskSpec & { on?: "pos" | "gap" | "score" | "m" | "n" | "method" };
};

const D = 32, P = 64;
const HANDS = [0, 2, 4, 7];
const Dq = 8;
const QV = [1.2, 0.4, 0.9, -0.5, 0.6, 0.8, -0.3, 1.0];
const KV = [0.9, 0.9, 0.2, -0.8, 1.0, 0.1, 0.5, 0.7];

/**
 * RoPEDial — three panels. Bands: the 32-number sinusoidal code of positions 0–63 (rows = number,
 * columns = position; orange +, blue −); the chosen column is the position's barcode. Clock hands:
 * four pairs drawn as hands turning pos·ωᵢ — the fast hand changes every step, slow hands give the
 * rough place (wavelengths printed). RoPE: one 2-D pair of a query (blue) at position m and a key
 * (green) at n, each rotated by its position; drag m and n, or "shift both", and the score q·k stays
 * the same while m − n is fixed. Switch to "add" (vectors + sinusoids) to see the score drift with
 * absolute position. A curve shows the score against the gap m − n.
 * Links: "pos" (4 pink: position / rotation), "q" (1 blue), "k" (2 green), "score" (5 accent),
 * "freq" (3 yellow: clock hands / frequencies).
 */
export function RoPEDial({ view = "all", pos: p0 = 5, m: m0 = 7, n: n0 = 4, method: me0 = "rope", title, task }: RoPEDialProps) {
  const announce = useAnnounce();
  const [box, inView] = useInView<HTMLDivElement>();
  const [pos, setPos] = useState(p0);
  const [playing, setPlaying] = useState(false);
  const [m, setM] = useState(m0);
  const [n, setN] = useState(n0);
  const [method, setMethod] = useState(me0);
  const [pair, setPair] = useState(0);
  const acc = useRef(0);
  const lp = useLink("pos"), lq = useLink("q"), lk = useLink("k"), ls = useLink("score"), lf = useLink("freq");

  useRaf(playing && inView, (dt) => {
    acc.current += dt * 3;
    if (acc.current >= 1) {
      acc.current = 0;
      setPos((p) => (p + 1) % P);
    }
  });

  const score = (mm: number, nn: number) => {
    if (method === "rope") return ropeScore(QV, KV, mm, nn) / Math.sqrt(Dq);
    const a = sinusoidal(mm, Dq), b = sinusoidal(nn, Dq);
    return dotv(QV.map((v, i) => v + a[i]), KV.map((v, i) => v + b[i])) / Math.sqrt(Dq);
  };
  const s = score(m, n);
  const value = { pos, gap: m - n, score: Math.round(s * 100) / 100, m, n, method: method === "rope" ? 1 : 0 }[task?.on ?? "gap"];
  const done = useTask(task, value);

  const shift = (k: number) => {
    const mm = Math.max(0, Math.min(P - 1, m + k)), nn = Math.max(0, Math.min(P - 1, n + k));
    if (mm - nn !== m - n) return;
    setM(mm);
    setN(nn);
    announce(`Both moved by ${k}. Gap still ${mm - nn}. Score ${fmt(score(mm, nn), 2)}.`);
  };

  const showBands = view !== "rope", showRope = view !== "bands";
  return (
    <Frame
      title={title ?? (view === "bands" ? "A clock with many hands" : view === "rope" ? "Rotate by position: only the gap matters" : "Where am I? Sinusoids and rotations")}
      desc={`Position ${pos}. Query at ${m}, key at ${n}, gap ${m - n}, ${method === "rope" ? "rotary" : "added sinusoid"} score ${fmt(s, 2)}.`}
      controls={
        <>
          {showBands && (
            <>
              <PlayButton playing={playing} onToggle={() => setPlaying(!playing)} />
              <span className="contents" {...lp.props}>
                <Slider label="position" value={pos} min={0} max={P - 1} onChange={setPos} color="var(--link-4)" />
              </span>
            </>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div ref={box}>
        {showBands && (
          <div className="flex flex-wrap items-start gap-4">
            <Bands pos={pos} onPick={setPos} lp={lp} />
            <div className="min-w-0 flex-1 basis-60" {...lf.props}>
              <p className="mb-1 text-sm">
                <span style={{ color: "var(--link-3)" }}>Clock hands</span>: each pair of numbers is a hand turning at its own speed.
              </p>
              <div className="grid grid-cols-4 gap-1">
                {HANDS.map((i) => (
                  <Dial key={i} angle={pos * pairFreq(i, D)} label={`pair ${i}`} sub={`turn every ${fmt(wavelength(i, D), wavelength(i, D) < 10 ? 1 : 0)}`} hi={lf.on} />
                ))}
              </div>
              <p className="mt-1 font-mono text-xs text-muted">position {pos} · barcode = the orange/blue column</p>
            </div>
          </div>
        )}
        {showRope && (
          <div className={`flex flex-wrap items-start gap-4 ${showBands ? "mt-4 border-t border-line pt-3" : ""}`}>
            <div className="w-full max-w-[300px] flex-none">
              <RotPlane m={m} n={n} pair={pair} method={method} lq={lq} lk={lk} />
              <div className="mt-1 flex flex-wrap gap-1">
                <Choice label="method" value={method} options={[{ id: "rope", label: "rotate (RoPE)" }, { id: "add", label: "add (2017)" }]} onChange={(v) => { setMethod(v); announce(v === "rope" ? "Rotary: score depends only on the gap." : "Added sinusoids: score depends on where you are."); }} />
                <Choice label="pair" value={String(pair)} options={[{ id: "0", label: "fast" }, { id: "1", label: "slow" }]} onChange={(v) => setPair(Number(v))} />
              </div>
            </div>
            <div className="min-w-0 flex-1 basis-64">
              <Slider label="query at m" value={m} min={0} max={P - 1} onChange={setM} color="var(--link-1)" />
              <Slider label="key at n" value={n} min={0} max={P - 1} onChange={setN} color="var(--link-2)" />
              <div className="mt-1 flex flex-wrap items-center gap-2">
                <Button onClick={() => shift(-5)}>shift both −5</Button>
                <Button onClick={() => shift(5)}>shift both +5</Button>
              </div>
              <p className="mt-2 font-mono text-sm" {...ls.props}>
                gap m − n = {m - n} · <span style={{ color: "var(--accent)", fontWeight: ls.on ? 700 : 400 }}>score = {fmt(s, 3)}</span>
              </p>
              <GapCurve m={m} n={n} score={score} method={method} />
            </div>
          </div>
        )}
      </div>
    </Frame>
  );
}

function Bands({ pos, onPick, lp }: { pos: number; onPick: (p: number) => void; lp: ReturnType<typeof useLink> }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const th = useThemeRGB();
  const cols = useMemo(() => Array.from({ length: P }, (_, p) => sinusoidal(p, D)), []);
  useEffect(() => {
    const cv = ref.current;
    if (!cv) return;
    const cw = 5, ch = 5;
    cv.width = P * cw;
    cv.height = D * ch;
    const g = cv.getContext("2d")!;
    const s = th["--surface"], a = th["--accent"], b = th["--link-1"];
    for (let p = 0; p < P; p++)
      for (let i = 0; i < D; i++) {
        const v = cols[p][i], c = v >= 0 ? a : b, t = Math.abs(v);
        g.fillStyle = `rgb(${s.map((x, j) => Math.round(x + (c[j] - x) * t)).join(",")})`;
        g.fillRect(p * cw, i * ch, cw, ch);
      }
    g.strokeStyle = `rgb(${th["--link-4"].join(",")})`;
    g.lineWidth = lp.on ? 2.5 : 1.5;
    g.strokeRect(pos * cw + 0.5, 0.5, cw - 1, D * ch - 1);
  }, [cols, pos, th, lp.on]);
  return (
    <div className="w-full max-w-[340px] flex-none">
      <p className="mb-1 font-mono text-xs text-muted">rows: number 0…31 (fast → slow) · columns: position 0…63</p>
      <canvas
        ref={ref}
        role="slider"
        tabIndex={0}
        aria-label="Sinusoid bands; left and right arrows pick the position"
        aria-valuemin={0}
        aria-valuemax={P - 1}
        aria-valuenow={pos}
        className="w-full cursor-pointer rounded"
        style={{ imageRendering: "pixelated", aspectRatio: `${P} / ${D}`, touchAction: "manipulation" }}
        onPointerDown={(e) => {
          const r = e.currentTarget.getBoundingClientRect();
          onPick(Math.max(0, Math.min(P - 1, Math.floor(((e.clientX - r.left) / r.width) * P))));
        }}
        onKeyDown={(e) => {
          const d = { ArrowLeft: -1, ArrowRight: 1, ArrowDown: -1, ArrowUp: 1 }[e.key];
          if (d === undefined) return;
          e.preventDefault();
          onPick(Math.max(0, Math.min(P - 1, pos + d)));
        }}
        {...lp.props}
      />
    </div>
  );
}

function Dial({ angle, label, sub, hi }: { angle: number; label: string; sub: string; hi: boolean }) {
  const r = 26, c = 32;
  return (
    <figure className="flex flex-col items-center text-center">
      <svg viewBox="0 0 64 64" className="w-full max-w-[72px]" aria-hidden>
        <circle cx={c} cy={c} r={r} fill="none" stroke="var(--line)" strokeWidth={1.5} />
        {[0, 1, 2, 3].map((t) => (
          <line key={t} x1={c + r * Math.cos((t * Math.PI) / 2)} y1={c - r * Math.sin((t * Math.PI) / 2)} x2={c + (r - 4) * Math.cos((t * Math.PI) / 2)} y2={c - (r - 4) * Math.sin((t * Math.PI) / 2)} stroke="var(--muted)" />
        ))}
        <line x1={c} y1={c} x2={c + (r - 3) * Math.cos(angle)} y2={c - (r - 3) * Math.sin(angle)} stroke="var(--link-3)" strokeWidth={hi ? 4 : 3} strokeLinecap="round" />
        <circle cx={c} cy={c} r={2.5} fill="var(--link-3)" />
      </svg>
      <figcaption className="font-mono text-[10px] leading-tight text-muted">
        {label}
        <br />
        {sub}
      </figcaption>
    </figure>
  );
}

function RotPlane({ m, n, pair, method, lq, lk }: { m: number; n: number; pair: number; method: "rope" | "add"; lq: ReturnType<typeof useLink>; lk: ReturnType<typeof useLink> }) {
  const S = 260;
  const two = (v: number[]) => [v[2 * pair], v[2 * pair + 1]];
  const q0 = two(QV), k0 = two(KV);
  const q = method === "rope" ? two(ropeRotate(QV, m)) : two(QV.map((v, i) => v + sinusoidal(m, Dq)[i]));
  const k = method === "rope" ? two(ropeRotate(KV, n)) : two(KV.map((v, i) => v + sinusoidal(n, Dq)[i]));
  const aq = Math.atan2(q[1], q[0]), ak = Math.atan2(k[1], k[0]);
  let diff = ((aq - ak) * 180) / Math.PI;
  diff = ((diff % 360) + 540) % 360 - 180;
  const rr = 30, c = S / 2;
  const arc = `M${c + rr * Math.cos(ak)},${c - rr * Math.sin(ak)} A${rr},${rr} 0 0 ${diff > 0 ? 0 : 1} ${c + rr * Math.cos(aq)},${c - rr * Math.sin(aq)}`;
  return (
    <svg viewBox={`0 0 ${S} ${S}`} className="w-full rounded-lg" role="img" aria-label={`One pair of numbers: the query and key arrows are ${Math.round(Math.abs(diff))} degrees apart`}>
      <PlaneGrid S={S} />
      <Arrow v={q0} S={S} color="var(--link-1)" width={1.2} dashed opacity={0.5} />
      <Arrow v={k0} S={S} color="var(--link-2)" width={1.2} dashed opacity={0.5} />
      <path d={arc} fill="none" stroke="var(--accent)" strokeWidth={2} aria-hidden />
      <g {...lq.props}>
        <Arrow v={q} S={S} color="var(--link-1)" width={lq.on ? 4.4 : 3} />
      </g>
      <g {...lk.props}>
        <Arrow v={k} S={S} color="var(--link-2)" width={lk.on ? 4.4 : 3} />
      </g>
      <text x={6} y={16} fontSize={11} fill="var(--muted)" className="font-mono">
        {pair === 0 ? "fast pair" : "slow pair"} · dashed = before
      </text>
      <text x={6} y={S - 8} fontSize={12} fill="var(--accent)" className="font-mono">
        angle between: {Math.round(Math.abs(diff))}°
      </text>
    </svg>
  );
}

function GapCurve({ m, n, score, method }: { m: number; n: number; score: (a: number, b: number) => number; method: string }) {
  const W = 300, H = 110, pad = 18;
  // score against gap, with the key fixed at n (RoPE: the same curve whatever n is)
  const pts = Array.from({ length: P }, (_, mm) => ({ g: mm - n, s: score(mm, n) }));
  const ys = pts.map((p) => p.s);
  const lo = Math.min(...ys, -1), hi = Math.max(...ys, 1);
  const x = (g: number) => pad + ((g + P) / (2 * P)) * (W - pad - 4);
  const y = (v: number) => H - 14 - ((v - lo) / (hi - lo)) * (H - 24);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="mt-2 w-full" role="img" aria-label={`Score against gap for a key at ${n} (${method})`}>
      <line x1={pad} x2={W - 4} y1={y(0)} y2={y(0)} stroke="var(--line)" />
      <line x1={x(0)} x2={x(0)} y1={6} y2={H - 14} stroke="var(--line)" strokeDasharray="2 3" />
      <polyline points={pts.map((p) => `${x(p.g).toFixed(1)},${y(p.s).toFixed(1)}`).join(" ")} fill="none" stroke="var(--accent)" strokeWidth={1.6} />
      <circle cx={x(m - n)} cy={y(score(m, n))} r={4} fill="var(--accent)" />
      <text x={pad} y={H - 2} fontSize={10} fill="var(--muted)" className="font-mono">score against gap m − n (key at {n})</text>
    </svg>
  );
}

export const demo: RoPEDialProps = {};
