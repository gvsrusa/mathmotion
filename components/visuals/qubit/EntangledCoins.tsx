"use client";
// @visual view
// @height 760
import { useRef, useState } from "react";
import { Button, Frame, Slider, fmt, useRaf } from "../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { chsh, classicalE, sampleShots, type Shot } from "@/lib/math/qubit";
import { mulberry32 } from "@/lib/math/probability";

const C = (n: number) => `var(--link-${n})`;
const D = Math.PI / 180;
type Model = "quantum" | "classical";
const Eq = (a: number, b: number) => Math.cos(a - b); // = quantumE, closed form

export type EntangledCoinsProps = {
  /** Start with the quantum Bell pair or the classical hidden-coin model (default "quantum"). */
  model?: Model;
  /** Show the full CHSH game with two settings per side (default true). false = one setting each. */
  chsh?: boolean;
  /** Initial settings in degrees on the Bloch circle: [a, a′, b, b′] (default the optimal 0, 90, 45, −45). */
  angles?: [number, number, number, number];
  title?: string;
  /**
   * on: "S" (exact |CHSH score| of the current model and angles, default), "Sseen" (score from the
   * flipped pairs), "E" (exact correlation of settings a, b), "same" (exact P(coins agree) for a, b),
   * "pairs" (number of pairs flipped).
   */
  task?: TaskSpec & { on?: "S" | "Sseen" | "E" | "same" | "pairs" };
};

type Tally = { n: number; sum: number }[];
const empty = (): Tally => [0, 1, 2, 3].map(() => ({ n: 0, sum: 0 }));

/**
 * Two "linked coins" from one source. Each side picks a measurement setting (an angle on the Bloch
 * circle) and the coin lands +1 or −1. Quantum (Bell state |Φ+⟩): the coins agree with probability
 * cos²(Δ/2), so E = cos Δ. Classical hidden-coin model: each pair carries a hidden arrow λ and each
 * coin shows +1 when its setting is within 90° of λ, giving E = 1 − 2|Δ|/π. With `chsh` the game uses
 * two settings per side and scores S = E(a,b) + E(a,b′) + E(a′,b) − E(a′,b′): no hidden-coin model
 * can beat 2; the Bell pair reaches 2√2 ≈ 2.83 at 0°, 90°, 45°, −45°. The plot shows E against the
 * angle difference for both models. Flip 1 / 100 pairs to see the statistics build up.
 * Links: a (1, Alice's setting), b (2, Bob's setting), E (4, correlation curve), S (5, score),
 * limit (3, the classical bound 2).
 */
export function EntangledCoins({ model: m0 = "quantum", chsh: game = true, angles = game ? [0, 90, 45, -45] : [0, 90, 0, -45], title, task }: EntangledCoinsProps) {
  const [model, setModel] = useState<Model>(m0);
  const [ang, setAng] = useState(angles);
  const [tally, setTally] = useState<Tally>(empty);
  const [last, setLast] = useState<{ shot: Shot; combo: number } | null>(null);
  const [flip, setFlip] = useState(1);
  const seed = useRef(11);
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const L = { a: useLink("a"), b: useLink("b"), E: useLink("E"), S: useLink("S"), limit: useLink("limit") };

  const [a, a2, b, b2] = ang.map((x) => x * D);
  const E = model === "quantum" ? Eq : classicalE;
  const S = chsh(E, a, a2, b, b2);
  const combos: [number, number][] = game ? [[a, b], [a, b2], [a2, b], [a2, b2]] : [[a, b]];
  const names = game ? ["a, b", "a, b′", "a′, b", "a′, b′"] : ["a, b"];
  const seenE = tally.map((t) => (t.n ? t.sum / t.n : NaN));
  const nPairs = tally.reduce((s, t) => s + t.n, 0);
  const Sseen = game && tally.every((t) => t.n > 0) ? seenE[0] + seenE[1] + seenE[2] - seenE[3] : NaN;
  const same = (1 + E(a, b)) / 2;
  const on = task?.on ?? "S";
  const value = on === "Sseen" ? Math.abs(Sseen) : on === "E" ? E(a, b) : on === "same" ? same : on === "pairs" ? nPairs : Math.abs(S);
  const done = useTask(task, value);

  useRaf(flip < 1, (dt) => setFlip((f) => Math.min(1, f + dt / 0.45)));

  const reset = () => {
    setTally(empty());
    setLast(null);
  };
  const setAngle = (i: number, v: number) => {
    setAng((p) => p.map((x, j) => (j === i ? v : x)) as typeof p);
    reset();
  };
  const run = (n: number) => {
    const rnd = mulberry32(seed.current++ * 2654435761);
    const next = tally.map((t) => ({ ...t }));
    let lastShot: { shot: Shot; combo: number } | null = null;
    for (let k = 0; k < n; k++) {
      const combo = game ? Math.floor(rnd() * 4) : 0;
      const [x, y] = combos[combo];
      const shot = sampleShots(model, x, y, 1, Math.floor(rnd() * 2 ** 31))[0];
      next[combo].n++;
      next[combo].sum += shot.A * shot.B;
      lastShot = { shot, combo };
    }
    setTally(next);
    setLast(lastShot);
    setFlip(reduced ? 1 : 0);
    if (n === 1 && lastShot) announce(`Settings ${names[lastShot.combo]}: Alice ${lastShot.shot.A > 0 ? "+1" : "−1"}, Bob ${lastShot.shot.B > 0 ? "+1" : "−1"}. ${lastShot.shot.A === lastShot.shot.B ? "Same." : "Different."}`);
    else announce(`${nPairs + n} pairs flipped.`);
  };

  const shownCombo = last?.combo ?? 0;
  const aUsed = combos[shownCombo][0], bUsed = combos[shownCombo][1];
  const sq = Math.abs(Math.cos(flip * Math.PI * 3)); // flip squash

  return (
    <Frame
      title={title ?? (game ? "Linked coins: the CHSH game" : "Linked coins")}
      desc={`${model === "quantum" ? "Quantum Bell pair" : "Classical hidden-coin model"}. Settings a ${ang[0]}°, b ${ang[2]}°${game ? `, a′ ${ang[1]}°, b′ ${ang[3]}°. CHSH score ${fmt(Math.abs(S))}` : ""}. Correlation E(a,b) = ${fmt(E(a, b))}; coins agree ${Math.round(same * 100)}% of the time. ${nPairs} pairs flipped.`}
      controls={
        <>
          <div className="flex flex-wrap gap-2" role="group" aria-label="Model">
            <Button pressed={model === "quantum"} onClick={() => { setModel("quantum"); reset(); }}>Quantum pair</Button>
            <Button pressed={model === "classical"} onClick={() => { setModel("classical"); reset(); }}>Hidden coin</Button>
          </div>
          <div className="flex flex-wrap gap-2">
            <Button onClick={() => run(1)}>Flip 1 pair</Button>
            <Button onClick={() => run(100)}>Flip 100</Button>
            <Button onClick={reset}>Reset</Button>
          </div>
          <Slider label="a" value={ang[0]} min={-180} max={180} step={5} color={C(1)} format={(v) => `${v}°`} onChange={(v) => setAngle(0, v)} />
          <Slider label="b" value={ang[2]} min={-180} max={180} step={5} color={C(2)} format={(v) => `${v}°`} onChange={(v) => setAngle(2, v)} />
          {game && (
            <>
              <Slider label="a′" value={ang[1]} min={-180} max={180} step={5} color={C(1)} format={(v) => `${v}°`} onChange={(v) => setAngle(1, v)} />
              <Slider label="b′" value={ang[3]} min={-180} max={180} step={5} color={C(2)} format={(v) => `${v}°`} onChange={(v) => setAngle(3, v)} />
            </>
          )}
          <div className="w-full overflow-x-auto" tabIndex={0} aria-label="Correlation table">
            <table className="w-full font-mono text-sm tabular-nums">
              <thead className="text-muted">
                <tr>
                  <th className="text-left font-normal">settings</th>
                  <th className="text-right font-normal">exact E</th>
                  <th className="text-right font-normal">seen E</th>
                  <th className="text-right font-normal">pairs</th>
                </tr>
              </thead>
              <tbody>
                {combos.map(([x, y], i) => (
                  <tr key={i} className={last?.combo === i ? "text-accent" : ""}>
                    <td>{names[i]}{game && i === 3 ? " (−)" : ""}</td>
                    <td className="text-right" style={{ color: C(4) }}>{fmt(E(x, y))}</td>
                    <td className="text-right">{tally[i].n ? fmt(seenE[i]) : "—"}</td>
                    <td className="text-right">{tally[i].n}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {game ? (
            <ScoreBar S={Math.abs(S)} seen={Sseen} lim={L.limit} sl={L.S} />
          ) : (
            <p className="w-full font-mono text-sm">
              coins agree <span style={{ color: C(4) }}>{Math.round(same * 100)}%</span> of the time
              {tally[0].n ? <> · seen {Math.round(((tally[0].n + tally[0].sum) / 2 / tally[0].n) * 100)}% of {tally[0].n}</> : null}
            </p>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox="0 0 600 220" className="w-full select-none" aria-hidden>
        {/* the link between the coins */}
        <path
          d={Array.from({ length: 61 }, (_, i) => `${i ? "L" : "M"}${190 + i * 3.67},${115 + (model === "quantum" ? 10 * Math.sin(i * 0.6) : 0)}`).join(" ")}
          fill="none"
          stroke={model === "quantum" ? "var(--accent)" : "var(--muted)"}
          strokeWidth={2}
          strokeDasharray={model === "quantum" ? undefined : "6 6"}
        />
        <circle cx={300} cy={115} r={14} fill="var(--surface)" stroke="var(--ink)" />
        <text x={300} y={168} textAnchor="middle" fontSize={21} fill="var(--muted)">{model === "quantum" ? "Bell pair source" : "hidden arrow λ"}</text>
        <Coin cx={110} who="Alice" set1={a} set2={game ? a2 : null} used={aUsed} color={C(1)} val={last?.shot.A} sq={sq} link={L.a} />
        <Coin cx={490} who="Bob" set1={b} set2={game ? b2 : null} used={bUsed} color={C(2)} val={last?.shot.B} sq={sq} link={L.b} />
        {last && (
          <text x={300} y={208} textAnchor="middle" fontSize={20} fill={last.shot.A === last.shot.B ? "var(--ok)" : "var(--bad)"} className="font-mono">
            {last.shot.A === last.shot.B ? "same" : "different"} ({names[last.combo]})
          </text>
        )}
      </svg>
      <CorrPlot model={model} diffs={combos.map(([x, y]) => x - y)} El={L.E} />
    </Frame>
  );
}

function Coin({ cx, who, set1, set2, used, color, val, sq, link }: { cx: number; who: string; set1: number; set2: number | null; used: number; color: string; val?: 1 | -1; sq: number; link: { on: boolean; props: object } }) {
  const R = 62;
  const tip = (t: number, k = R) => [cx + k * Math.sin(t), 115 - k * Math.cos(t)];
  return (
    <g {...link.props}>
      <circle cx={cx} cy={115} r={R} fill="none" stroke={color} strokeOpacity={0.35} strokeDasharray="2 4" />
      {[set1, set2].map((t, i) =>
        t === null ? null : (
          <line key={i} x1={tip(t, 44)[0]} y1={tip(t, 44)[1]} x2={tip(t, R + 12)[0]} y2={tip(t, R + 12)[1]} stroke={color} strokeWidth={Math.abs(t - used) < 1e-9 ? (link.on ? 7 : 5) : 2} strokeOpacity={Math.abs(t - used) < 1e-9 ? 1 : 0.45} strokeLinecap="round" />
        ),
      )}
      <ellipse cx={cx} cy={115} rx={40 * Math.max(0.08, sq)} ry={40} fill={val === 1 ? "var(--accent)" : "var(--surface)"} stroke="var(--ink)" strokeWidth={2} />
      {sq > 0.5 && (
        <text x={cx} y={122} textAnchor="middle" fontSize={22} fill={val === 1 ? "#000" : "var(--ink)"} className="font-mono">
          {val === undefined ? "?" : val > 0 ? "+1" : "−1"}
        </text>
      )}
      <text x={cx} y={22} textAnchor="middle" fontSize={22} fill={color}>{who}</text>
    </g>
  );
}

function ScoreBar({ S, seen, lim, sl }: { S: number; seen: number; lim: { on: boolean; props: object }; sl: { on: boolean; props: object } }) {
  const X = (v: number) => 10 + (v / 4) * 480;
  return (
    <div className="w-full">
      <p className="font-mono text-sm tabular-nums">
        score <span style={{ color: C(5) }}>|S| = {fmt(S, 3)}</span>
        {Number.isFinite(seen) ? <> · seen {fmt(Math.abs(seen), 2)}</> : <span className="text-muted"> · flip pairs to measure it</span>}
        {S > 2 + 1e-9 ? <span className="text-ok"> → beats every hidden-coin model</span> : null}
      </p>
      <svg viewBox="0 0 500 56" className="w-full" aria-hidden>
        <rect x={10} y={8} width={480} height={16} rx={4} fill="var(--line)" opacity={0.4} />
        <rect x={10} y={8} width={X(Math.min(4, S)) - 10} height={16} rx={4} fill={C(5)} opacity={sl.on ? 1 : 0.85} {...sl.props} />
        {Number.isFinite(seen) && <line x1={X(Math.min(4, Math.abs(seen)))} x2={X(Math.min(4, Math.abs(seen)))} y1={4} y2={28} stroke="var(--ink)" strokeWidth={2.5} />}
        <g {...lim.props}>
          <line x1={X(2)} x2={X(2)} y1={2} y2={30} stroke={C(3)} strokeWidth={lim.on ? 5 : 3} />
          <text x={X(2)} y={50} textAnchor="middle" fontSize={18} fill={C(3)}>2 classical</text>
        </g>
        <line x1={X(2 * Math.SQRT2)} x2={X(2 * Math.SQRT2)} y1={2} y2={30} stroke="var(--ink)" strokeDasharray="3 3" />
        <text x={X(2 * Math.SQRT2) + 4} y={50} textAnchor="start" fontSize={18} fill="var(--ink)">2√2</text>
        <text x={X(4)} y={50} textAnchor="end" fontSize={18} fill="var(--muted)">4</text>
      </svg>
    </div>
  );
}

function CorrPlot({ model, diffs, El }: { model: Model; diffs: number[]; El: { on: boolean; props: object } }) {
  // Labels are ≥ 20 user units so they stay ≥ 11 px when the 600-wide plot shrinks to a phone.
  const W = 600, H = 262, X = (d: number) => 46 + ((d + Math.PI) / (2 * Math.PI)) * (W - 72), Y = (e: number) => 56 + ((1 - e) / 2) * (H - 116);
  const wrap = (d: number) => Math.atan2(Math.sin(d), Math.cos(d));
  const curve = (f: (d: number) => number) => Array.from({ length: 121 }, (_, i) => { const d = -Math.PI + (i / 120) * 2 * Math.PI; return `${i ? "L" : "M"}${X(d).toFixed(1)},${Y(f(d)).toFixed(1)}`; }).join(" ");
  const fq = Math.cos, fc = (d: number) => classicalE(d, 0);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="mt-2 w-full" aria-hidden>
      <text x={8} y={20} fontSize={20} fill={C(4)}>— quantum: cos Δ</text>
      <text x={W - 8} y={20} textAnchor="end" fontSize={20} fill={C(3)}>- - hidden coin: 1 − 2|Δ|/π</text>
      <line x1={X(-Math.PI)} x2={X(Math.PI)} y1={Y(0)} y2={Y(0)} stroke="var(--line)" />
      <line x1={X(0)} x2={X(0)} y1={Y(1)} y2={Y(-1)} stroke="var(--line)" />
      {[-180, -90, 0, 90, 180].map((d) => (
        <text key={d} x={X(d * D)} y={H - 34} textAnchor="middle" fontSize={20} fill="var(--muted)">{d}°</text>
      ))}
      <text x={W / 2} y={H - 8} textAnchor="middle" fontSize={20} fill="var(--muted)">angle difference Δ between the dials</text>
      <text x={38} y={Y(1) + 6} textAnchor="end" fontSize={20} fill="var(--muted)">+1</text>
      <text x={38} y={Y(0) + 6} textAnchor="end" fontSize={20} fill="var(--muted)">E</text>
      <text x={38} y={Y(-1) + 6} textAnchor="end" fontSize={20} fill="var(--muted)">−1</text>
      <g {...El.props}>
        <path d={curve(fq)} fill="none" stroke={C(4)} strokeWidth={model === "quantum" ? (El.on ? 5 : 3) : 1.5} strokeOpacity={model === "quantum" ? 1 : 0.4} />
        <path d={curve(fc)} fill="none" stroke={C(3)} strokeWidth={model === "classical" ? (El.on ? 5 : 3) : 1.5} strokeOpacity={model === "classical" ? 1 : 0.4} strokeDasharray="6 4" />
      </g>
      {diffs.map((d, i) => {
        const w = wrap(d), e = model === "quantum" ? fq(w) : fc(w);
        return <circle key={i} cx={X(w)} cy={Y(e)} r={6} fill="var(--accent)" stroke="var(--bg)" strokeWidth={1.5} />;
      })}
    </svg>
  );
}

export const demo: EntangledCoinsProps = { chsh: true };
