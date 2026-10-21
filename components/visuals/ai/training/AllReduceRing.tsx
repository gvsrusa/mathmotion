"use client";
// @visual view
// @height 760
import { useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { gpipe, ringAllReduce, ringBytes, rng32 } from "@/lib/ml/optim";

type Mode = "data" | "tensor" | "pipeline";
export type AllReduceRingProps = {
  /** "data" (each GPU has its own gradient; ring all-reduce sums them), "tensor" (GPUs share one matrix product and sum partial results), "pipeline" (layers split into stages; micro-batches flow through). Default "data". */
  mode?: Mode;
  /** Show the mode picker (default true). */
  picker?: boolean;
  /** Number of GPUs, 2–8 (tensor mode uses at most 4). Default 4. */
  gpus?: number;
  /** Micro-batches for pipeline mode (default 4). */
  micro?: number;
  seed?: number;
  title?: string;
  /** on: "step" (ring steps done), "complete" (1 when every GPU holds the full sum), "gpus", "bubble" (pipeline idle fraction), "micro" */
  task?: TaskSpec & { on?: "step" | "complete" | "gpus" | "bubble" | "micro" };
};

const W = 400;
const H = 330;
const CX = 200;
const CY = 165;
const MODES: Record<Mode, string> = { data: "Data parallel", tensor: "Tensor parallel", pipeline: "Pipeline parallel" };

/**
 * AllReduceRing — how many GPUs train one model. "Data parallel": N GPUs sit in a ring, each holding its own gradient
 * cut into N chunks (numbers shown for N ≤ 5). Ring all-reduce passes chunks to the right neighbour: N − 1
 * reduce-scatter steps (blue packets: add what arrives) leave each GPU owning one finished chunk, then N − 1
 * all-gather steps (green packets: copy) spread the finished chunks, so after 2(N − 1) steps every GPU has the full
 * sum. A cell fills up as more GPUs' shares are added in; it turns orange when complete. A bar compares the busiest
 * link's traffic with sending everything to one GPU. "Tensor parallel": a 4-wide matrix–vector product y = Wx with W's
 * columns split across GPUs; each computes a partial y, and the same all-reduce sums them. "Pipeline parallel": a
 * GPipe timetable (stages × time) where idle "bubble" slots shrink as micro-batches grow, bubble = (p−1)/(m+p−1).
 * Links: "rs" (1 blue, reduce-scatter), "ag" (2 green, all-gather), "sum" (5 accent, finished chunks), "bubble" (4 pink).
 */
export function AllReduceRing({ mode: m0 = "data", picker = true, gpus = 4, micro = 4, seed = 2, title = "Many GPUs, one model", task }: AllReduceRingProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [mode, setMode] = useState<Mode>(m0);
  const [n, setN] = useState(Math.max(2, Math.min(8, gpus)));
  const [mb, setMb] = useState(micro);
  const [sd, setSd] = useState(seed);
  const [s, setS] = useState(0);
  const [u, setU] = useState(0);
  const [playing, setPlaying] = useState(!reduced);
  const lRS = useLink("rs");
  const lAG = useLink("ag");
  const lSum = useLink("sum");
  const lB = useLink("bubble");
  const N = mode === "tensor" ? Math.min(n, 4) : n;

  // tensor mode: W (4×4 when N = 4; N×N otherwise), x; GPU k owns column k
  const tens = useMemo(() => {
    const r = rng32(sd * 17 + 3);
    const Wm = Array.from({ length: N }, () => Array.from({ length: N }, () => Math.floor(r() * 7) - 3));
    const x = Array.from({ length: N }, () => Math.floor(r() * 5) - 2);
    const partial = Array.from({ length: N }, (_, k) => Wm.map((row) => row[k] * x[k]));
    return { Wm, x, partial, y: Wm.map((row) => row.reduce((a, w, k) => a + w * x[k], 0)) };
  }, [N, sd]);
  const grads = useMemo(() => {
    if (mode === "tensor") return tens.partial;
    const r = rng32(sd * 31 + N);
    return Array.from({ length: N }, () => Array.from({ length: N }, () => Math.floor(r() * 9) + 1));
  }, [mode, tens, sd, N]);
  const frames = useMemo(() => ringAllReduce(grads), [grads]);
  const last = frames.length - 1;
  const pipe = useMemo(() => gpipe(N, mb), [N, mb]);

  useRaf(playing && mode !== "pipeline" && s < last, (dt) => {
    const nu = u + dt / 0.9;
    if (nu >= 1) {
      setU(0);
      const ns = Math.min(last, s + 1);
      setS(ns);
      if (ns === N - 1) announce("Reduce-scatter done: each GPU owns one finished chunk.");
      if (ns === last) announce("All-reduce done: every GPU has the full sum.");
    } else setU(nu);
  });
  useRaf(playing && mode === "pipeline" && u < 1, (dt) => setU((v) => Math.min(1, v + dt / 6)));
  const reset = () => {
    setS(0);
    setU(0);
    setPlaying(!reduced);
  };
  const fr = frames[s];
  const next = s < last ? frames[s + 1] : null;
  const full = (1 << N) - 1;
  const pos = (k: number) => {
    const a = -Math.PI / 2 + (2 * Math.PI * k) / N;
    return [CX + 120 * Math.cos(a), CY + 118 * Math.sin(a)] as const;
  };
  const tileW = N <= 5 ? Math.min(96, 30 + N * 15) : 70;
  const tileH = 54;
  const cellW = (tileW - 8) / N;
  const showNum = N <= 5;
  const complete = s === last ? 1 : 0;
  const value = task?.on === "complete" ? complete : task?.on === "gpus" ? n : task?.on === "bubble" ? pipe.bubble : task?.on === "micro" ? mb : s;
  const done = useTask(task, value);
  const sumBusy = ringBytes(N, 1);
  const naive = 2 * (N - 1);

  return (
    <Frame
      title={`${title} — ${MODES[mode].toLowerCase()}`}
      desc={
        mode === "pipeline"
          ? `${N} pipeline stages, ${mb} micro-batches: ${pipe.T} time slots, bubble ${fmt(pipe.bubble * 100, 1)}% idle.`
          : `${N} GPUs. Step ${s} of ${last} (${fr.phase}). ${complete ? `Every GPU now holds ${frames[last].buf[0].join(", ")}.` : ""} Each GPU sends ${fmt(sumBusy, 2)} gradients' worth in total; sending everything to one GPU would load its link with ${naive}.`
      }
      controls={
        <>
          {picker && (
            <div className="flex flex-wrap gap-2" role="group" aria-label="Parallelism">
              {(Object.keys(MODES) as Mode[]).map((m) => (
                <Button key={m} pressed={mode === m} onClick={() => { setMode(m); reset(); announce(MODES[m]); }}>
                  {MODES[m]}
                </Button>
              ))}
            </div>
          )}
          <div className="flex flex-wrap gap-2">
            <PlayButton playing={playing && (mode === "pipeline" ? u < 1 : s < last)} onToggle={() => ((mode === "pipeline" ? u >= 1 : s >= last) ? reset() : setPlaying(!playing))} />
            {mode !== "pipeline" && <Button onClick={() => { setPlaying(false); setU(0); setS(Math.min(last, s + 1)); }}>Step</Button>}
            <Button onClick={reset}>Reset</Button>
            {mode !== "pipeline" && <Button onClick={() => { setSd(sd + 1); reset(); }}>New numbers</Button>}
          </div>
          <Slider label={mode === "pipeline" ? "stages (GPUs)" : "GPUs"} value={n} min={2} max={mode === "tensor" ? 4 : 8} onChange={(v) => { setN(v); reset(); }} />
          {mode === "pipeline" && <Slider label="micro-batches" value={mb} min={1} max={16} onChange={(v) => { setMb(v); setU(0); setPlaying(!reduced); }} />}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {mode === "tensor" && (
        <p className="mb-2 font-mono text-sm tabular-nums">
          y = W·x with x = ({tens.x.join(", ")}). GPU k holds column k of W and x<sub>k</sub>, so it can only make a partial y. Sum of partials = ({tens.y.join(", ")}){complete ? " ✓" : ""}
        </p>
      )}
      {mode !== "pipeline" ? (
        <>
          <svg viewBox={`0 0 ${W} ${H}`} className="w-full max-w-xl" role="img" aria-label={`Ring of ${N} GPUs, step ${s} of ${last}, phase ${fr.phase}.`}>
            <circle cx={CX} cy={CY} r={119} fill="none" stroke="var(--line)" strokeDasharray="4 5" />
            {next &&
              next.sends.map(({ from, to, chunk }) => {
                const [x1, y1] = pos(from);
                const [x2, y2] = pos(to);
                const rs = next.phase === "reduce-scatter";
                const l = rs ? lRS : lAG;
                const t = reduced || !playing ? 0.5 : Math.min(1, u / 0.75);
                const px = x1 + (x2 - x1) * t;
                const py = y1 + (y2 - y1) * t;
                const col = rs ? "var(--link-1)" : "var(--link-2)";
                return (
                  <g key={`${from}-${chunk}`} {...l.props}>
                    <line x1={x1} y1={y1} x2={x2} y2={y2} stroke={col} strokeOpacity={0.35} strokeWidth={l.on ? 4 : 2} />
                    <rect x={px - 11} y={py - 9} width={22} height={18} rx={4} fill={col} />
                    <text x={px} y={py + 4} fontSize={11} textAnchor="middle" fill="var(--surface)" className="font-mono">
                      {showNum ? fr.buf[from][chunk] : chunk + 1}
                    </text>
                  </g>
                );
              })}
            {fr.buf.map((row, g) => {
              const [x, y] = pos(g);
              return (
                <g key={g}>
                  <rect x={x - tileW / 2} y={y - tileH / 2} width={tileW} height={tileH} rx={8} fill="var(--surface)" stroke="var(--ink)" strokeOpacity={0.6} />
                  <text x={x} y={y - tileH / 2 + 13} fontSize={12} textAnchor="middle" fill="var(--muted)" className="font-mono">GPU {g + 1}</text>
                  {row.map((v, c) => {
                    const who = fr.who[g][c];
                    let cnt = 0;
                    for (let b = who; b; b >>= 1) cnt += b & 1;
                    const fin = who === full;
                    const cx0 = x - tileW / 2 + 4 + c * cellW;
                    const cellH = 30;
                    const fillH = (cnt / N) * cellH;
                    return (
                      <g key={c} {...(fin ? lSum.props : {})}>
                        <rect x={cx0 + 1} y={y + tileH / 2 - 4 - cellH} width={cellW - 2} height={cellH} fill="none" stroke="var(--line)" />
                        <rect x={cx0 + 1} y={y + tileH / 2 - 4 - fillH} width={cellW - 2} height={fillH} fill={fin ? "var(--link-5)" : "var(--link-1)"} fillOpacity={fin ? (lSum.on ? 1 : 0.85) : 0.35} />
                        {showNum && (
                          <text x={cx0 + cellW / 2} y={y + tileH / 2 - 12} fontSize={N <= 3 ? 15 : 13} textAnchor="middle" fill="var(--ink)" className="font-mono">
                            {v}
                          </text>
                        )}
                      </g>
                    );
                  })}
                </g>
              );
            })}
            <text x={CX} y={CY - 4} fontSize={12} textAnchor="middle" fill="var(--ink)" className="font-mono">
              step {s}/{last}
            </text>
            <text x={CX} y={CY + 12} fontSize={11} textAnchor="middle" fill={next?.phase === "all-gather" || s === last ? "var(--link-2)" : "var(--link-1)"}>
              {s === last ? "done: all equal" : next?.phase === "reduce-scatter" ? "reduce-scatter: add" : "all-gather: copy"}
            </text>
          </svg>
          <div className="mt-2 max-w-xl text-sm">
            <p className="mb-1 text-xs text-muted">busiest link, in gradients&apos; worth of data per all-reduce</p>
            {[
              { l: `ring: 2(N−1)/N = ${fmt(sumBusy, 2)}`, v: sumBusy, c: "var(--link-2)" },
              { l: `all to one GPU: 2(N−1) = ${naive}`, v: naive, c: "var(--link-4)" },
            ].map((b) => (
              <div key={b.l} className="mb-1 flex items-center gap-2">
                <div className="h-3 rounded" style={{ width: `${(b.v / 14) * 70}%`, minWidth: 6, background: b.c }} />
                <span className="font-mono text-xs">{b.l}</span>
              </div>
            ))}
          </div>
        </>
      ) : (
        <Pipeline p={N} m={mb} u={u} cells={pipe.cells} T={pipe.T} bubble={pipe.bubble} link={lB} />
      )}
    </Frame>
  );
}

function Pipeline({ p, m, u, cells, T, bubble, link }: { p: number; m: number; u: number; cells: ReturnType<typeof gpipe>["cells"]; T: number; bubble: number; link: ReturnType<typeof useLink> }) {
  const PW = 380;
  const L = 44;
  const cw = (PW - L - 4) / T;
  const rh = Math.min(28, 210 / p);
  const PH = p * rh + 30;
  const now = u * T;
  const busy = new Set(cells.map((c) => `${c.stage}:${c.t}`));
  return (
    <div>
      <svg viewBox={`0 0 ${PW} ${PH}`} className="w-full max-w-2xl" role="img" aria-label={`GPipe timetable: ${p} stages, ${m} micro-batches, ${T} time slots, ${fmt(bubble * 100, 1)}% idle.`}>
        {Array.from({ length: p }, (_, s) => (
          <text key={s} x={L - 4} y={s * rh + rh / 2 + 4} fontSize={11} textAnchor="end" fill="var(--muted)" className="font-mono">
            GPU {s + 1}
          </text>
        ))}
        <g {...link.props}>
          {Array.from({ length: p }, (_, s) =>
            Array.from({ length: T }, (_, t) =>
              busy.has(`${s}:${t}`) ? null : <rect key={`${s}-${t}`} x={L + t * cw + 0.5} y={s * rh + 1} width={cw - 1} height={rh - 2} fill="var(--link-4)" fillOpacity={link.on ? 0.45 : 0.18} />,
            ),
          )}
        </g>
        {cells.map((c) => {
          const shown = c.t < now;
          return (
            <g key={`${c.stage}-${c.t}`} opacity={shown ? 1 : 0.15}>
              <rect x={L + c.t * cw + 0.5} y={c.stage * rh + 1} width={cw - 1} height={rh - 2} rx={2} fill={c.kind === "F" ? "var(--link-1)" : "var(--link-2)"} fillOpacity={0.35 + (0.6 * (c.mb + 1)) / m} />
              {cw > 13 && (
                <text x={L + c.t * cw + cw / 2} y={c.stage * rh + rh / 2 + 4} fontSize={Math.min(11, cw * 0.62)} textAnchor="middle" fill="var(--ink)" className="font-mono">
                  {c.kind}
                  {c.mb + 1}
                </text>
              )}
            </g>
          );
        })}
        <line x1={L + now * cw} x2={L + now * cw} y1={0} y2={p * rh} stroke="var(--accent)" strokeWidth={2} />
        <text x={L} y={PH - 8} fontSize={10} fill="var(--muted)">time →</text>
      </svg>
      <p className="mt-1 font-mono text-sm tabular-nums">
        <span style={{ color: "var(--link-1)" }}>F = forward</span> · <span style={{ color: "var(--link-2)" }}>B = backward</span> ·{" "}
        <span style={{ color: "var(--link-4)" }}>bubble (idle) = (p−1)/(m+p−1) = {p - 1}/{m + p - 1} = {fmt(bubble * 100, 1)}%</span>
      </p>
    </div>
  );
}

export const demo: AllReduceRingProps = { mode: "data", gpus: 4 };
