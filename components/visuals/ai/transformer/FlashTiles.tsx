"use client";
// @visual view
// @height 900
// Why long context is hard, and the tricks around it: the T×T attention matrix (full), computed in
// tiles with an online softmax so it never exists in memory (FlashAttention, Dao et al. 2022), or
// thinned out (sliding window, strided, global tokens), or replaced by a running d×d state (linear
// attention). Every number comes from lib/ml/transformer.ts (tiledAttention, sparseMask,
// linearAttention, onlineAttention) run live on seeded random Q, K, V.
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { Choice } from "../../fourier/kit";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { useThemeRGB } from "../../chaos/fractalCanvas";
import { attentionFloats, fullAttention, linearAttention, maskCount, maxDiff, onlineAttention, randMat, reachable, sparseMask, tiledAttention, type SparseKind } from "@/lib/ml/transformer";
import { useInView } from "./kit";

type Method = "causal" | "flash" | "window" | "strided" | "global" | "linear";
export type FlashTilesProps = {
  /** Starting method (default "causal": the plain T×T matrix). */
  method?: Method;
  /** Methods offered (default all). */
  methods?: Method[];
  /** Grid size T for the picture (8–48, default 32). */
  T?: number;
  /** Tile size for flash (default 8) and window width for the sparse patterns (default 6). */
  block?: number;
  window?: number;
  /** Real context length for the memory meter (default 8192). */
  context?: number;
  title?: string;
  /**
   * on: "context" (meter length), "memory" (floats held per head at that length), "density"
   * (share of the T×T cells computed, 2 dp), "error" (max |output − exact softmax output|, as
   * log10, rounded), "hops" (layers needed for every token to reach every earlier one), "method"
   * (0 causal, 1 flash, 2 window, 3 strided, 4 global, 5 linear), "block".
   */
  task?: TaskSpec & { on?: "context" | "memory" | "density" | "error" | "hops" | "method" | "block" };
};

const ALL: Method[] = ["causal", "flash", "window", "strided", "global", "linear"];
const LABEL: Record<Method, string> = { causal: "full", flash: "flash tiles", window: "sliding window", strided: "strided", global: "global + window", linear: "linear" };
const D = 16;
const SRAM = 228 * 1024; // bytes of on-chip shared memory per SM on an NVIDIA H100
const HBM = 80e9; // bytes of HBM on an 80 GB card

const bytesStr = (b: number) => (b >= 1e9 ? `${fmt(b / 1e9, 1)} GB` : b >= 1e6 ? `${fmt(b / 1e6, 1)} MB` : b >= 1e3 ? `${fmt(b / 1e3, 1)} KB` : `${Math.round(b)} B`);

/**
 * FlashTiles — the T×T grid of attention scores for a causal model. "full" lights every allowed
 * cell at once and the memory meter fills with T² numbers. "flash tiles" walks Bq×Bk tiles one at
 * a time (Play / Step): only the current tile sits in fast memory, a running max m and sum ℓ per row
 * are rescaled as new tiles arrive (the online-softmax table follows one row), tiles above the
 * diagonal are skipped, and the final output equals the full one to rounding error. "sliding
 * window", "strided" and "global + window" compute only some cells (density, and how many layers
 * it takes for information to reach every earlier token); "linear" keeps a d×d running state
 * instead of any matrix but changes the function (its error is shown). The meter compares bytes per
 * head at a real context length (fp16) with GPU on-chip memory (228 KB per SM) and HBM (80 GB).
 * Links: "scores" (5 accent: computed cells), "tile" (1 blue: current tile / fast memory),
 * "mem" (4 pink: memory meter), "stats" (3 yellow: running max and sum), "T" (2 green: length).
 */
export function FlashTiles({ method: m0 = "causal", methods = ALL, T: T0 = 32, block = 8, window: w0 = 6, context = 8192, title, task }: FlashTilesProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const [box, inView] = useInView<HTMLDivElement>();
  const [method, setMethod] = useState<Method>(m0);
  const [T] = useState(Math.max(8, Math.min(48, T0)));
  const [B, setB] = useState(block);
  const [w, setW] = useState(w0);
  const [ctx, setCtx] = useState(Math.log2(context));
  const [tile, setTile] = useState(1e9);
  const [playing, setPlaying] = useState(false);
  const [row, setRow] = useState(Math.min(T - 1, 21));
  const acc = useRef(0);
  const ls = useLink("scores"), lt = useLink("tile"), lmm = useLink("mem"), lst = useLink("stats"), lT = useLink("T");

  const QKV = useMemo(() => ({ Q: randMat(T, D, 11, 1.4), K: randMat(T, D, 12, 1.4), V: randMat(T, 4, 13) }), [T]);
  const exact = useMemo(() => fullAttention(QKV.Q, QKV.K, QKV.V, { causal: true }), [QKV]);
  const tiles = useMemo(() => tiledAttention(QKV.Q, QKV.K, QKV.V, { Bq: B, Bk: B, causal: true }), [QKV, B]);
  const kind: SparseKind = method === "flash" ? "causal" : method;
  const mask = useMemo(() => sparseMask(kind, T, w, 2), [kind, T, w]);
  const result = useMemo(() => {
    if (method === "flash") return { out: tiles.out, weights: exact.weights };
    if (method === "linear") return { out: linearAttention(QKV.Q, QKV.K, QKV.V), weights: exact.weights };
    return fullAttention(QKV.Q, QKV.K, QKV.V, { mask });
  }, [method, tiles, exact, QKV, mask]);
  const err = maxDiff(result.out, exact.out);
  const density = method === "linear" ? 0 : maskCount(mask) / (T * T);
  const hops = useMemo(() => {
    if (method === "causal" || method === "flash" || method === "linear") return 1;
    for (let h = 1; h <= 12; h++) if (reachable(mask, h) >= 1) return h;
    return 13;
  }, [method, mask]);
  const visibleTiles = tiles.tiles.filter((t) => !t.skipped);
  const tileNow = Math.min(tile, visibleTiles.length);
  const realT = Math.round(2 ** ctx);
  const floats = attentionFloats(method === "causal" ? "causal" : method === "flash" ? "flash" : method, realT, { w: 4096, g: 64, d: 128, B: 128 });
  const bytes = floats * 2;

  useRaf(playing && inView && method === "flash", (dt) => {
    acc.current += dt * 5;
    if (acc.current >= 1) {
      acc.current = 0;
      setTile((t) => {
        const n = Math.min(t, visibleTiles.length) + 1;
        if (n >= visibleTiles.length) setPlaying(false);
        return n;
      });
    }
  });

  const errLog = err > 0 ? Math.round(Math.log10(err)) : -17;
  const value = { context: realT, memory: floats, density: Math.round(density * 100) / 100, error: errLog, hops, method: ALL.indexOf(method), block: B }[task?.on ?? "memory"];
  const done = useTask(task, value);

  // online softmax trace for the chosen row, following the tiles
  const online = useMemo(() => onlineAttention(QKV.Q[row], QKV.K, QKV.V, B, { limit: row + 1 }), [QKV, row, B]);
  const rowBlock = Math.floor(row / B);
  const doneBlocksForRow = method === "flash" ? visibleTiles.slice(0, tileNow).filter((t) => t.qi === rowBlock).length : online.steps.length;

  const choose = (m: Method) => {
    setMethod(m);
    setTile(m === "flash" && !reduced ? 0 : 1e9);
    setPlaying(m === "flash" && !reduced);
    announce(`${LABEL[m]}.`);
  };

  return (
    <Frame
      title={title ?? "The T×T problem, and four ways around it"}
      desc={`${LABEL[method]}: ${Math.round(density * 100)} percent of cells computed, max error ${err.toExponential(1)}, ${hops} layers to connect all tokens. At ${realT} tokens one head needs ${bytesStr(bytes)}.`}
      controls={
        <>
          <Choice label="method" value={method} options={methods.map((id) => ({ id, label: LABEL[id] }))} onChange={choose} />
          {method === "flash" && (
            <>
              <PlayButton playing={playing} onToggle={() => { if (tileNow >= visibleTiles.length) setTile(0); setPlaying(!playing); }} />
              <Button onClick={() => setTile(Math.min(tileNow + 1, visibleTiles.length))}>step tile</Button>
              <Slider label="tile size" value={B} min={4} max={16} step={4} onChange={(v) => { setB(v); setTile(1e9); }} color="var(--link-1)" />
            </>
          )}
          {(method === "window" || method === "strided" || method === "global") && <Slider label="window w" value={w} min={2} max={16} onChange={setW} color="var(--link-1)" />}
          <span className="contents" {...lT.props}>
            <Slider label="tokens" value={ctx} min={9} max={20} step={1} onChange={setCtx} format={(v) => `${2 ** v >= 1024 ? `${2 ** (v - 10)}k` : 2 ** v}`} color="var(--link-2)" />
          </span>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div ref={box} className="flex flex-wrap items-start gap-4">
        <div className="w-full max-w-[320px] flex-none">
          <p className="mb-1 font-mono text-xs text-muted">rows = queries · columns = keys · T = {T}</p>
          <Grid T={T} mask={mask} weights={result.weights} method={method} B={B} visible={visibleTiles} tileNow={tileNow} row={row} onRow={setRow} ls={ls} lt={lt} />
          <p className="mt-1 font-mono text-xs text-muted">
            {method === "linear" ? "no matrix: a running 16×4 state" : `${Math.round(density * 100)}% of cells computed`}
            {method === "flash" ? ` · tile ${tileNow}/${visibleTiles.length}` : ""}
          </p>
        </div>
        <div className="min-w-0 flex-1 basis-64 text-sm">
          <Meter bytes={bytes} realT={realT} lm={lmm} label={`${LABEL[method]}${method === "window" || method === "strided" || method === "global" ? " (w = 4,096)" : ""}`} />
          <dl className="mt-3 grid grid-cols-2 gap-x-3 gap-y-1 font-mono text-xs">
            <dt className="text-muted">same answer as full?</dt>
            <dd style={{ color: err < 1e-9 ? "var(--ok)" : "var(--bad)" }}>{err < 1e-9 ? `yes (error ${err === 0 ? "0" : err.toExponential(0)})` : `no (error ${fmt(err, 2)})`}</dd>
            <dt className="text-muted">layers to reach all</dt>
            <dd>{hops > 12 ? "> 12" : hops}</dd>
            <dt className="text-muted">cells computed</dt>
            <dd>{method === "linear" ? "0 (state only)" : `${maskCount(mask)} of ${T * T}`}</dd>
          </dl>
          {(method === "flash" || method === "causal") && (
            <div className="mt-3" {...lst.props}>
              <p className="mb-1 text-xs">
                <span style={{ color: "var(--link-3)" }}>online softmax</span> for row {row} (click a row): after each block of keys
              </p>
              <div className="overflow-x-auto" tabIndex={0} role="group" aria-label="Running max and sum per block">
                <table className="w-full min-w-[16rem] font-mono text-[11px] tabular-nums">
                  <thead className="text-muted">
                    <tr>
                      <th className="text-left font-normal">block</th>
                      <th className="text-right font-normal">max m</th>
                      <th className="text-right font-normal">sum ℓ</th>
                      <th className="text-right font-normal">out₁ so far</th>
                    </tr>
                  </thead>
                  <tbody>
                    {online.steps.map((s, i) => (
                      <tr key={i} style={{ opacity: i < doneBlocksForRow ? 1 : 0.3 }}>
                        <td>keys {i * B}–{Math.min(row, (i + 1) * B - 1)}</td>
                        <td className="text-right">{fmt(s.m, 2)}</td>
                        <td className="text-right">{fmt(s.l, 2)}</td>
                        <td className="text-right">{fmt(s.out[0], 3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="mt-1 font-mono text-[11px] text-muted">exact out₁ = {fmt(exact.out[row][0], 3)}</p>
            </div>
          )}
        </div>
      </div>
    </Frame>
  );
}

function Grid({ T, mask, weights, method, B, visible, tileNow, row, onRow, ls, lt }: { T: number; mask: boolean[][]; weights: number[][]; method: Method; B: number; visible: { qi: number; kj: number }[]; tileNow: number; row: number; onRow: (r: number) => void; ls: ReturnType<typeof useLink>; lt: ReturnType<typeof useLink> }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const th = useThemeRGB();
  useEffect(() => {
    const cv = ref.current;
    if (!cv) return;
    const S = 320, c = S / T, dpr = window.devicePixelRatio || 1;
    cv.width = S * dpr;
    cv.height = S * dpr;
    const g = cv.getContext("2d")!;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, S, S);
    const s = th["--surface"], a = th["--accent"], mu = th["--muted"], l1 = th["--link-1"], l2 = th["--link-2"];
    const doneTile = new Set(visible.slice(0, tileNow).map((t) => `${t.qi},${t.kj}`));
    for (let q = 0; q < T; q++)
      for (let k = 0; k < T; k++) {
        let on = mask[q][k];
        if (method === "flash") on = on && doneTile.has(`${Math.floor(q / B)},${Math.floor(k / B)}`);
        if (method === "linear") {
          if (k > q) continue;
          g.fillStyle = `rgba(${l2.join(",")},0.18)`;
          g.fillRect(k * c, q * c, c - 0.5, c - 0.5);
          continue;
        }
        if (!on) {
          if (k <= q || method === "global") {
            g.fillStyle = `rgba(${mu.join(",")},0.10)`;
            g.fillRect(k * c, q * c, c - 0.5, c - 0.5);
          }
          continue;
        }
        const wv = Math.min(1, 0.25 + Math.sqrt(weights[q][k]) * (ls.on ? 1.2 : 1));
        g.fillStyle = `rgb(${s.map((x, i) => Math.round(x + (a[i] - x) * wv)).join(",")})`;
        g.fillRect(k * c, q * c, c - 0.5, c - 0.5);
      }
    if (method === "flash") {
      g.strokeStyle = `rgba(${mu.join(",")},0.5)`;
      g.lineWidth = 0.6;
      for (let i = 0; i <= Math.ceil(T / B); i++) {
        g.beginPath();
        g.moveTo(i * B * c, 0);
        g.lineTo(i * B * c, S);
        g.moveTo(0, i * B * c);
        g.lineTo(S, i * B * c);
        g.stroke();
      }
      const cur = visible[Math.min(tileNow, visible.length) - 1];
      if (cur && tileNow < visible.length) {
        g.strokeStyle = `rgb(${l1.join(",")})`;
        g.lineWidth = lt.on ? 4 : 2.5;
        g.strokeRect(cur.kj * B * c, cur.qi * B * c, B * c, B * c);
      }
    }
    g.strokeStyle = `rgb(${th["--link-3"].join(",")})`;
    g.lineWidth = 1.2;
    g.strokeRect(0.5, row * c + 0.5, (row + 1) * c, c - 1);
  }, [T, mask, weights, method, B, visible, tileNow, row, th, ls.on, lt.on]);
  return (
    <canvas
      ref={ref}
      role="slider"
      tabIndex={0}
      aria-label="Attention grid; up and down arrows choose the row followed by the online-softmax table"
      aria-valuemin={0}
      aria-valuemax={T - 1}
      aria-valuenow={row}
      className="aspect-square w-full cursor-pointer rounded-md"
      style={{ touchAction: "manipulation" }}
      onPointerDown={(e) => {
        const r = e.currentTarget.getBoundingClientRect();
        onRow(Math.max(0, Math.min(T - 1, Math.floor(((e.clientY - r.top) / r.height) * T))));
      }}
      onKeyDown={(e) => {
        const d = { ArrowUp: -1, ArrowDown: 1 }[e.key];
        if (d === undefined) return;
        e.preventDefault();
        onRow(Math.max(0, Math.min(T - 1, row + d)));
      }}
      {...ls.props}
    />
  );
}

function Meter({ bytes, realT, lm, label }: { bytes: number; realT: number; lm: ReturnType<typeof useLink>; label: string }) {
  // log scale from 1 KB to 1 TB
  const pos = (b: number) => Math.max(0, Math.min(1, (Math.log10(b) - 3) / 9));
  const over = bytes > HBM, fits = bytes <= SRAM;
  return (
    <div {...lm.props}>
      <p className="mb-1 text-xs">
        <span style={{ color: "var(--link-4)" }}>memory meter</span>: one head, {realT.toLocaleString("en")} tokens, {label}
      </p>
      <div className="relative h-5 rounded bg-surface-2">
        <div className="absolute inset-y-0 left-0 rounded" style={{ width: `${pos(bytes) * 100}%`, background: over ? "var(--bad)" : "var(--link-4)", opacity: lm.on ? 1 : 0.85 }} />
        {[
          { b: SRAM, t: "on-chip 228 KB" },
          { b: HBM, t: "GPU 80 GB" },
        ].map((m) => (
          <div key={m.t} className="absolute inset-y-[-4px] w-0.5 bg-ink" style={{ left: `${pos(m.b) * 100}%` }} aria-hidden />
        ))}
      </div>
      <div className="relative mt-0.5 h-4 font-mono text-[10px] text-muted" aria-hidden>
        <span className="absolute -translate-x-1/2" style={{ left: `${pos(SRAM) * 100}%` }}>chip</span>
        <span className="absolute -translate-x-1/2" style={{ left: `${pos(HBM) * 100}%` }}>GPU</span>
      </div>
      <p className="font-mono text-sm" style={{ color: over ? "var(--bad)" : undefined }}>
        {bytesStr(bytes)} {fits ? "· fits on the chip" : over ? "· more than the whole GPU!" : "· must live in slow GPU memory"}
      </p>
    </div>
  );
}

export const demo: FlashTilesProps = { method: "flash" };
