"use client";
// @visual view
// @height 640
// Why low rank? A matrix (a picture you can draw on, or a real fine-tuning update ΔW of TinyGPT)
// next to its best rank-r approximation B·A from the SVD (Eckart–Young). Rank slider vs numbers
// stored r·(m+n) vs m·n vs error, plus the singular-value bars. Hu et al. 2021 (LoRA).
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, Slider, fmt } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { Pills, useThemeRGB } from "../aiKit";
import { energy, lowRank, lowRankError, svd } from "@/lib/ml/tuning";
import { Stat, useTuningReport } from "./tuneKit";

export type LowRankPicture = "dot" | "plaid" | "noise" | "learned";

export type LowRankDeltaProps = {
  /** Starting matrix: "dot" (a drawing of Dot, default), "plaid" (made of 3 stripe patterns), "noise" (random), "learned" (TinyGPT's real fine-tuning update ΔW of W_q in block 2, 64×64). */
  picture?: LowRankPicture;
  /** Which pictures can be picked (default all four). */
  pictures?: LowRankPicture[];
  /** Starting rank r (default 2). */
  rank?: number;
  /** Let the learner draw on the matrix (default true; not for "learned"). */
  draw?: boolean;
  title?: string;
  /**
   * Visual exercise. `on`: "rank", "error" (relative error %, 0 dp), "energy" (share of ‖ΔW‖² kept, %,
   * 0 dp), "params" (numbers stored r·(m+n)), "saving" (m·n ÷ r·(m+n), 1 dp).
   */
  task?: TaskSpec & { on?: "rank" | "error" | "energy" | "params" | "saving" };
};

const N = 24;

function makePicture(p: LowRankPicture): number[][] {
  const M = Array.from({ length: N }, () => new Array(N).fill(0));
  if (p === "dot") {
    const set = (x: number, y: number) => {
      const i = Math.round(y), j = Math.round(x);
      if (i >= 0 && i < N && j >= 0 && j < N) M[i][j] = 1;
    };
    const line = (x0: number, y0: number, x1: number, y1: number) => {
      for (let t = 0; t <= 1; t += 0.02) set(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t);
    };
    for (let a = 0; a < 2 * Math.PI; a += 0.05) set(12 + 3.6 * Math.cos(a), 5 + 3.6 * Math.sin(a)); // head
    line(12, 9, 12, 16); // body
    line(12, 11, 6, 7); // waving arm
    line(12, 11, 18, 14);
    line(12, 16, 8, 22); // legs
    line(12, 16, 16, 22);
    set(10.6, 4.4);
    set(13.4, 4.4);
    line(10.5, 6.3, 13.5, 6.3); // smile
  } else if (p === "plaid") {
    for (let i = 0; i < N; i++)
      for (let j = 0; j < N; j++)
        M[i][j] = 0.6 * Math.sin((i * Math.PI) / 6) * Math.cos((j * Math.PI) / 8) + 0.4 * (i > 12 ? 1 : 0) * (j % 6 < 3 ? 1 : -0.3) + 0.3 * Math.cos((i + j) / 3);
  } else if (p === "noise") {
    let a = 12345;
    for (let i = 0; i < N; i++)
      for (let j = 0; j < N; j++) {
        a = (a * 1103515245 + 12345) & 0x7fffffff;
        M[i][j] = (a / 0x7fffffff) * 2 - 1;
      }
  }
  return M;
}

/** Matrix painted on a canvas: positive → accent, negative → blue, scaled by `scale`. */
function MatCanvas({ M, scale, label, onPaint, ring }: { M: number[][]; scale: number; label: string; onPaint?: (i: number, j: number) => void; ring?: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const rgb = useThemeRGB();
  const rows = M.length, cols = M[0]?.length ?? 0;
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    c.width = cols;
    c.height = rows;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    const img = ctx.createImageData(cols, rows);
    const bg = rgb["--surface"], pos = rgb["--accent"], neg = rgb["--link-1"];
    for (let i = 0; i < rows; i++)
      for (let j = 0; j < cols; j++) {
        const v = M[i][j] / (scale || 1), t = Math.min(1, Math.abs(v)) ** 0.8, col = v >= 0 ? pos : neg, k = 4 * (i * cols + j);
        for (let ch = 0; ch < 3; ch++) img.data[k + ch] = Math.round(bg[ch] + (col[ch] - bg[ch]) * t);
        img.data[k + 3] = 255;
      }
    ctx.putImageData(img, 0, 0);
  }, [M, scale, rgb, rows, cols]);
  const paint = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!onPaint || (e.type === "pointermove" && e.buttons === 0)) return;
    const r = e.currentTarget.getBoundingClientRect();
    onPaint(Math.floor(((e.clientY - r.top) / r.height) * rows), Math.floor(((e.clientX - r.left) / r.width) * cols));
  };
  return (
    <canvas
      ref={ref}
      aria-label={label}
      role="img"
      onPointerDown={paint}
      onPointerMove={paint}
      className={`aspect-square w-full rounded-md border ${onPaint ? "cursor-crosshair touch-none" : ""}`}
      style={{ imageRendering: "pixelated", borderColor: ring ?? "var(--line)" }}
    />
  );
}

/**
 * LowRankDelta — the picture behind LoRA. Left: a matrix (draw on it with the pointer, or pick Dot,
 * plaid, noise, or TinyGPT's real fine-tuning update ΔW). Right: its best rank-r copy, built from
 * r "column × row" layers (the SVD; Eckart–Young). Below: the thin factors B (m×r) and A (r×n), the
 * singular values σ₁ ≥ σ₂ ≥ … (kept ones accent), and the bill: r·(m+n) numbers instead of m·n, and
 * the error left over. Links: "delta" (5 accent: the full ΔW), "B" (2 green), "A" (3 yellow),
 * "rank" (4 pink: r and the kept bars), "sigma" (1 blue: singular values).
 */
export function LowRankDelta({ picture: p0 = "dot", pictures = ["dot", "plaid", "noise", "learned"], rank: r0 = 2, draw = true, title = "How few numbers can rebuild this picture?", task }: LowRankDeltaProps) {
  const announce = useAnnounce();
  const report = useTuningReport();
  const [pic, setPic] = useState<LowRankPicture>(p0);
  const [drawn, setDrawn] = useState<number[][] | null>(null);
  const [rank, setRank] = useState(r0);
  const [ink, setInk] = useState<"draw" | "erase">("draw");
  const lD = useLink("delta"), lB = useLink("B"), lA = useLink("A"), lR = useLink("rank"), lS = useLink("sigma");

  const M = useMemo(() => {
    if (pic === "learned") return report?.delta?.rows ?? makePicture("noise").map((r) => r.map(() => 0));
    return drawn ?? makePicture(pic);
  }, [pic, drawn, report]);
  const d = useMemo(() => svd(M), [M]);
  const m = M.length, n = M[0].length, kmax = Math.min(m, n);
  const r = Math.min(rank, kmax);
  const approx = useMemo(() => lowRank(d, r), [d, r]);
  const scale = useMemo(() => Math.max(1e-9, ...M.flat().map(Math.abs)), [M]);
  const err = lowRankError(d.S, r), kept = energy(d.S, r);
  const params = r * (m + n), full = m * n;
  // factors drawn as B = U·√Σ (m×r) and A = √Σ·Vᵀ (r×n)
  const B = useMemo(() => d.U.map((row) => row.slice(0, r).map((u, k) => u * Math.sqrt(d.S[k]))), [d, r]);
  const A = useMemo(() => Array.from({ length: r }, (_, k) => d.V.map((row) => row[k] * Math.sqrt(d.S[k]))), [d, r]);
  const fScale = Math.max(1e-9, ...B.flat().map(Math.abs), ...A.flat().map(Math.abs));

  const value = { rank: r, error: Math.round(err * 100), energy: Math.round(kept * 100), params, saving: Math.round((full / params) * 10) / 10 }[task?.on ?? "rank"];
  const done = useTask(task, M.length ? value : NaN);
  const paint = (i: number, j: number) => {
    if (pic === "learned" || !draw || i < 0 || j < 0 || i >= N || j >= N) return;
    const base = (drawn ?? makePicture(pic)).map((row) => row.slice());
    const v = ink === "draw" ? 1 : 0;
    if (base[i][j] === v) return;
    base[i][j] = v;
    setDrawn(base);
  };
  const choose = (p: LowRankPicture) => {
    setPic(p);
    setDrawn(null);
    announce(`Picture: ${p}.`);
  };

  const smax = d.S[0] || 1;
  const bars = d.S.slice(0, Math.min(kmax, 24));
  const controls = (
    <>
      <span className="contents" {...lR.props}>
        <Slider label="rank r" value={r} min={1} max={kmax} onChange={(v) => { setRank(v); announce(`Rank ${v}: ${fmt(100 * lowRankError(d.S, v), 0)} percent error.`); }} color="var(--link-4)" />
      </span>
      <Pills label="picture" value={pic} options={pictures.map((v) => ({ v, label: v === "learned" ? "TinyGPT's real ΔW" : v }))} onChange={choose} />
      {draw && pic !== "learned" && (
        <>
          <Pills label="pen" value={ink} options={[{ v: "draw", label: "draw" }, { v: "erase", label: "erase" }]} onChange={setInk} />
          <Button onClick={() => setDrawn(makePicture("noise").map((row) => row.map(() => 0)))}>Blank</Button>
        </>
      )}
    </>
  );
  const desc = `${m} by ${n} matrix (${pic}). Rank ${r} copy stores ${params} numbers instead of ${full} and leaves ${fmt(err * 100, 0)} percent error; it keeps ${fmt(kept * 100, 0)} percent of the energy.`;

  return (
    <Frame title={title} desc={desc} controls={controls}>
      <TaskBanner task={task} done={done} />
      <div className="grid grid-cols-2 gap-3">
        <div {...lD.props}>
          <p className="mb-1 text-xs text-muted">{pic === "learned" ? `real ΔW (${m}×${n})` : draw ? "the matrix (draw on me!)" : "the matrix"}</p>
          <MatCanvas M={M} scale={scale} label={`Original ${m} by ${n} matrix`} onPaint={draw && pic !== "learned" ? paint : undefined} ring={lD.on ? "var(--accent)" : undefined} />
        </div>
        <div>
          <p className="mb-1 text-xs text-muted">
            rank-<span style={{ color: "var(--link-4)" }}>{r}</span> copy = B·A
          </p>
          <MatCanvas M={approx} scale={scale} label={`Rank ${r} approximation`} />
        </div>
      </div>
      <div className="mt-3 grid grid-cols-[minmax(0,1fr)_minmax(0,3fr)] items-start gap-3">
        <div {...lB.props}>
          <p className="mb-1 text-xs" style={{ color: "var(--link-2)" }}>B ({m}×{r})</p>
          <MatCanvasThin M={B} scale={fScale} label={`B, ${m} by ${r}`} tall ring={lB.on ? "var(--link-2)" : undefined} />
        </div>
        <div className="min-w-0">
          <div {...lA.props}>
            <p className="mb-1 text-xs" style={{ color: "var(--link-3)" }}>A ({r}×{n})</p>
            <MatCanvasThin M={A} scale={fScale} label={`A, ${r} by ${n}`} ring={lA.on ? "var(--link-3)" : undefined} />
          </div>
          <p className="mt-3 mb-1 text-xs" style={{ color: "var(--link-1)" }} {...lS.props}>singular values σₖ (strength of each layer)</p>
          <svg viewBox="0 0 240 60" className="w-full" role="img" aria-label={`Largest singular values: ${bars.slice(0, 5).map((x) => fmt(x, 2)).join(", ")}`}>
            {bars.map((s, k) => {
              const bw = 240 / bars.length;
              const h = Math.max(1, (s / smax) * 54);
              return <rect key={k} x={k * bw + 1} y={58 - h} width={Math.max(1, bw - 2)} height={h} rx={1} fill={k < r ? "var(--link-4)" : "var(--link-1)"} opacity={k < r ? 1 : 0.45} />;
            })}
            <path d="M0,58.5H240" stroke="var(--line)" />
          </svg>
        </div>
      </div>
      <div className="mt-3 grid grid-cols-3 gap-2">
        <Stat label={`numbers: r·(m+n) vs ${full.toLocaleString("en")}`} value={params.toLocaleString("en")} color="var(--link-4)" />
        <Stat label="error left over" value={`${fmt(err * 100, 0)}%`} color={err < 0.1 ? "var(--ok)" : undefined} />
        <Stat label="energy kept" value={`${fmt(kept * 100, 0)}%`} />
      </div>
    </Frame>
  );
}

/** A thin factor matrix, shown with its true aspect ratio (capped so it stays visible). */
function MatCanvasThin({ M, scale, label, tall, ring }: { M: number[][]; scale: number; label: string; tall?: boolean; ring?: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const rgb = useThemeRGB();
  const rows = M.length, cols = M[0]?.length ?? 0;
  useEffect(() => {
    const c = ref.current;
    if (!c || !rows || !cols) return;
    c.width = cols;
    c.height = rows;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    const img = ctx.createImageData(cols, rows);
    const bg = rgb["--surface"], pos = rgb["--link-2"], neg = rgb["--link-1"];
    for (let i = 0; i < rows; i++)
      for (let j = 0; j < cols; j++) {
        const v = M[i][j] / scale, t = Math.min(1, Math.abs(v)) ** 0.7, col = v >= 0 ? pos : neg, k = 4 * (i * cols + j);
        for (let ch = 0; ch < 3; ch++) img.data[k + ch] = Math.round(bg[ch] + (col[ch] - bg[ch]) * t);
        img.data[k + 3] = 255;
      }
    ctx.putImageData(img, 0, 0);
  }, [M, scale, rgb, rows, cols]);
  return <canvas ref={ref} role="img" aria-label={label} className="max-w-full rounded border" style={{ imageRendering: "pixelated", aspectRatio: `${cols} / ${rows}`, ...(tall ? { height: "9rem", width: "auto" } : { width: "100%" }), borderColor: ring ?? "var(--line)" }} />;
}

export const demo: LowRankDeltaProps = { picture: "dot", rank: 2 };
