"use client";
// @visual view
// @height 760
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { makeHighDim, neighbourKept, pca, pcaProject, sqDists, TSNE, tsneP, UMAPLite, type HighDimName } from "@/lib/ml/repr";
import { classColor, Pills } from "../aiKit";

export type TSNELiveProps = {
  title?: string;
  /** dataset: blobs | sizes | distances | noise | rings | trefoil | doodles (default blobs) */
  data?: HighDimName;
  /** datasets offered as pills (default all) */
  datasets?: HighDimName[];
  /** "tsne" | "umap" (default tsne) */
  method?: "tsne" | "umap";
  /** offer the t-SNE / UMAP switch (default true) */
  methods?: boolean;
  /** starting perplexity (t-SNE) — also used as the neighbour count for UMAP (default 30) */
  perplexity?: number;
  /** show the "myth" trap buttons (default true) */
  traps?: boolean;
  /** start running when it scrolls into view (default true) */
  autoplay?: boolean;
  seed?: number;
  /**
   * on: "perplexity" | "iter" (iterations / epochs run) | "kept" (fraction of 10 nearest high-dim neighbours kept
   * in the map, 0–1, measured when the run finishes or is paused) | "traps" (number of myth buttons tried)
   */
  task?: TaskSpec & { on?: "perplexity" | "iter" | "kept" | "traps" };
};

const NAMES: Record<HighDimName, string> = { blobs: "3 blobs", sizes: "big & small", distances: "near & far", noise: "pure noise", rings: "linked rings", trefoil: "knot", doodles: "doodles" };
const TRAPS: { id: string; label: string; data: HighDimName; perp: number; stopAt?: number; say: string }[] = [
  { id: "size", label: "Big blob = big cluster?", data: "sizes", perp: 30, say: "These clusters have spreads 0.2, 1 and 4 (a 20× difference), yet the map draws them about the same size. t-SNE gives every point a similar number of neighbours, so it evens out density. Size in the map means little." },
  { id: "gap", label: "Gap = distance?", data: "distances", perp: 30, say: "Two clusters are 6 apart and the third is 60 away, but the map spaces them about evenly. Gaps between clusters are not trustworthy. Try a much bigger perplexity: the far one drifts further." },
  { id: "noise", label: "Clumps = clusters?", data: "noise", perp: 3, say: "This is pure random noise with no groups at all. At a tiny perplexity t-SNE still shows clumps. Raise the perplexity and they melt into one ball." },
  { id: "perp", label: "One perplexity fits all?", data: "rings", perp: 2, say: "Perplexity 2 looks only at the nearest one or two friends, so the rings shatter into bits. Slide it up to about 30 and the two loops reappear. Always try several values." },
  { id: "early", label: "Stop early?", data: "trefoil", perp: 30, stopAt: 40, say: "Stopped after 40 steps, the knot looks like a squashed tangle. Press play: the shape keeps changing for hundreds of steps. Run until it stops moving." },
];
const S = 400;

/**
 * TSNELive — t-SNE (exact, O(N²)) and a compact UMAP running live on high-dimensional toy data. The main map is
 * the 2D layout updating every frame; the small inset is what plain PCA shows for the same data. Colours are the
 * true groups, which the method never sees. Perplexity (≈ how many neighbours each point listens to) and the
 * method can be changed; the run restarts. Tap a point to ring its 8 nearest neighbours in the ORIGINAL space
 * (blue): if the map is good they sit close by. Myth buttons set up the classic ways to misread a map (cluster
 * sizes, gaps, clumps in noise, one perplexity, stopping early), re-derived from Wattenberg, Viégas & Johnson (2016).
 * Links: "map" (5 accent, the layout / KL), "neighbours" (1 blue, high-dim neighbours), "perplexity" (3 yellow),
 * "pca" (2 green, the PCA inset).
 */
export function TSNELive({ title = "t-SNE, live", data: d0 = "blobs", datasets, method: m0 = "tsne", methods = true, perplexity: p0 = 30, traps = true, autoplay = true, seed = 1, task }: TSNELiveProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const [data, setData] = useState<HighDimName>(d0);
  const [method, setMethod] = useState(m0);
  const [perp, setPerp] = useState(p0);
  const [run, setRun] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [stopAt, setStopAt] = useState<number | null>(null);
  const [frame, setFrame] = useState(0);
  const [sel, setSel] = useState<number | null>(null);
  const [say, setSay] = useState<string | null>(null);
  const [tried, setTried] = useState<Set<string>>(new Set());
  const [kept, setKept] = useState(NaN);
  const [kl, setKl] = useState<number | null>(null);
  const box = useRef<HTMLDivElement>(null);
  const started = useRef(false);
  const mapL = useLink("map");
  const nbL = useLink("neighbours");
  const pL = useLink("perplexity");
  const pcaL = useLink("pca");

  const hd = useMemo(() => makeHighDim(data, seed, 150), [data, seed]);
  const D = useMemo(() => sqDists(hd.X), [hd]);
  const N = hd.X.length;
  const algo = useMemo(() => {
    void run;
    return method === "tsne" ? new TSNE(hd.X, { perplexity: perp, seed: seed + run }, D) : new UMAPLite(hd.X, { neighbors: Math.max(2, Math.round(perp / 2)), seed: seed + run, epochs: 400 }, D);
  }, [hd, D, method, perp, seed, run]);
  const maxIter = method === "tsne" ? 1000 : 400;
  const iter = algo instanceof TSNE ? algo.iter : algo.epoch;
  const limit = stopAt ?? maxIter;
  const pc = useMemo(() => { const p = pca(hd.X.length && hd.dim > 40 ? hd.X.map((x) => x.slice()) : hd.X); return hd.X.map((x) => pcaProject(p, x, 2)); }, [hd]);
  const nbrs = useMemo(() => (sel === null ? [] : Array.from({ length: N }, (_, j) => j).filter((j) => j !== sel).sort((a, b) => D[sel * N + a] - D[sel * N + b]).slice(0, 8)), [sel, D, N]);
  const sigma = useMemo(() => (method === "tsne" ? tsneP(D, N, perp).sigma : null), [D, N, perp, method]);

  // reduced motion: compute the finished layout at once
  useEffect(() => {
    if (!reduced) return;
    if (algo instanceof TSNE) algo.step(Math.max(0, limit - algo.iter));
    else algo.step(Math.max(0, limit - algo.epoch));
    // eslint-disable-next-line react-hooks/set-state-in-effect -- the layout object is external, mutable state
    setFrame((f) => f + 1);
  }, [reduced, algo, limit]);
  // autoplay when scrolled into view
  useEffect(() => {
    if (!autoplay || reduced || !box.current) return;
    const io = new IntersectionObserver(([e]) => { if (e.isIntersecting && !started.current) { started.current = true; setPlaying(true); } }, { threshold: 0.3 });
    io.observe(box.current);
    return () => io.disconnect();
  }, [autoplay, reduced]);

  useRaf(playing, () => {
    const t0 = performance.now();
    while (performance.now() - t0 < 6) {
      const it = algo instanceof TSNE ? algo.iter : algo.epoch;
      if (it >= limit) break;
      algo.step(1);
    }
    const it = algo instanceof TSNE ? algo.iter : algo.epoch;
    if (it >= limit) {
      setPlaying(false);
      setKept(neighbourKept(D, algo.Y, N, 10));
      announce(`Finished ${it} steps.`);
    }
    if (algo instanceof TSNE && (it % 10 === 0 || it >= limit)) setKl(algo.kl());
    setFrame((f) => f + 1);
  });

  // fit view (smoothed)
  const Yv = algo.Y;
  let mnx = Infinity, mxx = -Infinity, mny = Infinity, mxy = -Infinity;
  for (let i = 0; i < N; i++) { mnx = Math.min(mnx, Yv[2 * i]); mxx = Math.max(mxx, Yv[2 * i]); mny = Math.min(mny, Yv[2 * i + 1]); mxy = Math.max(mxy, Yv[2 * i + 1]); }
  const tgt = { cx: (mnx + mxx) / 2, cy: (mny + mxy) / 2, s: (S * 0.86) / Math.max(1e-6, mxx - mnx, mxy - mny) };
  const v = tgt;
  void frame;
  const px = (i: number) => S / 2 + (Yv[2 * i] - v.cx) * v.s;
  const py = (i: number) => S / 2 - (Yv[2 * i + 1] - v.cy) * v.s;

  const restart = (patch?: { data?: HighDimName; perp?: number; method?: "tsne" | "umap"; stopAt?: number | null }) => {
    if (patch?.data) setData(patch.data);
    if (patch?.perp !== undefined) setPerp(patch.perp);
    if (patch?.method) setMethod(patch.method);
    setStopAt(patch?.stopAt ?? null);
    setRun((r) => r + 1);
    setSel(null);
    setKept(NaN);
    setKl(null);
    setPlaying(!reduced);
  };
  const tv = { perplexity: perp, iter, kept, traps: tried.size };
  const done = useTask(task, tv[task?.on ?? "iter"]);

  // pca inset scale
  let pm = 1e-9;
  pc.forEach(([a, b]) => { pm = Math.max(pm, Math.abs(a), Math.abs(b)); });

  return (
    <Frame
      title={title}
      desc={`${method === "tsne" ? "t-SNE" : "UMAP"} on ${NAMES[data]} (${N} points in ${hd.dim} dimensions), perplexity ${perp}, step ${iter} of ${limit}.${Number.isFinite(kept) ? ` Keeps ${fmt(kept * 100, 0)} percent of nearest neighbours.` : ""}`}
      controls={
        <>
          <PlayButton playing={playing} onToggle={() => { if (iter >= limit) { if (stopAt) { setStopAt(null); setPlaying(!reduced); } else restart(); } else setPlaying(!playing); if (playing) setKept(neighbourKept(D, algo.Y, N, 10)); }} />
          <Button onClick={() => restart()}>↻ New start</Button>
          <Slider label="perplexity" value={perp} min={2} max={100} step={1} onChange={(p) => restart({ perp: p })} color="var(--link-3)" />
          {methods && <Pills label="method" value={method} options={[{ v: "tsne", label: "t-SNE" }, { v: "umap", label: "UMAP" }]} onChange={(m) => restart({ method: m })} />}
          <Pills label="data" value={data} options={(datasets ?? (Object.keys(NAMES) as HighDimName[])).map((d) => ({ v: d, label: NAMES[d] }))} onChange={(d) => { setSay(null); restart({ data: d }); }} />
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {traps && (
        <div className="mb-3 flex flex-wrap gap-1.5" role="group" aria-label="Ways to misread a map">
          <span className="mr-1 self-center text-xs text-muted">myths:</span>
          {TRAPS.map((t) => (
            <button key={t.id} type="button" className="min-h-9 rounded-md border border-line px-2 py-1 text-xs hover:border-accent aria-pressed:border-accent aria-pressed:text-accent" aria-pressed={say === t.say}
              onClick={() => { setSay(t.say); setTried((s) => new Set(s).add(t.id)); restart({ data: t.data, perp: t.perp, method: "tsne", stopAt: t.stopAt ?? null }); announce(t.say); }}>
              {t.label}
            </button>
          ))}
        </div>
      )}
      {say && <p className="mb-2 rounded-lg border border-line px-3 py-2 text-sm" aria-live="polite">{say}</p>}
      <div ref={box} className="grid items-start gap-3 sm:grid-cols-[minmax(0,1fr)_minmax(0,11rem)]">
        <div className="relative mx-auto w-full max-w-md" {...mapL.props}>
          <svg viewBox={`0 0 ${S} ${S}`} className="w-full rounded-xl border bg-surface-2" style={{ borderColor: mapL.on ? "var(--accent)" : "var(--line)" }} role="group" aria-label={`Map with ${N} points. Use the point buttons list below the map to select one.`}>
            {sel !== null && (
              <g {...nbL.props}>
                {nbrs.map((j) => <line key={j} x1={px(sel)} y1={py(sel)} x2={px(j)} y2={py(j)} stroke="var(--link-1)" strokeWidth={nbL.on ? 2.5 : 1.4} opacity={0.8} />)}
                {nbrs.map((j) => <circle key={`r${j}`} cx={px(j)} cy={py(j)} r={9} fill="none" stroke="var(--link-1)" strokeWidth={2} />)}
              </g>
            )}
            {Array.from({ length: N }, (_, i) => (
              <circle key={i} cx={px(i)} cy={py(i)} r={i === sel ? 7 : 4.5} fill={classColor(hd.labels[i])} stroke={i === sel ? "var(--ink)" : "var(--surface)"} strokeWidth={i === sel ? 2 : 0.8}
                onPointerDown={() => setSel(i === sel ? null : i)} style={{ cursor: "pointer" }} />
            ))}
          </svg>
          <p className="mt-1 font-mono text-xs tabular-nums text-muted">
            step {iter}/{limit}{kl !== null && method === "tsne" ? ` · KL ${fmt(kl, 3)}` : ""}{Number.isFinite(kept) ? ` · neighbours kept ${fmt(kept * 100, 0)}%` : ""}
          </p>
        </div>
        <div className="space-y-2">
          <div {...pcaL.props}>
            <p className="mb-1 text-xs text-muted">plain PCA of the same data</p>
            <svg viewBox="0 0 120 120" className="mx-auto w-36 rounded-lg border bg-surface-2 sm:w-full" style={{ borderColor: pcaL.on ? "var(--link-2)" : "var(--line)" }} role="img" aria-label="PCA projection of the data, for comparison.">
              {pc.map(([a, b], i) => <circle key={i} cx={60 + (a / pm) * 52} cy={60 - (b / pm) * 52} r={i === sel ? 3.5 : 2} fill={classColor(hd.labels[i])} />)}
            </svg>
          </div>
          <p className="text-xs text-muted" {...pL.props}>
            <span style={{ color: "var(--link-3)" }}>perplexity {perp}</span>: each point listens to about {perp} neighbours
            {sigma && sel !== null ? <>; this one&apos;s ball has radius σ = {fmt(sigma[sel])}</> : null}.
          </p>
          <div className="flex flex-wrap gap-1">
            <Button onClick={() => setSel((s) => (s === null ? 0 : (s + 1) % N))}>Next point ▸</Button>
            {sel !== null && <Button onClick={() => setSel(null)}>Clear</Button>}
          </div>
          <p className="text-xs text-muted">Tap a point: blue rings are its 8 nearest neighbours in the original {hd.dim}-D space.</p>
        </div>
      </div>
    </Frame>
  );
}

export const demo: TSNELiveProps = { data: "doodles" };
