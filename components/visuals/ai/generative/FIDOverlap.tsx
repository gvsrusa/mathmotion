"use client";
// @visual view
// @height 700
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, Slider, fmt } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { makeRng } from "@/lib/math/probability";
import { fidOf, precisionRecall, type Pt } from "@/lib/ml/generative";
import { Meter, Readout, drawDots, drawGrid, readPalette, useThemeTick, useWorldCanvas, type View } from "./genKit";

type Style = "mix" | "twin" | "copy";
type Preset = "good" | "collapse" | "blurry" | "shifted" | "twin" | "copy";
const PRESETS: Record<Preset, { label: string; style: Style; spread: number; balance: number; shift: Pt }> = {
  good: { label: "Good copy", style: "mix", spread: 1, balance: 0.5, shift: [0, 0] },
  collapse: { label: "Mode collapse", style: "mix", spread: 0.6, balance: 1, shift: [0, 0] },
  blurry: { label: "Blurry", style: "mix", spread: 2.2, balance: 0.5, shift: [0, 0] },
  shifted: { label: "Shifted", style: "mix", spread: 1, balance: 0.5, shift: [0.8, 0.6] },
  twin: { label: "Fake twin", style: "twin", spread: 1, balance: 0.5, shift: [0, 0] },
  copy: { label: "Copycat", style: "copy", spread: 1, balance: 0.5, shift: [0, 0] },
};
const PRESET_IDS = Object.keys(PRESETS) as Preset[];

export type FIDOverlapProps = {
  /** Starting generator (default "good"): good, collapse, blurry, shifted, twin, copy. */
  preset?: Preset;
  /** Number of generated samples (default 400). */
  n?: number;
  /** Show the precision/recall meters (default true). */
  pr?: boolean;
  title?: string;
  /**
   * on: "fid" (FID between the real and generated clouds), "precision", "recall" (k = 3 nearest-neighbour
   * balls), "n" (generated sample count), "spread", "balance" (share drawn from the left cluster),
   * "preset" (index: 0 good, 1 collapse, 2 blurry, 3 shifted, 4 twin, 5 copy; −1 after hand edits).
   */
  task?: TaskSpec & { on?: "fid" | "precision" | "recall" | "n" | "spread" | "balance" | "preset" };
};

const VIEW: View = { x0: -3, x1: 3, y0: -2.1, y1: 2.1 };
// the "real" feature distribution: two clusters
const C: Pt[] = [
  [-1.1, 0.35],
  [1.0, -0.35],
];
const S: [number, number, number, number][] = [
  [0.18, 0.06, 0.06, 0.1],
  [0.12, -0.04, -0.04, 0.2],
];
const chol = (c: readonly number[]): [number, number, number] => {
  const a = Math.sqrt(Math.max(1e-12, c[0]));
  const b = c[2] / a;
  return [a, b, Math.sqrt(Math.max(1e-12, c[3] - b * b))];
};
const L = S.map(chol);

function realSample(n: number, seed: number) {
  const r = makeRng(seed);
  const xs = new Float64Array(2 * n);
  for (let i = 0; i < n; i++) {
    const k = r.next() < 0.5 ? 0 : 1;
    const z1 = r.normal(), z2 = r.normal();
    xs[2 * i] = C[k][0] + L[k][0] * z1;
    xs[2 * i + 1] = C[k][1] + L[k][1] * z1 + L[k][2] * z2;
  }
  return xs;
}

/**
 * FIDOverlap — Fréchet Inception Distance on a 2-D "feature space". Green dots are features of real
 * images (two clusters); orange dots are features of generated images. FID fits one Gaussian to each
 * cloud (dashed 2σ ellipses) and measures ‖μ_r − μ_g‖² + Tr(Σ_r + Σ_g − 2(Σ_rΣ_g)^{1/2}) (Heusel et al.
 * 2017), split into a mean gap and a shape gap. Drag on the map (or arrow keys) to shift the fake cloud;
 * sliders change its spread, its balance between the clusters and its sample size. Presets show the
 * classic failures: mode collapse, blur, shift — and two that fool FID: a "fake twin" (one Gaussian with
 * the same mean and covariance as the real two-cluster cloud: FID ≈ 0) and a "copycat" that returns the
 * training features (FID = 0). Precision / recall (k-NN balls, Kynkäänniemi et al. 2019) catch some of
 * these. "Noise floor" is the FID between two independent real samples of the same size: FID is biased
 * upward for small n.
 * Links: "real" (2 green), "fake" (5 accent), "mean" (1 blue, mean-gap term), "shape" (4 pink, shape term),
 * "fid" (3 yellow, total).
 */
export function FIDOverlap({ preset = "good", n: n0 = 400, pr = true, title, task }: FIDOverlapProps) {
  const announce = useAnnounce();
  const themeTick = useThemeTick();
  const { wrap, canvas, w: cw, h: ch, toPx, toWorld, ctx } = useWorldCanvas(VIEW, 0.7);
  const p0 = PRESETS[preset];
  const [style, setStyle] = useState<Style>(p0.style);
  const [spread, setSpread] = useState(p0.spread);
  const [balance, setBalance] = useState(p0.balance);
  const [shift, setShift] = useState<Pt>(p0.shift);
  const [n, setN] = useState(n0);
  const [pid, setPid] = useState<number>(PRESET_IDS.indexOf(preset));
  const lR = useLink("real");
  const lF = useLink("fake");
  const lM = useLink("mean");
  const lS = useLink("shape");
  const lFid = useLink("fid");

  const real = useMemo(() => realSample(400, 1), []);
  // fixed random numbers per generated index so sliders move points smoothly
  const noise = useMemo(() => {
    const r = makeRng(99);
    return Array.from({ length: 1000 }, () => [r.next(), r.normal(), r.normal()] as const);
  }, []);

  const fake = useMemo(() => {
    const xs = new Float64Array(2 * n);
    if (style === "twin") {
      // one Gaussian with the mixture's mean and covariance
      const b = balance;
      const mu: Pt = [b * C[0][0] + (1 - b) * C[1][0], b * C[0][1] + (1 - b) * C[1][1]];
      const s2 = spread * spread;
      const cov = [0, 1, 2, 3].map((q) => {
        const [i, j] = [q >> 1, q & 1];
        return b * (s2 * S[0][q] + C[0][i] * C[0][j]) + (1 - b) * (s2 * S[1][q] + C[1][i] * C[1][j]) - mu[i] * mu[j];
      });
      const l = chol(cov);
      for (let i = 0; i < n; i++) {
        const [, z1, z2] = noise[i];
        xs[2 * i] = mu[0] + shift[0] + l[0] * z1;
        xs[2 * i + 1] = mu[1] + shift[1] + l[1] * z1 + l[2] * z2;
      }
    } else if (style === "copy") {
      for (let i = 0; i < n; i++) {
        xs[2 * i] = real[(2 * i) % real.length] + shift[0];
        xs[2 * i + 1] = real[(2 * i + 1) % real.length] + shift[1];
      }
    } else {
      for (let i = 0; i < n; i++) {
        const [u, z1, z2] = noise[i];
        const k = u < balance ? 0 : 1;
        xs[2 * i] = C[k][0] + shift[0] + spread * L[k][0] * z1;
        xs[2 * i + 1] = C[k][1] + shift[1] + spread * (L[k][1] * z1 + L[k][2] * z2);
      }
    }
    return xs;
  }, [style, spread, balance, shift, n, noise, real]);

  const F = useMemo(() => fidOf(real, fake), [real, fake]);
  const PR = useMemo(() => (pr ? precisionRecall(real, fake, 3) : { precision: NaN, recall: NaN }), [pr, real, fake]);
  const floor = useMemo(() => fidOf(real, realSample(n, 7)).fid, [real, n]);

  const render = useCallback(() => {
    const g = ctx();
    const el = canvas.current;
    if (!g || !el) return;
    const pal = readPalette(el);
    g.clearRect(0, 0, cw, ch);
    drawGrid(g, VIEW, toPx, pal, 1);
    drawDots(g, real, toPx, pal.l2, lR.on ? 2.8 : 2.2, lR.on ? 0.95 : 0.7);
    drawDots(g, fake, toPx, pal.accent, lF.on ? 2.8 : 2.2, lF.on ? 0.95 : 0.75);
    const ellipse = (mu: Pt, c: readonly number[], color: string, width: number) => {
      const tr = c[0] + c[3], det = c[0] * c[3] - c[1] * c[2];
      const disc = Math.sqrt(Math.max(0, tr * tr / 4 - det));
      const l1 = tr / 2 + disc, l2 = Math.max(0, tr / 2 - disc);
      const ang = Math.abs(c[1]) > 1e-12 ? Math.atan2(l1 - c[0], c[1]) : c[0] >= c[3] ? 0 : Math.PI / 2;
      g.save();
      g.strokeStyle = color;
      g.lineWidth = width;
      g.setLineDash([6, 4]);
      g.beginPath();
      for (let q = 0; q <= 64; q++) {
        const t = (2 * Math.PI * q) / 64;
        const ex = 2 * Math.sqrt(l1) * Math.cos(t), ey = 2 * Math.sqrt(l2) * Math.sin(t);
        const x = mu[0] + ex * Math.cos(ang) - ey * Math.sin(ang);
        const y = mu[1] + ex * Math.sin(ang) + ey * Math.cos(ang);
        const [px, py] = toPx(x, y);
        if (q) g.lineTo(px, py);
        else g.moveTo(px, py);
      }
      g.stroke();
      g.setLineDash([]);
      const [mx, my] = toPx(mu[0], mu[1]);
      g.lineWidth = 2.5;
      g.beginPath();
      g.moveTo(mx - 7, my);
      g.lineTo(mx + 7, my);
      g.moveTo(mx, my - 7);
      g.lineTo(mx, my + 7);
      g.stroke();
      g.restore();
    };
    ellipse(F.A.mu, F.A.cov, pal.l2, lS.on ? 3 : 2);
    ellipse(F.B.mu, F.B.cov, pal.accent, lS.on ? 3 : 2);
    // mean-gap arrow
    const [ax, ay] = toPx(F.A.mu[0], F.A.mu[1]);
    const [bx, by] = toPx(F.B.mu[0], F.B.mu[1]);
    if (Math.hypot(bx - ax, by - ay) > 4) {
      g.save();
      g.strokeStyle = pal.l1;
      g.lineWidth = lM.on ? 3.5 : 2.5;
      g.beginPath();
      g.moveTo(ax, ay);
      g.lineTo(bx, by);
      g.stroke();
      g.restore();
    }
  }, [ctx, canvas, cw, ch, toPx, real, fake, F, lR.on, lF.on, lM.on, lS.on]);

  useEffect(() => render(), [render, themeTick]);

  const lastAnn = useRef(0);
  useEffect(() => {
    const now = Date.now();
    if (now - lastAnn.current < 800) return;
    lastAnn.current = now;
    announce(`FID ${fmt(F.fid, 2)}: mean gap ${fmt(F.mean, 2)}, shape gap ${fmt(F.shape, 2)}.`);
  }, [F, announce]);

  const apply = (id: Preset) => {
    const p = PRESETS[id];
    setStyle(p.style);
    setSpread(p.spread);
    setBalance(p.balance);
    setShift(p.shift);
    setPid(PRESET_IDS.indexOf(id));
    if (p.style === "copy" && n > 400) setN(400);
  };

  // drag to shift the fake cloud
  const drag = useRef<{ start: Pt; s0: Pt } | null>(null);
  const onDown = (e: React.PointerEvent) => {
    (e.target as Element).setPointerCapture?.(e.pointerId);
    drag.current = { start: toWorld(e.clientX, e.clientY), s0: shift };
  };
  const onMove = (e: React.PointerEvent) => {
    const d = drag.current;
    if (!d) return;
    const p = toWorld(e.clientX, e.clientY);
    setShift([Math.max(-2, Math.min(2, d.s0[0] + p[0] - d.start[0])), Math.max(-1.6, Math.min(1.6, d.s0[1] + p[1] - d.start[1]))]);
    setPid(-1);
  };
  const onUp = () => {
    drag.current = null;
  };
  const onKey = (e: React.KeyboardEvent) => {
    const d = e.shiftKey ? 0.4 : 0.1;
    const mv: Record<string, Pt> = { ArrowLeft: [-d, 0], ArrowRight: [d, 0], ArrowUp: [0, d], ArrowDown: [0, -d] };
    if (mv[e.key]) {
      e.preventDefault();
      setShift((s) => [s[0] + mv[e.key][0], s[1] + mv[e.key][1]]);
      setPid(-1);
    }
  };

  const value =
    task?.on === "fid" ? F.fid : task?.on === "precision" ? PR.precision : task?.on === "recall" ? PR.recall : task?.on === "n" ? n : task?.on === "spread" ? spread : task?.on === "balance" ? balance : task?.on === "preset" ? pid : NaN;
  const done = useTask(task, value);

  return (
    <Frame
      title={title ?? "FID: how far apart are two clouds of features?"}
      desc={`Generator: ${pid >= 0 ? PRESETS[PRESET_IDS[pid]].label : "custom"}, ${n} samples. FID = ${fmt(F.fid, 2)} (mean gap ${fmt(F.mean, 2)}, shape gap ${fmt(F.shape, 2)}). Precision ${Math.round(PR.precision * 100)}%, recall ${Math.round(PR.recall * 100)}%.`}
      controls={
        <>
          <div role="group" aria-label="Generator presets" className="flex flex-wrap gap-1.5">
            {PRESET_IDS.map((id, i) => (
              <Button key={id} onClick={() => apply(id)} pressed={pid === i}>
                {PRESETS[id].label}
              </Button>
            ))}
          </div>
          <Slider
            label="Spread"
            value={spread}
            min={0.2}
            max={2.5}
            step={0.05}
            format={(v) => `×${fmt(v, 2)}`}
            onChange={(v) => {
              setSpread(v);
              if (style === "copy") setStyle("mix");
              setPid(-1);
            }}
          />
          <Slider
            label="Left cluster share"
            value={balance}
            min={0}
            max={1}
            step={0.05}
            format={(v) => `${Math.round(v * 100)}%`}
            onChange={(v) => {
              setBalance(v);
              if (style === "copy") setStyle("mix");
              setPid(-1);
            }}
          />
          <Slider label="Samples n" value={n} min={10} max={style === "copy" ? 400 : 1000} step={10} onChange={setN} />
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div
        ref={wrap}
        role="group"
        tabIndex={0}
        aria-label="Feature map. Drag, or use the arrow keys, to shift the generated cloud."
        onKeyDown={onKey}
        className="relative w-full touch-none select-none rounded-lg focus-visible:outline focus-visible:outline-2 focus-visible:outline-accent"
      >
        <canvas ref={canvas} aria-hidden className="block w-full cursor-grab rounded-lg" style={{ height: ch }} onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} onPointerCancel={onUp} />
        <span {...lFid.props} className={`absolute right-2 top-2 rounded-lg border border-line bg-surface/85 px-3 py-1 text-right ${lFid.on ? "ring-1 ring-accent" : ""}`}>
          <span className="block text-[11px] text-muted">FID</span>
          <span className="font-mono text-2xl tabular-nums" style={{ color: "var(--link-3)" }}>
            {fmt(F.fid, 2)}
          </span>
        </span>
      </div>
      <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs">
        {[
          { l: lR, c: "var(--link-2)", t: "real features" },
          { l: lF, c: "var(--accent)", t: "generated features" },
        ].map(({ l, c, t }) => (
          <span key={t} {...l.props} className={`inline-flex items-center gap-1.5 ${l.on ? "font-semibold" : ""}`}>
            <span aria-hidden className="inline-block h-2.5 w-2.5 rounded-full" style={{ background: c }} />
            <span className="text-muted">{t}</span>
          </span>
        ))}
        <span className="text-muted">dashed = fitted Gaussian (2σ), + = mean</span>
      </div>
      <div className="mt-2 flex flex-wrap gap-2">
        <span {...lM.props}>
          <Readout label="mean gap ‖Δμ‖²" value={fmt(F.mean, 2)} color="var(--link-1)" />
        </span>
        <span {...lS.props}>
          <Readout label="shape gap (trace term)" value={fmt(F.shape, 2)} color="var(--link-4)" />
        </span>
        <Readout label={`noise floor at n = ${n}`} value={fmt(floor, 3)} />
      </div>
      {pr && (
        <div className="mt-2 flex flex-wrap gap-x-4 gap-y-2">
          <Meter label="precision (fakes look real)" value={PR.precision} color="var(--link-2)" />
          <Meter label="recall (real is covered)" value={PR.recall} color="var(--link-1)" />
        </div>
      )}
    </Frame>
  );
}

export const demo: FIDOverlapProps = { preset: "good" };
