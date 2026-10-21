"use client";
// @visual view
// @height 820
import { useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { makeRng, randn } from "@/lib/ml/nn";
import { VAE_EXTENT, decodeWith, makeDoodles, type V2 } from "@/lib/ml/repr";
import { classColor } from "../aiKit";
import { PixelSheet, Stat } from "./pix";
import { useReprTrainer } from "./useReprTrainer";

export type VAELatentPlayProps = {
  title?: string;
  /** starting β (weight of the KL term), one of 0, 0.1, 0.25, 0.5, 1, 2, 4, 8 (default 1) */
  beta?: number;
  /** doodle kinds (default 0, 1, 7, ring, cross) */
  kinds?: string[];
  /** start training when it scrolls into view (default true) */
  autoplay?: boolean;
  /** show the decoded thumbnail grid behind the latent plane (default true) */
  grid?: boolean;
  seed?: number;
  /**
   * on: "beta" | "kl" (mean KL, nats) | "rec" (mean reconstruction loss, nats) | "spread" (mean ‖μ‖² of the codes) |
   * "samples" (Sample presses) | "epoch"
   */
  task?: TaskSpec & { on?: "beta" | "kl" | "rec" | "spread" | "samples" | "epoch" };
};

const BETAS = [0, 0.1, 0.25, 0.5, 1, 2, 4, 8];
const S = 400;
const E = VAE_EXTENT;
const X = (v: number) => ((v + E) / (2 * E)) * S;
const Y = (v: number) => S - ((v + E) / (2 * E)) * S;

/**
 * VAELatentPlay — a variational autoencoder with a 2-number code, training live (Web Worker) on 150 doodles.
 * Every doodle's code (encoder mean μ) is a coloured dot; the faint tiles are what the decoder draws at each spot;
 * the blue rings are the prior N(0, I) at 1σ and 2σ. Drag the orange cursor (or arrow keys) to decode any code.
 * The β slider weighs the KL term: β = 0 is a plain autoencoder (codes fly apart, sampling from the prior hits empty
 * holes), β ≈ 1 packs them into the rings with smooth morphs, β = 8 squeezes everything to the centre and the
 * decoder gives up (posterior collapse: every picture is the same blur). Training continues as you slide.
 * Links: "mu" (5 accent, codes + cursor), "prior" (1 blue, rings), "kl" (3 yellow), "rec" (2 green, decoding),
 * "beta" (4 pink).
 */
export function VAELatentPlay({ title = "Shape the latent space", beta: b0 = 1, kinds = ["0", "1", "7", "ring", "cross"], autoplay = true, grid = true, seed = 2, task }: VAELatentPlayProps) {
  const announce = useAnnounce();
  const [bi, setBi] = useState(Math.max(0, BETAS.indexOf(b0)));
  const beta = BETAS[bi];
  const [z, setZ] = useState<V2>([0.4, 0.3]);
  const [samples, setSamples] = useState(0);
  const [seen, setSeen] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  const svg = useRef<SVGSVGElement>(null);
  const drag = useRef(false);
  const rng = useRef(makeRng(seed + 5));
  const muL = useLink("mu");
  const prL = useLink("prior");
  const klL = useLink("kl");
  const reL = useLink("rec");
  const beL = useLink("beta");
  const kindList = kinds.join(",").split(",");
  const kindKey = kinds.join(",");
  const { X: data, y } = useMemo(() => {
    const d = makeDoodles({ size: 12, perKind: 30, kinds: kindKey.split(","), seed });
    return { X: d.X.map((x) => Array.from(x)), y: d.y };
  }, [kindKey, seed]);
  useEffect(() => {
    if (!box.current) return;
    const io = new IntersectionObserver(([e]) => e.isIntersecting && setSeen(true), { threshold: 0.25 });
    io.observe(box.current);
    return () => io.disconnect();
  }, []);
  const tr = useReprTrainer("vae", { beta, seed }, data, { autoplay: autoplay && seen });
  const s = tr.snap?.kind === "vae" ? tr.snap : null;
  const big = useMemo(() => (s ? decodeWith(s.decW, s.decB, z) : null), [s, z]);
  let spread = 0;
  if (s) for (let i = 0; i < s.mu.length / 2; i++) spread += (s.mu[2 * i] ** 2 + s.mu[2 * i + 1] ** 2) / (s.mu.length / 2);
  const tv = { beta, kl: s?.kl ?? NaN, rec: s?.rec ?? NaN, spread: s ? spread : NaN, samples, epoch: s?.epoch ?? 0 };
  const done = useTask(task, tv[task?.on ?? "beta"]);
  const clampZ = (v: number) => Math.max(-E, Math.min(E, v));
  const toZ = (e: React.PointerEvent): V2 => {
    const r = svg.current!.getBoundingClientRect();
    return [clampZ(((e.clientX - r.left) / r.width) * 2 * E - E), clampZ(E - ((e.clientY - r.top) / r.height) * 2 * E)];
  };
  const sample = () => {
    const p: V2 = [clampZ(randn(rng.current)), clampZ(randn(rng.current))];
    setZ(p);
    setSamples((k) => k + 1);
    announce(`Sampled z = (${fmt(p[0])}, ${fmt(p[1])}) from the prior.`);
  };
  const N = s ? s.mu.length / 2 : 0;
  const hist = s?.history ?? [];
  const hMax = Math.max(1, ...hist.map((h) => h.rec + h.kl));

  return (
    <Frame
      title={title}
      desc={`β = ${beta}. Epoch ${s?.epoch ?? 0}. Reconstruction ${fmt(s?.rec ?? NaN, 1)} nats, KL ${fmt(s?.kl ?? NaN, 2)} nats. Codes have mean squared size ${fmt(spread)}. Cursor at (${fmt(z[0])}, ${fmt(z[1])}).`}
      controls={
        <>
          <PlayButton playing={tr.playing} onToggle={tr.toggle} />
          <Button onClick={() => tr.step(20)}>+20 epochs</Button>
          <Button onClick={() => tr.reset()}>Reset</Button>
          <Button onClick={sample}>🎲 Sample z ~ N(0, I)</Button>
          <span {...beL.props} className="flex min-w-0 flex-1 basis-48">
            <Slider label="β (KL weight)" value={bi} min={0} max={BETAS.length - 1} step={1} onChange={(v) => { setBi(v); announce(`beta ${BETAS[v]}. Training continues with the new weight.`); }} format={(v) => String(BETAS[v])} color="var(--link-4)" />
          </span>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div ref={box} className="grid items-start gap-4 sm:grid-cols-[minmax(0,1fr)_minmax(0,13rem)]">
        <div
          role="slider"
          tabIndex={0}
          aria-label="Latent cursor. Arrow keys move it, Shift for big steps, Home centres it."
          aria-valuemin={E * -1}
          aria-valuemax={E}
          aria-valuenow={Number(z[0].toFixed(2))}
          aria-valuetext={`z1 ${fmt(z[0])}, z2 ${fmt(z[1])}`}
          onKeyDown={(e) => {
            const st = e.shiftKey ? 0.5 : 0.1;
            const d: Record<string, V2> = { ArrowLeft: [-st, 0], ArrowRight: [st, 0], ArrowUp: [0, st], ArrowDown: [0, -st] };
            if (d[e.key]) { e.preventDefault(); setZ(([a, b]) => [clampZ(a + d[e.key][0]), clampZ(b + d[e.key][1])]); }
            else if (e.key === "Home") { e.preventDefault(); setZ([0, 0]); }
          }}
          className="relative mx-auto w-full max-w-md rounded-xl outline-offset-2"
        >
          {grid && s && <PixelSheet data={s.grid} n={12} count={s.gridN * s.gridN} cols={s.gridN} gap={1} className="absolute inset-0 h-full w-full rounded-xl opacity-50" />}
          <svg ref={svg} viewBox={`0 0 ${S} ${S}`} aria-hidden className={`relative w-full cursor-crosshair touch-none select-none rounded-xl border border-line ${grid && s ? "" : "bg-surface-2"}`}
            onPointerDown={(e) => { drag.current = true; svg.current!.setPointerCapture(e.pointerId); setZ(toZ(e)); }}
            onPointerMove={(e) => drag.current && setZ(toZ(e))}
            onPointerUp={() => { drag.current = false; }}
            onPointerCancel={() => { drag.current = false; }}>
            <path d={`M${S / 2},0V${S}M0,${S / 2}H${S}`} stroke="var(--ink)" strokeOpacity={0.15} />
            <g {...prL.props}>
              {[1, 2].map((k) => <circle key={k} cx={S / 2} cy={S / 2} r={(k / (2 * E)) * S} fill="none" stroke="var(--link-1)" strokeWidth={prL.on ? 3.5 : 2} strokeDasharray={k === 2 ? "6 5" : undefined} />)}
            </g>
            <g {...muL.props}>
              {s && Array.from({ length: N }, (_, i) => (
                <circle key={i} cx={X(Math.max(-E, Math.min(E, s.mu[2 * i])))} cy={Y(Math.max(-E, Math.min(E, s.mu[2 * i + 1])))} r={muL.on ? 4.5 : 3.6} fill={classColor(y[i])} stroke="var(--surface)" strokeWidth={0.8} />
              ))}
            </g>
            <circle cx={X(z[0])} cy={Y(z[1])} r={12} fill="var(--accent)" fillOpacity={0.25} stroke="var(--accent)" strokeWidth={3} />
            <circle cx={X(z[0])} cy={Y(z[1])} r={3} fill="var(--accent)" />
          </svg>
          <div className="mt-1 flex flex-wrap gap-x-3 gap-y-1 text-xs">
            {kindList.map((k, i) => <span key={k}><span style={{ color: classColor(i) }}>●</span> {k}</span>)}
          </div>
        </div>
        <div className="space-y-2">
          <p className="font-mono text-xs" style={{ color: "var(--accent)" }}>z = ({fmt(z[0])}, {fmt(z[1])})</p>
          <div {...reL.props} className="mx-auto w-36 sm:w-full">
            <PixelSheet data={big} n={12} count={1} cols={1} gap={0} tone="--link-2" className="w-full rounded-lg border border-line" label={`Decoded picture at z = ${fmt(z[0])}, ${fmt(z[1])}`} />
          </div>
          <div className="grid grid-cols-2 gap-2">
            <Stat {...reL.props} label="reconstruction" value={fmt(s?.rec ?? NaN, 1)} color="var(--link-2)" />
            <Stat {...klL.props} label="KL" value={fmt(s?.kl ?? NaN, 2)} color="var(--link-3)" />
            <Stat label="epoch" value={String(s?.epoch ?? 0)} />
            <Stat {...muL.props} label="spread ‖μ‖²" value={fmt(spread)} color="var(--accent)" />
          </div>
          <svg viewBox="0 0 200 60" className="w-full rounded-md border border-line bg-surface-2" role="img" aria-label="Reconstruction and KL over training.">
            <path d={hist.map((h, i) => `${i ? "L" : "M"}${((i / Math.max(1, hist.length - 1)) * 196 + 2).toFixed(1)},${(56 - (h.rec / hMax) * 50).toFixed(1)}`).join("")} fill="none" stroke="var(--link-2)" strokeWidth={1.8} />
            <path d={hist.map((h, i) => `${i ? "L" : "M"}${((i / Math.max(1, hist.length - 1)) * 196 + 2).toFixed(1)},${Math.max(2, 56 - (h.kl / hMax) * 50 * 8).toFixed(1)}`).join("")} fill="none" stroke="var(--link-3)" strokeWidth={1.8} strokeDasharray="4 3" />
            <text x={196} y={10} textAnchor="end" fontSize={8} fill="var(--muted)">green rec · yellow KL ×8</text>
          </svg>
        </div>
      </div>
    </Frame>
  );
}

export const demo: VAELatentPlayProps = { autoplay: false };
