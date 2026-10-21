"use client";
// @visual view
// @height 760
import { useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { fitQ, fitStep, gaussPdf, klForward, klReverse, mixLogPdf, mixPdf, momentMatch, twoBumps, type KLKind } from "@/lib/ml/prob";

export type KLFitterProps = {
  /** Distance between the two bumps of p (default 4). */
  gap?: number;
  /** Starting q: mean and standard deviation (default 1.4, 0.8). */
  mu?: number;
  sigma?: number;
  /** Which KL the "fit" button minimises first (default "reverse"). */
  kind?: KLKind;
  title?: string;
  /** on: "forward" = KL(p‖q); "reverse" = KL(q‖p); "mu" / "sigma" = q's parameters; "gap" = the bump distance. */
  task?: TaskSpec & { on?: "forward" | "reverse" | "mu" | "sigma" | "gap" };
};

const XL = -6;
const XR = 6;
const PW = 460;
const PH = 250;
const TOP = 20;

/**
 * KLFitter — variational inference in one picture. p (blue, filled) is a two-bump distribution; q (orange) is a
 * single bell curve you can drag: grab its peak to move it, grab the side handle to widen it (or use the sliders).
 * Two bars score the fit both ways: forward KL(p‖q) punishes q for missing places where p lives (a spotlight that
 * must light every dancer), reverse KL(q‖p) punishes q for shining where p is empty (a spotlight that must not
 * light empty stage). The pink strip below shows where the chosen KL's penalty comes from. "Fit" runs gradient
 * descent live: forward KL spreads q over both bumps (moment matching); reverse KL snaps onto one bump, and from a
 * centred start it can get stuck straddling both. Links: "p" (1 blue), "q" (5 accent), "fwd" (2 green, forward KL
 * bar), "rev" (4 pink, reverse KL bar and penalty strip).
 */
export function KLFitter({ gap: g0 = 4, mu: m0 = 1.4, sigma: s0 = 0.8, kind: k0 = "reverse", title = "Fit one bell curve to two bumps", task }: KLFitterProps) {
  const reduced = useReducedMotion();
  const announce = useAnnounce();
  const [gap, setGap] = useState(g0);
  const [mu, setMu] = useState(m0);
  const [sig, setSig] = useState(s0);
  const [kind, setKind] = useState<KLKind>(k0);
  const [fitting, setFitting] = useState(false);
  const [drag, setDrag] = useState<null | "mu" | "sig">(null);
  const lp = useLink("p");
  const lq = useLink("q");
  const lf = useLink("fwd");
  const lr = useLink("rev");

  const p = useMemo(() => twoBumps(gap), [gap]);
  const fwd = useMemo(() => klForward(p, mu, sig), [p, mu, sig]);
  const rev = useMemo(() => klReverse(p, mu, sig), [p, mu, sig]);

  useRaf(fitting, () => {
    let m = mu;
    let s = sig;
    for (let k = 0; k < 3; k++) [m, s] = fitStep(p, kind, m, s);
    const moved = Math.abs(m - mu) + Math.abs(s - sig);
    setMu(m);
    setSig(s);
    if (moved < 1e-4) {
      setFitting(false);
      announce(`Fitted with ${kind} KL: q has mean ${fmt(m)} and width ${fmt(s)}.`);
    }
  });

  const startFit = (k: KLKind) => {
    setKind(k);
    if (reduced) {
      const [m, s] = fitQ(p, k, mu, sig, 400);
      setMu(m);
      setSig(s);
      announce(`Fitted with ${k} KL: q has mean ${fmt(m)} and width ${fmt(s)}.`);
    } else setFitting(true);
  };

  const value = task?.on === "forward" ? fwd : task?.on === "reverse" ? rev : task?.on === "mu" ? mu : task?.on === "sigma" ? sig : task?.on === "gap" ? gap : NaN;
  const done = useTask(task, fitting ? NaN : value);

  // geometry
  const sx = (x: number) => ((x - XL) / (XR - XL)) * PW + 10;
  const ymax = 0.7;
  const sy = (y: number) => TOP + PH - (Math.min(y, ymax) / ymax) * PH;
  const xs = useMemo(() => Array.from({ length: 241 }, (_, i) => XL + (i * (XR - XL)) / 240), []);
  const pPath = `M${sx(XL)},${sy(0)} ` + xs.map((x) => `L${sx(x).toFixed(1)},${sy(mixPdf(p, x)).toFixed(1)}`).join(" ") + ` L${sx(XR)},${sy(0)} Z`;
  const qPath = xs.map((x, i) => `${i ? "L" : "M"}${sx(x).toFixed(1)},${sy(gaussPdf(x, mu, sig)).toFixed(1)}`).join(" ");
  // penalty density of the selected KL
  const pen = xs.map((x) => {
    const lq = -((x - mu) ** 2) / (2 * sig * sig) - Math.log(sig) - 0.5 * Math.log(2 * Math.PI);
    const lpx = mixLogPdf(p, x);
    return kind === "forward" ? Math.exp(lpx) * (lpx - lq) : Math.exp(lq) * (lq - lpx);
  });
  const penMax = Math.max(0.05, ...pen.map(Math.abs));
  const SY0 = TOP + PH + 52;
  const penPath = xs.map((x, i) => `${i ? "L" : "M"}${sx(x).toFixed(1)},${(SY0 - (pen[i] / penMax) * 26).toFixed(1)}`).join(" ");

  const onMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!drag) return;
    const r = e.currentTarget.getBoundingClientRect();
    const x = XL + (((e.clientX - r.left) / r.width) * 480 - 10) / PW * (XR - XL);
    if (drag === "mu") setMu(Math.max(-5, Math.min(5, x)));
    else setSig(Math.max(0.2, Math.min(4, Math.abs(x - mu))));
  };
  const peakY = sy(gaussPdf(mu, mu, sig));
  const halfY = sy(gaussPdf(mu + sig, mu, sig));
  const BAR = 290;
  const bar = (v: number) => Math.min(BAR, (v / 2.5) * BAR);

  return (
    <Frame
      title={title}
      desc={`p has two bumps ${fmt(gap)} apart. q is a bell curve at ${fmt(mu)} with width ${fmt(sig)}. Forward KL ${fmt(fwd, 3)}, reverse KL ${fmt(rev, 3)}.`}
      controls={
        <>
          <Button pressed={fitting && kind === "forward"} onClick={() => startFit("forward")}>fit: cover everything (forward KL)</Button>
          <Button pressed={fitting && kind === "reverse"} onClick={() => startFit("reverse")}>fit: no empty stage (reverse KL)</Button>
          {fitting && <PlayButton playing onToggle={() => setFitting(false)} />}
          <Button onClick={() => { setFitting(false); setMu(m0); setSig(s0); }}>↺ reset q</Button>
          <Button onClick={() => { setFitting(false); setMu(0); setSig(1.5); announce("q centred between the bumps."); }}>start q in the middle</Button>
          <Slider label="q centre μ" value={mu} min={-5} max={5} step={0.05} format={(v) => fmt(v)} color="var(--accent)" onChange={(v) => { setFitting(false); setMu(v); }} />
          <Slider label="q width σ" value={sig} min={0.2} max={4} step={0.02} format={(v) => fmt(v)} color="var(--accent)" onChange={(v) => { setFitting(false); setSig(v); }} />
          <Slider label="gap between bumps" value={gap} min={0} max={6} step={0.1} format={(v) => fmt(v, 1)} color="var(--link-1)" onChange={(v) => { setFitting(false); setGap(v); }} />
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox="0 0 480 420" className="w-full max-w-2xl select-none" role="group" aria-label="p and q curves; drag q's peak or side handle" onPointerMove={onMove} onPointerUp={() => setDrag(null)} onPointerLeave={() => setDrag(null)}>
        <line x1={10} x2={470} y1={sy(0)} y2={sy(0)} stroke="var(--line)" />
        <g {...lp.props}>
          <path d={pPath} fill="var(--link-1)" fillOpacity={lp.on ? 0.55 : 0.3} stroke="var(--link-1)" strokeWidth={2} />
          <text x={sx(gap / 2) + 14} y={sy(mixPdf(p, gap / 2)) - 4} fontSize={18} fill="var(--link-1)" fontWeight={700}>p</text>
        </g>
        <g {...lq.props}>
          <path d={qPath} fill="none" stroke="var(--accent)" strokeWidth={lq.on ? 5 : 3.5} />
          <text x={sx(mu) - 22} y={Math.max(TOP + 12, peakY - 8)} fontSize={18} fill="var(--accent)" fontWeight={700}>q</text>
          <line x1={sx(mu)} x2={sx(mu + sig)} y1={halfY} y2={halfY} stroke="var(--accent)" strokeDasharray="3 3" />
          <circle
            cx={sx(mu)}
            cy={Math.max(TOP + 4, peakY)}
            r={11}
            fill="var(--accent)"
            role="slider"
            tabIndex={0}
            aria-label="q centre"
            aria-valuemin={-5}
            aria-valuemax={5}
            aria-valuenow={Number(mu.toFixed(2))}
            className="cursor-grab touch-none"
            onPointerDown={(e) => { e.currentTarget.setPointerCapture?.(e.pointerId); setFitting(false); setDrag("mu"); }}
            onKeyDown={(e) => {
              const d = e.key === "ArrowRight" || e.key === "ArrowUp" ? 0.1 : e.key === "ArrowLeft" || e.key === "ArrowDown" ? -0.1 : 0;
              if (d) {
                e.preventDefault();
                setFitting(false);
                setMu(Math.max(-5, Math.min(5, mu + d)));
              }
            }}
          />
          <rect
            x={sx(mu + sig) - 8}
            y={halfY - 8}
            width={16}
            height={16}
            rx={3}
            fill="var(--surface)"
            stroke="var(--accent)"
            strokeWidth={3}
            role="slider"
            tabIndex={0}
            aria-label="q width"
            aria-valuemin={0.2}
            aria-valuemax={4}
            aria-valuenow={Number(sig.toFixed(2))}
            className="cursor-ew-resize touch-none"
            onPointerDown={(e) => { e.currentTarget.setPointerCapture?.(e.pointerId); setFitting(false); setDrag("sig"); }}
            onKeyDown={(e) => {
              const d = e.key === "ArrowRight" || e.key === "ArrowUp" ? 0.05 : e.key === "ArrowLeft" || e.key === "ArrowDown" ? -0.05 : 0;
              if (d) {
                e.preventDefault();
                setFitting(false);
                setSig(Math.max(0.2, Math.min(4, sig + d)));
              }
            }}
          />
        </g>
        {/* penalty strip */}
        <g {...lr.props}>
          <text x={10} y={SY0 - 32} fontSize={17} fill="var(--link-4)">where the {kind === "forward" ? "forward" : "reverse"} KL penalty comes from</text>
          <line x1={10} x2={470} y1={SY0} y2={SY0} stroke="var(--line)" />
          <path d={penPath} fill="none" stroke="var(--link-4)" strokeWidth={2.5} />
        </g>
        {/* score bars */}
        {[
          { k: "forward" as const, v: fwd, c: "var(--link-2)", l: lf, label: "forward KL" },
          { k: "reverse" as const, v: rev, c: "var(--link-4)", l: lr, label: "reverse KL" },
        ].map(({ k, v, c, l, label }, i) => (
          <g key={k} {...l.props} onClick={() => setKind(k)} className="cursor-pointer">
            <text x={10} y={SY0 + 40 + i * 30} fontSize={17} fill={c} fontWeight={kind === k ? 700 : 400}>{label}</text>
            <rect x={170} y={SY0 + 24 + i * 30} width={BAR} height={22} rx={3} fill="none" stroke="var(--line)" />
            <rect x={170} y={SY0 + 24 + i * 30} width={bar(v)} height={22} rx={3} fill={c} fillOpacity={l.on ? 1 : 0.8} />
            <text x={170 + Math.min(BAR - 4, bar(v) + 6)} y={SY0 + 40 + i * 30} fill="var(--ink)" textAnchor={bar(v) > BAR - 50 ? "end" : "start"} className="font-mono" fontSize={16}>{fmt(v, 3)}</text>
          </g>
        ))}
      </svg>
      <p className="font-mono text-sm tabular-nums text-muted" aria-live="off">
        moment match (best for forward KL): centre {fmt(momentMatch(p)[0])}, width {fmt(momentMatch(p)[1])} · ELBO = −KL(q‖p) = {fmt(-rev, 3)} (p normalised, so log Z = 0)
      </p>
    </Frame>
  );
}

export const demo: KLFitterProps = { gap: 4 };
