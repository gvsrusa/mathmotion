"use client";
// Shared building blocks for the complex-analysis visuals (not a visual itself: no @visual tag).
// A <ComplexStage> paints a domain-coloured canvas for f over a box and lays an SVG overlay on
// top, in the same coordinates (viewBox = W × H pixels, y up in maths coordinates).
import { useEffect, useRef } from "react";
import { c, type Complex } from "@/lib/math/complex";
import { domainColor, type CFn } from "@/lib/math/complexfn";
import { fmt } from "../shared";

export type Box = { x: [number, number]; y: [number, number] };

export function boxScale(box: Box, W: number, H: number) {
  const kx = W / (box.x[1] - box.x[0]);
  const ky = H / (box.y[1] - box.y[0]);
  return {
    X: (x: number) => (x - box.x[0]) * kx,
    Y: (y: number) => H - (y - box.y[0]) * ky,
    toZ: (px: number, py: number): Complex => c(box.x[0] + px / kx, box.y[0] + (H - py) / ky),
    kx,
    ky,
  };
}

/** "a + bi" with typographic minus. */
export function fmtC(z: Complex, d = 3): string {
  if (!Number.isFinite(z.re) || !Number.isFinite(z.im)) return "∞";
  const re = fmt(z.re, d);
  const im = fmt(Math.abs(z.im), d);
  if (im === "0") return re;
  const sign = z.im < 0 ? "−" : "+";
  if (re === "0") return `${z.im < 0 ? "−" : ""}${im === "1" ? "" : im}i`;
  return `${re} ${sign} ${im === "1" ? "" : im}i`;
}

/**
 * Domain-coloured canvas for f over `box`, `res` pixels wide. Renders a coarse preview at once,
 * then the full image a few rows per frame so sliders stay responsive even for ζ(s).
 */
export function DomainCanvas({ f, box, res = 260, aspect, contours = true, dim = 0 }: { f: CFn | null | undefined; box: Box; res?: number; aspect?: number; contours?: boolean; dim?: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const key = `${box.x.join()}|${box.y.join()}|${res}|${aspect}|${contours}|${dim}`;
  useEffect(() => {
    const cv = ref.current;
    if (!cv || !f) return;
    const W = res;
    const H = Math.max(1, Math.round(res * (aspect ?? (box.y[1] - box.y[0]) / (box.x[1] - box.x[0]))));
    cv.width = W;
    cv.height = H;
    const ctx = cv.getContext("2d");
    if (!ctx) return;
    const img = ctx.createImageData(W, H);
    const d = img.data;
    const keep = 1 - dim;
    const px = (i: number, j: number) => {
      const z = c(box.x[0] + ((i + 0.5) / W) * (box.x[1] - box.x[0]), box.y[1] - ((j + 0.5) / H) * (box.y[1] - box.y[0]));
      const [r, g, b] = domainColor(f(z), contours);
      return [r * keep, g * keep, b * keep];
    };
    // coarse preview (every 6th pixel, blocky)
    const step = 6;
    for (let j = 0; j < H; j += step)
      for (let i = 0; i < W; i += step) {
        const [r, g, b] = px(i, j);
        for (let jj = j; jj < Math.min(H, j + step); jj++)
          for (let ii = i; ii < Math.min(W, i + step); ii++) {
            const k = 4 * (jj * W + ii);
            d[k] = r;
            d[k + 1] = g;
            d[k + 2] = b;
            d[k + 3] = 255;
          }
      }
    ctx.putImageData(img, 0, 0);
    let row = 0;
    let raf = 0;
    const work = () => {
      const t0 = performance.now();
      while (row < H && performance.now() - t0 < 10) {
        for (let i = 0; i < W; i++) {
          const [r, g, b] = px(i, row);
          const k = 4 * (row * W + i);
          d[k] = r;
          d[k + 1] = g;
          d[k + 2] = b;
        }
        row++;
      }
      ctx.putImageData(img, 0, 0);
      if (row < H) raf = requestAnimationFrame(work);
    };
    raf = requestAnimationFrame(work);
    return () => cancelAnimationFrame(raf);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [f, key]);
  return <canvas ref={ref} aria-hidden className="absolute inset-0 h-full w-full" />;
}

/** Canvas + SVG overlay in one box. Overlay children draw in pixel coordinates of W × H. */
export function ComplexStage({
  f,
  box,
  W = 400,
  H,
  res,
  contours = true,
  dim = 0,
  label,
  children,
  svgRef,
  onPointerDown,
  onPointerMove,
  onPointerUp,
  maxWidth = 520,
}: {
  f: CFn | null | undefined;
  box: Box;
  W?: number;
  H?: number;
  res?: number;
  contours?: boolean;
  dim?: number;
  label: string;
  children?: React.ReactNode;
  svgRef?: React.Ref<SVGSVGElement>;
  onPointerDown?: (e: React.PointerEvent<SVGSVGElement>) => void;
  onPointerMove?: (e: React.PointerEvent<SVGSVGElement>) => void;
  onPointerUp?: (e: React.PointerEvent<SVGSVGElement>) => void;
  maxWidth?: number;
}) {
  const h = H ?? Math.round((W * (box.y[1] - box.y[0])) / (box.x[1] - box.x[0]));
  return (
    <div className="relative mx-auto w-full overflow-hidden rounded-xl border border-line bg-surface-2" style={{ maxWidth, aspectRatio: `${W} / ${h}` }}>
      <DomainCanvas f={f} box={box} res={res ?? Math.min(W, 320)} aspect={h / W} contours={contours} dim={dim} />
      <svg
        ref={svgRef}
        viewBox={`0 0 ${W} ${h}`}
        className="absolute inset-0 h-full w-full touch-none select-none"
        role="group"
        aria-label={label}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
      >
        {children}
      </svg>
    </div>
  );
}

/** Thin axes through 0 (if inside the box) drawn with a halo so they read on any colour. */
export function Axes({ box, W, H }: { box: Box; W: number; H: number }) {
  const s = boxScale(box, W, H);
  return (
    <g aria-hidden strokeWidth={1}>
      {box.y[0] < 0 && box.y[1] > 0 && <line x1={0} x2={W} y1={s.Y(0)} y2={s.Y(0)} stroke="var(--surface)" strokeOpacity={0.55} />}
      {box.x[0] < 0 && box.x[1] > 0 && <line y1={0} y2={H} x1={s.X(0)} x2={s.X(0)} stroke="var(--surface)" strokeOpacity={0.55} />}
    </g>
  );
}

/** Text with a contrasting outline (readable on top of domain colouring in both themes). */
export function HaloText({ children, ...p }: React.SVGProps<SVGTextElement>) {
  return (
    <text paintOrder="stroke" stroke="var(--surface)" strokeWidth={4} strokeLinejoin="round" fill="var(--ink)" fontSize={15} {...p}>
      {children}
    </text>
  );
}

/** Keyboard + pointer draggable point (role="slider" on the real part, value text = the complex number). */
export function ZHandle({
  at,
  X,
  Y,
  label,
  color = "var(--accent)",
  r = 8,
  step = 0.05,
  onMove,
  onDragStart,
  onKeyMove,
}: {
  at: Complex;
  X: (x: number) => number;
  Y: (y: number) => number;
  label: string;
  color?: string;
  r?: number;
  step?: number;
  onMove: (z: Complex) => void;
  onDragStart?: (e: React.PointerEvent) => void;
  onKeyMove?: () => void;
}) {
  return (
    <g
      role="slider"
      tabIndex={0}
      aria-label={label}
      aria-valuenow={Number(at.re.toFixed(3))}
      aria-valuetext={fmtC(at, 2)}
      className="cursor-grab outline-none [&:focus-visible>circle:first-child]:stroke-[var(--accent)]"
      onPointerDown={(e) => {
        e.stopPropagation();
        onDragStart?.(e);
      }}
      onKeyDown={(e) => {
        const s = e.shiftKey ? step * 5 : step;
        const d: Record<string, [number, number]> = { ArrowLeft: [-s, 0], ArrowRight: [s, 0], ArrowUp: [0, s], ArrowDown: [0, -s] };
        const v = d[e.key];
        if (!v) return;
        e.preventDefault();
        onMove(c(at.re + v[0], at.im + v[1]));
        onKeyMove?.();
      }}
    >
      <circle cx={X(at.re)} cy={Y(at.im)} r={r + 6} fill="transparent" stroke="transparent" strokeWidth={3} />
      <circle cx={X(at.re)} cy={Y(at.im)} r={r} fill={color} stroke="var(--surface)" strokeWidth={2.5} />
    </g>
  );
}
