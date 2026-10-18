"use client";
// @visual view
// @height 640
import { useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../shared";
import { KERNELS_1D, KERNELS_2D, conv1d, conv1dTerms, conv2d, conv2dTerms, type Img } from "@/lib/math/ml";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

type K1 = keyof typeof KERNELS_1D;
type K2 = keyof typeof KERNELS_2D;
type Sig = "step" | "spike" | "pulse" | "noisy";
const N = 16;
const SIGNALS: Record<Sig, { label: string; s: number[] }> = {
  step: { label: "Step", s: Array.from({ length: N }, (_, i) => (i < 8 ? 0 : 1)) },
  spike: { label: "Spike", s: Array.from({ length: N }, (_, i) => (i === 7 ? 1 : 0)) },
  pulse: { label: "Pulse", s: Array.from({ length: N }, (_, i) => (i >= 5 && i <= 10 ? 1 : 0)) },
  // a ramp with fixed "noise" so it renders identically on server and client
  noisy: { label: "Noisy ramp", s: [0.1, -0.1, 0.3, 0.1, 0.5, 0.3, 0.7, 0.4, 0.9, 0.6, 1.0, 0.8, 1.1, 0.9, 1.2, 1.1] },
};
type Pic = "square" | "smile" | "stripe" | "diagonal";
const G = 10;
const grid = (f: (y: number, x: number) => number): Img => Array.from({ length: G }, (_, y) => Array.from({ length: G }, (_, x) => f(y, x)));
const SMILE = ["..........", "..........", "..##..##..", "..##..##..", "..........", ".#......#.", "..#....#..", "...####...", "..........", ".........."];
const PICS: Record<Pic, { label: string; img: Img }> = {
  square: { label: "Square", img: grid((y, x) => (y >= 3 && y <= 6 && x >= 3 && x <= 6 ? 1 : 0)) },
  smile: { label: "Smiley", img: grid((y, x) => (SMILE[y][x] === "#" ? 1 : 0)) },
  stripe: { label: "Half & half", img: grid((_, x) => (x >= 5 ? 1 : 0)) },
  diagonal: { label: "Diagonal", img: grid((y, x) => (x >= y ? 1 : 0)) },
};

export type ConvolutionSlideProps = {
  /** Which demos: "1d" (signal ⊛ kernel, sliding) and/or "2d" (image ⊛ 3×3 kernel). Default both. */
  parts?: ("1d" | "2d")[];
  signal?: Sig;
  kernel?: K1;
  /** 1D output position n shown first (0–15). */
  n?: number;
  image?: Pic;
  kernel2d?: K2;
  /** 2D: the selected output pixel [row, col]. */
  cell?: [number, number];
  title?: string;
  /**
   * Visual exercise. `on`: "n" (output position), "y" (output value at n), "pixel" (selected output pixel value in 2D),
   * "row" | "col" (selected pixel), "lit" (number of lit input pixels).
   */
  task?: TaskSpec & { on?: "n" | "y" | "pixel" | "row" | "col" | "lit" };
};

/**
 * ConvolutionSlide — convolution as "flip, slide, multiply, add". 1D: a 16-sample signal (blue) and a kernel
 * (yellow, drawn flipped under the samples it touches); every product appears, and their sum is output yₙ (accent),
 * built up as the kernel slides (slider or play). 2D: a 10×10 pixel image ⊛ a 3×3 kernel (blur, sharpen, edges,
 * Sobel). Click / arrow-key a pixel of either image to see the 3×3 patch, the nine products and their sum; Space or a
 * click on the input toggles that pixel. Output colours: brighter = larger, blue = negative.
 * Links: "signal" (1 blue), "kernel" (3 yellow), "output" (5 accent), "products" (2 green).
 */
export function ConvolutionSlide({ parts = ["1d", "2d"], signal = "step", kernel = "average", n: n0 = 7, image = "square", kernel2d = "blur", cell = [3, 3], title = "Convolution: flip, slide, multiply, add", task }: ConvolutionSlideProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  // 1D
  const [sig, setSig] = useState<Sig>(signal);
  const [k1, setK1] = useState<K1>(kernel);
  const [n, setN] = useState(n0);
  const [playing, setPlaying] = useState(false);
  const [acc, setAcc] = useState(0);
  const s = SIGNALS[sig].s;
  const k = KERNELS_1D[k1].k;
  const y = useMemo(() => conv1d(s, k), [s, k]);
  const terms = conv1dTerms(s, k, n);
  // 2D
  const [img, setImg] = useState<Img>(PICS[image].img);
  const [pic, setPic] = useState<Pic | null>(image);
  const [k2, setK2] = useState<K2>(kernel2d);
  const [cur, setCur] = useState<[number, number]>(cell);
  const out = useMemo(() => conv2d(img, KERNELS_2D[k2].k), [img, k2]);
  const pt = conv2dTerms(img, KERNELS_2D[k2].k, cur[0], cur[1]);

  useRaf(playing, (dt) => {
    const a = acc + dt;
    if (a < 0.5) return setAcc(a);
    setAcc(0);
    if (n >= N - 1) {
      setPlaying(false);
      announce("The kernel reached the end of the signal.");
    } else setN(n + 1);
  });

  const lit = img.flat().filter((v) => v > 0).length;
  const on = task?.on ?? "n";
  const tv: Record<string, number> = { n, y: y[n], pixel: out[cur[0]][cur[1]], row: cur[0], col: cur[1], lit };
  const done = useTask(task, tv[on] ?? NaN);

  const desc =
    (parts.includes("1d") ? `1D: ${SIGNALS[sig].label} signal convolved with ${KERNELS_1D[k1].label} [${k.map((v) => fmt(v, 3)).join(", ")}]. At n = ${n} the products ${terms.map((t) => fmt(t.product, 3)).join(" + ")} sum to ${fmt(y[n], 3)}. ` : "") +
    (parts.includes("2d") ? `2D: ${KERNELS_2D[k2].label} on a 10 by 10 image with ${lit} lit pixels; output pixel row ${cur[0] + 1}, column ${cur[1] + 1} = ${fmt(out[cur[0]][cur[1]], 3)}.` : "");

  return (
    <Frame title={title} desc={desc}>
      <TaskBanner task={task} done={done} />
      {parts.includes("1d") && (
        <div className="mb-4">
          <Slide1D s={s} k={k} y={y} n={n} terms={terms} />
          <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-3">
            <Slider label="n" value={n} min={0} max={N - 1} onChange={(v) => { setN(v); setPlaying(false); }} color="var(--link-5)" />
            <PlayButton playing={playing} onToggle={() => { if (reduced) return setN(N - 1); if (!playing && n >= N - 1) setN(0); setPlaying((p) => !p); }} />
            <div className="flex flex-wrap gap-2" role="group" aria-label="Signal">
              {(Object.keys(SIGNALS) as Sig[]).map((q) => (
                <Button key={q} pressed={sig === q} onClick={() => setSig(q)}>
                  {SIGNALS[q].label}
                </Button>
              ))}
            </div>
            <div className="flex flex-wrap gap-2" role="group" aria-label="Kernel">
              {(Object.keys(KERNELS_1D) as K1[]).map((q) => (
                <Button key={q} pressed={k1 === q} onClick={() => setK1(q)}>
                  {KERNELS_1D[q].label}
                </Button>
              ))}
            </div>
          </div>
        </div>
      )}
      {parts.includes("2d") && (
        <div>
          <Image2D
            img={img}
            out={out}
            kernel={KERNELS_2D[k2].k}
            cur={cur}
            terms={pt}
            onCur={(c) => {
              setCur(c);
              announce(`Output pixel row ${c[0] + 1}, column ${c[1] + 1}: ${fmt(conv2d(img, KERNELS_2D[k2].k)[c[0]][c[1]], 3)}`);
            }}
            onToggle={(c) => {
              setImg((im) => im.map((row, yy) => row.map((v, xx) => (yy === c[0] && xx === c[1] ? 1 - v : v))));
              setPic(null);
            }}
          />
          <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-3">
            <div className="flex flex-wrap gap-2" role="group" aria-label="Image">
              {(Object.keys(PICS) as Pic[]).map((q) => (
                <Button key={q} pressed={pic === q} onClick={() => { setImg(PICS[q].img); setPic(q); }}>
                  {PICS[q].label}
                </Button>
              ))}
            </div>
            <div className="flex flex-wrap gap-2" role="group" aria-label="3 by 3 kernel">
              {(Object.keys(KERNELS_2D) as K2[]).map((q) => (
                <Button key={q} pressed={k2 === q} onClick={() => { setK2(q); announce(`${KERNELS_2D[q].label} kernel`); }}>
                  {KERNELS_2D[q].label}
                </Button>
              ))}
            </div>
          </div>
        </div>
      )}
    </Frame>
  );
}

function Slide1D({ s, k, y, n, terms }: { s: number[]; k: number[]; y: number[]; n: number; terms: ReturnType<typeof conv1dTerms> }) {
  const sL = useLink("signal");
  const kL = useLink("kernel");
  const oL = useLink("output");
  const pL = useLink("products");
  const W = 420;
  const H = 300;
  const X = (i: number) => 34 + i * 24;
  const S0 = 70; // signal baseline
  const K0 = 150; // kernel baseline
  const O0 = 265; // output baseline
  const sc = 38;
  const h = Math.floor((k.length - 1) / 2);
  const kmax = Math.max(...k.map(Math.abs), 1e-9);
  const ks = 30 / kmax;
  return (
    <div className="overflow-x-auto" tabIndex={0} role="group" aria-label="Sliding convolution">
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full max-w-2xl" style={{ minWidth: 380 }} role="img" aria-label={`Kernel at n = ${n}; output ${fmt(y[n], 3)}`}>
        <text x={4} y={S0 - 46} fontSize={12} fill="var(--link-1)">signal s</text>
        <text x={4} y={K0 - 38} fontSize={12} fill="var(--link-3)">kernel k, flipped</text>
        <text x={4} y={O0 - 52} fontSize={12} fill="var(--link-5)">output (s ⊛ k)ₙ</text>
        {/* window */}
        <rect x={X(n - h) - 11} y={S0 - 46} width={k.length * 24 - 2} height={K0 - S0 + 84} rx={8} fill="var(--link-5)" fillOpacity={0.08} stroke="var(--link-5)" strokeOpacity={0.5} />
        {[S0, K0, O0].map((b) => (
          <line key={b} x1={X(0) - 12} x2={X(N - 1) + 12} y1={b} y2={b} stroke="var(--line)" />
        ))}
        <g {...sL.props}>
          {s.map((v, i) => (
            <g key={i}>
              <line x1={X(i)} x2={X(i)} y1={S0} y2={S0 - v * sc} stroke="var(--link-1)" strokeWidth={sL.on ? 4 : 2.5} />
              <circle cx={X(i)} cy={S0 - v * sc} r={3.5} fill="var(--link-1)" />
            </g>
          ))}
        </g>
        <g {...kL.props}>
          {terms.map((t) => (
            <g key={t.j}>
              <line x1={X(t.m)} x2={X(t.m)} y1={K0} y2={K0 - t.k * ks} stroke="var(--link-3)" strokeWidth={kL.on ? 4 : 2.5} />
              <circle cx={X(t.m)} cy={K0 - t.k * ks} r={3.5} fill="var(--link-3)" />
              <text x={X(t.m)} y={K0 + 15} fontSize={10.5} textAnchor="middle" fill="var(--link-3)">{short(t.k)}</text>
            </g>
          ))}
        </g>
        <g {...pL.props}>
          {terms.map((t) => (
            <text key={t.j} x={X(t.m)} y={K0 + 31} fontSize={10.5} textAnchor="middle" fill="var(--link-2)" fontWeight={pL.on ? 700 : 400}>
              {short(t.product)}
            </text>
          ))}
        </g>
        <g {...oL.props}>
          {y.map((v, i) =>
            i <= n ? (
              <g key={i}>
                <line x1={X(i)} x2={X(i)} y1={O0} y2={O0 - v * sc} stroke="var(--link-5)" strokeWidth={i === n ? 4 : 2.5} strokeOpacity={i === n ? 1 : 0.7} />
                <circle cx={X(i)} cy={O0 - v * sc} r={i === n ? 5 : 3.5} fill="var(--link-5)" />
              </g>
            ) : null,
          )}
        </g>
        <line x1={X(n)} x2={X(n)} y1={K0 + 36} y2={O0 - y[n] * sc - 8} stroke="var(--link-5)" strokeDasharray="2 3" />
      </svg>
      <p className="mt-1 font-mono text-sm">
        <span style={{ color: "var(--link-5)" }}>y{sub(n)}</span> = {terms.map((t, i) => (
          <span key={t.j}>
            {i > 0 && " + "}
            <span style={{ color: "var(--link-1)" }}>{fmt(t.s, 2)}</span>·<span style={{ color: "var(--link-3)" }}>{fmt(t.k, 2)}</span>
          </span>
        ))}{" "}
        = <span style={{ color: "var(--link-5)" }}>{fmt(y[n], 3)}</span>
      </p>
    </div>
  );
}

const SUBS = "₀₁₂₃₄₅₆₇₈₉";
/** Compact label: 0.33 → .33, −0.5 → −.5 (fits under 24-px sample spacing). */
const short = (v: number) => fmt(v, 2).replace(/^(−?)0\./, "$1.");
const sub = (n: number) => String(n).split("").map((d) => SUBS[+d]).join("");

function Image2D({ img, out, kernel, cur, terms, onCur, onToggle }: { img: Img; out: Img; kernel: Img; cur: [number, number]; terms: ReturnType<typeof conv2dTerms>; onCur: (c: [number, number]) => void; onToggle: (c: [number, number]) => void }) {
  const sL = useLink("signal");
  const kL = useLink("kernel");
  const oL = useLink("output");
  const pL = useLink("products");
  const C = 22;
  const S = G * C;
  const key = (e: React.KeyboardEvent) => {
    const d: Record<string, [number, number]> = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0] };
    if (d[e.key]) {
      e.preventDefault();
      onCur([Math.min(G - 1, Math.max(0, cur[0] + d[e.key][0])), Math.min(G - 1, Math.max(0, cur[1] + d[e.key][1]))]);
    } else if (e.key === " " || e.key === "Enter") {
      e.preventDefault();
      onToggle(cur);
    }
  };
  const cellAt = (e: React.MouseEvent<SVGSVGElement>): [number, number] => {
    const r = e.currentTarget.getBoundingClientRect();
    return [Math.min(G - 1, Math.floor(((e.clientY - r.top) / r.height) * G)), Math.min(G - 1, Math.floor(((e.clientX - r.left) / r.width) * G))];
  };
  const shade = (v: number) => (v >= 0 ? { fill: "var(--ink)", opacity: Math.min(1, v) } : { fill: "var(--link-1)", opacity: Math.min(1, -v) });
  const patch = (
    <rect x={(cur[1] - 1) * C} y={(cur[0] - 1) * C} width={3 * C} height={3 * C} fill="none" stroke="var(--link-3)" strokeWidth={kL.on ? 4 : 2.5} />
  );
  return (
    <div
      role="group"
      tabIndex={0}
      onKeyDown={key}
      aria-label={`Image convolution. Arrow keys move the selected pixel (row ${cur[0] + 1}, column ${cur[1] + 1}); Space toggles the input pixel there.`}
      className="rounded-xl outline-offset-4"
    >
      <div className="flex flex-wrap items-start justify-center gap-4">
        <div className="w-[min(100%,15rem)]">
          <p className="mb-1 text-xs" style={{ color: "var(--link-1)" }}>input (click to paint)</p>
          <svg viewBox={`-2 -2 ${S + 4} ${S + 4}`} className="w-full cursor-pointer rounded border border-line bg-surface" aria-hidden onClick={(e) => { const c = cellAt(e); onCur(c); onToggle(c); }} {...sL.props}>
            {img.map((row, yy) => row.map((v, xx) => (
                <g key={`${yy}-${xx}`}>
                  <rect x={xx * C} y={yy * C} width={C - 1} height={C - 1} fill="var(--surface-2)" />
                  <rect x={xx * C} y={yy * C} width={C - 1} height={C - 1} {...shade(v)} />
                </g>
              )))}
            {patch}
          </svg>
        </div>
        <div className="w-[min(100%,10rem)] self-center">
          <p className="mb-1 text-xs" style={{ color: "var(--link-3)" }}>kernel (3×3)</p>
          <table className="w-full border-collapse font-mono text-xs" {...kL.props}>
            <tbody>
              {kernel.map((row, i) => (
                <tr key={i}>
                  {row.map((w, j) => (
                    <td key={j} className="border border-line px-1 py-1 text-center" style={{ color: "var(--link-3)" }}>
                      {Math.abs(w) < 1 && w !== 0 ? fmt(w, 3) : fmt(w)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-2 text-xs" style={{ color: "var(--link-2)" }} {...pL.props}>
            9 products (patch × flipped kernel):
          </p>
          <table className="w-full border-collapse font-mono text-[0.65rem]">
            <tbody>
              {[0, 1, 2].map((i) => (
                <tr key={i}>
                  {terms.slice(3 * i, 3 * i + 3).map((t) => (
                    <td key={`${t.dy}${t.dx}`} className="border border-line px-0.5 py-0.5 text-center" style={{ color: "var(--link-2)" }}>
                      {fmt(t.product, 2)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-1 font-mono text-sm">
            sum = <span style={{ color: "var(--link-5)" }}>{fmt(out[cur[0]][cur[1]], 3)}</span>
          </p>
        </div>
        <div className="w-[min(100%,15rem)]">
          <p className="mb-1 text-xs" style={{ color: "var(--link-5)" }}>output (click a pixel)</p>
          <svg viewBox={`-2 -2 ${S + 4} ${S + 4}`} className="w-full cursor-pointer rounded border border-line bg-surface" aria-hidden onClick={(e) => onCur(cellAt(e))} {...oL.props}>
            {out.map((row, yy) => row.map((v, xx) => (
                <g key={`${yy}-${xx}`}>
                  <rect x={xx * C} y={yy * C} width={C - 1} height={C - 1} fill="var(--surface-2)" />
                  <rect x={xx * C} y={yy * C} width={C - 1} height={C - 1} {...shade(v)} />
                </g>
              )))}
            <rect x={cur[1] * C - 1} y={cur[0] * C - 1} width={C + 1} height={C + 1} fill="none" stroke="var(--link-5)" strokeWidth={oL.on ? 4 : 2.5} />
          </svg>
        </div>
      </div>
      <p className="mt-2 text-xs text-muted">Stronger ink = bigger value; blue = negative.</p>
    </div>
  );
}

export const demo: ConvolutionSlideProps = { parts: ["1d", "2d"] };
