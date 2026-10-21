"use client";
// @visual view
// @height 980
import { useMemo, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { convOut, convParams } from "@/lib/ml/cnn";
import { GRIDS, KERNELS, SCENES, convGrid, convTerms, renderScene, resizeKernel, toGrey, type GridName, type KernelName, type SceneName } from "@/lib/ml/vision";
import { MapCanvas } from "./visionKit";

const PHOTO = 64;

export type KernelPlaygroundProps = {
  image?: GridName;
  kernel?: KernelName;
  /** Kernel size 1, 3 or 5. */
  k?: 1 | 3 | 5;
  stride?: number;
  pad?: number;
  bias?: number;
  relu?: boolean;
  /** Picture for the "on a real picture" panel. Default "sunset". */
  photo?: SceneName;
  /** Show the C_in / C_out parameter calculator. Default true. */
  calculator?: boolean;
  title?: string;
  /**
   * on: "out" (output width), "value" (selected output pixel), "max" (largest output value), "k", "stride", "pad",
   * "params" (weights + biases of the layer in the calculator), "cells" (output pixels = out²).
   */
  task?: TaskSpec & { on?: "out" | "value" | "max" | "k" | "stride" | "pad" | "params" | "cells" };
};

/**
 * KernelPlayground — a convolutional layer, piece by piece. An 8×8 input grid (blue), optional zero padding (pink
 * dashed ring), and a k×k kernel (yellow) whose weights you type or pick from presets (blur, sharpen, outline, Sobel
 * edges, emboss). The window slides with your stride (green): pick any output pixel (accent) to see its k² products and
 * sum (+ bias, then optional ReLU). The output size follows ⌊(n + 2p − k)/s⌋ + 1 live, the same kernel runs on a 64×64
 * picture so you can see what it does, and a calculator gives the parameters of a whole layer with C_in → C_out channels.
 * Keyboard: arrow keys on the output grid move the selected pixel. Links: "input" (1), "kernel" (3), "output" (5),
 * "pad" (4), "stride" (2), "bias" (3).
 */
export function KernelPlayground({ image = "plus", kernel = "edges", k = 3, stride = 1, pad = 0, bias = 0, relu = false, photo = "sunset", calculator = true, title = "Build a convolution layer", task }: KernelPlaygroundProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const [img, setImg] = useState<GridName>(image);
  const [K, setK] = useState<number[][]>(() => resizeKernel(KERNELS[kernel].k, k));
  const [preset, setPreset] = useState<KernelName | null>(kernel);
  const [s, setS] = useState(stride);
  const [p, setP] = useState(pad);
  const [b, setB] = useState(bias);
  const [r, setR] = useState(relu);
  const [ph, setPh] = useState<SceneName>(photo);
  const [cin, setCin] = useState(3);
  const [cout, setCout] = useState(16);
  const [cur, setCur] = useState<[number, number]>([0, 0]);
  const [playing, setPlaying] = useState(false);
  const [acc, setAcc] = useState(0);
  const lIn = useLink("input");
  const lK = useLink("kernel");
  const lO = useLink("output");
  const lP = useLink("pad");
  const lS = useLink("stride");
  const lB = useLink("bias");

  const grid = GRIDS[img].img;
  const n = grid.length;
  const ks = K.length;
  const out = useMemo(() => convGrid(grid, K, s, p, b, r), [grid, K, s, p, b, r]);
  const m = out.length;
  const c: [number, number] = [Math.min(cur[0], Math.max(0, m - 1)), Math.min(cur[1], Math.max(0, m - 1))];
  const terms = m ? convTerms(grid, K, s, p, c[0], c[1]) : [];
  const raw = terms.reduce((t, q) => t + q.v * q.w, 0) + b;
  const val = m ? out[c[0]][c[1]] : NaN;

  const photoIn = useMemo(() => {
    const g = toGrey(renderScene(ph, PHOTO));
    return Array.from({ length: PHOTO }, (_, y) => Array.from(g.subarray(y * PHOTO, (y + 1) * PHOTO)));
  }, [ph]);
  const photoInFlat = useMemo(() => Float32Array.from(photoIn.flat()), [photoIn]);
  const photoOut = useMemo(() => convGrid(photoIn, K, s, p, b, r), [photoIn, K, s, p, b, r]);
  const photoFlat = useMemo(() => Float32Array.from(photoOut.flat()), [photoOut]);
  const photoScale = useMemo(() => Math.max(1e-6, ...Array.from(photoFlat).map(Math.abs)), [photoFlat]);

  useRaf(playing, (dt) => {
    const a = acc + dt;
    if (a < 0.45) return setAcc(a);
    setAcc(0);
    const idx = c[0] * m + c[1] + 1;
    if (idx >= m * m) {
      setPlaying(false);
      announce("The kernel visited every position.");
    } else setCur([Math.floor(idx / m), idx % m]);
  });

  const params = convParams(cin, cout, ks);
  const tv: Record<string, number> = { out: m, value: val, max: m ? Math.max(...out.flat()) : NaN, k: ks, stride: s, pad: p, params, cells: m * m };
  const done = useTask(task, tv[task?.on ?? "out"]);

  const setW = (i: number, j: number, v: number) => {
    setK((old) => old.map((row, y) => row.map((w, x) => (y === i && x === j ? v : w))));
    setPreset(null);
  };
  const setSize = (nk: number) => {
    setK(preset ? resizeKernel(KERNELS[preset].k, nk) : resizeKernel(K, nk));
    if (nk !== 3 && preset && !["identity", "blur"].includes(preset)) setPreset(null);
    if (nk === 5 && preset === "blur") setK(Array.from({ length: 5 }, () => Array(5).fill(1 / 25)));
  };

  // SVG geometry: padded input on the left, output on the right
  const C = 26;
  const P = n + 2 * p;
  const inW = P * C;
  const outC = Math.max(18, Math.min(30, Math.floor(200 / Math.max(1, m))));
  const outW = Math.max(1, m) * outC;
  const shade = (v: number, sc = 1) => (v >= 0 ? { fill: "var(--ink)", fillOpacity: Math.min(1, v / sc) } : { fill: "var(--link-1)", fillOpacity: Math.min(1, -v / sc) });
  const oMax = Math.max(1e-6, ...out.flat().map(Math.abs));
  const wy = c[0] * s;
  const wx = c[1] * s;

  const onKey = (e: React.KeyboardEvent) => {
    const d: Record<string, [number, number]> = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0] };
    if (!d[e.key] || !m) return;
    e.preventDefault();
    const nc: [number, number] = [Math.max(0, Math.min(m - 1, c[0] + d[e.key][0])), Math.max(0, Math.min(m - 1, c[1] + d[e.key][1]))];
    setCur(nc);
    announce(`Output row ${nc[0] + 1}, column ${nc[1] + 1}: ${fmt(out[nc[0]][nc[1]], 2)}`);
  };
  const pickOut = (e: React.PointerEvent<SVGSVGElement>) => {
    const rc = e.currentTarget.getBoundingClientRect();
    setCur([Math.min(m - 1, Math.floor(((e.clientY - rc.top) / rc.height) * m)), Math.min(m - 1, Math.floor(((e.clientX - rc.left) / rc.width) * m))]);
    setPlaying(false);
  };

  const desc = `Input ${n} by ${n}, padding ${p}, kernel ${ks} by ${ks}${preset ? ` (${KERNELS[preset].label})` : ""}, stride ${s}, bias ${fmt(b, 2)}${r ? ", ReLU on" : ""}. Output ${m} by ${m}. Selected output row ${c[0] + 1}, column ${c[1] + 1} = ${fmt(val, 3)}.`;

  return (
    <Frame title={title} desc={desc}>
      <TaskBanner task={task} done={done} />
      <div className="flex flex-wrap items-start justify-center gap-4">
        <div className="w-[min(100%,16rem)]">
          <p className="mb-1 text-xs" style={{ color: "var(--link-1)" }}>input {n}×{n}{p > 0 && <span style={{ color: "var(--link-4)" }}> + padding {p}</span>}</p>
          <svg viewBox={`-3 -3 ${inW + 6} ${inW + 6}`} className="w-full" aria-hidden>
            {Array.from({ length: P }, (_, yy) =>
              Array.from({ length: P }, (_, xx) => {
                const y = yy - p;
                const x = xx - p;
                const padded = y < 0 || x < 0 || y >= n || x >= n;
                return (
                  <g key={`${yy}-${xx}`}>
                    <rect x={xx * C} y={yy * C} width={C - 2} height={C - 2} rx={3} fill="var(--surface-2)" stroke={padded ? "var(--link-4)" : "none"} strokeDasharray={padded ? "3 2" : undefined} strokeWidth={lP.on && padded ? 2.5 : 1} />
                    {!padded && <rect x={xx * C} y={yy * C} width={C - 2} height={C - 2} rx={3} {...shade(grid[y][x])} {...(x === 0 && y === 0 ? lIn.props : {})} />}
                    {padded && <text x={xx * C + C / 2 - 1} y={yy * C + C / 2 + 3} fontSize={9} textAnchor="middle" fill="var(--link-4)">0</text>}
                  </g>
                );
              }),
            )}
            {lIn.on && <rect x={p * C - 2} y={p * C - 2} width={n * C + 2} height={n * C + 2} fill="none" stroke="var(--link-1)" strokeWidth={3} />}
            {m > 0 && <rect x={wx * C - 2} y={wy * C - 2} width={ks * C + 2} height={ks * C + 2} rx={4} fill="var(--link-3)" fillOpacity={0.12} stroke="var(--link-3)" strokeWidth={lK.on ? 4 : 2.5} />}
            {m > 0 && s > 1 && c[1] + 1 < m && <path d={`M${wx * C + (ks * C) / 2} ${wy * C - 1} l${s * C} 0`} stroke="var(--link-2)" strokeWidth={lS.on ? 4 : 2.5} />}
          </svg>
        </div>
        <div className="w-[min(100%,12rem)] self-center" {...lK.props}>
          <p className="mb-1 text-xs" style={{ color: "var(--link-3)" }}>kernel {ks}×{ks} (type the weights)</p>
          <div className="grid gap-1" style={{ gridTemplateColumns: `repeat(${ks}, minmax(0, 1fr))` }}>
            {K.map((row, i) =>
              row.map((w, j) => (
                <input
                  key={`${i}-${j}`}
                  type="number"
                  step={0.5}
                  inputMode="decimal"
                  aria-label={`Kernel weight row ${i + 1}, column ${j + 1}`}
                  value={Number.isInteger(w) ? w : Number(w.toFixed(3))}
                  onChange={(e) => setW(i, j, Number(e.target.value) || 0)}
                  className="min-h-9 w-full min-w-0 rounded border bg-surface px-0.5 text-center font-mono text-xs"
                  style={{ borderColor: "var(--link-3)", color: "var(--link-3)", borderWidth: lK.on ? 2 : 1 }}
                />
              )),
            )}
          </div>
          {m > 0 && (
            <p className="mt-2 font-mono text-[11px] leading-snug">
              {terms.filter((q) => q.w !== 0).map((q, i) => (
                <span key={i}>
                  {i > 0 && " + "}
                  <span style={{ color: q.pad ? "var(--link-4)" : "var(--link-1)" }}>{fmt(q.v, 2)}</span>·<span style={{ color: "var(--link-3)" }}>{fmt(q.w, 2)}</span>
                </span>
              ))}
              {b !== 0 && <span {...lB.props}> + <span style={{ color: "var(--link-3)" }}>{fmt(b, 2)}</span></span>} = {fmt(raw, 3)}
              {r && <> → ReLU → </>}
              {r && <span style={{ color: "var(--link-5)" }}>{fmt(val, 3)}</span>}
            </p>
          )}
        </div>
        <div className="w-[min(100%,13rem)]">
          <p className="mb-1 text-xs" style={{ color: "var(--link-5)" }}>output {m}×{m} (pick a pixel)</p>
          {m > 0 ? (
            <div role="group" tabIndex={0} onKeyDown={onKey} aria-label={`Output grid, ${m} by ${m}. Arrow keys move the selected pixel; now row ${c[0] + 1}, column ${c[1] + 1}, value ${fmt(val, 2)}.`} className="rounded outline-offset-2">
              <svg viewBox={`-3 -3 ${outW + 6} ${outW + 6}`} className="w-full cursor-pointer" aria-hidden onPointerDown={pickOut} {...lO.props}>
                {out.map((row, y) =>
                  row.map((v, x) => (
                    <g key={`${y}-${x}`}>
                      <rect x={x * outC} y={y * outC} width={outC - 2} height={outC - 2} rx={3} fill="var(--surface-2)" />
                      <rect x={x * outC} y={y * outC} width={outC - 2} height={outC - 2} rx={3} {...shade(v, oMax)} />
                      {outC >= 22 && m <= 8 && <text x={x * outC + outC / 2 - 1} y={y * outC + outC / 2 + 3} fontSize={8} textAnchor="middle" fill={Math.abs(v) / oMax > 0.55 ? "var(--surface)" : "var(--muted)"}>{fmt(v, 1)}</text>}
                    </g>
                  )),
                )}
                <rect x={c[1] * outC - 2} y={c[0] * outC - 2} width={outC + 2} height={outC + 2} rx={4} fill="none" stroke="var(--link-5)" strokeWidth={lO.on ? 4 : 2.5} />
              </svg>
            </div>
          ) : (
            <p className="text-sm text-bad">The kernel does not fit: add padding or use a smaller kernel.</p>
          )}
        </div>
      </div>

      <p className="mt-2 text-center text-xs text-muted">Grids: brighter = bigger value, blue = negative, pink 0 = padding.</p>
      <p className="mt-1 text-center font-mono text-sm">
        output size = ⌊(<span style={{ color: "var(--link-1)" }}>{n}</span> + 2·<span style={{ color: "var(--link-4)" }}>{p}</span> − <span style={{ color: "var(--link-3)" }}>{ks}</span>) / <span style={{ color: "var(--link-2)" }}>{s}</span>⌋ + 1 = <span style={{ color: "var(--link-5)" }}>{convOut(n, ks, s, p)}</span>
      </p>

      <div className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-3">
        <div className="flex flex-wrap gap-2" role="group" aria-label="Kernel presets">
          {(Object.keys(KERNELS) as KernelName[]).map((q) => (
            <Button key={q} pressed={preset === q} onClick={() => { setK(resizeKernel(KERNELS[q].k, 3)); setPreset(q); announce(`${KERNELS[q].label} kernel`); }}>
              {KERNELS[q].label}
            </Button>
          ))}
        </div>
        <div className="flex flex-wrap gap-2" role="group" aria-label="Kernel size">
          {[1, 3, 5].map((q) => (
            <Button key={q} pressed={ks === q} onClick={() => setSize(q)}>
              {q}×{q}
            </Button>
          ))}
        </div>
        <Slider label="stride s" value={s} min={1} max={3} onChange={(v) => { setS(v); setCur([0, 0]); }} color="var(--link-2)" />
        <Slider label="padding p" value={p} min={0} max={2} onChange={(v) => { setP(v); setCur([0, 0]); }} color="var(--link-4)" />
        <Slider label="bias b" value={b} min={-3} max={3} step={0.5} onChange={setB} color="var(--link-3)" format={(v) => fmt(v, 1)} />
        <Button pressed={r} onClick={() => setR((v) => !v)}>ReLU {r ? "on" : "off"}</Button>
        <PlayButton playing={playing} onToggle={() => { if (reduced) return setCur([m - 1, m - 1]); if (!playing && c[0] * m + c[1] >= m * m - 1) setCur([0, 0]); setPlaying((v) => !v); }} />
        <div className="flex flex-wrap gap-2" role="group" aria-label="Input grid">
          {(Object.keys(GRIDS) as GridName[]).map((q) => (
            <Button key={q} pressed={img === q} onClick={() => setImg(q)}>
              {GRIDS[q].label}
            </Button>
          ))}
        </div>
      </div>

      <div className="mt-4 grid grid-cols-2 gap-3 rounded-xl border border-line p-3">
        <div className="col-span-2 flex items-start gap-3">
          <p className="text-sm text-muted">The same kernel, stride, padding, bias and ReLU on a real picture ({PHOTO}×{PHOTO} → {photoOut.length}×{photoOut.length}). Orange = positive, blue = negative.</p>
        </div>
        <figure className="m-0">
          <MapCanvas v={photoInFlat} n={PHOTO} mode="ink" className="aspect-square w-full rounded border border-line" />
          <figcaption className="mt-1 text-xs text-muted">input</figcaption>
        </figure>
        <figure className="m-0">
          {photoOut.length > 0 ? <MapCanvas v={photoFlat} n={photoOut.length} mode={preset === "identity" || preset === "blur" || preset === "gauss" ? "ink" : "signed"} scale={preset === "identity" || preset === "blur" || preset === "gauss" ? 1 : photoScale} className="aspect-square w-full rounded border border-line" /> : <div className="aspect-square w-full rounded border border-line" />}
          <figcaption className="mt-1 text-xs text-muted">output</figcaption>
        </figure>
        <div className="col-span-2 flex flex-wrap gap-2" role="group" aria-label="Picture">
          {(Object.keys(SCENES) as SceneName[]).map((q) => (
            <Button key={q} pressed={ph === q} onClick={() => setPh(q)}>
              {SCENES[q]}
            </Button>
          ))}
        </div>
      </div>

      {calculator && (
        <div className="mt-4 rounded-xl border border-line p-3 text-sm">
          <p className="mb-2 text-muted">A real layer has many input channels (C_in) and many filters (C_out). Each filter is a {ks}×{ks}×C_in block plus one bias.</p>
          <div className="flex flex-wrap gap-x-5 gap-y-2">
            <Slider label="C_in" value={cin} min={1} max={64} onChange={setCin} />
            <Slider label="C_out" value={cout} min={1} max={64} onChange={setCout} />
          </div>
          <p className="mt-2 font-mono text-xs">
            parameters = ({ks}·{ks}·{cin} + 1) · {cout} = <span className="text-accent">{params.toLocaleString("en-US")}</span> · output shape {convOut(PHOTO, ks, s, p)}×{convOut(PHOTO, ks, s, p)}×{cout} for a {PHOTO}×{PHOTO}×{cin} input
          </p>
          <p className="mt-1 font-mono text-xs text-muted">a dense layer between the same shapes would need {(PHOTO * PHOTO * cin * convOut(PHOTO, ks, s, p) ** 2 * cout).toLocaleString("en-US")} weights</p>
        </div>
      )}
    </Frame>
  );
}

export const demo: KernelPlaygroundProps = { kernel: "vertical", pad: 1 };
