// lib/ml/vision.ts — data and pure helpers for the L13 vision visuals (PixelZoom, KernelPlayground,
// ReceptiveFieldProbe, ArchitectureTimeline). Pictures are drawn by code; architecture parameter counts are computed
// from the published layer tables, not typed in. Tested in tests/unit/ml-vision.test.ts.
import { convOut, convParams, denseParams, receptiveFields, type WindowSpec } from "./cnn";

// ---------------------------------------------------------------- pictures made of numbers (PixelZoom)

export type RGBImage = { w: number; h: number; d: Uint8ClampedArray }; // d = [r, g, b, r, g, b, …], row-major
export type SceneName = "sunset" | "dot" | "apple";
export const SCENES: Record<SceneName, string> = { sunset: "Sunset", dot: "Dot", apple: "Apple" };

const clamp01 = (v: number) => Math.max(0, Math.min(1, v));
const mix = (a: number[], b: number[], t: number) => a.map((v, i) => v + (b[i] - v) * clamp01(t));
const segDist = (px: number, py: number, ax: number, ay: number, bx: number, by: number) => {
  const dx = bx - ax;
  const dy = by - ay;
  const t = clamp01(((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy || 1));
  return Math.hypot(px - ax - t * dx, py - ay - t * dy);
};

/** Colour of a scene at (u, v) ∈ [0, 1]² (v down), as [r, g, b] in 0–255. */
function sceneColor(name: SceneName, u: number, v: number): number[] {
  const ORANGE = [255, 122, 0];
  if (name === "sunset") {
    let c = v < 0.62 ? mix([24, 32, 92], [255, 150, 70], (v / 0.62) ** 1.6) : mix([20, 70, 120], [6, 24, 52], (v - 0.62) / 0.38);
    const sd = Math.hypot(u - 0.62, v - 0.52);
    if (sd < 0.16 && v < 0.62) c = mix([255, 236, 120], [255, 190, 60], sd / 0.16);
    if (v > 0.62 && Math.abs(u - 0.62) < 0.2 - (v - 0.62) * 0.3 && Math.floor(v * 48) % 3 === 0) c = mix(c, [255, 200, 90], 0.55); // reflection
    const hill = 0.7 + 0.08 * Math.sin(u * 7 + 1) - 0.12 * Math.exp(-((u - 0.18) ** 2) / 0.02);
    if (v > hill && u < 0.42) c = [24, 92, 48];
    // Dot standing on the hill
    const hx = 0.2;
    const hy = 0.43;
    if (Math.hypot(u - hx, v - hy) < 0.035) c = ORANGE;
    const body = Math.min(segDist(u, v, hx, hy + 0.03, hx, hy + 0.11), segDist(u, v, hx, hy + 0.11, hx - 0.04, hy + 0.17), segDist(u, v, hx, hy + 0.11, hx + 0.04, hy + 0.17), segDist(u, v, hx, hy + 0.06, hx + 0.06, hy + 0.02), segDist(u, v, hx, hy + 0.06, hx - 0.05, hy + 0.09));
    if (body < 0.012) c = ORANGE;
    return c;
  }
  if (name === "dot") {
    let c = [12, 12, 12];
    if (Math.abs(((u * 8) % 1) - 0.5) > 0.47 || Math.abs(((v * 8) % 1) - 0.5) > 0.47) c = [60, 60, 60]; // the grid
    const head = Math.hypot(u - 0.5, v - 0.27);
    if (head < 0.13) c = head > 0.105 ? [200, 90, 0] : ORANGE;
    const eye = Math.min(Math.hypot(u - 0.46, v - 0.25), Math.hypot(u - 0.55, v - 0.25));
    if (eye < 0.018) c = [255, 255, 255];
    const limbs = Math.min(segDist(u, v, 0.5, 0.4, 0.5, 0.66), segDist(u, v, 0.5, 0.66, 0.38, 0.9), segDist(u, v, 0.5, 0.66, 0.63, 0.9), segDist(u, v, 0.5, 0.47, 0.32, 0.36), segDist(u, v, 0.5, 0.47, 0.7, 0.55));
    if (limbs < 0.03) c = ORANGE;
    return c;
  }
  // apple on a table
  let c = v < 0.72 ? mix([235, 225, 205], [205, 190, 165], v / 0.72) : mix([150, 95, 55], [110, 65, 35], (v - 0.72) / 0.28);
  const sh = Math.hypot((u - 0.53) / 1.6, (v - 0.84) / 0.4);
  if (sh < 0.12 && v > 0.72) c = mix(c, [60, 35, 20], 0.5);
  const ax = Math.abs(u - 0.5);
  const r = Math.hypot(ax * 1.05 + 0.06 * (1 - v), v - 0.56) - 0.03 * Math.exp(-((ax) ** 2) / 0.003) * (v < 0.4 ? 1 : 0);
  if (r < 0.27) {
    const light = clamp01(1 - Math.hypot(u - 0.4, v - 0.45) / 0.3);
    c = mix([150, 10, 20], [235, 40, 45], light);
    if (Math.hypot(u - 0.38, v - 0.43) < 0.04) c = [255, 200, 200];
  }
  if (segDist(u, v, 0.5, 0.31, 0.53, 0.2) < 0.018) c = [90, 55, 25];
  const leaf = Math.hypot((u - 0.62) / 1.8, (v - 0.24) / 0.8);
  if (leaf < 0.05) c = [40, 150, 50];
  return c;
}

/** Render a scene at n×n pixels (2×2 supersampled). */
export function renderScene(name: SceneName, n = 48): RGBImage {
  const d = new Uint8ClampedArray(n * n * 3);
  for (let y = 0; y < n; y++)
    for (let x = 0; x < n; x++) {
      const acc = [0, 0, 0];
      for (const [a, b] of [[0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]]) {
        const c = sceneColor(name, (x + a) / n, (y + b) / n);
        acc[0] += c[0] / 4;
        acc[1] += c[1] / 4;
        acc[2] += c[2] / 4;
      }
      d.set(acc.map(Math.round), (y * n + x) * 3);
    }
  return { w: n, h: n, d };
}

/** ITU-R BT.601 luma: Y = 0.299 R + 0.587 G + 0.114 B. */
export const luma = (r: number, g: number, b: number) => 0.299 * r + 0.587 * g + 0.114 * b;

/** Grey copy of an RGB image, values in 0–1. */
export function toGrey(img: RGBImage): Float32Array {
  const out = new Float32Array(img.w * img.h);
  for (let i = 0; i < out.length; i++) out[i] = luma(img.d[3 * i], img.d[3 * i + 1], img.d[3 * i + 2]) / 255;
  return out;
}

/** A fixed pseudo-random permutation of 0..n−1 (Fisher–Yates with a tiny LCG). */
export function permutation(n: number, seed = 7): Int32Array {
  const p = Int32Array.from({ length: n }, (_, i) => i);
  let s = seed >>> 0;
  for (let i = n - 1; i > 0; i--) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    const j = s % (i + 1);
    [p[i], p[j]] = [p[j], p[i]];
  }
  return p;
}
/** Move pixel i to position perm[i]: the same numbers, in a different order. */
export function shufflePixels(img: RGBImage, perm: Int32Array): RGBImage {
  const d = new Uint8ClampedArray(img.d.length);
  for (let i = 0; i < perm.length; i++) d.set(img.d.subarray(3 * i, 3 * i + 3), 3 * perm[i]);
  return { ...img, d };
}

// ---------------------------------------------------------------- kernels (KernelPlayground)

export type KernelName = "identity" | "blur" | "gauss" | "sharpen" | "edges" | "vertical" | "horizontal" | "emboss";
export const KERNELS: Record<KernelName, { label: string; k: number[][] }> = {
  identity: { label: "Identity", k: [[0, 0, 0], [0, 1, 0], [0, 0, 0]] },
  blur: { label: "Box blur", k: [[1 / 9, 1 / 9, 1 / 9], [1 / 9, 1 / 9, 1 / 9], [1 / 9, 1 / 9, 1 / 9]] },
  gauss: { label: "Gaussian", k: [[1 / 16, 2 / 16, 1 / 16], [2 / 16, 4 / 16, 2 / 16], [1 / 16, 2 / 16, 1 / 16]] },
  sharpen: { label: "Sharpen", k: [[0, -1, 0], [-1, 5, -1], [0, -1, 0]] },
  edges: { label: "Outline", k: [[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]] },
  vertical: { label: "Vertical edges", k: [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]] },
  horizontal: { label: "Horizontal edges", k: [[-1, -2, -1], [0, 0, 0], [1, 2, 1]] },
  emboss: { label: "Emboss", k: [[-2, -1, 0], [-1, 1, 1], [0, 1, 2]] },
};
/** Resize a kernel to k×k, keeping its centre (new cells are 0). */
export function resizeKernel(K: number[][], k: number): number[][] {
  const o = (K.length - k) / 2;
  return Array.from({ length: k }, (_, i) => Array.from({ length: k }, (_, j) => K[i + o]?.[j + o] ?? 0));
}

/** Single-channel conv on a grid (cross-correlation), zero padding p, stride s, plus bias; optional ReLU. */
export function convGrid(img: number[][], K: number[][], s = 1, p = 0, bias = 0, reluOn = false): number[][] {
  const n = img.length;
  const k = K.length;
  const m = convOut(n, k, s, p);
  return Array.from({ length: m }, (_, oy) =>
    Array.from({ length: m }, (_, ox) => {
      let t = bias;
      for (let i = 0; i < k; i++)
        for (let j = 0; j < k; j++) {
          const y = oy * s - p + i;
          const x = ox * s - p + j;
          if (y >= 0 && x >= 0 && y < n && x < n) t += K[i][j] * img[y][x];
        }
      return reluOn ? Math.max(0, t) : t;
    }),
  );
}

/** The k² products behind output (oy, ox); padded positions give value 0 and `pad: true`. */
export function convTerms(img: number[][], K: number[][], s: number, p: number, oy: number, ox: number) {
  const n = img.length;
  const k = K.length;
  const out: { y: number; x: number; v: number; w: number; pad: boolean }[] = [];
  for (let i = 0; i < k; i++)
    for (let j = 0; j < k; j++) {
      const y = oy * s - p + i;
      const x = ox * s - p + j;
      const pad = y < 0 || x < 0 || y >= n || x >= n;
      out.push({ y, x, v: pad ? 0 : img[y][x], w: K[i][j], pad });
    }
  return out;
}

const pat = (rows: string[]) => rows.map((r) => [...r].map((c) => (c === "#" ? 1 : c === "+" ? 0.5 : 0)));
export type GridName = "plus" | "stripes" | "corner" | "letter";
export const GRIDS: Record<GridName, { label: string; img: number[][] }> = {
  plus: { label: "Plus", img: pat(["........", "...##...", "...##...", ".######.", ".######.", "...##...", "...##...", "........"]) },
  stripes: { label: "Stripes", img: pat(["#..#..#.", "#..#..#.", "#..#..#.", "#..#..#.", "#..#..#.", "#..#..#.", "#..#..#.", "#..#..#."]) },
  corner: { label: "Corner", img: pat(["........", "........", "..######", "..######", "..##....", "..##....", "..##....", "........"]) },
  letter: { label: "Letter A", img: pat(["...##...", "..#..#..", ".#....#.", ".#....#.", ".######.", ".#....#.", ".#....#.", "........"]) },
};

// ---------------------------------------------------------------- receptive fields & pooling (ReceptiveFieldProbe)

export type StackLayer = WindowSpec & { kind: "conv" | "pool" };
export const STACKS: Record<string, { label: string; layers: StackLayer[] }> = {
  two: { label: "Two 3×3 convs", layers: [{ kind: "conv", k: 3 }, { kind: "conv", k: 3 }] },
  pooled: { label: "Conv, pool, conv", layers: [{ kind: "conv", k: 3 }, { kind: "pool", k: 2, s: 2 }, { kind: "conv", k: 3 }] },
  tinyvgg: { label: "TinyVGG", layers: [{ kind: "conv", k: 3 }, { kind: "conv", k: 3 }, { kind: "pool", k: 2, s: 2 }, { kind: "conv", k: 3 }, { kind: "conv", k: 3 }, { kind: "pool", k: 2, s: 2 }] },
  dilated: { label: "Dilated 1, 2, 4", layers: [{ kind: "conv", k: 3, p: 1 }, { kind: "conv", k: 3, d: 2, p: 2 }, { kind: "conv", k: 3, d: 4, p: 4 }] },
  strided: { label: "Stride-2 convs", layers: [{ kind: "conv", k: 3, s: 2, p: 1 }, { kind: "conv", k: 3, s: 2, p: 1 }, { kind: "conv", k: 3, s: 2, p: 1 }] },
};

/**
 * Path-count maps: how many paths connect each unit of every layer at or below `layer` to the chosen unit (y, x) of
 * `layer`. maps[0] is the input. Units with count 0 are outside the receptive field.
 */
export function rfMaps(layers: WindowSpec[], n: number, layer: number, y: number, x: number): Float64Array[] {
  const sizes = receptiveFields(layers, n).map((r) => r.n);
  const maps = sizes.map((m) => new Float64Array(m * m));
  maps[layer][y * sizes[layer] + x] = 1;
  for (let l = layer; l >= 1; l--) {
    const { k } = layers[l - 1];
    const s = layers[l - 1].s ?? 1;
    const p = layers[l - 1].p ?? 0;
    const d = layers[l - 1].d ?? 1;
    const m = sizes[l];
    const mi = sizes[l - 1];
    const src = maps[l];
    const dst = maps[l - 1];
    for (let i = 0; i < m; i++)
      for (let j = 0; j < m; j++) {
        const c = src[i * m + j];
        if (!c) continue;
        for (let t = 0; t < k; t++)
          for (let u = 0; u < k; u++) {
            const yy = i * s - p + t * d;
            const xx = j * s - p + u * d;
            if (yy >= 0 && xx >= 0 && yy < mi && xx < mi) dst[yy * mi + xx] += c;
          }
      }
  }
  return maps;
}

/** Shift a grid by (dx, dy) cells, filling with 0. */
export function shiftGrid(g: number[][], dx: number, dy: number): number[][] {
  const n = g.length;
  return g.map((row, y) => row.map((_, x) => (y - dy >= 0 && y - dy < n && x - dx >= 0 && x - dx < n ? g[y - dy][x - dx] : 0)));
}
/** k×k pooling with stride s (no padding): "max" or "avg". */
export function poolGrid(g: number[][], k = 2, s = k, mode: "max" | "avg" = "max"): number[][] {
  const m = convOut(g.length, k, s);
  return Array.from({ length: m }, (_, oy) =>
    Array.from({ length: m }, (_, ox) => {
      const vals: number[] = [];
      for (let i = 0; i < k; i++) for (let j = 0; j < k; j++) vals.push(g[oy * s + i][ox * s + j]);
      return mode === "max" ? Math.max(...vals) : vals.reduce((a, b) => a + b, 0) / vals.length;
    }),
  );
}
/** Fraction of cells that differ by more than `tol` between two equal-size grids. */
export function changedFraction(a: number[][], b: number[][], tol = 0.05): number {
  let c = 0;
  let t = 0;
  for (let y = 0; y < a.length; y++)
    for (let x = 0; x < a.length; x++) {
      t++;
      if (Math.abs(a[y][x] - b[y][x]) > tol) c++;
    }
  return t ? c / t : 0;
}

// ---------------------------------------------------------------- architectures (ArchitectureTimeline)

type Inception = [cin: number, c1: number, r3: number, c3: number, r5: number, c5: number, pool: number];
const GOOGLENET: Inception[] = [
  [192, 64, 96, 128, 16, 32, 32], [256, 128, 128, 192, 32, 96, 64], [480, 192, 96, 208, 16, 48, 64], [512, 160, 112, 224, 24, 64, 64], [512, 128, 128, 256, 24, 64, 64],
  [512, 112, 144, 288, 32, 64, 64], [528, 256, 160, 320, 32, 128, 128], [832, 256, 160, 320, 32, 128, 128], [832, 384, 192, 384, 48, 128, 128],
];
/** Conv without bias followed by batch norm (2 learned numbers per channel), as in ResNet. */
const convBN = (cin: number, cout: number, k: number) => convParams(cin, cout, k, false) + 2 * cout;

/** ResNet parameter count from its block table (He et al. 2015, Table 1), with batch-norm and projection shortcuts. */
export function resnetParams(blocks: number[], bottleneck: boolean, classes = 1000): number {
  let p = convBN(3, 64, 7);
  let cin = 64;
  blocks.forEach((n, stage) => {
    const w = 64 << stage;
    const out = bottleneck ? 4 * w : w;
    for (let b = 0; b < n; b++) {
      p += bottleneck ? convBN(cin, w, 1) + convBN(w, w, 3) + convBN(w, out, 1) : convBN(cin, w, 3) + convBN(w, w, 3);
      if (cin !== out || (b === 0 && stage > 0)) p += convBN(cin, out, 1); // projection shortcut
      cin = out;
    }
  });
  return p + denseParams(cin, classes);
}

export const ARCH_PARAMS = {
  /** LeNet-5 in its common modern form (full C3 connectivity, dense output). */
  lenet: convParams(1, 6, 5) + convParams(6, 16, 5) + convParams(16, 120, 5) + denseParams(120, 84) + denseParams(84, 10),
  /** AlexNet as published: conv2, conv4, conv5 see half the channels (two GPUs). */
  alexnet: convParams(3, 96, 11) + convParams(48, 256, 5) + convParams(256, 384, 3) + convParams(192, 384, 3) + convParams(192, 256, 3) + denseParams(9216, 4096) + denseParams(4096, 4096) + denseParams(4096, 1000),
  vgg16: [[3, 64], [64, 64], [64, 128], [128, 128], [128, 256], [256, 256], [256, 256], [256, 512], [512, 512], [512, 512], [512, 512], [512, 512], [512, 512]].reduce((s, [a, b]) => s + convParams(a, b, 3), 0) + denseParams(25088, 4096) + denseParams(4096, 4096) + denseParams(4096, 1000),
  /** GoogLeNet (Szegedy et al. 2014, Table 1) with biases, without the two auxiliary training heads. */
  googlenet: convParams(3, 64, 7) + convParams(64, 64, 1) + convParams(64, 192, 3) + GOOGLENET.reduce((s, [ci, a, r3, c3, r5, c5, pp]) => s + convParams(ci, a, 1) + convParams(ci, r3, 1) + convParams(r3, c3, 3) + convParams(ci, r5, 1) + convParams(r5, c5, 5) + convParams(ci, pp, 1), 0) + denseParams(1024, 1000),
  resnet18: resnetParams([2, 2, 2, 2], false),
  resnet34: resnetParams([3, 4, 6, 3], false),
  resnet50: resnetParams([3, 4, 6, 3], true),
  resnet152: resnetParams([3, 8, 36, 3], true),
};

/** Receptive field (input pixels) of the last conv/pool unit, along the main path. */
export const ARCH_RF = {
  alexnet: receptiveFields([{ k: 11, s: 4, p: 2 }, { k: 3, s: 2 }, { k: 5, p: 2 }, { k: 3, s: 2 }, { k: 3, p: 1 }, { k: 3, p: 1 }, { k: 3, p: 1 }, { k: 3, s: 2 }], 224).at(-1)!.r,
  vgg16: receptiveFields(([2, 2, 3, 3, 3] as number[]).flatMap((n) => [...Array.from({ length: n }, () => ({ k: 3, p: 1 })), { k: 2, s: 2 }]), 224).at(-1)!.r,
};

export type Arch = {
  id: string;
  name: string;
  year: number;
  /** Learned (weight) layers along the deepest path. */
  depth: number;
  params: number;
  /** ILSVRC top-5 error (%) on the test set as reported by the authors or the challenge; null = not an ImageNet entry. */
  top5: number | null;
  cnn: boolean;
  idea: string;
  kid: string;
  cite: string;
  /** Block diagram: [kind, relative width] — c conv, p pool, f dense, i inception, r residual block. */
  blocks: string;
};

export const ARCHS: Arch[] = [
  { id: "lenet", name: "LeNet-5", year: 1998, depth: 5, params: ARCH_PARAMS.lenet, top5: null, cnn: true, idea: "Conv → subsample → conv → subsample → dense: the template. 0.95% error on MNIST digits.", kid: "Read handwritten numbers on bank cheques.", cite: "LeCun et al. 1998", blocks: "cpcpfff" },
  { id: "nec", name: "NEC (pre-CNN)", year: 2010, depth: 0, params: 0, top5: 28.2, cnn: false, idea: "Hand-designed features (SIFT, LBP) + sparse coding + linear SVMs. ILSVRC 2010 winner.", kid: "People told the computer which patterns to look for.", cite: "Lin et al. 2011", blocks: "" },
  { id: "xrce", name: "XRCE (pre-CNN)", year: 2011, depth: 0, params: 0, top5: 25.8, cnn: false, idea: "Fisher-vector encodings of hand-made features + linear classifiers. ILSVRC 2011 winner.", kid: "Still hand-made patterns, a little better.", cite: "Sánchez & Perronnin 2011", blocks: "" },
  { id: "alexnet", name: "AlexNet", year: 2012, depth: 8, params: ARCH_PARAMS.alexnet, top5: 15.3, cnn: true, idea: "ReLU, dropout, data augmentation and two GPUs. Beat the runner-up (26.2%) by almost 11 points.", kid: "The computer learned its own patterns, and won by a mile.", cite: "Krizhevsky, Sutskever & Hinton 2012", blocks: "cpcpcccpfff" },
  { id: "zfnet", name: "ZFNet / Clarifai", year: 2013, depth: 8, params: 0, top5: 11.7, cnn: true, idea: "AlexNet with smaller first-layer filters and stride, tuned by visualising what each layer sees.", kid: "Looked inside the network to fix it.", cite: "Zeiler & Fergus 2014", blocks: "cpcpcccpfff" },
  { id: "vgg16", name: "VGG-16", year: 2014, depth: 16, params: ARCH_PARAMS.vgg16, top5: 7.3, cnn: true, idea: "Only 3×3 convolutions, stacked deep. Two 3×3 layers see as far as one 5×5 with fewer weights.", kid: "Tiny windows, lots of floors.", cite: "Simonyan & Zisserman 2014", blocks: "ccpccpcccpcccpcccpfff" },
  { id: "googlenet", name: "GoogLeNet", year: 2014, depth: 22, params: ARCH_PARAMS.googlenet, top5: 6.67, cnn: true, idea: "Inception modules run 1×1, 3×3 and 5×5 filters side by side; 1×1 convs shrink channels first.", kid: "Look through small, medium and big windows at once.", cite: "Szegedy et al. 2014", blocks: "cpccpiipiiiiipiif" },
  { id: "resnet", name: "ResNet-152", year: 2015, depth: 152, params: ARCH_PARAMS.resnet152, top5: 3.57, cnn: true, idea: "Skip connections: each block learns a correction F(x) added to x. Depth 152 trains fine; 3.57% (ensemble).", kid: "Give every floor an express lift, and you can build a skyscraper.", cite: "He et al. 2015", blocks: "cp" + "r".repeat(50) + "f" },
];
/** Human top-5 error on ILSVRC (one trained annotator, Russakovsky et al. 2015). */
export const HUMAN_TOP5 = 5.1;

/** He et al. 2015, Table 2: ImageNet top-1 validation error (%, 10-crop) — deeper plain nets get worse; residual nets get better. */
export const DEGRADATION = { plain: { 18: 27.94, 34: 28.54 }, resnet: { 18: 27.88, 34: 25.03 } } as const;

/** Parameters of n stacked 3×3 convs vs one (2n+1)×(2n+1) conv, both C → C channels, no bias (the VGG argument). */
export const stackVsBig = (n: number, C: number) => ({ stacked: n * 9 * C * C, big: (2 * n + 1) ** 2 * C * C, rf: 2 * n + 1 });
