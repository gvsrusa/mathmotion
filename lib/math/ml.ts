// Machine-learning maths: loss surfaces, a tiny reverse-mode autodiff graph, and convolution.
// Pure functions used by LossLandscape / BackpropGraph / ConvolutionSlide; tested in tests/unit/ml.test.ts.

// ---------- loss surfaces (for LossLandscape) ----------
export type LossName = "bowl" | "ravine" | "valleys" | "saddle";
export type LossPreset = { label: string; expr: string; f: (x: number, y: number) => number; start: [number, number]; lr: number; note: string; /** learning rates that are too small, about right, too big */ lrs: [number, number, number] };

const g2 = (x: number, y: number, a: number, b: number, s: number) => Math.exp(-((x - a) ** 2 + (y - b) ** 2) * s);
/** Each preset gives the same function as a mathjs string (for Surface3D) and as JS (for charts and tests). */
export const LOSSES: Record<LossName, LossPreset> = {
  bowl: { label: "Bowl", expr: "x^2 + y^2", f: (x, y) => x * x + y * y, start: [1.6, 1.2], lr: 0.1, lrs: [0.01, 0.1, 1.05], note: "One round valley: any small step size gets you to the bottom." },
  ravine: { label: "Ravine", expr: "0.1*x^2 + 2*y^2", f: (x, y) => 0.1 * x * x + 2 * y * y, start: [-1.8, 1], lr: 0.2, lrs: [0.02, 0.2, 0.52], note: "Steep walls, flat floor: big steps zig-zag, small steps crawl. Momentum helps." },
  valleys: {
    label: "Two valleys",
    expr: "0.3*(x^2 + y^2) - exp(-2*((x-1)^2 + (y-1)^2)) - 0.6*exp(-2*((x+1)^2 + (y+0.8)^2))",
    f: (x, y) => 0.3 * (x * x + y * y) - g2(x, y, 1, 1, 2) - 0.6 * g2(x, y, -1, -0.8, 2),
    start: [-1.6, -1.6],
    lr: 0.1,
    lrs: [0.01, 0.1, 1.1],
    note: "A shallow valley and a deeper one: where you start (and momentum) decides where you end.",
  },
  saddle: { label: "Saddle", expr: "x^2 - y^2 + 0.25*y^4", f: (x, y) => x * x - y * y + 0.25 * y ** 4, start: [1.5, 0.05], lr: 0.1, lrs: [0.01, 0.1, 1.1], note: "A mountain pass: flat in the middle, so descent dawdles before it slides off." },
};

/** Gradient descent with optional heavy-ball momentum β: v ← βv − lr∇f, p ← p + v. Returns the loss after each step. */
export function lossCurve(f: (x: number, y: number) => number, start: [number, number], lr: number, steps: number, beta = 0, h = 1e-5) {
  let [x, y] = start;
  let vx = 0;
  let vy = 0;
  const out = [f(x, y)];
  for (let i = 0; i < steps; i++) {
    const gx = (f(x + h, y) - f(x - h, y)) / (2 * h);
    const gy = (f(x, y + h) - f(x, y - h)) / (2 * h);
    vx = beta * vx - lr * gx;
    vy = beta * vy - lr * gy;
    x += vx;
    y += vy;
    const v = f(x, y);
    if (!Number.isFinite(v) || Math.abs(x) > 1e3 || Math.abs(y) > 1e3) break;
    out.push(v);
  }
  return out;
}

// ---------- tiny computation graph (reverse-mode autodiff) ----------
export type Op = "input" | "add" | "sub" | "mul" | "sigmoid" | "square" | "relu";
export type GNode = { id: string; label: string; op: Op; inputs: string[]; col: number; row: number };
export type Graph = { name: string; nodes: GNode[]; output: string; inputs: Record<string, number> };

export const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));

function apply(op: Op, a: number[]): number {
  switch (op) {
    case "add":
      return a[0] + a[1];
    case "sub":
      return a[0] - a[1];
    case "mul":
      return a[0] * a[1];
    case "sigmoid":
      return sigmoid(a[0]);
    case "square":
      return a[0] * a[0];
    case "relu":
      return Math.max(0, a[0]);
    default:
      return NaN;
  }
}

/** ∂(node)/∂(its k-th input), evaluated at the inputs `a` (and the node's own output `out`). */
function local(op: Op, a: number[], out: number, k: number): number {
  switch (op) {
    case "add":
      return 1;
    case "sub":
      return k === 0 ? 1 : -1;
    case "mul":
      return k === 0 ? a[1] : a[0];
    case "sigmoid":
      return out * (1 - out);
    case "square":
      return 2 * a[0];
    case "relu":
      return a[0] > 0 ? 1 : 0;
    default:
      return 0;
  }
}

/** Forward pass. Nodes must be listed in topological order (inputs first). */
export function forward(g: Graph, inputs: Record<string, number> = g.inputs) {
  const v: Record<string, number> = {};
  for (const n of g.nodes) v[n.id] = n.op === "input" ? (inputs[n.id] ?? 0) : apply(n.op, n.inputs.map((i) => v[i]));
  return v;
}

/**
 * Backward pass: grad[id] = ∂output/∂id, built from the output down by the chain rule
 * (each edge contributes upstream grad × local derivative). Also returns every edge's local derivative.
 */
export function backward(g: Graph, v: Record<string, number>) {
  const grad: Record<string, number> = Object.fromEntries(g.nodes.map((n) => [n.id, 0]));
  const edges: { from: string; to: string; local: number; flow: number }[] = [];
  grad[g.output] = 1;
  for (let k = g.nodes.length - 1; k >= 0; k--) {
    const n = g.nodes[k];
    if (n.op === "input") continue;
    const a = n.inputs.map((i) => v[i]);
    n.inputs.forEach((i, idx) => {
      const l = local(n.op, a, v[n.id], idx);
      grad[i] += grad[n.id] * l;
      edges.push({ from: i, to: n.id, local: l, flow: grad[n.id] * l });
    });
  }
  return { grad, edges };
}

/** Central-difference gradient of the output with respect to each input: (f(x+h) − f(x−h)) / 2h. */
export function numericGrad(g: Graph, inputs: Record<string, number> = g.inputs, h = 1e-5) {
  const out: Record<string, number> = {};
  for (const id of Object.keys(inputs)) {
    const up = forward(g, { ...inputs, [id]: inputs[id] + h })[g.output];
    const dn = forward(g, { ...inputs, [id]: inputs[id] - h })[g.output];
    out[id] = (up - dn) / (2 * h);
  }
  return out;
}

export const GRAPHS: Record<"classic" | "neuron", Graph> = {
  classic: {
    name: "f = (x + y) · z",
    output: "f",
    inputs: { x: -2, y: 5, z: -4 },
    nodes: [
      { id: "x", label: "x", op: "input", inputs: [], col: 0, row: 0 },
      { id: "y", label: "y", op: "input", inputs: [], col: 0, row: 1 },
      { id: "z", label: "z", op: "input", inputs: [], col: 0, row: 2 },
      { id: "q", label: "q = x + y", op: "add", inputs: ["x", "y"], col: 1, row: 0.5 },
      { id: "f", label: "f = q · z", op: "mul", inputs: ["q", "z"], col: 2, row: 1.25 },
    ],
  },
  neuron: {
    name: "L = (σ(w·x + b) − y)²",
    output: "L",
    inputs: { w: 0.8, x: 1.5, b: -0.5, y: 1 },
    nodes: [
      { id: "w", label: "w", op: "input", inputs: [], col: 0, row: 0 },
      { id: "x", label: "x", op: "input", inputs: [], col: 0, row: 1 },
      { id: "b", label: "b", op: "input", inputs: [], col: 0, row: 2 },
      { id: "y", label: "y (target)", op: "input", inputs: [], col: 0, row: 3 },
      { id: "u", label: "u = w·x", op: "mul", inputs: ["w", "x"], col: 1, row: 0.5 },
      { id: "z", label: "z = u + b", op: "add", inputs: ["u", "b"], col: 2, row: 1.25 },
      { id: "a", label: "a = σ(z)", op: "sigmoid", inputs: ["z"], col: 3, row: 1.25 },
      { id: "d", label: "d = a − y", op: "sub", inputs: ["a", "y"], col: 4, row: 2 },
      { id: "L", label: "L = d²", op: "square", inputs: ["d"], col: 5, row: 2 },
    ],
  },
};

// ---------- convolution ----------
/**
 * Discrete convolution (s ⊛ k)[n] = Σ_m s[m]·k[n − m] with zero padding.
 * "full" has length N + K − 1; "same" keeps length N (kernel centred, K odd); "valid" only where the kernel fits.
 */
export function conv1d(s: number[], k: number[], mode: "full" | "same" | "valid" = "same") {
  const N = s.length;
  const K = k.length;
  const full: number[] = [];
  for (let n = 0; n < N + K - 1; n++) {
    let acc = 0;
    for (let j = 0; j < K; j++) {
      const m = n - j;
      if (m >= 0 && m < N) acc += s[m] * k[j];
    }
    full.push(acc);
  }
  if (mode === "full") return full;
  if (mode === "valid") return full.slice(K - 1, N);
  const h = Math.floor((K - 1) / 2);
  return full.slice(h, h + N);
}

/** The products that make output n of a "same" convolution: kernel tap j meets sample n + h − j (0 outside the signal). */
export function conv1dTerms(s: number[], k: number[], n: number) {
  const h = Math.floor((k.length - 1) / 2);
  return k.map((kj, j) => {
    const m = n + h - j;
    const sm = m >= 0 && m < s.length ? s[m] : 0;
    return { j, m, s: sm, k: kj, product: sm * kj };
  });
}

export type Img = number[][];
/** 2D convolution, output the same size as the image; kernel flipped in both axes (true convolution). */
export function conv2d(img: Img, k: Img, pad: "zero" | "edge" = "zero") {
  const H = img.length;
  const W = img[0]?.length ?? 0;
  const kh = k.length;
  const kw = k[0].length;
  const cy = Math.floor((kh - 1) / 2);
  const cx = Math.floor((kw - 1) / 2);
  const px = (y: number, x: number) => {
    if (pad === "edge") return img[Math.min(H - 1, Math.max(0, y))][Math.min(W - 1, Math.max(0, x))];
    return y >= 0 && y < H && x >= 0 && x < W ? img[y][x] : 0;
  };
  return img.map((row, y) =>
    row.map((_, x) => {
      let acc = 0;
      for (let i = 0; i < kh; i++) for (let j = 0; j < kw; j++) acc += k[i][j] * px(y + cy - i, x + cx - j);
      return acc;
    }),
  );
}

/** The 9 (or K²) products behind output pixel (y, x) of conv2d, laid out as the image patch they come from. */
export function conv2dTerms(img: Img, k: Img, y: number, x: number, pad: "zero" | "edge" = "zero") {
  const H = img.length;
  const W = img[0].length;
  const kh = k.length;
  const kw = k[0].length;
  const cy = Math.floor((kh - 1) / 2);
  const cx = Math.floor((kw - 1) / 2);
  const out: { dy: number; dx: number; p: number; w: number; product: number }[] = [];
  for (let dy = -cy; dy < kh - cy; dy++)
    for (let dx = -cx; dx < kw - cx; dx++) {
      const yy = y + dy;
      const xx = x + dx;
      const p = pad === "edge" ? img[Math.min(H - 1, Math.max(0, yy))][Math.min(W - 1, Math.max(0, xx))] : yy >= 0 && yy < H && xx >= 0 && xx < W ? img[yy][xx] : 0;
      const w = k[cy - dy][cx - dx];
      out.push({ dy, dx, p, w, product: p * w });
    }
  return out;
}

export const KERNELS_1D: Record<"average" | "smooth" | "derivative" | "identity", { label: string; k: number[] }> = {
  average: { label: "Moving average", k: [1 / 3, 1 / 3, 1 / 3] },
  smooth: { label: "Gaussian blur", k: [1 / 16, 4 / 16, 6 / 16, 4 / 16, 1 / 16] },
  derivative: { label: "Slope (difference)", k: [0.5, 0, -0.5] },
  identity: { label: "Identity", k: [0, 1, 0] },
};

export const KERNELS_2D: Record<"blur" | "gaussian" | "sharpen" | "edge" | "sobel" | "identity", { label: string; k: Img }> = {
  blur: { label: "Box blur", k: [[1 / 9, 1 / 9, 1 / 9], [1 / 9, 1 / 9, 1 / 9], [1 / 9, 1 / 9, 1 / 9]] },
  gaussian: { label: "Gaussian blur", k: [[1 / 16, 2 / 16, 1 / 16], [2 / 16, 4 / 16, 2 / 16], [1 / 16, 2 / 16, 1 / 16]] },
  sharpen: { label: "Sharpen", k: [[0, -1, 0], [-1, 5, -1], [0, -1, 0]] },
  edge: { label: "Edges (Laplacian)", k: [[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]] },
  sobel: { label: "Vertical edges (Sobel)", k: [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]] },
  identity: { label: "Identity", k: [[0, 0, 0], [0, 1, 0], [0, 0, 0]] },
};
