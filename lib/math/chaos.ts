// Chaos & fractals: logistic map, Lorenz system, Mandelbrot / Julia escape-time.
// Pure functions shared by the visuals (and the fractal Web Worker) and tested in tests/unit/chaos.test.ts.

// ---------- logistic map x ↦ r x (1 − x) ----------
export const logistic = (r: number, x: number) => r * x * (1 - x);

/** x₀, x₁, …, x_n (n + 1 values). */
export function logisticOrbit(r: number, x0: number, n: number) {
  const xs = [x0];
  let x = x0;
  for (let i = 0; i < n; i++) xs.push((x = logistic(r, x)));
  return xs;
}

/**
 * Cobweb polyline for the orbit from x₀: (x₀,0) → (x₀,x₁) → (x₁,x₁) → (x₁,x₂) → …
 * Vertical moves go to the parabola, horizontal moves to the diagonal y = x.
 */
export function cobweb(r: number, x0: number, n: number): [number, number][] {
  const pts: [number, number][] = [[x0, 0]];
  let x = x0;
  for (let i = 0; i < n; i++) {
    const y = logistic(r, x);
    pts.push([x, y], [y, y]);
    x = y;
  }
  return pts;
}

/**
 * Long-run values of the orbit for each r (the bifurcation diagram).
 * Returns `cols` columns; column i holds `keep` values of x after `transient` warm-up steps, at r = rMin + i·Δr.
 */
export function bifurcation(rMin: number, rMax: number, cols: number, transient = 400, keep = 120, x0 = 0.5) {
  const out = new Float32Array(cols * keep);
  for (let i = 0; i < cols; i++) {
    const r = rMin + ((rMax - rMin) * i) / Math.max(1, cols - 1);
    let x = x0;
    for (let k = 0; k < transient; k++) x = logistic(r, x);
    for (let k = 0; k < keep; k++) out[i * keep + k] = x = logistic(r, x);
  }
  return out;
}

// generic start (x₀ = ½ lands on the unstable fixed point 0 when r = 4: ½ → 1 → 0)
const X0 = 0.2345;

/** Period of the attracting cycle at r (1, 2, 4, …, ≤ maxPeriod), or 0 if none is found (chaos, or not settled). */
export function logisticPeriod(r: number, maxPeriod = 64, tol = 1e-6, transient = 4000) {
  let x = X0;
  for (let k = 0; k < transient; k++) x = logistic(r, x);
  const start = x;
  for (let p = 1; p <= maxPeriod; p++) {
    x = logistic(r, x);
    if (Math.abs(x - start) < tol) return p;
  }
  return 0;
}

/** Lyapunov exponent λ = average of ln|f′(x)| = ln|r(1 − 2x)| along the orbit. λ < 0: settles to a cycle; λ > 0: chaos. */
export function lyapunov(r: number, n = 4000, transient = 500) {
  let x = X0;
  for (let k = 0; k < transient; k++) x = logistic(r, x);
  let s = 0;
  for (let k = 0; k < n; k++) {
    s += Math.log(Math.max(1e-12, Math.abs(r * (1 - 2 * x))));
    x = logistic(r, x);
  }
  return s / n;
}

/** r values where the logistic map's cycle doubles: 1 → 2 → 4 → 8 → 16 → 32 (Feigenbaum's data), and where chaos begins. */
export const DOUBLINGS = [3, 1 + Math.sqrt(6), 3.5440903596, 3.5644072661, 3.5687590195, 3.5696916098];
export const R_CHAOS = 3.5699456718;
/** Feigenbaum's constant δ = lim (r_n − r_{n−1}) / (r_{n+1} − r_n). */
export const FEIGENBAUM = 4.669201609;
/** Successive gap ratios (r_n − r_{n−1}) / (r_{n+1} − r_n). */
export const feigenbaumRatios = (rs: number[] = DOUBLINGS) => rs.slice(2).map((r, i) => (rs[i + 1] - rs[i]) / (r - rs[i + 1]));

// ---------- Lorenz system ----------
export type Vec3 = [number, number, number];
export type LorenzParams = { sigma: number; rho: number; beta: number };
export const LORENZ: LorenzParams = { sigma: 10, rho: 28, beta: 8 / 3 };

export function lorenzDeriv([x, y, z]: Vec3, { sigma, rho, beta }: LorenzParams): Vec3 {
  return [sigma * (y - x), x * (rho - z) - y, x * y - beta * z];
}

/** One classical Runge–Kutta (RK4) step of size dt. */
export function lorenzStep(s: Vec3, dt: number, p: LorenzParams): Vec3 {
  const k1 = lorenzDeriv(s, p);
  const k2 = lorenzDeriv([s[0] + (dt / 2) * k1[0], s[1] + (dt / 2) * k1[1], s[2] + (dt / 2) * k1[2]], p);
  const k3 = lorenzDeriv([s[0] + (dt / 2) * k2[0], s[1] + (dt / 2) * k2[1], s[2] + (dt / 2) * k2[2]], p);
  const k4 = lorenzDeriv([s[0] + dt * k3[0], s[1] + dt * k3[1], s[2] + dt * k3[2]], p);
  return [0, 1, 2].map((i) => s[i] + (dt / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i])) as Vec3;
}

/** n + 1 states starting at `start` (packed xyz in a Float64Array of length 3(n+1); doubles keep tiny nudges visible). */
export function lorenzTrajectory(start: Vec3, n: number, dt: number, p: LorenzParams) {
  const out = new Float64Array(3 * (n + 1));
  let s = start;
  out.set(s, 0);
  for (let i = 1; i <= n; i++) {
    s = lorenzStep(s, dt, p);
    out.set(s, 3 * i);
  }
  return out;
}

/** The two non-zero equilibria C± = (±√(β(ρ−1)), ±√(β(ρ−1)), ρ−1); empty when ρ ≤ 1. */
export function lorenzEquilibria({ rho, beta }: LorenzParams): Vec3[] {
  if (rho <= 1) return [];
  const a = Math.sqrt(beta * (rho - 1));
  return [
    [a, a, rho - 1],
    [-a, -a, rho - 1],
  ];
}

export const dist3 = (a: ArrayLike<number>, b: ArrayLike<number>, i = 0) => Math.hypot(a[i] - b[i], a[i + 1] - b[i + 1], a[i + 2] - b[i + 2]);

// ---------- Mandelbrot & Julia (z ↦ z² + c) ----------
/**
 * Escape-time count: iterate z ↦ z² + c from z₀ and return the first n with |zₙ| > 2,
 * or maxIter if the orbit stays inside the disc of radius 2 for maxIter steps.
 */
export function escapeCount(zx: number, zy: number, cx: number, cy: number, maxIter: number) {
  let x = zx;
  let y = zy;
  for (let n = 1; n <= maxIter; n++) {
    const xt = x * x - y * y + cx;
    y = 2 * x * y + cy;
    x = xt;
    if (x * x + y * y > 4) return n;
  }
  return maxIter;
}

/** Mandelbrot set: z₀ = 0, c is the pixel. */
export const mandelbrotCount = (cx: number, cy: number, maxIter: number) => escapeCount(0, 0, cx, cy, maxIter);
/** Julia set of c: z₀ is the pixel. */
export const juliaCount = (zx: number, zy: number, cx: number, cy: number, maxIter: number) => escapeCount(zx, zy, cx, cy, maxIter);

/**
 * Smooth (fractional) escape count for colouring, in [0, maxIter); returns −1 for points that never escaped.
 * Uses a large bailout (|z| > 16) and ν = n + 1 − log₂(log|z|) so bands blend continuously.
 */
export function smoothEscape(zx: number, zy: number, cx: number, cy: number, maxIter: number) {
  let x = zx;
  let y = zy;
  for (let n = 0; n < maxIter; n++) {
    const xt = x * x - y * y + cx;
    y = 2 * x * y + cy;
    x = xt;
    const m = x * x + y * y;
    if (m > 256) return Math.max(0, n + 1 - Math.log2(Math.log(m) / 2));
  }
  return -1;
}

/** The orbit z₀, z₁, …, z_n of z ↦ z² + c (stops early once |z| > 1e3). */
export function orbit(z0: [number, number], c: [number, number], n: number): [number, number][] {
  const pts: [number, number][] = [z0];
  let [x, y] = z0;
  for (let i = 0; i < n; i++) {
    const xt = x * x - y * y + c[0];
    y = 2 * x * y + c[1];
    x = xt;
    pts.push([x, y]);
    if (x * x + y * y > 1e6) break;
  }
  return pts;
}

/** View of the complex plane: centre (cx, cy), `scale` = units per pixel, w × h pixels. */
export type FractalSpec = {
  kind: "mandelbrot" | "julia";
  cx: number;
  cy: number;
  scale: number;
  w: number;
  h: number;
  maxIter: number;
  /** Julia parameter c (ignored for the Mandelbrot set). */
  c: [number, number];
};

/** Pixel (px, py) → complex number (re, im); py grows downwards. */
export const pixelToComplex = (s: FractalSpec, px: number, py: number): [number, number] => [s.cx + (px - s.w / 2) * s.scale, s.cy - (py - s.h / 2) * s.scale];

/**
 * Smooth escape values for rows [y0, y1) sampled every `step` pixels (each sample fills a step × step block).
 * Returns a Float32Array of length w·(y1−y0); −1 = inside the set.
 */
export function fractalRows(s: FractalSpec, y0: number, y1: number, step = 1) {
  const out = new Float32Array(s.w * (y1 - y0));
  for (let py = y0; py < y1; py += step) {
    const im = s.cy - (py - s.h / 2) * s.scale;
    for (let px = 0; px < s.w; px += step) {
      const re = s.cx + (px - s.w / 2) * s.scale;
      const v = s.kind === "mandelbrot" ? smoothEscape(0, 0, re, im, s.maxIter) : smoothEscape(re, im, s.c[0], s.c[1], s.maxIter);
      for (let dy = 0; dy < step && py + dy < y1; dy++) for (let dx = 0; dx < step && px + dx < s.w; dx++) out[(py + dy - y0) * s.w + px + dx] = v;
    }
  }
  return out;
}

/** Progressive rendering: coarse 8×8 blocks, then 2×2, then every pixel; rows in chunks (a multiple of every step). */
export const FRACTAL_PASSES = [8, 2, 1];
export const FRACTAL_CHUNK = 24;
export type FractalJob = { id: number; spec: FractalSpec };
export type FractalChunk = { id: number; y0: number; y1: number; step: number; data: Float32Array };
