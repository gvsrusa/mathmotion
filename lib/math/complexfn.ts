// Complex-function numerics for the L8 complex-analysis lessons: elementary functions, domain
// colouring, contour integrals, winding numbers, residues, and the Riemann zeta function.
// Pure functions (no React, no mathjs) — tested in tests/unit/complexfn.test.ts.
import { c, type Complex } from "./complex";

export type { Complex };
export type CFn = (z: Complex) => Complex;

/* ───────────────────────── arithmetic ───────────────────────── */

export const cadd = (a: Complex, b: Complex): Complex => c(a.re + b.re, a.im + b.im);
export const csub = (a: Complex, b: Complex): Complex => c(a.re - b.re, a.im - b.im);
export const cmul = (a: Complex, b: Complex): Complex => c(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
export function cdiv(a: Complex, b: Complex): Complex {
  const d = b.re * b.re + b.im * b.im;
  if (d === 0) return c(a.re === 0 && a.im === 0 ? NaN : Infinity, 0);
  return c((a.re * b.re + a.im * b.im) / d, (a.im * b.re - a.re * b.im) / d);
}
export const cabs = (a: Complex) => Math.hypot(a.re, a.im);
export const carg = (a: Complex) => Math.atan2(a.im, a.re);
export const cneg = (a: Complex): Complex => c(-a.re, -a.im);
export const conj = (a: Complex): Complex => c(a.re, -a.im);
export function cexp(a: Complex): Complex {
  const r = Math.exp(a.re);
  return c(r * Math.cos(a.im), r * Math.sin(a.im));
}
/** Principal logarithm. */
export const clog = (a: Complex): Complex => c(Math.log(cabs(a)), carg(a));
export const csin = (a: Complex): Complex => c(Math.sin(a.re) * Math.cosh(a.im), Math.cos(a.re) * Math.sinh(a.im));
export const ccos = (a: Complex): Complex => c(Math.cos(a.re) * Math.cosh(a.im), -Math.sin(a.re) * Math.sinh(a.im));
export const csinh = (a: Complex): Complex => c(Math.sinh(a.re) * Math.cos(a.im), Math.cosh(a.re) * Math.sin(a.im));
export const ccosh = (a: Complex): Complex => c(Math.cosh(a.re) * Math.cos(a.im), Math.sinh(a.re) * Math.sin(a.im));
export const ctan = (a: Complex): Complex => cdiv(csin(a), ccos(a));
export function csqrt(a: Complex): Complex {
  const r = cabs(a);
  const re = Math.sqrt((r + a.re) / 2);
  const im = Math.sqrt(Math.max(0, (r - a.re) / 2));
  return c(re, a.im < 0 ? -im : im);
}
/** a^b = e^{b log a} (principal branch); integer powers are done by repeated multiplication. */
export function cpow(a: Complex, b: Complex): Complex {
  if (b.im === 0 && Number.isInteger(b.re) && Math.abs(b.re) <= 64) {
    let n = Math.abs(b.re);
    let base = a;
    let r = c(1, 0);
    while (n) {
      if (n & 1) r = cmul(r, base);
      base = cmul(base, base);
      n >>= 1;
    }
    return b.re < 0 ? cdiv(c(1, 0), r) : r;
  }
  if (a.re === 0 && a.im === 0) return c(0, 0);
  return cexp(cmul(b, clog(a)));
}
/** n^{-s} for a positive integer (real) n, given ln n. */
const nPowNeg = (lnN: number, s: Complex): Complex => {
  const m = Math.exp(-s.re * lnN);
  return c(m * Math.cos(s.im * lnN), -m * Math.sin(s.im * lnN));
};

/* ───────────────────────── domain colouring ───────────────────────── */

/** HSL (h in turns, s, l in 0..1) → RGB 0..255. */
export function hslToRgb(h: number, s: number, l: number): [number, number, number] {
  h = ((h % 1) + 1) % 1;
  const q = l < 0.5 ? l * (1 + s) : l + s - l * s;
  const p = 2 * l - q;
  const ch = (t: number) => {
    t = ((t % 1) + 1) % 1;
    const v = t < 1 / 6 ? p + (q - p) * 6 * t : t < 1 / 2 ? q : t < 2 / 3 ? p + (q - p) * (2 / 3 - t) * 6 : p;
    return Math.round(v * 255);
  };
  return [ch(h + 1 / 3), ch(h), ch(h - 1 / 3)];
}

/**
 * Domain-colouring colour of a value w = f(z): hue = arg w (red at arg 0, through yellow, green,
 * cyan, blue, magenta), lightness = (2/π)·atan|w| (black at zeros, white at poles). With
 * `contours`, faint bands mark each doubling of |w|.
 */
export function domainColor(w: Complex, contours = true): [number, number, number] {
  const r = cabs(w);
  if (!Number.isFinite(r)) return Number.isNaN(r) ? [128, 128, 128] : [255, 255, 255];
  let l = (2 / Math.PI) * Math.atan(r);
  if (contours && r > 0) {
    const f = Math.log2(r) - Math.floor(Math.log2(r));
    l *= 0.86 + 0.14 * f;
  }
  return hslToRgb(carg(w) / (2 * Math.PI), 1, l);
}

/** Paint f over a box into an RGBA buffer (row 0 = top = y1). */
export function renderDomain(f: CFn, box: { x: [number, number]; y: [number, number] }, w: number, h: number, contours = true, out = new Uint8ClampedArray(w * h * 4)) {
  const [x0, x1] = box.x;
  const [y0, y1] = box.y;
  for (let j = 0; j < h; j++) {
    const y = y1 - ((j + 0.5) / h) * (y1 - y0);
    for (let i = 0; i < w; i++) {
      const x = x0 + ((i + 0.5) / w) * (x1 - x0);
      const [r, g, b] = domainColor(f(c(x, y)), contours);
      const k = 4 * (j * w + i);
      out[k] = r;
      out[k + 1] = g;
      out[k + 2] = b;
      out[k + 3] = 255;
    }
  }
  return out;
}

/* ───────────────────── zeros & poles (argument principle) ───────────────────── */

/** Winding number of the closed polyline f(pts) around 0 (arg change / 2π, rounded). */
export function windingOfImage(f: CFn, pts: Complex[]): number {
  let total = 0;
  let prev = f(pts[pts.length - 1]);
  for (const p of pts) {
    const w = f(p);
    let d = carg(w) - carg(prev);
    if (d > Math.PI) d -= 2 * Math.PI;
    else if (d < -Math.PI) d += 2 * Math.PI;
    total += d;
    prev = w;
  }
  return Math.round(total / (2 * Math.PI)) || 0;
}

export type Singular = { z: Complex; order: number };

/**
 * Locate zeros (order > 0) and poles (order < 0) of a meromorphic f in a box: the argument
 * principle on an n×n grid of cells (count = zeros − poles inside each cell), then Newton
 * refinement on f (zeros) or 1/f (poles). The grid is offset by a fraction of a cell so lattice
 * points such as z = 0 or ±1 sit well inside a cell, away from its edges.
 */
export function zerosPoles(f: CFn, box: { x: [number, number]; y: [number, number] }, n = 36): Singular[] {
  const [x0, x1] = box.x;
  const [y0, y1] = box.y;
  const hx = (x1 - x0) / n;
  const hy = (y1 - y0) / n;
  const ox = x0 + 0.37 * hx;
  const oy = y0 + 0.29 * hy;
  const per = 16;
  const out: Singular[] = [];
  for (let j = 0; j < n; j++)
    for (let i = 0; i < n; i++) {
      const a = ox + i * hx;
      const b = oy + j * hy;
      const pts: Complex[] = [];
      for (let k = 0; k < per; k++) pts.push(c(a + (hx * k) / per, b));
      for (let k = 0; k < per; k++) pts.push(c(a + hx, b + (hy * k) / per));
      for (let k = 0; k < per; k++) pts.push(c(a + hx - (hx * k) / per, b + hy));
      for (let k = 0; k < per; k++) pts.push(c(a, b + hy - (hy * k) / per));
      const w = windingOfImage(f, pts);
      if (w === 0) continue;
      const g: CFn = w > 0 ? f : (z) => cdiv(c(1, 0), f(z));
      let z = c(a + hx / 2, b + hy / 2);
      const order = Math.abs(w);
      for (let it = 0; it < 30; it++) {
        // Newton for a root of multiplicity m: z ← z − m g/g'
        const hh = 1e-6;
        const gz = g(z);
        const d = cdiv(csub(g(c(z.re + hh, z.im)), g(c(z.re - hh, z.im))), c(2 * hh, 0));
        const step = cmul(c(order, 0), cdiv(gz, d));
        if (!Number.isFinite(step.re) || !Number.isFinite(step.im)) break;
        z = csub(z, step);
        if (cabs(step) < 1e-12) break;
      }
      if (!(Math.abs(z.re - (a + hx / 2)) <= hx && Math.abs(z.im - (b + hy / 2)) <= hy)) z = c(a + hx / 2, b + hy / 2);
      out.push({ z: c(snap(z.re), snap(z.im)), order: w });
    }
  return out;
}
const snap = (v: number) => (Math.abs(v - Math.round(v * 1e6) / 1e6) < 1e-8 ? Math.round(v * 1e6) / 1e6 : v);

/* ───────────────────────── contours ───────────────────────── */

/** A sampled closed curve: points z_k, derivatives z'(u_k) and quadrature weights w_k, so ∮ g dz ≈ Σ g(z_k) z'_k w_k. */
export type Curve = { z: Complex[]; dz: Complex[]; w: number[] };

/**
 * Closed Catmull–Rom spline through control points (periodic). Each of the K segments is sampled
 * at m+1 equally spaced parameters with composite-Simpson weights (m ≈ n/K, even), so contour
 * integrals along it are accurate to ~1e-9 for curves that stay away from singularities.
 */
export function closedSpline(ctrl: Complex[], n = 600): Curve {
  const K = ctrl.length;
  const m = Math.max(2, 2 * Math.round(n / K / 2));
  const z: Complex[] = [];
  const dz: Complex[] = [];
  const w: number[] = [];
  for (let i = 0; i < K; i++) {
    const P = [ctrl[(i - 1 + K) % K], ctrl[i], ctrl[(i + 1) % K], ctrl[(i + 2) % K]];
    for (let j = 0; j <= m; j++) {
      const t = j / m;
      const t2 = t * t;
      const t3 = t2 * t;
      // uniform Catmull–Rom basis (×½) and its derivative
      const b = [-t3 + 2 * t2 - t, 3 * t3 - 5 * t2 + 2, -3 * t3 + 4 * t2 + t, t3 - t2];
      const db = [-3 * t2 + 4 * t - 1, 9 * t2 - 10 * t, -9 * t2 + 8 * t + 1, 3 * t2 - 2 * t];
      z.push(c(P.reduce((s, p, q) => s + p.re * b[q], 0) / 2, P.reduce((s, p, q) => s + p.im * b[q], 0) / 2));
      dz.push(c(P.reduce((s, p, q) => s + p.re * db[q], 0) / 2, P.reduce((s, p, q) => s + p.im * db[q], 0) / 2));
      w.push((j === 0 || j === m ? 1 : j % 2 ? 4 : 2) / (3 * m));
    }
  }
  return { z, dz, w };
}

/** Circle of radius r around a, counter-clockwise (periodic trapezoid weights: spectrally accurate). */
export function circleCurve(a: Complex, r: number, n = 400): Curve {
  const z: Complex[] = [];
  const dz: Complex[] = [];
  for (let k = 0; k < n; k++) {
    const th = (2 * Math.PI * k) / n;
    z.push(c(a.re + r * Math.cos(th), a.im + r * Math.sin(th)));
    dz.push(c(-r * Math.sin(th), r * Math.cos(th)));
  }
  return { z, dz, w: z.map(() => (2 * Math.PI) / n) };
}

/** ∮_γ g(z) dz for a sampled closed curve. */
export function contourIntegral(g: CFn, curve: Curve): Complex {
  let re = 0;
  let im = 0;
  for (let k = 0; k < curve.z.length; k++) {
    const v = cmul(g(curve.z[k]), curve.dz[k]);
    re += v.re * curve.w[k];
    im += v.im * curve.w[k];
  }
  return c(re, im);
}

/** Winding number n(γ, a) of a sampled closed curve around a (sum of angle steps / 2π). */
export function windingNumber(pts: Complex[], a: Complex): number {
  return windingOfImage((z) => csub(z, a), pts);
}

/** Res(f, p) = (1/2πi) ∮_{|z−p|=r} f dz, computed on a small circle. */
export function residue(f: CFn, p: Complex, r = 0.02, n = 256): Complex {
  const I = contourIntegral(f, circleCurve(p, r, n));
  return cdiv(I, c(0, 2 * Math.PI));
}

/** Distance from a to the nearest sample of a curve. */
export const distToCurve = (pts: Complex[], a: Complex) => Math.min(...pts.map((p) => cabs(csub(p, a))));

/* ───────────────────────── Riemann zeta ───────────────────────── */

// Bernoulli numbers B_2 … B_30 and the Euler–Maclaurin coefficients B_2k / (2k)!
const B2K = [1 / 6, -1 / 30, 1 / 42, -1 / 30, 5 / 66, -691 / 2730, 7 / 6, -3617 / 510, 43867 / 798, -174611 / 330, 854513 / 138, -236364091 / 2730, 8553103 / 6, -23749461029 / 870, 8615841276005 / 14322];
const EMC = B2K.map((b, k) => {
  let f = 1;
  for (let i = 2; i <= 2 * (k + 1); i++) f *= i;
  return b / f;
});

/**
 * ζ(s) for any complex s ≠ 1 with Re s ≥ −20 or so, by Euler–Maclaurin summation:
 *   ζ(s) = Σ_{n<N} n^{-s} + N^{1-s}/(s−1) + N^{-s}/2 + Σ_{k=1}^{15} B_2k/(2k)! · s(s+1)…(s+2k−2) · N^{-s-2k+1}
 * with N ≈ 10 + 0.6|s| so the tail is below 1e-12 for |Im s| ≤ 100.
 */
export function zeta(s: Complex): Complex {
  if (s.re === 1 && s.im === 0) return c(Infinity, 0);
  const N = Math.max(12, Math.ceil(10 + 0.6 * cabs(s)));
  let re = 0;
  let im = 0;
  for (let n = 1; n < N; n++) {
    const t = nPowNeg(Math.log(n), s);
    re += t.re;
    im += t.im;
  }
  const lnN = Math.log(N);
  const Ns = nPowNeg(lnN, s); // N^{-s}
  const tail = cdiv(cmul(Ns, c(N, 0)), c(s.re - 1, s.im)); // N^{1-s}/(s-1)
  re += tail.re + Ns.re / 2;
  im += tail.im + Ns.im / 2;
  // Σ_k c_k · s(s+1)…(s+2k−2) · N^{-s-2k+1}
  let poch = s; // s(s+1)…(s+2k−2), starting with k = 1: just s
  let Np = cdiv(Ns, c(N, 0)); // N^{-s-1}
  for (let k = 0; k < EMC.length; k++) {
    const term = cmul(poch, Np);
    re += EMC[k] * term.re;
    im += EMC[k] * term.im;
    poch = cmul(cmul(poch, c(s.re + 2 * k + 1, s.im)), c(s.re + 2 * k + 2, s.im));
    Np = c(Np.re / (N * N), Np.im / (N * N));
  }
  return c(re, im);
}

/**
 * Dirichlet eta η(s) = Σ (−1)^{n−1} n^{-s} by Borwein's acceleration (n terms); ζ(s) = η(s)/(1 − 2^{1−s}).
 * Independent of `zeta` — used to cross-check it for moderate |Im s|.
 */
export function etaBorwein(s: Complex, n = 60): Complex {
  const d: number[] = [];
  let sum = 0;
  let term = 1 / n; // (n+i−1)! 4^i / ((n−i)! (2i)!) at i = 0 is (n−1)!/n! = 1/n
  for (let i = 0; i <= n; i++) {
    if (i > 0) term *= ((n + i - 1) * 4 * (n - i + 1)) / ((2 * i - 1) * (2 * i));
    sum += term;
    d.push(n * sum);
  }
  let re = 0;
  let im = 0;
  for (let k = 0; k < n; k++) {
    const t = nPowNeg(Math.log(k + 1), s);
    const w = ((k % 2 ? -1 : 1) * (d[k] - d[n])) / d[n];
    re += w * t.re;
    im += w * t.im;
  }
  return c(-re, -im);
}

export function zetaViaEta(s: Complex, n = 60): Complex {
  return cdiv(etaBorwein(s, n), csub(c(1, 0), cpow(c(2, 0), c(1 - s.re, -s.im))));
}

/** log Γ(z) for Re z > 0 (Stirling after shifting by 8); its imaginary part is continuous in z. */
export function logGamma(z: Complex): Complex {
  let re = 0;
  let im = 0;
  let w = z;
  for (let k = 0; k < 8; k++) {
    const l = clog(w);
    re -= l.re;
    im -= l.im;
    w = c(w.re + 1, w.im);
  }
  const lw = clog(w);
  const a = cmul(c(w.re - 0.5, w.im), lw); // (w − ½) log w
  const inv = cdiv(c(1, 0), w);
  const inv2 = cmul(inv, inv);
  // 1/(12w) − 1/(360w³) + 1/(1260w⁵) − 1/(1680w⁷)
  let ser = c(-1 / 1680, 0);
  ser = cadd(cmul(ser, inv2), c(1 / 1260, 0));
  ser = cadd(cmul(ser, inv2), c(-1 / 360, 0));
  ser = cadd(cmul(ser, inv2), c(1 / 12, 0));
  ser = cmul(ser, inv);
  return c(re + a.re - w.re + 0.5 * Math.log(2 * Math.PI) + ser.re, im + a.im - w.im + ser.im);
}

/** Riemann–Siegel theta θ(t) = arg Γ(1/4 + it/2) − (t/2) log π. */
export const rsTheta = (t: number) => logGamma(c(0.25, t / 2)).im - (t / 2) * Math.log(Math.PI);

/** Hardy's Z(t) = e^{iθ(t)} ζ(1/2 + it): real, |Z(t)| = |ζ(1/2 + it)|, sign changes at zeros. */
export function hardyZ(t: number): number {
  const th = rsTheta(t);
  const z = zeta(c(0.5, t));
  return Math.cos(th) * z.re - Math.sin(th) * z.im;
}

/** Zeros of ζ on the critical line with 0 < t ≤ tMax (sign changes of Z, refined by bisection). */
export function criticalZeros(tMax = 60, step = 0.05): number[] {
  const out: number[] = [];
  let t0 = 1;
  let z0 = hardyZ(t0);
  for (let t = t0 + step; t <= tMax + 1e-9; t += step) {
    const z = hardyZ(t);
    if (z0 === 0 || z0 * z < 0) {
      let a = t0;
      let b = t;
      let fa = z0;
      for (let k = 0; k < 60; k++) {
        const m = (a + b) / 2;
        const fm = hardyZ(m);
        if (fa * fm <= 0) b = m;
        else {
          a = m;
          fa = fm;
        }
      }
      out.push((a + b) / 2);
    }
    t0 = t;
    z0 = z;
  }
  return out;
}

/** The first nontrivial zeros (imaginary parts), from Odlyzko's tables. */
export const KNOWN_ZEROS = [14.134725141734693, 21.022039638771555, 25.010857580145688, 30.424876125859513, 32.935061587739189, 37.586178158825671, 40.918719012147495, 43.327073280914999, 48.005150881167159, 49.773832477672302, 52.970321477714460, 56.446247697063394, 59.347044002602353];

/** Partial sums S_1 … S_N of Σ n^{-s}. */
export function dirichletPartialSums(s: Complex, N: number): Complex[] {
  const out: Complex[] = [];
  let re = 0;
  let im = 0;
  for (let n = 1; n <= N; n++) {
    const t = nPowNeg(Math.log(n), s);
    re += t.re;
    im += t.im;
    out.push(c(re, im));
  }
  return out;
}

/** S_N − N^{1−s}/(1−s): for 0 < Re s < 1 these "corrected" partial sums do converge to ζ(s). */
export function correctedPartialSum(s: Complex, N: number): Complex {
  const S = dirichletPartialSums(s, N)[N - 1];
  const corr = cdiv(cmul(nPowNeg(Math.log(N), s), c(N, 0)), c(1 - s.re, -s.im));
  return csub(S, corr);
}

export function primesUpTo(n: number): number[] {
  const sieve = new Uint8Array(n + 1);
  const out: number[] = [];
  for (let i = 2; i <= n; i++) {
    if (sieve[i]) continue;
    out.push(i);
    for (let j = i * i; j <= n; j += i) sieve[j] = 1;
  }
  return out;
}

/** Partial Euler products Π_{p ≤ P} (1 − p^{-s})^{-1}, one per prime up to P. */
export function eulerProducts(s: Complex, P: number): { p: number; value: Complex }[] {
  let v = c(1, 0);
  return primesUpTo(P).map((p) => {
    v = cdiv(v, csub(c(1, 0), nPowNeg(Math.log(p), s)));
    return { p, value: v };
  });
}
