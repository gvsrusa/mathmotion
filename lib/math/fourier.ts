// Fourier & Laplace numerics: DFT/FFT, Fourier-series coefficients, epicycles, the winding
// machine (Fourier transform as a centre of mass) and e^{st} spirals. Pure functions, no DOM.

export type Pt = [number, number];
/** Complex signal as two parallel arrays. */
export type CxArr = { re: Float64Array; im: Float64Array };

const TAU = 2 * Math.PI;

/** Direct discrete Fourier transform X_k = Σ x_n e^{−2πikn/N} (inverse: sign +, divided by N). O(N²). */
export function dft(re: ArrayLike<number>, im?: ArrayLike<number>, inverse = false): CxArr {
  const N = re.length;
  const oRe = new Float64Array(N);
  const oIm = new Float64Array(N);
  const s = inverse ? 1 : -1;
  for (let k = 0; k < N; k++) {
    let a = 0;
    let b = 0;
    for (let n = 0; n < N; n++) {
      const th = (s * TAU * k * n) / N;
      const c = Math.cos(th);
      const d = Math.sin(th);
      const xr = re[n];
      const xi = im ? im[n] : 0;
      a += xr * c - xi * d;
      b += xr * d + xi * c;
    }
    oRe[k] = inverse ? a / N : a;
    oIm[k] = inverse ? b / N : b;
  }
  return { re: oRe, im: oIm };
}

export const isPow2 = (n: number) => n > 0 && (n & (n - 1)) === 0;

/** Radix-2 Cooley–Tukey FFT (iterative, in place on copies). Falls back to `dft` when N is not a power of 2. */
export function fft(re: ArrayLike<number>, im?: ArrayLike<number>, inverse = false): CxArr {
  const N = re.length;
  if (!isPow2(N)) return dft(re, im, inverse);
  const R = Float64Array.from(re);
  const I = im ? Float64Array.from(im) : new Float64Array(N);
  for (let i = 1, j = 0; i < N; i++) {
    let bit = N >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [R[i], R[j]] = [R[j], R[i]];
      [I[i], I[j]] = [I[j], I[i]];
    }
  }
  const s = inverse ? 1 : -1;
  for (let len = 2; len <= N; len <<= 1) {
    const th = (s * TAU) / len;
    const wr = Math.cos(th);
    const wi = Math.sin(th);
    for (let i = 0; i < N; i += len) {
      let cr = 1;
      let ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const a = i + k;
        const b = a + len / 2;
        const tr = R[b] * cr - I[b] * ci;
        const ti = R[b] * ci + I[b] * cr;
        R[b] = R[a] - tr;
        I[b] = I[a] - ti;
        R[a] += tr;
        I[a] += ti;
        const ncr = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = ncr;
      }
    }
  }
  if (inverse)
    for (let k = 0; k < N; k++) {
      R[k] /= N;
      I[k] /= N;
    }
  return { re: R, im: I };
}

// ---------- Fourier series of 2π-periodic waves ----------

export type WaveKind = "square" | "sawtooth" | "triangle";

/** Target wave on (−π, π]: square = sign(x), sawtooth = x/π, triangle = 1 − 2|x|/π. */
export function wave(kind: WaveKind, x: number) {
  const t = ((((x + Math.PI) % TAU) + TAU) % TAU) - Math.PI;
  if (kind === "square") return t === 0 || Math.abs(t) === Math.PI ? 0 : Math.sign(t);
  if (kind === "sawtooth") return Math.abs(t) === Math.PI ? 0 : t / Math.PI;
  return 1 - (2 * Math.abs(t)) / Math.PI;
}

/** Exact sine coefficient b_n (square: 4/(nπ) for odd n; sawtooth: 2(−1)^{n+1}/(nπ)). Triangle is a cosine series: see `waveCosCoef`. */
export function waveSinCoef(kind: WaveKind, n: number) {
  if (n < 1) return 0;
  if (kind === "square") return n % 2 ? 4 / (n * Math.PI) : 0;
  if (kind === "sawtooth") return (2 * (n % 2 ? 1 : -1)) / (n * Math.PI);
  return 0;
}
/** Exact cosine coefficient a_n (triangle: 8/(n²π²) for odd n, else 0). */
export function waveCosCoef(kind: WaveKind, n: number) {
  if (kind === "triangle" && n >= 1) return n % 2 ? 8 / (n * n * Math.PI * Math.PI) : 0;
  return 0;
}

/** Partial Fourier sum S_N(x) using harmonics 1..N. */
export function wavePartial(kind: WaveKind, x: number, N: number) {
  let s = 0;
  for (let n = 1; n <= N; n++) s += waveSinCoef(kind, n) * Math.sin(n * x) + waveCosCoef(kind, n) * Math.cos(n * x);
  return s;
}

/** Numerical Fourier coefficients of a 2π-periodic f: a_n = (1/π)∫f cos nx, b_n = (1/π)∫f sin nx (midpoint rule, M samples). */
export function fourierCoefficients(f: (x: number) => number, N: number, M = 4096) {
  const a = new Float64Array(N + 1);
  const b = new Float64Array(N + 1);
  const h = TAU / M;
  for (let m = 0; m < M; m++) {
    const x = -Math.PI + (m + 0.5) * h;
    const y = f(x);
    for (let n = 0; n <= N; n++) {
      a[n] += y * Math.cos(n * x) * h;
      b[n] += y * Math.sin(n * x) * h;
    }
  }
  for (let n = 0; n <= N; n++) {
    a[n] /= Math.PI;
    b[n] /= Math.PI;
  }
  return { a, b };
}

/** Gibbs: peak of S_N for the square wave on (0, π) — tends to ≈ 1.17898 (overshoot ≈ 8.95 % of the jump 2). */
export function gibbsPeak(kind: WaveKind, N: number, samples = 4000) {
  let m = -Infinity;
  for (let i = 1; i < samples; i++) {
    const x = (i / samples) * Math.PI;
    m = Math.max(m, wavePartial(kind, x, N));
  }
  return m;
}

// ---------- Epicycles (complex Fourier series of a closed path) ----------

export type Epicycle = { freq: number; amp: number; phase: number; re: number; im: number };

/** Resample a polyline (closed by joining last → first) to n points evenly spaced by arc length. */
export function resampleClosed(pts: Pt[], n: number): Pt[] {
  if (pts.length < 2) return Array.from({ length: n }, () => (pts[0] ? [...pts[0]] : [0, 0]) as Pt);
  const segs: number[] = [];
  let total = 0;
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % pts.length];
    const l = Math.hypot(b[0] - a[0], b[1] - a[1]);
    segs.push(l);
    total += l;
  }
  if (total === 0) return Array.from({ length: n }, () => [...pts[0]] as Pt);
  const out: Pt[] = [];
  let seg = 0;
  let acc = 0;
  for (let k = 0; k < n; k++) {
    const target = (k / n) * total;
    while (seg < segs.length - 1 && acc + segs[seg] < target) acc += segs[seg++];
    const a = pts[seg];
    const b = pts[(seg + 1) % pts.length];
    const f = segs[seg] ? (target - acc) / segs[seg] : 0;
    out.push([a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f]);
  }
  return out;
}

/**
 * DFT of a closed path z_n = x_n + i y_n → circles c_k e^{ikt}, frequencies −N/2..N/2−1,
 * sorted by radius (largest first). c_k = (1/N)Σ z_n e^{−2πikn/N}.
 */
export function epicycles(pts: Pt[]): Epicycle[] {
  const N = pts.length;
  const X = fft(
    pts.map((p) => p[0]),
    pts.map((p) => p[1]),
  );
  const out: Epicycle[] = [];
  for (let k = 0; k < N; k++) {
    const freq = k < N / 2 ? k : k - N;
    const re = X.re[k] / N;
    const im = X.im[k] / N;
    out.push({ freq, re, im, amp: Math.hypot(re, im), phase: Math.atan2(im, re) });
  }
  return out.sort((a, b) => b.amp - a.amp || Math.abs(a.freq) - Math.abs(b.freq));
}

/** Tip positions of the first `count` circles (centre chain) at time t ∈ [0, 2π). Returns count+1 points starting at the origin. */
export function epicycleChain(cs: Epicycle[], t: number, count: number): Pt[] {
  let x = 0;
  let y = 0;
  const chain: Pt[] = [[0, 0]];
  for (let i = 0; i < Math.min(count, cs.length); i++) {
    const c = cs[i];
    const th = c.freq * t + c.phase;
    x += c.amp * Math.cos(th);
    y += c.amp * Math.sin(th);
    chain.push([x, y]);
  }
  return chain;
}

/** The whole curve traced by `count` circles, sampled at `samples` times. */
export function epicycleTrace(cs: Epicycle[], count: number, samples = 400): Pt[] {
  const out: Pt[] = [];
  for (let s = 0; s < samples; s++) {
    const ch = epicycleChain(cs, (s / samples) * TAU, count);
    out.push(ch[ch.length - 1]);
  }
  return out;
}

/** Root-mean-square distance between the target samples and the `count`-circle reconstruction at the same times. */
export function epicycleError(pts: Pt[], cs: Epicycle[], count: number) {
  const N = pts.length;
  let s = 0;
  for (let n = 0; n < N; n++) {
    const ch = epicycleChain(cs, (n / N) * TAU, count);
    const [x, y] = ch[ch.length - 1];
    s += (x - pts[n][0]) ** 2 + (y - pts[n][1]) ** 2;
  }
  return Math.sqrt(s / N);
}

/** Preset closed shapes, roughly in [−1, 1]², listed counter-clockwise. */
export type ShapeId = "heart" | "star" | "pi" | "square" | "circle";
export function shapePath(id: ShapeId, n = 256): Pt[] {
  if (id === "circle") return Array.from({ length: n }, (_, k) => [0.8 * Math.cos((TAU * k) / n), 0.8 * Math.sin((TAU * k) / n)] as Pt);
  if (id === "heart")
    return Array.from({ length: n }, (_, k) => {
      const t = (TAU * k) / n;
      const x = 16 * Math.sin(t) ** 3;
      const y = 13 * Math.cos(t) - 5 * Math.cos(2 * t) - 2 * Math.cos(3 * t) - Math.cos(4 * t);
      return [-x / 18, y / 18 + 0.1] as Pt;
    });
  if (id === "star") {
    const v: Pt[] = [];
    for (let i = 0; i < 10; i++) {
      const r = i % 2 ? 0.38 : 0.95;
      const a = Math.PI / 2 + (i * Math.PI) / 5;
      v.push([r * Math.cos(a), r * Math.sin(a)]);
    }
    return resampleClosed(v, n);
  }
  if (id === "square") return resampleClosed([[-0.75, -0.75], [0.75, -0.75], [0.75, 0.75], [-0.75, 0.75]], n);
  // the letter π as one closed outline (bar on top, two legs)
  const P: Pt[] = [
    [-0.95, 0.55], [-0.85, 0.75], [0.9, 0.75], [0.9, 0.5], [0.45, 0.5], [0.45, -0.45], [0.55, -0.6], [0.75, -0.55],
    [0.8, -0.72], [0.5, -0.85], [0.25, -0.65], [0.22, 0.5], [-0.25, 0.5], [-0.35, -0.3], [-0.6, -0.85], [-0.85, -0.78],
    [-0.55, -0.25], [-0.45, 0.5], [-0.75, 0.5],
  ];
  return resampleClosed(
    P.map(([x, y]) => [x, y]),
    n,
  ).reverse();
}

// ---------- Fourier transform: the winding machine ----------

/** Signal made of cosines: g(t) = offset + Σ a_j cos(2π f_j t). */
export type Tone = { freq: number; amp: number };
export const toneSignal = (tones: Tone[], t: number, offset = 1) => tones.reduce((s, w) => s + w.amp * Math.cos(TAU * w.freq * t), offset);

/**
 * Wind g(t), t ∈ [0, T], around the circle at winding frequency f: points g(t)·e^{−2πift}.
 * Returns the centre of mass (1/T)∫ g(t)e^{−2πift} dt (midpoint rule with `samples` points).
 */
export function windingCentre(g: (t: number) => number, f: number, T: number, samples = 1200): Pt {
  let x = 0;
  let y = 0;
  for (let i = 0; i < samples; i++) {
    const t = ((i + 0.5) / samples) * T;
    const v = g(t);
    x += v * Math.cos(-TAU * f * t);
    y += v * Math.sin(-TAU * f * t);
  }
  return [x / samples, y / samples];
}

/** |centre of mass| as a function of winding frequency, f from 0 to fMax. */
export function windingSpectrum(g: (t: number) => number, T: number, fMax: number, steps = 240, samples = 600) {
  return Array.from({ length: steps + 1 }, (_, i) => {
    const f = (i / steps) * fMax;
    const [x, y] = windingCentre(g, f, T, samples);
    return { f, mag: Math.hypot(x, y), re: x };
  });
}

// ---------- Laplace: e^{st} and impulse responses ----------

/** e^{st} for complex s = σ + iω, at real t: point (e^{σt}cos ωt, e^{σt} sin ωt). */
export const expST = (sigma: number, omega: number, t: number): Pt => [Math.exp(sigma * t) * Math.cos(omega * t), Math.exp(sigma * t) * Math.sin(omega * t)];

/** Impulse response of a conjugate pole pair at s = σ ± iω (unit gain): h(t) = e^{σt} cos(ωt). Its transform is (s − σ)/((s − σ)² + ω²). */
export const poleResponse = (sigma: number, omega: number, t: number) => Math.exp(sigma * t) * Math.cos(omega * t);

/** Numerical Laplace transform F(s) = ∫₀^∞ f(t)e^{−st} dt for real s > 0 (trapezoid on [0, tMax]). */
export function laplaceNumeric(f: (t: number) => number, s: number, tMax = 60, steps = 60000) {
  const h = tMax / steps;
  let acc = 0;
  for (let i = 0; i <= steps; i++) {
    const t = i * h;
    const w = i === 0 || i === steps ? 0.5 : 1;
    acc += w * f(t) * Math.exp(-s * t);
  }
  return acc * h;
}

/** Stability class of a pole with real part σ. */
export const poleStability = (sigma: number) => (sigma < -1e-9 ? "decays" : sigma > 1e-9 ? "grows" : "rings forever");
