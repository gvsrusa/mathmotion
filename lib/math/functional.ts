// Functional analysis: ℓᵖ norms and unit balls in ℝ², the parallelogram law, Cauchy sequences of
// functions under different norms, Fourier coordinates in L², operators on ℝ²/ℓ² and their spectra
// (2×2 eigenvalues, singular values, shifts, the discrete Laplacian).
// References: Kreyszig, Introductory Functional Analysis with Applications (1978);
// Brezis, Functional Analysis, Sobolev Spaces and PDEs (2011); Reed & Simon, Methods of Modern
// Mathematical Physics I.

export type V2 = [number, number];
export type C = [number, number]; // complex number [re, im]

/** ‖x‖_p = (Σ|xᵢ|ᵖ)^{1/p}; p = Infinity gives max |xᵢ|. Stable for large p. */
export function lpNorm(x: number[], p: number): number {
  const m = Math.max(0, ...x.map(Math.abs));
  if (p === Infinity || m === 0) return m;
  return m * Math.pow(x.reduce((s, xi) => s + Math.pow(Math.abs(xi) / m, p), 0), 1 / p);
}

/** Boundary of the ℓᵖ unit ball in ℝ² as a closed polygon (rays at n angles rescaled to norm 1). */
export function unitBall(p: number, n = 240): V2[] {
  return Array.from({ length: n + 1 }, (_, i) => {
    const a = (2 * Math.PI * i) / n;
    const d: V2 = [Math.cos(a), Math.sin(a)];
    const r = lpNorm(d, p);
    return [d[0] / r, d[1] / r];
  });
}

/** Area of the ℓᵖ unit ball in ℝ²: 4Γ(1+1/p)²/Γ(1+2/p) (p = 1 → 2, p = 2 → π, p = ∞ → 4). */
export function ballArea(p: number): number {
  if (p === Infinity) return 4;
  return (4 * gamma(1 + 1 / p) ** 2) / gamma(1 + 2 / p);
}

/** Lanczos Γ(z) for z > 0. */
export function gamma(z: number): number {
  if (z < 0.5) return Math.PI / (Math.sin(Math.PI * z) * gamma(1 - z));
  const g = 7;
  const c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  z -= 1;
  let x = c[0];
  for (let i = 1; i < g + 2; i++) x += c[i] / (z + i);
  const t = z + g + 0.5;
  return Math.sqrt(2 * Math.PI) * Math.pow(t, z + 0.5) * Math.exp(-t) * x;
}

/** Parallelogram law gap ‖x+y‖² + ‖x−y‖² − 2‖x‖² − 2‖y‖² in ℓᵖ (zero for all x, y iff p = 2). */
export function parallelogramGap(x: V2, y: V2, p: number) {
  const n = (v: V2) => lpNorm(v, p) ** 2;
  return n([x[0] + y[0], x[1] + y[1]]) + n([x[0] - y[0], x[1] - y[1]]) - 2 * n(x) - 2 * n(y);
}

// ---------- functions on an interval ----------
/** Sample f on [a, b] at n+1 equally spaced points. */
export const sample = (f: (x: number) => number, a: number, b: number, n = 400) => Array.from({ length: n + 1 }, (_, i) => f(a + ((b - a) * i) / n));

/** Trapezoid ∫ₐᵇ f. */
export function integrate(f: (x: number) => number, a: number, b: number, n = 2000) {
  const h = (b - a) / n;
  let s = (f(a) + f(b)) / 2;
  for (let i = 1; i < n; i++) s += f(a + i * h);
  return s * h;
}
/** L² inner product ⟨f, g⟩ = ∫ f g on [a, b]. */
export const innerL2 = (f: (x: number) => number, g: (x: number) => number, a: number, b: number, n = 2000) => integrate((x) => f(x) * g(x), a, b, n);
export const normL2 = (f: (x: number) => number, a: number, b: number, n = 2000) => Math.sqrt(innerL2(f, f, a, b, n));
/** sup |f| on [a, b], approximated on a fine grid. */
export const normSup = (f: (x: number) => number, a: number, b: number, n = 4000) => Math.max(...sample((x) => Math.abs(f(x)), a, b, n));

/** Ramp f_n on [0, 1]: 0 left of ½ − 1/(2n), 1 right of ½ + 1/(2n), linear between. Cauchy in L², not in sup. */
export const ramp = (n: number) => (x: number) => Math.min(1, Math.max(0, n * (x - 0.5) + 0.5));
/** ‖f_n − f_m‖₂ and ‖f_n − f_m‖_∞ for the ramps (numerical). */
export const rampDistL2 = (n: number, m: number) => normL2((x) => ramp(n)(x) - ramp(m)(x), 0, 1, 20000);
export const rampDistSup = (n: number, m: number) => normSup((x) => ramp(n)(x) - ramp(m)(x), 0, 1, 20000);

// ---------- Fourier coordinates in L²(−π, π) ----------
export type WaveName = "square" | "sawtooth" | "triangle";
export function wave(name: WaveName): (x: number) => number {
  if (name === "square") return (x) => (x === 0 || Math.abs(x) === Math.PI ? 0 : Math.sign(Math.sin(x)));
  if (name === "sawtooth") return (x) => (Math.abs(x) >= Math.PI ? 0 : x / Math.PI);
  return (x) => 1 - (2 * Math.abs(x)) / Math.PI;
}
/** Exact Fourier sine/cosine coefficients: f ≈ a₀/2 + Σ aₖ cos kx + bₖ sin kx. */
export function waveCoeffs(name: WaveName, N: number): { a: number[]; b: number[] } {
  const a = Array(N + 1).fill(0), b = Array(N + 1).fill(0);
  for (let k = 1; k <= N; k++) {
    if (name === "square") b[k] = k % 2 ? 4 / (Math.PI * k) : 0;
    else if (name === "sawtooth") b[k] = (2 * (k % 2 ? 1 : -1)) / (Math.PI * k);
    else a[k] = k % 2 ? 8 / (Math.PI * Math.PI * k * k) : 0;
  }
  return { a, b };
}
/** Fourier coefficients computed numerically (cross-check). */
export function fourierCoeffs(f: (x: number) => number, N: number) {
  const a = [], b = [];
  for (let k = 0; k <= N; k++) {
    a.push(integrate((x) => f(x) * Math.cos(k * x), -Math.PI, Math.PI, 4000) / Math.PI);
    b.push(integrate((x) => f(x) * Math.sin(k * x), -Math.PI, Math.PI, 4000) / Math.PI);
  }
  return { a, b };
}
export const partialSum = (c: { a: number[]; b: number[] }, N: number) => (x: number) => {
  let s = c.a[0] / 2;
  for (let k = 1; k <= N; k++) s += c.a[k] * Math.cos(k * x) + c.b[k] * Math.sin(k * x);
  return s;
};
/** ‖f‖² in L²(−π, π) for the waves (square: 2π, sawtooth: 2π/3, triangle: 2π/3). */
export const waveNormSq = (name: WaveName) => (name === "square" ? 2 * Math.PI : (2 * Math.PI) / 3);
/** Squared L² error ‖f − S_N f‖² by Parseval: ‖f‖² − π(a₀²/2 + Σ aₖ² + bₖ²). */
export function fourierErrorSq(name: WaveName, N: number) {
  const c = waveCoeffs(name, N);
  let s = (c.a[0] * c.a[0]) / 2;
  for (let k = 1; k <= N; k++) s += c.a[k] ** 2 + c.b[k] ** 2;
  return Math.max(0, waveNormSq(name) - Math.PI * s);
}

// ---------- operators ----------
export type M2 = number[][];
/** Eigenvalues of a real 2×2 matrix as complex numbers. */
export function eigvals2(A: M2): [C, C] {
  const tr = A[0][0] + A[1][1], det = A[0][0] * A[1][1] - A[0][1] * A[1][0];
  const disc = (tr * tr) / 4 - det;
  if (disc >= 0) {
    const s = Math.sqrt(disc);
    return [[tr / 2 + s, 0], [tr / 2 - s, 0]];
  }
  const s = Math.sqrt(-disc);
  return [[tr / 2, s], [tr / 2, -s]];
}
/** Singular values σ₁ ≥ σ₂ of a 2×2 matrix (semi-axes of the image of the unit circle). */
export function singular2(A: M2): [number, number] {
  const a = A[0][0], b = A[0][1], c = A[1][0], d = A[1][1];
  const s = a * a + b * b + c * c + d * d, det = Math.abs(a * d - b * c);
  const r = Math.sqrt(Math.max(0, s * s - 4 * det * det));
  return [Math.sqrt((s + r) / 2), Math.sqrt(Math.max(0, (s - r) / 2))];
}
export const spectralRadius = (ls: C[]) => Math.max(...ls.map((l) => Math.hypot(l[0], l[1])));

/** Right shift S(x₀, x₁, …) = (0, x₀, x₁, …) truncated to n entries (left shift = transpose). */
export const rightShift = (n: number): number[][] => Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j + 1 ? 1 : 0)));
export const matVec = (A: number[][], x: number[]) => A.map((r) => r.reduce((s, a, j) => s + a * x[j], 0));
/** ‖(1, λ, λ², …)‖² = 1/(1 − |λ|²) for |λ| < 1 — the left shift's eigenvector lies in ℓ² iff |λ| < 1. */
export const geomNormSq = (lam: number) => (Math.abs(lam) < 1 ? 1 / (1 - lam * lam) : Infinity);

/** Discrete −d²/dx² on (0, L) with Dirichlet ends, n interior points: tridiagonal (2, −1)/h². */
export function laplacian1D(n: number, L = Math.PI): number[][] {
  const h = L / (n + 1);
  return Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 2 : Math.abs(i - j) === 1 ? -1 : 0) / (h * h)));
}
/** Its exact eigenvalues λ_k = (4/h²) sin²(kh/2) → k² (L = π) as n → ∞; eigenvector sin(k x_j). */
export const laplacianEig = (n: number, k: number, L = Math.PI) => {
  const h = L / (n + 1);
  return (4 / (h * h)) * Math.sin((k * Math.PI * h) / (2 * L)) ** 2;
};
export const laplacianMode = (n: number, k: number) => Array.from({ length: n }, (_, j) => Math.sin((k * Math.PI * (j + 1)) / (n + 1)));
