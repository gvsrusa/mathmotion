// PDE numerics: explicit finite differences for the heat equation (1D rod, 2D plate),
// the vibrating string (sine modes + d'Alembert), Laplace relaxation and separated mode sums.
// Pure functions on typed arrays (also imported by the heat Web Worker).

/** Boundary conditions. dirichlet = edges held at a fixed temperature; insulated = no heat crosses the edge (Neumann); periodic = wrap around. */
export type HeatBC = "dirichlet" | "insulated" | "periodic";

/** Largest stable explicit step ratio r = κΔt/Δx² (1D: 1/2, 2D: 1/4). */
export const stableR = (dims: 1 | 2) => (dims === 1 ? 0.5 : 0.25);

/**
 * One explicit (FTCS) step of u_t = κ u_xx on a rod: uᵢ ← uᵢ + r(uᵢ₊₁ − 2uᵢ + uᵢ₋₁).
 * Dirichlet: the end cells are held at `edge` (they act as the boundary). Insulated: mirror
 * ghost cells (total heat Σuᵢ is conserved exactly). Periodic: wrap.
 */
export function heatStep1D(u: Float64Array, r: number, bc: HeatBC = "dirichlet", edge = 0, out = new Float64Array(u.length)) {
  const n = u.length;
  for (let i = 0; i < n; i++) {
    let l = i - 1;
    let rr = i + 1;
    if (bc === "periodic") {
      l = (l + n) % n;
      rr = rr % n;
    } else if (bc === "insulated") {
      if (l < 0) l = 0;
      if (rr >= n) rr = n - 1;
    }
    if (bc === "dirichlet" && (i === 0 || i === n - 1)) {
      out[i] = edge;
      continue;
    }
    out[i] = u[i] + r * (u[rr] - 2 * u[i] + u[l]);
  }
  return out;
}

/**
 * One explicit step of u_t = κ(u_xx + u_yy) on a w×h grid (row-major), 5-point Laplacian.
 * `fixed` (optional mask, 1 = clamped cell such as a held heater) keeps those cells unchanged.
 * Boundaries as in `heatStep1D`; for "dirichlet" the outside of the grid is held at `edge`.
 */
export function heatStep2D(
  u: Float64Array,
  w: number,
  h: number,
  r: number,
  bc: HeatBC = "insulated",
  edge = 0,
  fixed?: Uint8Array,
  out = new Float64Array(u.length),
) {
  const at = (x: number, y: number) => {
    if (x < 0 || x >= w || y < 0 || y >= h) {
      if (bc === "dirichlet") return edge;
      if (bc === "periodic") return u[((y + h) % h) * w + ((x + w) % w)];
      return u[Math.min(h - 1, Math.max(0, y)) * w + Math.min(w - 1, Math.max(0, x))];
    }
    return u[y * w + x];
  };
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (fixed && fixed[i]) {
        out[i] = u[i];
        continue;
      }
      out[i] = u[i] + r * (at(x + 1, y) + at(x - 1, y) + at(x, y + 1) + at(x, y - 1) - 4 * u[i]);
    }
  return out;
}

/** Run `steps` 2D heat steps, ping-ponging two buffers; returns the final grid. */
export function heatRun2D(u0: Float64Array, w: number, h: number, r: number, steps: number, bc: HeatBC = "insulated", edge = 0, fixed?: Uint8Array) {
  let a = Float64Array.from(u0);
  let b = new Float64Array(u0.length);
  for (let s = 0; s < steps; s++) {
    heatStep2D(a, w, h, r, bc, edge, fixed, b);
    [a, b] = [b, a];
  }
  return a;
}

export const total = (u: ArrayLike<number>) => {
  let s = 0;
  for (let i = 0; i < u.length; i++) s += u[i];
  return s;
};

// ---------- Vibrating string on [0, L] (fixed ends), unit wave speed unless given ----------

/** Sine coefficients bₙ = (2/L)∫₀ᴸ f(x) sin(nπx/L) dx of samples f(xⱼ), xⱼ = jL/(M−1) (trapezoid). */
export function sineCoefficients(samples: ArrayLike<number>, N: number, L = 1) {
  const M = samples.length;
  const dx = L / (M - 1);
  const b = new Float64Array(N + 1);
  for (let n = 1; n <= N; n++) {
    let s = 0;
    for (let j = 0; j < M; j++) {
      const w = j === 0 || j === M - 1 ? 0.5 : 1;
      s += w * samples[j] * Math.sin((n * Math.PI * j * dx) / L);
    }
    b[n] = (2 / L) * s * dx;
  }
  return b;
}

/** Standing-wave sum u(x, t) = Σ bₙ sin(nπx/L) cos(nπct/L) (string released from rest). */
export function stringModes(b: ArrayLike<number>, x: number, t: number, L = 1, c = 1) {
  let s = 0;
  for (let n = 1; n < b.length; n++) s += b[n] * Math.sin((n * Math.PI * x) / L) * Math.cos((n * Math.PI * c * t) / L);
  return s;
}

/** Odd, 2L-periodic extension of samples f on [0, L] (linear interpolation) — the shape d'Alembert's waves carry. */
export function oddExtension(samples: ArrayLike<number>, x: number, L = 1) {
  const M = samples.length;
  let y = ((x % (2 * L)) + 2 * L) % (2 * L);
  let sign = 1;
  if (y > L) {
    y = 2 * L - y;
    sign = -1;
  }
  const p = (y / L) * (M - 1);
  const i = Math.min(M - 2, Math.floor(p));
  const f = p - i;
  return sign * (samples[i] * (1 - f) + samples[i + 1] * f);
}

/** d'Alembert: u(x, t) = ½[F(x − ct) + F(x + ct)] with F the odd periodic extension. Returns [right-moving, left-moving] halves. */
export function dAlembert(samples: ArrayLike<number>, x: number, t: number, L = 1, c = 1): [number, number] {
  return [0.5 * oddExtension(samples, x - c * t, L), 0.5 * oddExtension(samples, x + c * t, L)];
}

/** Triangle "pluck" at position p ∈ (0, 1) of height a, sampled at M points of [0, L]. */
export function pluckShape(p: number, a: number, M: number, L = 1) {
  const out = new Float64Array(M);
  for (let j = 0; j < M; j++) {
    const x = (j / (M - 1)) * L;
    out[j] = x <= p * L ? (a * x) / (p * L) : (a * (L - x)) / (L - p * L);
  }
  return out;
}

/** Energy in mode n relative to the total: bₙ²n² / Σ bₖ²k² (string energy ∝ n²bₙ²). */
export function modeEnergy(b: ArrayLike<number>) {
  let tot = 0;
  for (let n = 1; n < b.length; n++) tot += n * n * b[n] * b[n];
  return Array.from(b, (v, n) => (n === 0 || tot === 0 ? 0 : (n * n * v * v) / tot));
}

// ---------- Laplace's equation: relaxation ----------

/**
 * One Gauss–Seidel / SOR sweep for ∇²u = 0 on a w×h grid; cells with fixed[i] = 1 are boundary
 * values (never changed). ω = 1 is Gauss–Seidel, 1 < ω < 2 over-relaxes. Returns the max change.
 */
export function relaxSweep(u: Float64Array, w: number, h: number, fixed: Uint8Array, omega = 1) {
  let maxD = 0;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (fixed[i]) continue;
      let s = 0;
      let k = 0;
      if (x > 0) {
        s += u[i - 1];
        k++;
      }
      if (x < w - 1) {
        s += u[i + 1];
        k++;
      }
      if (y > 0) {
        s += u[i - w];
        k++;
      }
      if (y < h - 1) {
        s += u[i + w];
        k++;
      }
      const nu = u[i] + omega * (s / k - u[i]);
      maxD = Math.max(maxD, Math.abs(nu - u[i]));
      u[i] = nu;
    }
  return maxD;
}

/** Largest |∇²u| (discrete, 5-point) over interior free cells: 0 for an exactly harmonic grid. */
export function laplacianResidual(u: Float64Array, w: number, h: number, fixed: Uint8Array) {
  let m = 0;
  for (let y = 1; y < h - 1; y++)
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      if (fixed[i]) continue;
      m = Math.max(m, Math.abs(u[i - 1] + u[i + 1] + u[i - w] + u[i + w] - 4 * u[i]));
    }
  return m;
}

/** Frame boundary for an n×n grid: outer ring fixed, heights from `edgeFn(side, s)` with side 0=bottom,1=right,2=top,3=left and s ∈ [0, 1]. */
export function frameGrid(n: number, edgeFn: (side: number, s: number) => number) {
  const u = new Float64Array(n * n);
  const fixed = new Uint8Array(n * n);
  for (let k = 0; k < n; k++) {
    const s = k / (n - 1);
    const set = (x: number, y: number, v: number) => {
      u[y * n + x] = v;
      fixed[y * n + x] = 1;
    };
    set(k, 0, edgeFn(0, s));
    set(n - 1, k, edgeFn(1, s));
    set(k, n - 1, edgeFn(2, s));
    set(0, k, edgeFn(3, s));
  }
  return { u, fixed };
}

// ---------- Separation of variables: mode sums on [0, π] ----------

/** Heat: u(x, t) = Σ bₙ sin(nx) e^{−n²t}. Wave: u(x, t) = Σ bₙ sin(nx) cos(nt). (L = π, κ = c = 1.) */
export function modeSum(kind: "heat" | "wave", b: ArrayLike<number>, x: number, t: number) {
  let s = 0;
  for (let i = 0; i < b.length; i++) {
    const n = i + 1;
    s += b[i] * Math.sin(n * x) * (kind === "heat" ? Math.exp(-n * n * t) : Math.cos(n * t));
  }
  return s;
}
/** Time factor of mode n. */
export const modeTime = (kind: "heat" | "wave", n: number, t: number) => (kind === "heat" ? Math.exp(-n * n * t) : Math.cos(n * t));
