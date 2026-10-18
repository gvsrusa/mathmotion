// Number theory II: Gaussian integers ℤ[i], prime counting π(x), li(x), Riemann's R(x) and the
// explicit formula with a fixed table of zeta zeros.

// ---------- Gaussian integers ----------

export type G = [number, number]; // a + b i

export const gNorm = ([a, b]: G) => a * a + b * b;
export const gMul = ([a, b]: G, [c, d]: G): G => [a * c - b * d, a * d + b * c];
export const gConj = ([a, b]: G): G => [a, -b];
const z0 = (v: number) => (Object.is(v, -0) ? 0 : v);

export const isPrimeInt = (n: number) => {
  n = Math.abs(n);
  if (n < 2 || !Number.isInteger(n)) return false;
  for (let d = 2; d * d <= n; d++) if (n % d === 0) return false;
  return true;
};

/** Exact quotient z / w in ℤ[i], or null if w does not divide z. */
export function gDiv(z: G, w: G): G | null {
  const n = gNorm(w);
  if (n === 0) return null;
  const [p, q] = gMul(z, gConj(w));
  if (p % n !== 0 || q % n !== 0) return null;
  return [z0(p / n), z0(q / n)];
}

/**
 * a + bi is a Gaussian prime iff (i) ab ≠ 0 and a² + b² is a rational prime, or
 * (ii) one of a, b is 0 and the other is ± a rational prime ≡ 3 (mod 4).
 */
export function isGaussianPrime([a, b]: G) {
  if (a === 0 || b === 0) {
    const m = Math.abs(a + b);
    return isPrimeInt(m) && m % 4 === 3;
  }
  return isPrimeInt(a * a + b * b);
}

/** All (x, y) ∈ ℤ² with x² + y² = n. Their number is r₂(n). */
export function twoSquares(n: number): G[] {
  const out: G[] = [];
  const r = Math.floor(Math.sqrt(n));
  for (let x = -r; x <= r; x++) {
    const y2 = n - x * x;
    const y = Math.round(Math.sqrt(y2));
    if (y * y === y2) {
      out.push([x, y]);
      if (y !== 0) out.push([x, -y]);
    }
  }
  return out;
}
export const r2 = (n: number) => (n === 0 ? 1 : twoSquares(n).length);

/** Rational prime factorisation as [p, e] pairs. */
export function factorInt(n: number): [number, number][] {
  n = Math.abs(n);
  const out: [number, number][] = [];
  for (let p = 2; p * p <= n; p++) {
    let e = 0;
    while (n % p === 0) {
      n /= p;
      e++;
    }
    if (e) out.push([p, e]);
  }
  if (n > 1) out.push([n, 1]);
  return out;
}

/** How the rational prime p behaves in ℤ[i]. */
export const primeType = (p: number): "ramified" | "split" | "inert" => (p === 2 ? "ramified" : p % 4 === 1 ? "split" : "inert");

/** The Gaussian prime a + bi with a > b > 0 and a² + b² = p, for p ≡ 1 (mod 4) (or 1 + i for p = 2). */
export function splitPrime(p: number): G | null {
  if (p === 2) return [1, 1];
  if (p % 4 !== 1) return null;
  for (let b = 1; 2 * b * b < p; b++) {
    const a = Math.round(Math.sqrt(p - b * b));
    if (a * a + b * b === p) return [a, b];
  }
  return null;
}

/**
 * Factor z ≠ 0 in ℤ[i] into Gaussian primes: z = unit · π₁ · π₂ ⋯. Factors are normalised to
 * a > 0 (so split primes appear as a ± bi); the unit is one of 1, i, −1, −i.
 */
export function gFactor(z: G): { unit: G; primes: G[] } {
  if (gNorm(z) === 0) throw new Error("0 has no factorisation");
  let rest: G = z;
  const primes: G[] = [];
  const tryDiv = (w: G) => {
    const q = gDiv(rest, w);
    if (q) {
      rest = q;
      primes.push(w);
      return true;
    }
    return false;
  };
  for (const [p] of factorInt(gNorm(z))) {
    if (p % 4 === 3) {
      while (tryDiv([p, 0]));
    } else {
      const pi = splitPrime(p)!;
      const cands: G[] = p === 2 ? [pi] : [pi, gConj(pi)]; // a + bi and a − bi
      for (const c of cands) while (tryDiv(c));
    }
  }
  return { unit: rest, primes };
}

export function gToString([a, b]: G) {
  if (b === 0) return `${a}`;
  const bi = Math.abs(b) === 1 ? "i" : `${Math.abs(b)}i`;
  if (a === 0) return `${b < 0 ? "−" : ""}${bi}`;
  return `${a < 0 ? "−" : ""}${Math.abs(a)} ${b < 0 ? "−" : "+"} ${bi}`;
}

// ---------- prime counting ----------

/** π(k) for every integer 0 ≤ k ≤ n. */
export function primePiTable(n: number): Int32Array {
  const comp = new Uint8Array(n + 1);
  const pi = new Int32Array(n + 1);
  let c = 0;
  for (let k = 2; k <= n; k++) {
    if (!comp[k]) {
      c++;
      for (let m = k * k; m <= n; m += k) comp[m] = 1;
    }
    pi[k] = c;
  }
  return pi;
}

export const EULER_GAMMA = 0.5772156649015329;

/** Logarithmic integral li(x) = PV ∫₀ˣ dt / ln t (x > 1), by the series γ + ln ln x + Σ (ln x)ᵏ / (k·k!). */
export function li(x: number): number {
  const L = Math.log(x);
  let s = EULER_GAMMA + Math.log(Math.abs(L));
  let term = 1;
  for (let k = 1; k < 400; k++) {
    term *= L / k;
    const add = term / k;
    s += add;
    if (Math.abs(add) < 1e-16 * Math.abs(s)) break;
  }
  return s;
}
/** Offset logarithmic integral Li(x) = ∫₂ˣ dt / ln t. */
export const Li = (x: number) => li(x) - li(2);

/** ζ(s) for real s > 1 (Euler–Maclaurin with 20 terms). */
export function zetaReal(s: number) {
  const N = 20;
  let z = 0;
  for (let n = 1; n < N; n++) z += n ** -s;
  return z + N ** (1 - s) / (s - 1) + 0.5 * N ** -s + (s * N ** (-s - 1)) / 12;
}

/** Riemann's R(x) = Σ μ(n)/n · li(x^{1/n}), via the Gram series 1 + Σ (ln x)ᵏ / (k! · k · ζ(k+1)). */
export function riemannR(x: number) {
  const L = Math.log(x);
  let s = 1;
  let term = 1;
  for (let k = 1; k < 300; k++) {
    term *= L / k;
    const add = term / (k * zetaReal(k + 1));
    s += add;
    if (Math.abs(add) < 1e-15 * Math.abs(s)) break;
  }
  return s;
}

/** Möbius μ(n). */
export function mobius(n: number) {
  let m = 1;
  for (const [, e] of factorInt(n)) {
    if (e > 1) return 0;
    m = -m;
  }
  return n === 1 ? 1 : m;
}

/** Imaginary parts γₖ of the first 50 non-trivial zeros ½ + iγₖ of ζ(s) (Odlyzko's tables). */
export const ZETA_ZEROS = [
  14.134725, 21.02204, 25.010858, 30.424876, 32.935062, 37.586178, 40.918719, 43.327073, 48.005151, 49.773832,
  52.970321, 56.446248, 59.347044, 60.831779, 65.112544, 67.079811, 69.546402, 72.067158, 75.704691, 77.14484,
  79.337375, 82.910381, 84.735493, 87.425275, 88.809111, 92.491899, 94.651344, 95.870634, 98.831194, 101.317851,
  103.725538, 105.446623, 107.168611, 111.029536, 111.874659, 114.320221, 116.22668, 118.790783, 121.370125, 122.946829,
  124.256819, 127.516684, 129.578704, 131.087689, 133.497737, 134.75651, 138.116042, 139.736209, 141.123707, 143.111846,
];

/**
 * 2·Re li(y^ρ) for ρ = ½ + iγ, i.e. the contribution of the pair ρ, ρ̄. Uses the asymptotic series
 * Ei(z) ~ iπ + (eᶻ/z) Σ k!/zᵏ (Im z > 0), accurate here because |z| = |ρ| ln y ≥ 9.8 for y ≥ 2.
 */
export function liPairRe(y: number, gamma: number) {
  const L = Math.log(y);
  const zr = 0.5 * L;
  const zi = gamma * L;
  // e^z / z
  const ez = Math.exp(zr);
  const er = ez * Math.cos(zi);
  const ei = ez * Math.sin(zi);
  const d = zr * zr + zi * zi;
  // 1/z
  const ir = zr / d;
  const ii = -zi / d;
  let sr = 1;
  let si = 0;
  let tr = 1;
  let ti = 0;
  let prev = Infinity;
  for (let k = 1; k < 30; k++) {
    // t *= k / z
    const nr = (tr * ir - ti * ii) * k;
    const ni = (tr * ii + ti * ir) * k;
    const mag = Math.hypot(nr, ni);
    if (mag > prev || mag < 1e-17) break;
    prev = mag;
    tr = nr;
    ti = ni;
    sr += tr;
    si += ti;
  }
  // (e^z / z) · s
  const qr = er * ir - ei * ii;
  const qi = er * ii + ei * ir;
  return 2 * (qr * sr - qi * si);
}

/** ∫_y^∞ dt / (t (t² − 1) ln t), the trivial-zero term (Simpson on u = ln t). */
export function trivialTerm(y: number) {
  const a = Math.log(y);
  const b = a + 25;
  const n = 400;
  const h = (b - a) / n;
  const f = (u: number) => 1 / (Math.expm1(2 * u) * u);
  let s = f(a) + f(b);
  for (let k = 1; k < n; k++) s += (k % 2 ? 4 : 2) * f(a + k * h);
  return (s * h) / 3;
}

/**
 * Riemann's explicit formula with the first `zeros` pairs of zeta zeros:
 *   J(y) = li(y) − Σ_ρ li(y^ρ) − ln 2 + ∫_y^∞ dt/(t(t²−1) ln t),   π(x) = Σₙ μ(n)/n · J(x^{1/n}),
 * where J(y) = 0 for y < 2. With all zeros this equals π(x) (mid-value at primes).
 */
export function piExplicit(x: number, zeros: number) {
  let s = 0;
  for (let n = 1; ; n++) {
    const y = x ** (1 / n);
    if (y < 2) break;
    const mu = mobius(n);
    if (!mu) continue;
    let J = li(y) - Math.LN2 + trivialTerm(y);
    for (let k = 0; k < zeros && k < ZETA_ZEROS.length; k++) J -= liPairRe(y, ZETA_ZEROS[k]);
    s += (mu / n) * J;
  }
  return s;
}

/**
 * Per-zero contributions on a grid of x values, so a "number of zeros" slider is a prefix sum:
 * base[i] is the zero-free part at xs[i]; waves[k][i] is −Σₙ μ(n)/n · 2Re li(xs[i]^{ρₖ/n}).
 */
export function explicitWaves(xs: number[], zeros = ZETA_ZEROS.length) {
  const base = new Float64Array(xs.length);
  const waves = Array.from({ length: zeros }, () => new Float64Array(xs.length));
  xs.forEach((x, i) => {
    for (let n = 1; ; n++) {
      const y = x ** (1 / n);
      if (y < 2) break;
      const mu = mobius(n);
      if (!mu) continue;
      base[i] += (mu / n) * (li(y) - Math.LN2 + trivialTerm(y));
      for (let k = 0; k < zeros; k++) waves[k][i] -= (mu / n) * liPairRe(y, ZETA_ZEROS[k]);
    }
  });
  return { base, waves };
}
