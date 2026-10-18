// Pure quantum-computing core: a small state-vector simulator plus the maths behind
// Deutsch–Jozsa, Grover, the QFT / Shor period finding and the 3-qubit repetition code.
//
// Qubit ordering (used everywhere): qubit 0 is the TOP wire and the LEFTMOST bit of a ket.
// For n qubits, basis index i ↔ ket |b0 b1 … b(n−1)⟩ with b_k = (i >> (n−1−k)) & 1.
// So |10⟩ (qubit 0 = 1, qubit 1 = 0) is index 2.

import { mulberry32 } from "./probability";

// ---------- complex scalars ----------
export type C = [number, number];
export const cmul = (a: C, b: C): C => [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
export const cadd = (a: C, b: C): C => [a[0] + b[0], a[1] + b[1]];
export const cabs2 = (a: C) => a[0] * a[0] + a[1] * a[1];
export const cexp = (theta: number): C => [Math.cos(theta), Math.sin(theta)];

/** 2×2 complex matrix, row-major [[u00, u01], [u10, u11]]. */
export type U2 = [[C, C], [C, C]];

const S2 = Math.SQRT1_2;
export const GATES: Record<"I" | "H" | "X" | "Y" | "Z" | "S" | "T", U2> = {
  I: [[[1, 0], [0, 0]], [[0, 0], [1, 0]]],
  H: [[[S2, 0], [S2, 0]], [[S2, 0], [-S2, 0]]],
  X: [[[0, 0], [1, 0]], [[1, 0], [0, 0]]],
  Y: [[[0, 0], [0, -1]], [[0, 1], [0, 0]]],
  Z: [[[1, 0], [0, 0]], [[0, 0], [-1, 0]]],
  S: [[[1, 0], [0, 0]], [[0, 0], [0, 1]]],
  T: [[[1, 0], [0, 0]], [[0, 0], cexp(Math.PI / 4)]],
};
/** Phase gate diag(1, e^{iφ}). */
export const phaseGate = (phi: number): U2 => [[[1, 0], [0, 0]], [[0, 0], cexp(phi)]];

// ---------- state vectors ----------
export type State = { n: number; re: Float64Array; im: Float64Array };

/** |b0 b1 …⟩ — `bits` is an index (number) or a bitstring like "010". */
export function basis(n: number, bits: number | string = 0): State {
  const re = new Float64Array(1 << n);
  const im = new Float64Array(1 << n);
  re[typeof bits === "string" ? parseInt(bits || "0", 2) : bits] = 1;
  return { n, re, im };
}
export const cloneState = (s: State): State => ({ n: s.n, re: Float64Array.from(s.re), im: Float64Array.from(s.im) });
export const bitOf = (i: number, k: number, n: number) => (i >> (n - 1 - k)) & 1;
export const ketLabel = (i: number, n: number) => i.toString(2).padStart(n, "0");
export const amp = (s: State, i: number): C => [s.re[i], s.im[i]];
export const probs = (s: State) => Array.from(s.re, (r, i) => r * r + s.im[i] * s.im[i]);
export const norm2 = (s: State) => probs(s).reduce((a, b) => a + b, 0);

/** Apply a 2×2 unitary to qubit k (in place). Optional `controls`: only where all those qubits are 1. */
export function apply1(s: State, k: number, u: U2, controls: number[] = []): State {
  const { n, re, im } = s;
  const step = 1 << (n - 1 - k);
  const cmask = controls.reduce((m, c) => m | (1 << (n - 1 - c)), 0);
  for (let i = 0; i < re.length; i++) {
    if (i & step) continue; // visit each (i0, i1) pair once via its 0 member
    if ((i & cmask) !== cmask) continue;
    const j = i | step;
    const a0r = re[i], a0i = im[i], a1r = re[j], a1i = im[j];
    const [[u00, u01], [u10, u11]] = u;
    re[i] = u00[0] * a0r - u00[1] * a0i + u01[0] * a1r - u01[1] * a1i;
    im[i] = u00[0] * a0i + u00[1] * a0r + u01[0] * a1i + u01[1] * a1r;
    re[j] = u10[0] * a0r - u10[1] * a0i + u11[0] * a1r - u11[1] * a1i;
    im[j] = u10[0] * a0i + u10[1] * a0r + u11[0] * a1i + u11[1] * a1r;
  }
  return s;
}
export const cnot = (s: State, c: number, t: number) => apply1(s, t, GATES.X, [c]);
export const cz = (s: State, c: number, t: number) => apply1(s, t, GATES.Z, [c]);
export function swap(s: State, a: number, b: number): State {
  cnot(s, a, b);
  cnot(s, b, a);
  return cnot(s, a, b);
}
/** Probability that qubit k reads 1. */
export function probOne(s: State, k: number): number {
  let p = 0;
  for (let i = 0; i < s.re.length; i++) if (bitOf(i, k, s.n)) p += s.re[i] * s.re[i] + s.im[i] * s.im[i];
  return p;
}
/** Measure qubit k using uniform random r ∈ [0,1): returns the bit and collapses s in place. */
export function measure(s: State, k: number, r: number): 0 | 1 {
  const p1 = probOne(s, k);
  const out: 0 | 1 = r < p1 ? 1 : 0;
  const keep = out ? p1 : 1 - p1;
  const f = keep > 0 ? 1 / Math.sqrt(keep) : 0;
  for (let i = 0; i < s.re.length; i++) {
    const ok = bitOf(i, k, s.n) === out;
    s.re[i] = ok ? s.re[i] * f : 0;
    s.im[i] = ok ? s.im[i] * f : 0;
  }
  return out;
}

// ---------- circuits ----------
export type GateType = "H" | "X" | "Y" | "Z" | "S" | "T" | "CNOT" | "CZ" | "CS" | "CT" | "SWAP" | "M";
export const TWO_QUBIT: GateType[] = ["CNOT", "CZ", "CS", "CT", "SWAP"];
/** One gate at time step `col`. `q` = target; `c` = control (or the other qubit for SWAP). */
export type CircuitGate = { type: GateType; col: number; q: number; c?: number };
export type CircuitResult = { state: State; measured: Record<number, 0 | 1> };

/** Run gates in column order on n qubits starting from |input⟩. Measurements use a seeded RNG. */
export function runCircuit(n: number, gates: CircuitGate[], input: number | string = 0, seed = 1): CircuitResult {
  const s = basis(n, input);
  const rnd = mulberry32(seed);
  const measured: Record<number, 0 | 1> = {};
  const sorted = [...gates].sort((a, b) => a.col - b.col);
  for (const g of sorted) {
    if (g.q >= n || (g.c !== undefined && g.c >= n)) continue;
    switch (g.type) {
      case "CNOT": cnot(s, g.c!, g.q); break;
      case "CZ": cz(s, g.c!, g.q); break;
      case "CS": apply1(s, g.q, GATES.S, [g.c!]); break;
      case "CT": apply1(s, g.q, GATES.T, [g.c!]); break;
      case "SWAP": swap(s, g.c!, g.q); break;
      case "M": measured[g.q] = measure(s, g.q, rnd()); break;
      default: apply1(s, g.q, GATES[g.type]);
    }
  }
  return { state: s, measured };
}

export type PresetName = "empty" | "bell" | "ghz" | "deutsch-jozsa" | "grover" | "qft";
export type DJOracle = "const0" | "const1" | "balanced-x0" | "balanced-xor";

/** Deutsch–Jozsa on 2 input qubits (q0,q1) + ancilla q2 = |1⟩ (made by X). */
export function djCircuit(oracle: DJOracle = "balanced-xor"): CircuitGate[] {
  const g: CircuitGate[] = [{ type: "X", col: 0, q: 2 }, { type: "H", col: 1, q: 0 }, { type: "H", col: 1, q: 1 }, { type: "H", col: 1, q: 2 }];
  if (oracle === "const1") g.push({ type: "X", col: 2, q: 2 });
  if (oracle === "balanced-x0" || oracle === "balanced-xor") g.push({ type: "CNOT", col: 2, q: 2, c: 0 });
  if (oracle === "balanced-xor") g.push({ type: "CNOT", col: 3, q: 2, c: 1 });
  g.push({ type: "H", col: 4, q: 0 }, { type: "H", col: 4, q: 1 }, { type: "M", col: 5, q: 0 }, { type: "M", col: 5, q: 1 });
  return g;
}

/** Ready-made circuits: [qubits, gates]. */
export function presetCircuit(name: PresetName, oracle?: DJOracle): { n: number; gates: CircuitGate[] } {
  switch (name) {
    case "bell":
      return { n: 2, gates: [{ type: "H", col: 0, q: 0 }, { type: "CNOT", col: 1, q: 1, c: 0 }] };
    case "ghz":
      return { n: 3, gates: [{ type: "H", col: 0, q: 0 }, { type: "CNOT", col: 1, q: 1, c: 0 }, { type: "CNOT", col: 2, q: 2, c: 1 }] };
    case "deutsch-jozsa":
      return { n: 3, gates: djCircuit(oracle) };
    case "grover": // 2 qubits, marked item |11⟩: oracle = CZ, diffusion = H X CZ X H
      return {
        n: 2,
        gates: [
          { type: "H", col: 0, q: 0 }, { type: "H", col: 0, q: 1 },
          { type: "CZ", col: 1, q: 1, c: 0 },
          { type: "H", col: 2, q: 0 }, { type: "H", col: 2, q: 1 },
          { type: "X", col: 3, q: 0 }, { type: "X", col: 3, q: 1 },
          { type: "CZ", col: 4, q: 1, c: 0 },
          { type: "X", col: 5, q: 0 }, { type: "X", col: 5, q: 1 },
          { type: "H", col: 6, q: 0 }, { type: "H", col: 6, q: 1 },
        ],
      };
    case "qft": // prepare the period-4 state (|000⟩+|100⟩)/√2, then the 3-qubit QFT
      return { n: 3, gates: [{ type: "H", col: 0, q: 0 }, ...qftGates(3, 1)] };
    default:
      return { n: 2, gates: [] };
  }
}

/** Textbook QFT circuit (H + controlled phase R_k, then swaps) for n ≤ 3 using CS = R2, CT = R3. */
export function qftGates(n: number, col0 = 0): CircuitGate[] {
  const g: CircuitGate[] = [];
  let col = col0;
  for (let j = 0; j < n; j++) {
    g.push({ type: "H", col: col++, q: j });
    for (let m = j + 1; m < n; m++) {
      const k = m - j + 1;
      if (k > 3) throw new Error("qftGates supports n ≤ 3");
      g.push({ type: k === 2 ? "CS" : "CT", col: col++, q: j, c: m });
    }
  }
  for (let j = 0; j < Math.floor(n / 2); j++) g.push({ type: "SWAP", col, q: n - 1 - j, c: j });
  return g;
}

/** Bell state (|00⟩+|11⟩)/√2 and GHZ (|0…0⟩+|1…1⟩)/√2. */
export const bellState = () => runCircuit(2, presetCircuit("bell").gates).state;
export function ghzState(n: number): State {
  const s = basis(n);
  apply1(s, 0, GATES.H);
  for (let k = 1; k < n; k++) cnot(s, k - 1, k);
  return s;
}
/** True when the 2-qubit pure state is a product state (determinant of the amplitude matrix ≈ 0). */
export function isProduct2(s: State): boolean {
  const det = cadd(cmul(amp(s, 0), amp(s, 3)), cmul([-1, 0], cmul(amp(s, 1), amp(s, 2))));
  return cabs2(det) < 1e-12;
}

// ---------- Deutsch–Jozsa (phase-oracle form) ----------
/** Truth table f: {0,1}^n → {0,1} as an array of length 2^n. Returns P(measure |0…0⟩) = (Σ(−1)^f / N)². */
export function djProbZero(f: number[]): number {
  const a = f.reduce((acc, v) => acc + (v ? -1 : 1), 0) / f.length;
  return a * a;
}
/** Full simulation: H^n, phase oracle, H^n. Returns the final state. */
export function djState(f: number[]): State {
  const n = Math.log2(f.length);
  const s = basis(n);
  for (let k = 0; k < n; k++) apply1(s, k, GATES.H);
  for (let i = 0; i < f.length; i++) if (f[i]) { s.re[i] = -s.re[i]; s.im[i] = -s.im[i]; }
  for (let k = 0; k < n; k++) apply1(s, k, GATES.H);
  return s;
}
export function classifyF(f: number[]): "constant" | "balanced" | "neither" {
  const ones = f.reduce((a, b) => a + (b ? 1 : 0), 0);
  return ones === 0 || ones === f.length ? "constant" : ones * 2 === f.length ? "balanced" : "neither";
}

// ---------- Grover (real amplitudes) ----------
export const uniform = (N: number) => new Array<number>(N).fill(1 / Math.sqrt(N));
export const oracleFlip = (a: number[], marked: number[]) => a.map((v, i) => (marked.includes(i) ? -v : v));
export const meanOf = (a: number[]) => a.reduce((x, y) => x + y, 0) / a.length;
/** Inversion about the mean: a_i → 2·mean − a_i (the diffusion operator 2|s⟩⟨s| − I). */
export const diffuse = (a: number[]) => {
  const m = meanOf(a);
  return a.map((v) => 2 * m - v);
};
export function groverAmps(N: number, marked: number[], iterations: number): number[] {
  let a = uniform(N);
  for (let t = 0; t < iterations; t++) a = diffuse(oracleFlip(a, marked));
  return a;
}
/** Exact success probability after k iterations with M marked of N: sin²((2k+1)θ), sin θ = √(M/N). */
export function groverSuccess(N: number, k: number, M = 1): number {
  const th = Math.asin(Math.sqrt(M / N));
  return Math.sin((2 * k + 1) * th) ** 2;
}
/** Best iteration count ⌊π/(4θ)⌋ ≈ (π/4)√(N/M). */
export const groverOptimal = (N: number, M = 1) => Math.floor(Math.PI / (4 * Math.asin(Math.sqrt(M / N))));

// ---------- QFT ----------
/** N×N QFT matrix F_{jk} = ω^{jk}/√N, ω = e^{2πi/N}. */
export function qftMatrix(N: number): C[][] {
  const f = 1 / Math.sqrt(N);
  return Array.from({ length: N }, (_, j) => Array.from({ length: N }, (_, k) => {
    const [c, s] = cexp((2 * Math.PI * ((j * k) % N)) / N);
    return [c * f, s * f] as C;
  }));
}
/** max |(U†U − I)_{jk}| */
export function unitarityError(U: C[][]): number {
  const N = U.length;
  let err = 0;
  for (let i = 0; i < N; i++)
    for (let j = 0; j < N; j++) {
      let r = 0, im = 0;
      for (let k = 0; k < N; k++) {
        // conj(U_ki) · U_kj
        r += U[k][i][0] * U[k][j][0] + U[k][i][1] * U[k][j][1];
        im += U[k][i][0] * U[k][j][1] - U[k][i][1] * U[k][j][0];
      }
      err = Math.max(err, Math.hypot(r - (i === j ? 1 : 0), im));
    }
  return err;
}
/** QFT of a state (direct O(N²) sum; N ≤ 4096 is fine). */
export function qft(s: State): State {
  const N = s.re.length;
  const out = basis(s.n);
  out.re[0] = 0;
  const f = 1 / Math.sqrt(N);
  for (let k = 0; k < N; k++) {
    let r = 0, im = 0;
    for (let j = 0; j < N; j++) {
      if (s.re[j] === 0 && s.im[j] === 0) continue;
      const th = (2 * Math.PI * ((j * k) % N)) / N;
      const c = Math.cos(th), sn = Math.sin(th);
      r += s.re[j] * c - s.im[j] * sn;
      im += s.re[j] * sn + s.im[j] * c;
    }
    out.re[k] = r * f;
    out.im[k] = im * f;
  }
  return out;
}
/** Uniform superposition over x ≡ offset (mod r), 0 ≤ x < 2^n. */
export function periodicState(n: number, r: number, offset = 0): State {
  const s = basis(n);
  s.re[0] = 0;
  const xs: number[] = [];
  for (let x = offset; x < 1 << n; x += r) xs.push(x);
  for (const x of xs) s.re[x] = 1 / Math.sqrt(xs.length);
  return s;
}

// ---------- Shor: number theory + period finding ----------
export const gcd = (a: number, b: number): number => (b === 0 ? Math.abs(a) : gcd(b, a % b));
export function modPow(a: number, e: number, m: number): number {
  let r = 1 % m, b = a % m;
  while (e > 0) {
    if (e & 1) r = (r * b) % m;
    b = (b * b) % m;
    e = Math.floor(e / 2);
  }
  return r;
}
/** Multiplicative order of a mod N (smallest r ≥ 1 with a^r ≡ 1), or 0 if gcd(a,N) ≠ 1. */
export function orderOf(a: number, N: number): number {
  if (gcd(a, N) !== 1) return 0;
  let x = a % N;
  for (let r = 1; r <= N; r++) {
    if (x === 1) return r;
    x = (x * a) % N;
  }
  return 0;
}
/** Smallest Q = 2^q with N² ≤ Q (the size of Shor's first register). */
export const shorQ = (N: number) => 2 ** Math.ceil(Math.log2(N * N));
/**
 * P(measure k) in the first register after QFT_Q of Σ_x |x⟩|a^x mod N⟩ (second register traced out):
 * (1/Q²) Σ_{x0<r} |Σ_{j<m(x0)} e^{2πi k (x0 + j r)/Q}|², m(x0) = ⌈(Q − x0)/r⌉.
 */
export function shorSpectrum(Q: number, r: number): number[] {
  const out = new Array<number>(Q).fill(0);
  for (let k = 0; k < Q; k++) {
    const phi = (Math.PI * k * r) / Q;
    const sn = Math.sin(phi);
    let p = 0;
    for (let x0 = 0; x0 < r; x0++) {
      const m = Math.ceil((Q - x0) / r);
      p += Math.abs(sn) < 1e-12 ? m * m : (Math.sin(m * phi) / sn) ** 2;
    }
    out[k] = p / (Q * Q);
  }
  return out;
}
/** Continued-fraction terms [a0; a1, a2, …] of p/q. */
export function continuedFraction(p: number, q: number): number[] {
  const t: number[] = [];
  while (q !== 0 && t.length < 40) {
    t.push(Math.floor(p / q));
    [p, q] = [q, p % q];
  }
  return t;
}
/** Convergents h/k of a continued fraction. */
export function convergents(terms: number[]): [number, number][] {
  const out: [number, number][] = [];
  let [h1, h2, k1, k2] = [1, 0, 0, 1];
  for (const a of terms) {
    const h = a * h1 + h2, k = a * k1 + k2;
    out.push([h, k]);
    [h2, h1, k2, k1] = [h1, h, k1, k];
  }
  return out;
}
/**
 * Classical post-processing of a measured k: walk the convergents of k/Q, take the first denominator
 * d < N with a^d ≡ 1 (mod N). Returns that period, or 0 if this k did not reveal it (e.g. k = 0 or
 * gcd(j, r) > 1 — then you rerun).
 */
export function recoverPeriod(k: number, Q: number, a: number, N: number): number {
  if (k === 0) return 0;
  for (const [, d] of convergents(continuedFraction(k, Q))) {
    if (d >= N) break;
    if (d > 0 && modPow(a, d, N) === 1) return d;
  }
  return 0;
}
/** From an even period r with a^{r/2} ≢ −1: the factors gcd(a^{r/2} ± 1, N). Else null. */
export function factorsFromPeriod(a: number, r: number, N: number): [number, number] | null {
  if (r === 0 || r % 2) return null;
  const h = modPow(a, r / 2, N);
  if (h === N - 1) return null;
  const p = gcd(h + 1, N), q = gcd(h - 1 + N, N);
  const f = [p, q].find((x) => x > 1 && x < N);
  return f ? ([Math.min(f, N / f), Math.max(f, N / f)] as [number, number]) : null;
}

// ---------- 3-qubit bit-flip repetition code ----------
/** Encode α|0⟩+β|1⟩ → α|000⟩+β|111⟩ (on qubits 0,1,2 of an n ≥ 3 register). */
export function encodeRepetition(alpha: number, beta: number, n = 3): State {
  const s = basis(n);
  s.re[0] = alpha;
  s.re[0b111 << (n - 3)] = beta;
  return s;
}
/** Parity syndrome (Z0Z1, Z1Z2) of a bit-flip pattern: 1 = the pair disagrees. */
export const syndrome = (flips: boolean[]): [0 | 1, 0 | 1] => [(+flips[0] ^ +flips[1]) as 0 | 1, (+flips[1] ^ +flips[2]) as 0 | 1];
/** Which qubit to flip back for a syndrome (−1 = none). */
export const correctionFor = (s: [number, number]) => (s[0] && s[1] ? 1 : s[0] ? 0 : s[1] ? 2 : -1);
/** ⟨Z_a Z_b⟩ on a state — ±1 on code states with bit flips. */
export function zzExpectation(s: State, a: number, b: number): number {
  let e = 0;
  for (let i = 0; i < s.re.length; i++) {
    const p = s.re[i] * s.re[i] + s.im[i] * s.im[i];
    e += (bitOf(i, a, s.n) ^ bitOf(i, b, s.n) ? -1 : 1) * p;
  }
  return e;
}
/** After correction, the logical bit is wrong iff ≥ 2 of the 3 qubits flipped. */
export const logicalFails = (flips: boolean[]) => flips.filter(Boolean).length >= 2;
/** Exact logical error rate with independent flips of probability p: 3p²(1−p) + p³ = 3p² − 2p³. */
export const logicalErrorRate = (p: number) => 3 * p * p - 2 * p * p * p;
/** Monte-Carlo estimate of the logical error rate (seeded). */
export function simulateRepetition(p: number, trials: number, seed = 7): number {
  const rnd = mulberry32(seed);
  let fails = 0;
  for (let t = 0; t < trials; t++) if (logicalFails([rnd() < p, rnd() < p, rnd() < p])) fails++;
  return fails / trials;
}
