// Lie groups & representations: SO(3) rotations (axis–angle, composition, exp of so(3)),
// SU(2)/unit quaternions (the double cover), finite groups D₃ and C₄ as matrices, characters.
// References: Hall, Lie Groups, Lie Algebras, and Representations (2nd ed., 2015);
// Fulton & Harris, Representation Theory; Serre, Linear Representations of Finite Groups.
import type { V3 } from "./diffgeo";

export type M3 = [V3, V3, V3];
export type M2 = [[number, number], [number, number]];

export const I3: M3 = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
export const mul3 = (A: M3, B: M3): M3 =>
  [0, 1, 2].map((i) => [0, 1, 2].map((j) => A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j])) as M3;
export const apply3 = (A: M3, v: V3): V3 => [
  A[0][0] * v[0] + A[0][1] * v[1] + A[0][2] * v[2],
  A[1][0] * v[0] + A[1][1] * v[1] + A[1][2] * v[2],
  A[2][0] * v[0] + A[2][1] * v[1] + A[2][2] * v[2],
];
export const transpose3 = (A: M3): M3 => [0, 1, 2].map((i) => [A[0][i], A[1][i], A[2][i]]) as M3;
export const trace3 = (A: M3) => A[0][0] + A[1][1] + A[2][2];
export const det3 = (A: M3) =>
  A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
export const maxDiff3 = (A: M3, B: M3) => Math.max(...A.flatMap((r, i) => r.map((x, j) => Math.abs(x - B[i][j]))));

/** hat map ℝ³ → so(3): ω ↦ [ω]ₓ with [ω]ₓ v = ω × v. */
export const hat = (w: V3): M3 => [[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]];

/** Rotation by angle θ about the unit axis n (Rodrigues' formula = exp(θ[n]ₓ)). */
export function axisAngle(n: V3, th: number): M3 {
  const l = Math.hypot(n[0], n[1], n[2]) || 1;
  const [x, y, z] = [n[0] / l, n[1] / l, n[2] / l];
  const c = Math.cos(th), s = Math.sin(th), C = 1 - c;
  return [
    [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
    [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
    [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
  ];
}

/** Matrix exponential by scaling-and-squaring Taylor series (works for any 3×3; tests compare to Rodrigues). */
export function expm3(X: M3): M3 {
  const nrm = Math.max(...X.flat().map(Math.abs));
  const k = Math.max(0, Math.ceil(Math.log2(nrm + 1e-300)) + 1);
  const Y = X.map((r) => r.map((x) => x / 2 ** k)) as M3;
  let term: M3 = I3, sum: M3 = I3;
  for (let n = 1; n < 20; n++) {
    term = mul3(term, Y).map((r) => r.map((x) => x / n)) as M3;
    sum = sum.map((r, i) => r.map((x, j) => x + term[i][j])) as M3;
  }
  for (let i = 0; i < k; i++) sum = mul3(sum, sum);
  return sum;
}

/** Axis and angle (θ ∈ [0, π]) of a rotation matrix. */
export function toAxisAngle(R: M3): { axis: V3; angle: number } {
  let axis: V3 = [R[2][1] - R[1][2], R[0][2] - R[2][0], R[1][0] - R[0][1]];
  const l = Math.hypot(...axis); // = 2 sin θ
  const angle = Math.atan2(l / 2, (trace3(R) - 1) / 2);
  if (l > 1e-9) axis = [axis[0] / l, axis[1] / l, axis[2] / l];
  else if (angle < 1e-6) axis = [0, 0, 1];
  else {
    // θ = π: R = 2nnᵀ − I
    const d = [R[0][0], R[1][1], R[2][2]];
    const i = d.indexOf(Math.max(...d));
    const col = [R[0][i] + (i === 0 ? 1 : 0), R[1][i] + (i === 1 ? 1 : 0), R[2][i] + (i === 2 ? 1 : 0)];
    const m = Math.hypot(...col);
    axis = [col[0] / m, col[1] / m, col[2] / m];
  }
  return { axis, angle };
}

/** Lie bracket [A, B] = AB − BA. */
export const bracket = (A: M3, B: M3): M3 => {
  const P = mul3(A, B), Q = mul3(B, A);
  return P.map((r, i) => r.map((x, j) => x - Q[i][j])) as M3;
};
/** so(3) basis: infinitesimal rotations about x, y, z. [Lx, Ly] = Lz (cyclic). */
export const Lx = hat([1, 0, 0]), Ly = hat([0, 1, 0]), Lz = hat([0, 0, 1]);

// ---------- SU(2) as unit quaternions ----------
export type Quat = [number, number, number, number]; // w + xi + yj + zk
export const quatAxisAngle = (n: V3, th: number): Quat => {
  const l = Math.hypot(...n) || 1, s = Math.sin(th / 2);
  return [Math.cos(th / 2), (n[0] / l) * s, (n[1] / l) * s, (n[2] / l) * s];
};
export const qmul = (a: Quat, b: Quat): Quat => [
  a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
  a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
  a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
  a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
];
/** The covering map SU(2) → SO(3): q and −q give the same rotation. */
export function quatToMat(q: Quat): M3 {
  const [w, x, y, z] = q;
  return [
    [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
  ];
}

/**
 * Dirac belt: the ribbon frame at position s ∈ [0, 1] when the end has turned through θ about z,
 * deformed by λ ∈ [0, 1]. λ = 0: frame = rot(θs, z) (a plain twist). For θ = 4π, λ tilts the axis of
 * the second full turn from +z to −z through x; at λ = 1 the loop is "turn 2π, then undo it", which
 * the second slider μ ∈ [0, 1] retracts to the constant loop. Returns the frame's rotation matrix.
 */
export function beltFrame(theta: number, s: number, lam: number, mu: number): M3 {
  const z: V3 = [0, 0, 1];
  if (theta <= 2 * Math.PI + 1e-9 || (lam <= 0 && mu <= 0)) return axisAngle(z, theta * s);
  // θ ∈ (2π, 4π]: first full turn about z, then the rest about n_λ
  const n: V3 = [Math.sin(Math.PI * lam), 0, Math.cos(Math.PI * lam)];
  const t = theta * s; // angle reached at s
  if (lam < 1 || mu <= 0) return t <= 2 * Math.PI ? axisAngle(z, t) : axisAngle(n, t - 2 * Math.PI);
  // λ = 1: loop α·ᾱ with α(r) = rot(2πr·(θ/4π)·2) — retract: only go out to (1 − μ) of the way and back
  const f = theta / (4 * Math.PI); // fraction of the loop that exists
  const u = s * 2 * f; // 0..2f, turning point at u = 1
  const reach = 1 - mu;
  const r = u <= 1 ? Math.min(u, reach) : Math.min(2 - u, reach);
  return axisAngle(z, 2 * Math.PI * Math.max(0, r));
}

// ---------- finite groups as matrices ----------
export type GroupName = "D3" | "C4" | "D4";
export type GroupElement = { name: string; rot: number; flip: boolean }; // r^rot s^flip
/** Elements of the dihedral group D_n (order 2n) or cyclic C_n, as r^k s^f. */
export function groupElements(g: GroupName): GroupElement[] {
  const n = g === "D3" ? 3 : 4;
  const rots = Array.from({ length: n }, (_, k) => ({ name: k === 0 ? "e" : k === 1 ? "r" : `r${"⁰¹²³"[k]}`, rot: k, flip: false }));
  if (g === "C4") return rots;
  return [...rots, ...Array.from({ length: n }, (_, k) => ({ name: k === 0 ? "s" : k === 1 ? "rs" : `r${"⁰¹²³"[k]}s`, rot: k, flip: true }))];
}
export const groupOrder = (g: GroupName) => (g === "D3" ? 3 : 4);

/** Group law for r^a s^f · r^b s^h in D_n (s r = r⁻¹ s); C_n ignores flips. */
export function compose(g: GroupName, x: GroupElement, y: GroupElement): GroupElement {
  const n = groupOrder(g);
  const rot = (((x.rot + (x.flip ? -y.rot : y.rot)) % n) + n) % n;
  const flip = x.flip !== y.flip;
  return groupElements(g).find((e) => e.rot === rot && e.flip === flip)!;
}

/** The 2D "standard" representation: r = rotation by 2π/n, s = reflection in the x-axis. */
export function stdMatrix(g: GroupName, e: GroupElement): M2 {
  const a = (2 * Math.PI * e.rot) / groupOrder(g);
  const c = Math.cos(a), s = Math.sin(a);
  return e.flip ? [[c, s], [s, -c]] : [[c, -s], [s, c]];
}
export const mul2 = (A: M2, B: M2): M2 => [
  [A[0][0] * B[0][0] + A[0][1] * B[1][0], A[0][0] * B[0][1] + A[0][1] * B[1][1]],
  [A[1][0] * B[0][0] + A[1][1] * B[1][0], A[1][0] * B[0][1] + A[1][1] * B[1][1]],
];

/** Polygon vertex k sits at angle 2πk/n (k = 0 on the +x axis). Where does g send vertex k? */
export function vertexImage(g: GroupName, e: GroupElement, k: number) {
  const n = groupOrder(g);
  const k1 = e.flip ? (n - k) % n : k; // s: reflect in the x-axis
  return (k1 + e.rot) % n;
}
/** Permutation representation on the polygon's vertices (n×n 0/1 matrix, column k = image of vertex k). */
export function permMatrix(g: GroupName, e: GroupElement): number[][] {
  const n = groupOrder(g);
  const P = Array.from({ length: n }, () => Array(n).fill(0));
  for (let k = 0; k < n; k++) P[vertexImage(g, e, k)][k] = 1;
  return P;
}

/** Conjugacy classes (as element-name lists) and the irreducible character table over ℂ ([re, im]). */
export function characterTable(g: GroupName): { classes: string[][]; irreps: { name: string; chi: [number, number][] }[] } {
  if (g === "D3")
    return {
      classes: [["e"], ["r", "r²"], ["s", "rs", "r²s"]],
      irreps: [
        { name: "trivial", chi: [[1, 0], [1, 0], [1, 0]] },
        { name: "sign", chi: [[1, 0], [1, 0], [-1, 0]] },
        { name: "standard", chi: [[2, 0], [-1, 0], [0, 0]] },
      ],
    };
  if (g === "C4")
    return {
      classes: [["e"], ["r"], ["r²"], ["r³"]],
      irreps: [0, 1, 2, 3].map((k) => ({
        name: `χ${"₀₁₂₃"[k]}`,
        chi: [0, 1, 2, 3].map((j) => [Math.round(Math.cos((Math.PI * j * k) / 2)), Math.round(Math.sin((Math.PI * j * k) / 2))] as [number, number]),
      })),
    };
  return {
    classes: [["e"], ["r", "r³"], ["r²"], ["s", "r²s"], ["rs", "r³s"]],
    irreps: [
      { name: "trivial", chi: [[1, 0], [1, 0], [1, 0], [1, 0], [1, 0]] },
      { name: "A₂", chi: [[1, 0], [1, 0], [1, 0], [-1, 0], [-1, 0]] },
      { name: "B₁", chi: [[1, 0], [-1, 0], [1, 0], [1, 0], [-1, 0]] },
      { name: "B₂", chi: [[1, 0], [-1, 0], [1, 0], [-1, 0], [1, 0]] },
      { name: "standard", chi: [[2, 0], [0, 0], [-2, 0], [0, 0], [0, 0]] },
    ],
  };
}

/** Character of a representation: χ(g) = trace ρ(g), listed per element. */
export const characterOf = (g: GroupName, rho: (e: GroupElement) => number[][]) =>
  groupElements(g).map((e) => rho(e).reduce((s, r, i) => s + r[i], 0));

/** Multiplicity ⟨χ, ψ⟩ = (1/|G|) Σ χ(g) conj ψ(g) of each irrep in a real character given per element. */
export function decompose(g: GroupName, chi: number[]): number[] {
  const els = groupElements(g);
  const { classes, irreps } = characterTable(g);
  return irreps.map((ir) => {
    let re = 0;
    els.forEach((e, i) => {
      const c = classes.findIndex((cl) => cl.includes(prettyName(e.name)));
      re += chi[i] * ir.chi[c][0]; // conj(ψ) real part · χ (χ real)
    });
    return Math.round((re / els.length) * 1e9) / 1e9 + 0;
  });
}
/** "r²" style names used by the character table. */
const prettyName = (n: string) => n.replace("r⁰", "e");
