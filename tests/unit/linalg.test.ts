import { describe, expect, it } from "vitest";
import {
  angleBetween, apply2, cov2, det, det2, det3, dot, eig2, eigSym, fitLine, gramSchmidt, gramSchmidtSteps, identity,
  inverse, leastSquares, lerpMat, lineErrors, makeCloud, matMul, norm, nullSpace, outer, outer3, pca2, proj, qr, rank,
  rot, rref, solve, svd2, svd2Rotations, transpose, varianceAlong, type Mat, type V2,
} from "@/lib/math/linalg";

const close = (A: Mat, B: Mat, d = 9) => A.forEach((r, i) => r.forEach((x, j) => expect(x).toBeCloseTo(B[i][j], d)));

describe("determinant", () => {
  it("2×2 and 3×3 closed forms", () => {
    expect(det2([[3, 1], [1, 2]])).toBe(5);
    expect(det2([[1, 2], [2, 4]])).toBe(0);
    expect(det2([[0, 1], [1, 0]])).toBe(-1); // reflection flips orientation
    expect(det3([[2, 0, 0], [0, 3, 0], [0, 0, 4]])).toBe(24);
    expect(det3([[1, 2, 3], [4, 5, 6], [7, 8, 10]])).toBeCloseTo(-3, 12);
  });
  it("general n by elimination agrees and is multiplicative", () => {
    const A = [[2, 1, 0, 3], [1, 0, 2, 1], [0, 4, 1, 2], [1, 1, 1, 1]];
    const B = [[1, 0, 2, 0], [3, 1, 0, 1], [0, 2, 1, 1], [1, 0, 0, 2]];
    expect(det(matMul(A, B))).toBeCloseTo(det(A) * det(B), 9);
    expect(det([[1, 2, 3], [4, 5, 6], [7, 8, 10]])).toBeCloseTo(-3, 12);
    expect(det(identity(5))).toBe(1);
  });
  it("shear keeps area, rotation keeps area", () => {
    expect(det2([[1, 1], [0, 1]])).toBe(1);
    expect(det2(rot(0.7))).toBeCloseTo(1, 12);
  });
});

describe("inverse, rank, null space", () => {
  it("inverse undoes the matrix", () => {
    const A = [[2, 1], [1, 1]];
    const inv = inverse(A)!;
    close(inv, [[1, -1], [-1, 2]]);
    close(matMul(A, inv), identity(2));
    const B = [[1, 2, 3], [0, 1, 4], [5, 6, 0]];
    close(matMul(B, inverse(B)!), identity(3));
  });
  it("singular matrices have no inverse and a non-trivial null space", () => {
    const A = [[1, 2], [2, 4]];
    expect(inverse(A)).toBeNull();
    expect(rank(A)).toBe(1);
    const [n] = nullSpace(A);
    expect(apply2(A, n as V2)).toEqual([0, 0]);
    expect(n).toEqual([-2, 1]);
    expect(nullSpace([[1, 0], [0, 1]])).toEqual([]);
    expect(rank([[0, 0], [0, 0]])).toBe(0);
  });
  it("rank–nullity on a 3×4 matrix", () => {
    const A = [[1, 2, 0, 1], [2, 4, 1, 3], [3, 6, 1, 4]];
    expect(rank(A)).toBe(2);
    const N = nullSpace(A);
    expect(N.length).toBe(4 - 2);
    for (const x of N) for (const r of A) expect(dot(r, x)).toBeCloseTo(0, 12);
    expect(rref([[2, 4], [1, 3]]).R).toEqual([[1, 0], [0, 1]]);
  });
  it("solve", () => {
    expect(solve([[2, 1], [1, 3]], [3, 5])).toEqual([expect.closeTo(0.8, 12), expect.closeTo(1.4, 12)]);
  });
});

describe("eigen", () => {
  it("2×2 diagonal, triangular, symmetric", () => {
    const e = eig2([[3, 1], [0, 2]]);
    expect(e.real).toBe(true);
    if (!e.real) return;
    expect(e.values).toEqual([3, 2]);
    expect(e.vectors[0]).toEqual([1, 0]);
    const v = e.vectors[1];
    const Av = apply2([[3, 1], [0, 2]], v);
    expect(Av[0]).toBeCloseTo(2 * v[0], 12);
    expect(Av[1]).toBeCloseTo(2 * v[1], 12);
    const s = eig2([[2, 1], [1, 2]]);
    if (!s.real) throw new Error("real expected");
    expect(s.values[0]).toBeCloseTo(3, 12);
    expect(s.values[1]).toBeCloseTo(1, 12);
    expect(s.vectors[0][0]).toBeCloseTo(Math.SQRT1_2, 12);
    expect(s.vectors[0][1]).toBeCloseTo(Math.SQRT1_2, 12);
  });
  it("rotation has complex eigenvalues", () => {
    const e = eig2(rot(Math.PI / 2));
    expect(e.real).toBe(false);
    if (e.real) return;
    expect(e.values[0].re).toBeCloseTo(0, 12);
    expect(e.values[0].im).toBeCloseTo(1, 12);
  });
  it("shear is defective: repeated eigenvalue, one direction", () => {
    const e = eig2([[1, 1], [0, 1]]);
    if (!e.real) throw new Error("real expected");
    expect(e.values).toEqual([1, 1]);
    expect(e.vectors[0]).toEqual([1, 0]);
  });
  it("Jacobi on a symmetric 3×3: A = QΛQᵀ, Q orthogonal", () => {
    const A = [[4, 1, 2], [1, 3, 0], [2, 0, 5]];
    const { values, vectors } = eigSym(A);
    expect(values[0]).toBeGreaterThanOrEqual(values[1]);
    const Q = transpose(vectors);
    close(matMul(transpose(Q), Q), identity(3));
    const L = [[values[0], 0, 0], [0, values[1], 0], [0, 0, values[2]]];
    close(matMul(matMul(Q, L), transpose(Q)), A);
    expect(values.reduce((a, b) => a + b)).toBeCloseTo(12, 9); // trace
  });
  it("diagonalisation A = P D P⁻¹", () => {
    const A = [[1, 2], [2, 1]];
    const e = eig2(A);
    if (!e.real) throw new Error();
    const P = transpose(e.vectors);
    const D = [[e.values[0], 0], [0, e.values[1]]];
    close(matMul(matMul(P, D), inverse(P)!), A);
    expect(e.values).toEqual([3, -1]);
  });
});

describe("projections and Gram–Schmidt", () => {
  it("projection and angle", () => {
    expect(proj([3, 4], [1, 0])).toEqual([3, 0]);
    expect(proj([2, 2], [0, 0])).toEqual([0, 0]);
    expect(angleBetween([1, 0], [0, 2])).toBeCloseTo(Math.PI / 2, 12);
    const v = [2, 3];
    const u = [4, 1];
    const p = proj(v, u);
    expect(dot([v[0] - p[0], v[1] - p[1]], u)).toBeCloseTo(0, 12); // residual ⟂ u
  });
  it("Gram–Schmidt gives an orthonormal basis and the steps", () => {
    const es = gramSchmidt([[3, 1], [2, 2]]);
    expect(es.length).toBe(2);
    expect(norm(es[0])).toBeCloseTo(1, 12);
    expect(dot(es[0], es[1])).toBeCloseTo(0, 12);
    const steps = gramSchmidtSteps([[1, 1, 0], [1, 0, 1], [0, 1, 1]]);
    expect(steps[1].projections[0]).toEqual([expect.closeTo(0.5, 12), expect.closeTo(0.5, 12), expect.closeTo(0, 12)]);
    const E = steps.map((s) => s.e!);
    close(matMul(E, transpose(E)), identity(3));
    expect(gramSchmidtSteps([[1, 2], [2, 4]])[1].e).toBeNull(); // dependent
  });
  it("QR", () => {
    const A = [[1, 1], [1, 0], [0, 1]];
    const { Q, R } = qr(A);
    close(matMul(Q, R), A);
    expect(R[1][0]).toBe(0);
  });
});

describe("least squares", () => {
  it("fits an exact line exactly", () => {
    const f = fitLine([[0, 1], [1, 3], [2, 5]])!;
    expect(f.m).toBeCloseTo(2, 12);
    expect(f.b).toBeCloseTo(1, 12);
    expect(f.sse).toBeCloseTo(0, 12);
  });
  it("textbook example and orthogonality of residuals", () => {
    const pts: V2[] = [[0, 6], [1, 0], [2, 0]];
    const f = fitLine(pts)!;
    expect(f.m).toBeCloseTo(-3, 12);
    expect(f.b).toBeCloseTo(5, 12);
    expect(f.sse).toBeCloseTo(6, 12);
    expect(f.residuals.reduce((a, b) => a + b)).toBeCloseTo(0, 12); // r ⟂ (1,1,1)
    expect(f.residuals.reduce((a, r, i) => a + r * pts[i][0], 0)).toBeCloseTo(0, 12); // r ⟂ x
    expect(lineErrors(pts, -3, 5.5).sse).toBeGreaterThan(f.sse);
  });
  it("general normal equations", () => {
    const x = leastSquares([[1, 0], [0, 1], [1, 1]], [1, 1, 0])!;
    expect(x[0]).toBeCloseTo(1 / 3, 12);
    expect(x[1]).toBeCloseTo(1 / 3, 12);
  });
});

describe("SVD", () => {
  const check = (A: Mat) => {
    const { U, S, V } = svd2(A);
    expect(S[0]).toBeGreaterThanOrEqual(S[1]);
    expect(S[1]).toBeGreaterThanOrEqual(0);
    close(matMul(transpose(U), U), identity(2));
    close(matMul(transpose(V), V), identity(2));
    close(matMul(matMul(U, [[S[0], 0], [0, S[1]]]), transpose(V)), A);
    const r = svd2Rotations(A);
    close(matMul(matMul(rot(r.phiU), [[r.s1, 0], [0, r.s2]]), transpose(rot(r.phiV))), A);
    expect(Math.abs(r.s1 * r.s2)).toBeCloseTo(Math.abs(det2(A)), 9);
    return S;
  };
  it("reconstructs A for many matrices (incl. reflections and singular)", () => {
    check([[3, 0], [4, 5]]);
    check([[1, 1], [0, 1]]);
    check([[0, 1], [1, 0]]);
    check([[1, 2], [2, 4]]);
    check([[-2, 1], [0.5, 3]]);
    check([[0, 0], [0, 0]]);
  });
  it("known singular values", () => {
    const S = check([[3, 0], [4, 5]]);
    expect(S[0]).toBeCloseTo(3 * Math.sqrt(5), 12);
    expect(S[1]).toBeCloseTo(Math.sqrt(5), 12);
    const sh = check([[1, 1], [0, 1]]);
    expect(sh[0]).toBeCloseTo((1 + Math.sqrt(5)) / 2, 12); // golden ratio
  });
});

describe("PCA", () => {
  it("finds the stretched direction of a cloud", () => {
    const pts = makeCloud(400, 2, 0.4, Math.PI / 6, 3, [1, -1]);
    const p = pca2(pts);
    const angle = Math.atan2(p.axes[0][1], p.axes[0][0]);
    expect(Math.abs(Math.sin(angle - Math.PI / 6))).toBeLessThan(0.05);
    expect(p.explained[0]).toBeGreaterThan(0.9);
    expect(p.mean[0]).toBeCloseTo(1, 0);
    expect(varianceAlong(pts, p.axes[0])).toBeCloseTo(p.variances[0], 9);
    expect(varianceAlong(pts, [Math.cos(1), Math.sin(1)])).toBeLessThanOrEqual(p.variances[0] + 1e-12);
  });
  it("covariance of a known set", () => {
    const C = cov2([[1, 2], [3, 4], [5, 6]]);
    close(C, [[4, 4], [4, 4]]);
    const p = pca2([[1, 2], [3, 4], [5, 6]]);
    expect(p.explained[0]).toBeCloseTo(1, 12);
  });
});

describe("misc", () => {
  it("lerp, outer products", () => {
    close(lerpMat(identity(2), [[3, 1], [0, 2]], 0.5), [[2, 0.5], [0, 1.5]]);
    expect(outer([1, 2], [3, 4])).toEqual([[3, 4], [6, 8]]);
    expect(rank(outer([1, 2, 3], [4, 5, 6]))).toBe(1);
    expect(outer3([1, 2], [1, 3], [2, 1])[1][1][0]).toBe(12);
  });
});

describe("functions as vectors", () => {
  it("samples, inner products, polynomials", async () => {
    const { FN_LIBRARY, sampleFn, fnInner, polyEval } = await import("@/lib/math/linalg");
    expect(sampleFn(FN_LIBRARY.x2.f, -1, 1, 3)).toEqual([1, 0, 1]);
    expect(fnInner(Math.sin, Math.cos, -Math.PI, Math.PI)).toBeCloseTo(0, 9); // orthogonal
    expect(fnInner(Math.sin, Math.sin, -Math.PI, Math.PI)).toBeCloseTo(Math.PI, 9);
    expect(fnInner((x) => x, (x) => x * x, -1, 1)).toBeCloseTo(0, 12); // odd·even
    expect(fnInner((x) => x, (x) => x, 0, 1)).toBeCloseTo(1 / 3, 12);
    expect(polyEval([1, 2, 3], 2)).toBe(17);
  });
});
