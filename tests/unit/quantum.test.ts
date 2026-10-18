import { describe, expect, it } from "vitest";
import {
  GATES, amp, apply1, basis, bellState, classifyF, cnot, continuedFraction, convergents, correctionFor, djProbZero, djState,
  encodeRepetition, factorsFromPeriod, ghzState, groverAmps, groverOptimal, groverSuccess, isProduct2, logicalErrorRate,
  logicalFails, modPow, norm2, orderOf, periodicState, presetCircuit, probOne, probs, qft, qftGates, qftMatrix, recoverPeriod,
  runCircuit, shorQ, shorSpectrum, simulateRepetition, syndrome, unitarityError, zzExpectation, type State,
} from "@/lib/math/quantum";

const S2 = Math.SQRT1_2;
const close = (a: number, b: number, d = 1e-12) => expect(Math.abs(a - b)).toBeLessThan(d);

describe("state-vector basics", () => {
  it("qubit 0 is the leftmost bit", () => {
    const s = basis(2);
    apply1(s, 0, GATES.X);
    expect(probs(s)).toEqual([0, 0, 1, 0]); // |10⟩ = index 2
  });
  it("CNOT: control q0 flips target q1 only when q0 = 1", () => {
    for (const [inp, out] of [["00", "00"], ["01", "01"], ["10", "11"], ["11", "10"]]) {
      const s = cnot(basis(2, inp), 0, 1);
      close(probs(s)[parseInt(out, 2)], 1);
    }
    const r = runCircuit(2, [{ type: "CNOT", col: 0, q: 0, c: 1 }], "01").state; // control q1
    close(probs(r)[3], 1);
  });
  it("gates are unitary and preserve the norm", () => {
    const s = basis(4, 5);
    const ops: (keyof typeof GATES)[] = ["H", "Y", "S", "T", "H", "X", "Z", "H"];
    ops.forEach((g, i) => apply1(s, i % 4, GATES[g], i % 3 ? [(i + 1) % 4] : []));
    close(norm2(s), 1, 1e-12);
  });
  it("Bell state has amplitudes 1/√2 on |00⟩ and |11⟩ and is entangled", () => {
    const b = bellState();
    close(amp(b, 0)[0], S2);
    close(amp(b, 3)[0], S2);
    close(probs(b)[1] + probs(b)[2], 0);
    expect(isProduct2(b)).toBe(false);
    const p = basis(2);
    apply1(p, 0, GATES.H);
    expect(isProduct2(p)).toBe(true);
  });
  it("GHZ state", () => {
    const g = ghzState(4);
    close(g.re[0], S2);
    close(g.re[15], S2);
    close(norm2(g), 1);
    const pre = runCircuit(3, presetCircuit("ghz").gates).state;
    close(pre.re[0], S2);
    close(pre.re[7], S2);
  });
  it("measurement collapses Bell pairs to agreeing bits", () => {
    for (const seed of [1, 2, 3, 4, 5, 6]) {
      const { measured } = runCircuit(2, [...presetCircuit("bell").gates, { type: "M", col: 2, q: 0 }, { type: "M", col: 2, q: 1 }], 0, seed);
      expect(measured[0]).toBe(measured[1]);
    }
  });
});

describe("Deutsch–Jozsa", () => {
  it("phase-oracle form: constant → |0…0⟩ with certainty, balanced → never", () => {
    expect(djProbZero([0, 0, 0, 0, 0, 0, 0, 0])).toBe(1);
    expect(djProbZero([1, 1, 1, 1])).toBe(1);
    expect(djProbZero([0, 1, 1, 0, 1, 0, 0, 1])).toBe(0);
    close(probs(djState([0, 1, 0, 1]))[0], 0);
    close(probs(djState([1, 1, 1, 1]))[0], 1);
    expect(classifyF([0, 1, 1, 0])).toBe("balanced");
    expect(classifyF([0, 1, 1, 1])).toBe("neither");
  });
  it("circuit preset with ancilla reads 00 iff constant", () => {
    for (const o of ["const0", "const1"] as const) {
      const r = runCircuit(3, presetCircuit("deutsch-jozsa", o).gates);
      expect([r.measured[0], r.measured[1]]).toEqual([0, 0]);
    }
    for (const [o, want] of [["balanced-x0", [1, 0]], ["balanced-xor", [1, 1]]] as const) {
      for (const seed of [1, 9, 17]) {
        const r = runCircuit(3, presetCircuit("deutsch-jozsa", o).gates, 0, seed);
        expect([r.measured[0], r.measured[1]]).toEqual(want);
      }
    }
  });
});

describe("Grover", () => {
  it("finds the marked item after ~π/4·√N iterations", () => {
    for (const N of [4, 16, 64, 256, 1024]) {
      const k = groverOptimal(N);
      expect(Math.abs(k - (Math.PI / 4) * Math.sqrt(N))).toBeLessThan(1);
      const a = groverAmps(N, [3], k);
      close(a[3] ** 2, groverSuccess(N, k), 1e-9);
      expect(a[3] ** 2).toBeGreaterThan(0.9);
      close(a.reduce((s, v) => s + v * v, 0), 1, 1e-9);
    }
    close(groverSuccess(4, 1), 1);
  });
  it("overshooting lowers the success probability", () => {
    expect(groverSuccess(16, 6)).toBeLessThan(groverSuccess(16, 3));
  });
  it("2-qubit circuit preset finds |11⟩", () => {
    close(probs(runCircuit(2, presetCircuit("grover").gates).state)[3], 1, 1e-12);
  });
});

describe("QFT", () => {
  it("matrix is unitary", () => {
    for (const N of [2, 4, 8, 16]) expect(unitarityError(qftMatrix(N))).toBeLessThan(1e-12);
  });
  it("circuit (H, CS, CT, SWAP) equals the QFT matrix", () => {
    const F = qftMatrix(8);
    for (let j = 0; j < 8; j++) {
      const s = runCircuit(3, qftGates(3), j).state;
      for (let k = 0; k < 8; k++) {
        close(s.re[k], F[k][j][0], 1e-12);
        close(s.im[k], F[k][j][1], 1e-12);
      }
    }
  });
  it("QFT of a period-r state peaks at multiples of N/r", () => {
    for (const [n, r] of [[3, 4], [5, 8], [6, 4]]) {
      const N = 2 ** n;
      const p = probs(qft(periodicState(n, r, 1)));
      for (let k = 0; k < N; k++) close(p[k], k % (N / r) === 0 ? 1 / r : 0, 1e-12);
    }
    const pre = probs(runCircuit(3, presetCircuit("qft").gates).state);
    [0.25, 0, 0.25, 0, 0.25, 0, 0.25, 0].forEach((v, k) => close(pre[k], v, 1e-12));
  });
  it("QFT preserves the norm", () => {
    const s: State = periodicState(7, 5, 2);
    close(norm2(qft(s)), 1, 1e-10);
  });
});

describe("Shor period finding", () => {
  it("order and modular exponentiation", () => {
    expect(modPow(7, 4, 15)).toBe(1);
    expect(orderOf(7, 15)).toBe(4);
    expect(orderOf(2, 21)).toBe(6);
    expect(orderOf(3, 15)).toBe(0);
    expect(shorQ(15)).toBe(256);
    expect(shorQ(21)).toBe(512);
  });
  it("spectrum sums to 1 and peaks near multiples of Q/r", () => {
    const Q = 512, r = 6;
    const P = shorSpectrum(Q, r);
    close(P.reduce((a, b) => a + b, 0), 1, 1e-9);
    const top = P.map((p, k) => [p, k]).sort((a, b) => b[0] - a[0]).slice(0, 6).map((x) => x[1]).sort((a, b) => a - b);
    top.forEach((k, j) => expect(Math.abs(k - (j * Q) / r)).toBeLessThanOrEqual(0.5));
    const P15 = shorSpectrum(256, 4); // r divides Q: exact peaks
    [0, 64, 128, 192].forEach((k) => close(P15[k], 0.25, 1e-12));
  });
  it("continued fractions recover r", () => {
    expect(continuedFraction(85, 512)).toEqual([0, 6, 42, 2]);
    expect(convergents([0, 6, 42, 2]).map((c) => c[1])).toEqual([1, 6, 253, 512]);
    expect(recoverPeriod(85, 512, 2, 21)).toBe(6);
    expect(recoverPeriod(192, 256, 7, 15)).toBe(4);
    expect(recoverPeriod(128, 256, 7, 15)).toBe(0); // 1/2: gcd(j, r) > 1 → rerun
    expect(factorsFromPeriod(7, 4, 15)).toEqual([3, 5]);
    expect(factorsFromPeriod(2, 6, 21)).toEqual([3, 7]);
  });
});

describe("repetition code", () => {
  it("syndrome locates any single flip", () => {
    expect(correctionFor(syndrome([false, false, false]))).toBe(-1);
    expect(correctionFor(syndrome([true, false, false]))).toBe(0);
    expect(correctionFor(syndrome([false, true, false]))).toBe(1);
    expect(correctionFor(syndrome([false, false, true]))).toBe(2);
    expect(logicalFails([true, true, false])).toBe(true);
  });
  it("syndrome measurement does not disturb α, β", () => {
    const s = encodeRepetition(0.6, 0.8);
    apply1(s, 1, GATES.X);
    close(zzExpectation(s, 0, 1), -1);
    close(zzExpectation(s, 1, 2), -1);
    apply1(s, correctionFor([1, 1]), GATES.X);
    close(s.re[0], 0.6);
    close(s.re[7], 0.8);
    close(probOne(s, 0), 0.64);
  });
  it("logical error rate is 3p² − 2p³", () => {
    for (const p of [0.01, 0.1, 0.3]) {
      const exact = 3 * p * p * (1 - p) + p ** 3;
      close(logicalErrorRate(p), exact);
      expect(Math.abs(simulateRepetition(p, 40000, 3) - exact)).toBeLessThan(0.01);
    }
    close(logicalErrorRate(0.5), 0.5);
    expect(logicalErrorRate(0.1)).toBeLessThan(0.1);
  });
});
