import { describe, expect, it } from "vitest";
import {
  AUTOMATA,
  CIRCUIT_PRESETS,
  GATE_TYPES,
  SORT_ALGOS,
  TMS,
  accepts,
  assignments,
  countSymbol,
  diagonalRow,
  evalCircuit,
  firstDifference,
  gateEval,
  godelDecode,
  godelNumber,
  growth,
  humanTime,
  makeArray,
  meanComparisons,
  primes,
  runAutomaton,
  sortRun,
  tapeString,
  tmInit,
  tmRun,
  tmStep,
  truthTable,
} from "@/lib/math/computation";

describe("sorting", () => {
  it("every algorithm sorts every input kind", () => {
    for (const a of SORT_ALGOS)
      for (const k of ["random", "sorted", "reversed", "nearly"] as const)
        for (const n of [1, 2, 7, 33]) expect(sortRun(a, makeArray(n, k, 5), false).sorted).toEqual(Array.from({ length: n }, (_, i) => i + 1));
  });
  it("makeArray is a seeded permutation", () => {
    expect(makeArray(20, "random", 3)).toEqual(makeArray(20, "random", 3));
    expect([...makeArray(20, "random", 3)].sort((x, y) => x - y)).toEqual(makeArray(20, "sorted"));
  });
  it("textbook comparison counts", () => {
    const n = 10;
    expect(sortRun("bubble", makeArray(n, "reversed")).cmp).toBe((n * (n - 1)) / 2);
    expect(sortRun("insertion", makeArray(n, "reversed")).cmp).toBe((n * (n - 1)) / 2);
    expect(sortRun("bubble", makeArray(n, "sorted")).cmp).toBe(n - 1);
    expect(sortRun("insertion", makeArray(n, "sorted")).cmp).toBe(n - 1);
    expect(sortRun("quick", makeArray(n, "sorted")).cmp).toBe((n * (n - 1)) / 2);
    // merge sort on 2^k sorted items: (n/2)·log2 n comparisons
    expect(sortRun("merge", makeArray(16, "sorted")).cmp).toBe(32);
  });
  it("frames: one per comparison plus a final frame", () => {
    const r = sortRun("merge", makeArray(12, "random", 2));
    expect(r.frames.length).toBe(r.cmp + 1);
    expect(r.frames.at(-1)!.hi).toBeNull();
    expect(r.frames.at(-1)!.a).toEqual(r.sorted);
  });
  it("merge sort stays under n·log2 n; bubble grows like n²/2", () => {
    for (const n of [16, 32, 64]) {
      expect(meanComparisons("merge", n)).toBeLessThanOrEqual(n * Math.log2(n));
      expect(meanComparisons("bubble", n)).toBeGreaterThan(0.4 * n * n);
    }
  });
});

describe("growth", () => {
  it("values", () => {
    expect(growth("nlogn", 8)).toBe(24);
    expect(growth("2n", 10)).toBe(1024);
    expect(growth("nfact", 5)).toBe(120);
    expect(growth("logn", 1024)).toBe(10);
  });
  it("humanTime", () => {
    expect(humanTime(1e9)).toBe("1 s");
    expect(humanTime(2 ** 60)).toMatch(/years/);
    expect(humanTime(5e5)).toBe("500 µs");
  });
});

describe("Boolean circuits", () => {
  it("gate truth tables", () => {
    const tt = (t: (typeof GATE_TYPES)[number]) => [false, true].flatMap((x) => [false, true].map((y) => (gateEval(t, x, y) ? 1 : 0))).join("");
    expect(tt("AND")).toBe("0001");
    expect(tt("OR")).toBe("0111");
    expect(tt("XOR")).toBe("0110");
    expect(tt("NAND")).toBe("1110");
    expect(tt("NOR")).toBe("1000");
    expect(tt("XNOR")).toBe("1001");
    expect(gateEval("NOT", true)).toBe(false);
  });
  it("adders add", () => {
    for (const v of assignments(["A", "B", "Cin"])) {
      const o = evalCircuit(CIRCUIT_PRESETS.fullAdder, v);
      const sum = +v.A + +v.B + +v.Cin;
      expect(+o["out:S"] + 2 * +o["out:Cout"]).toBe(sum);
    }
    expect(truthTable(CIRCUIT_PRESETS.halfAdder)).toEqual(["0110", "0001"]);
  });
  it("De Morgan: both sides agree; NAND builds OR", () => {
    const [l, r] = truthTable(CIRCUIT_PRESETS.deMorgan);
    expect(l).toBe(r);
    expect(truthTable(CIRCUIT_PRESETS.nandOnly)).toEqual(["0111"]);
  });
  it("unconnected inputs read 0 and cycles do not hang", () => {
    const c = { inputs: ["A"], gates: [{ id: "g1", type: "NOT" as const, col: 0, row: 0, ins: ["g1"] }], outputs: [{ name: "Q", src: "g1" }] };
    expect(() => evalCircuit(c, { A: true })).not.toThrow();
    expect(truthTable(CIRCUIT_PRESETS.blank)).toEqual(["0000"]);
  });
});

describe("automata", () => {
  it("even number of 1s", () => {
    for (const s of ["", "0", "11", "1010", "0110"]) expect(accepts(AUTOMATA.even1s, s)).toBe(true);
    for (const s of ["1", "111", "1011"]) expect(accepts(AUTOMATA.even1s, s)).toBe(false);
  });
  it("divisible by 3 matches arithmetic", () => {
    for (let k = 0; k < 64; k++) expect(accepts(AUTOMATA.div3, k.toString(2))).toBe(k % 3 === 0);
  });
  it("ends with ab: DFA and NFA agree", () => {
    const strs = ["", "a", "b", "ab", "ba", "aab", "abb", "abab", "bbab", "abba"];
    for (const s of strs) {
      expect(accepts(AUTOMATA.endsAb, s)).toBe(s.endsWith("ab"));
      expect(accepts(AUTOMATA.endsAbNfa, s)).toBe(s.endsWith("ab"));
    }
    expect(runAutomaton(AUTOMATA.endsAbNfa, "ab")).toEqual([["s"], ["p", "s"], ["f", "s"]]);
  });
});

describe("Turing machines", () => {
  it("binary increment", () => {
    for (const k of [0, 1, 5, 7, 11, 255]) {
      const t = TMS.increment;
      const c = tmRun(t.m, k.toString(2));
      expect(c.halted).toBe(true);
      expect(parseInt(tapeString(t.m, c), 2)).toBe(k + 1);
    }
  });
  it("unary addition", () => {
    const c = tmRun(TMS.unaryAdd.m, "111+11");
    expect(tapeString(TMS.unaryAdd.m, c)).toBe("11111");
  });
  it("palindromes", () => {
    for (const s of ["", "a", "aa", "aba", "abba", "babab"]) expect(tmRun(TMS.palindrome.m, s).state).toBe("accept");
    for (const s of ["ab", "abab", "aab", "baa"]) expect(tmRun(TMS.palindrome.m, s).state).toBe("reject");
  });
  it("busy beavers", () => {
    const b2 = tmRun(TMS.bb2.m, "");
    expect([b2.steps, countSymbol(b2)]).toEqual([6, 4]);
    const b3 = tmRun(TMS.bb3.m, "");
    expect([b3.steps, countSymbol(b3)]).toEqual([14, 6]);
  });
  it("the runaway machine hits the step limit", () => {
    const c = tmRun(TMS.forever.m, "", 300);
    expect(c.halted).toBe(false);
    expect(c.steps).toBe(300);
  });
  it("step is pure", () => {
    const c0 = tmInit(TMS.bb2.m, "");
    const c1 = tmStep(TMS.bb2.m, c0);
    expect(c0.tape.size).toBe(0);
    expect(c1.tape.get(0)).toBe("1");
    expect(c1.rule).toBe("A,0");
  });
});

describe("Gödel numbering", () => {
  it("primes", () => expect(primes(6)).toEqual([2, 3, 5, 7, 11, 13]));
  it("encode / decode round trip", () => {
    expect(godelNumber(["0", "=", "0"])).toBe(243000000n);
    expect(godelNumber(["S", "0"])).toBe(93312n);
    for (const s of [["0", "=", "0"], ["¬", "(", "x", "=", "S", "0", ")"], ["∃", "x"]]) expect(godelDecode(godelNumber(s))).toEqual(s);
    expect(godelDecode(270n)).toEqual(["¬", "⇒", "¬"]);
    expect(godelDecode(10n)).toBeNull(); // 2·5: gap at 3
  });
  it("diagonal row differs from every row on the diagonal", () => {
    const t = [
      [true, false, true],
      [false, false, true],
      [true, true, true],
    ];
    const d = diagonalRow(t);
    expect(d).toEqual([false, true, false]);
    t.forEach((row, k) => expect(firstDifference(d, row)).toBeLessThanOrEqual(k));
    t.forEach((row, k) => expect(d[k]).not.toBe(row[k]));
  });
});
