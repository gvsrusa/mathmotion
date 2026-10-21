import { describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import {
  base64ToBytes,
  benchmark,
  binaryMajority,
  bruteForce,
  buildHNSW,
  bytesToBase64,
  calculate,
  choose,
  cosine,
  decodeInt8,
  encodeInt8,
  expectedVoteAccuracy,
  hashText,
  layerCounts,
  loopGuard,
  lookupFact,
  makePoints,
  parseAction,
  parseAnswer,
  radarLayout,
  rankBySimilarity,
  recall,
  runTool,
  searchHNSW,
  splitStep,
  tally,
  topK,
  voteCredit,
  voteCurvePoint,
} from "@/lib/ml/llmapps";
import { AGENT_SCENARIOS, AGENT_TASKS, CHUNKS, FACTS, RAG_QUESTIONS, RAG_SETTINGS, ragPrompt } from "@/lib/ml/gridville";
import { COT_MODELS, COT_SAMPLES, PUZZLES, cotPrompt, directPrompt } from "@/lib/ml/cotPuzzles";
import { KIT_PROMPTS, kitKey } from "@/lib/llm/shared";

const fixture = (n: string) => JSON.parse(fs.readFileSync(path.join(__dirname, "../../public/ml/fixtures", `${n}.json`), "utf8"));

describe("vectors", () => {
  it("cosine similarity and ranking", () => {
    expect(cosine([1, 0], [0, 1])).toBe(0);
    expect(cosine([1, 2], [2, 4])).toBeCloseTo(1, 12);
    expect(cosine([1, 0], [-1, 0])).toBe(-1);
    expect(cosine([0, 0], [1, 0])).toBe(0);
    const V = [[1, 0], [0.8, 0.6], [0, 1], [-1, 0]];
    expect(topK([1, 0.1], V, 2).map((h) => h.i)).toEqual([0, 1]);
    expect(rankBySimilarity([1, 0.1], V, [0]).map((h) => h.i)).toEqual([1, 2, 3]);
    expect(topK([1, 0], V, 0)).toEqual([]);
  });

  it("base64 matches Node's encoder both ways", () => {
    for (const n of [0, 1, 2, 3, 4, 5, 31, 1024]) {
      const b = Uint8Array.from({ length: n }, (_, i) => (i * 37 + 11) & 255);
      const s = bytesToBase64(b);
      expect(s).toBe(Buffer.from(b).toString("base64"));
      expect(Array.from(base64ToBytes(s))).toEqual(Array.from(b));
    }
  });

  it("int8 storage keeps cosine similarity to ~3 decimals", () => {
    const a = makePoints(1, 1024, 3)[0], b = makePoints(1, 1024, 4)[0];
    const qa = decodeInt8(encodeInt8(a)), qb = decodeInt8(encodeInt8(b));
    expect(Math.abs(cosine(qa, qb) - cosine(a, b))).toBeLessThan(2e-3);
    expect(Math.abs(cosine(qa, a) - 1)).toBeLessThan(1e-3);
  });

  it("radar layout: more similar = closer to the centre; one sector per group", () => {
    const L = radarLayout([0.8, 0.5, 0.3, 0.1], ["a", "a", "b", "b"]);
    expect(L[0].r).toBeLessThan(L[1].r);
    expect(L[1].r).toBeLessThan(L[2].r);
    expect(L[3].r).toBe(1); // clamped
    for (const p of L) expect(Math.hypot(p.x, p.y)).toBeCloseTo(p.r, 12);
    expect(L[0].angle).toBeLessThan(L[2].angle); // group a before group b
    expect(radarLayout([0.99], ["a"])[0].r).toBe(0.06);
  });
});

describe("chain of thought & self-consistency", () => {
  it("parses final answers", () => {
    expect(parseAnswer("First 3 × 4 = 12, then 12 + 5 = 17.\nAnswer: 17")).toBe(17);
    expect(parseAnswer("The answer is 42.")).toBe(42);
    expect(parseAnswer("Answer: **1,250** coins")).toBe(1250);
    expect(parseAnswer("so 9 + 4 = 13")).toBe(13);
    expect(parseAnswer("Answer: -3")).toBe(-3);
    expect(parseAnswer("I am not sure")).toBeNull();
  });

  it("tallies votes and splits ties", () => {
    expect(tally([1, 2, 1, null, 3])).toEqual([{ answer: 1, votes: 2 }, { answer: 2, votes: 1 }, { answer: 3, votes: 1 }]);
    expect(voteCredit([1, 1, 2], 1)).toBe(1);
    expect(voteCredit([1, 2], 1)).toBe(0.5);
    expect(voteCredit([1, 2, 3], 3)).toBeCloseTo(1 / 3);
    expect(voteCredit([null, null], 1)).toBe(0);
  });

  it("expected majority-vote accuracy is exact over all k-subsets", () => {
    // samples 1, 1, 2 (truth 1): k = 1 → 2/3; k = 2 → ({1,1} = 1, {1,2} = ½, {1,2} = ½) / 3 = 2/3; k = 3 → 1
    expect(expectedVoteAccuracy([1, 1, 2], 1, 1)).toBeCloseTo(2 / 3);
    expect(expectedVoteAccuracy([1, 1, 2], 1, 2)).toBeCloseTo(2 / 3);
    expect(expectedVoteAccuracy([1, 1, 2], 1, 3)).toBe(1);
    // a systematic mistake: voting makes it worse, not better
    expect(expectedVoteAccuracy([5, 5, 5, 1], 1, 3)).toBe(0);
    expect(expectedVoteAccuracy([5, 5, 5, 1], 1, 1)).toBe(0.25);
    expect(voteCurvePoint([{ samples: [1, 1, 2], truth: 1 }, { samples: [2, 2, 2], truth: 2 }], 3)).toBe(1);
  });

  it("independent votes: Condorcet's jury curve", () => {
    expect(choose(7, 3)).toBe(35);
    expect(binaryMajority(0.6, 1)).toBeCloseTo(0.6);
    expect(binaryMajority(0.6, 3)).toBeCloseTo(0.648);
    expect(binaryMajority(0.6, 2)).toBeCloseTo(0.6); // a 1–1 tie is a coin flip
    expect(binaryMajority(0.4, 9)).toBeLessThan(0.4);
    expect(binaryMajority(0.7, 25)).toBeGreaterThan(0.97);
  });
});

describe("HNSW", () => {
  const pts = makePoints(600, 8, 11, 6);
  const queries = makePoints(40, 8, 99, 6);
  const index = buildHNSW(pts, { M: 8, efConstruction: 48, seed: 2 });

  it("brute force returns the true nearest points in order", () => {
    const q = queries[0];
    const ids = bruteForce(pts, q, 5);
    const d = (i: number) => pts[i].reduce((s, x, j) => s + (x - q[j]) ** 2, 0);
    for (let i = 1; i < ids.length; i++) expect(d(ids[i])).toBeGreaterThanOrEqual(d(ids[i - 1]));
    expect(pts.every((_, i) => ids.includes(i) || d(i) >= d(ids[4]))).toBe(true);
  });

  it("layers thin out geometrically", () => {
    const c = layerCounts(index);
    expect(c[0]).toBe(600);
    for (let l = 1; l < c.length; l++) expect(c[l]).toBeLessThan(c[l - 1]);
    expect(c[1] / c[0]).toBeGreaterThan(0.05);
    expect(c[1] / c[0]).toBeLessThan(0.25); // ≈ 1/M
  });

  it("high recall with far fewer distance computations than brute force", () => {
    const b = benchmark(index, queries, 10, 64);
    expect(b.recall).toBeGreaterThan(0.95);
    expect(b.distances).toBeLessThan(600);
  });

  it("recall grows with efSearch", () => {
    const low = benchmark(index, queries, 10, 10).recall;
    const high = benchmark(index, queries, 10, 100).recall;
    expect(high).toBeGreaterThanOrEqual(low);
    expect(recall([1, 2, 3], [3, 4])).toBe(0.5);
  });

  it("a sparse flat graph gets stuck more often (greedy local minima)", () => {
    const flat = buildHNSW(pts, { M: 2, efConstruction: 4, seed: 2, flat: true, heuristic: false });
    expect(flat.maxLevel).toBe(0);
    expect(benchmark(flat, queries, 1, 1).recall).toBeLessThan(benchmark(index, queries, 1, 1).recall);
  });

  it("search trace walks down the layers and starts at the entry point", () => {
    const tr = searchHNSW(index, queries[3], 3, 16);
    expect(tr.layers[0].layer).toBe(index.maxLevel);
    expect(tr.layers[0].path[0]).toBe(index.entry);
    expect(tr.layers[tr.layers.length - 1].layer).toBe(0);
    expect(tr.ids).toHaveLength(3);
  });
});

describe("agent tools", () => {
  it("calculator", () => {
    expect(calculate("(3 + 1) * 3")).toBe(12);
    expect(calculate("25 - (12 + 4)")).toBe(9);
    expect(calculate("2+3*4")).toBe(14);
    expect(calculate("-2 * -3")).toBe(6);
    expect(calculate("7 / 2")).toBe(3.5);
    expect(calculate("4 x 3")).toBe(12);
    expect(() => calculate("2 +")).toThrow();
    expect(() => calculate("1/0")).toThrow(/zero/);
    expect(() => calculate("alert(1)")).toThrow();
    expect(() => calculate("(1+2")).toThrow(/bracket/);
  });

  it("lookup, actions, tools and the loop guard", () => {
    expect(lookupFact("cinnamon loops", FACTS)).toMatch(/3 coins/);
    expect(lookupFact("Dot's piggy bank balance", FACTS)).toMatch(/25 coins/);
    expect(lookupFact("volcano", FACTS)).toBeNull();
    expect(parseAction("Thought: x\nAction: calculator[2 * 2]")).toEqual({ kind: "tool", tool: "calculator", arg: "2 * 2" });
    expect(parseAction("Thought: done\nFinal Answer: 9 coins")).toEqual({ kind: "final", answer: "9 coins" });
    expect(parseAction("hmm")).toEqual({ kind: "none" });
    expect(runTool({ kind: "tool", tool: "calculator", arg: "2*2" }, FACTS)).toEqual({ ok: true, text: "4" });
    expect(runTool({ kind: "tool", tool: "calculator", arg: "2*2" }, FACTS, "broken-calculator").ok).toBe(false);
    expect(runTool({ kind: "tool", tool: "lookup", arg: "bus" }, FACTS, "busy-lookup").text).toMatch(/Busy/);
    expect(loopGuard(["a", "b", "c"], 10)).toEqual({ stop: false });
    expect(loopGuard(["a", "b", "b", "b"], 10)).toEqual({ stop: true, reason: "repeat", at: 3 });
    expect(loopGuard(["a", "b", "c", "d"], 2)).toEqual({ stop: true, reason: "max-steps", at: 2 });
    expect(splitStep("thought\nthought\nPlan first.\n\nThought: look it up\nAction: lookup[bus]")).toEqual({ thought: "Plan first. look it up", action: { kind: "tool", tool: "lookup", arg: "bus" } });
  });
});

describe("recorded fixtures match their sources", () => {
  it("rag.json: every note and question embedded from the current text, every answer recorded", () => {
    const fx = fixture("rag");
    for (const c of CHUNKS) expect(fx.chunks[c.id]?.h, `note ${c.id}`).toBe(hashText(c.text));
    for (const q of RAG_QUESTIONS) expect(fx.questions[q.id]?.h).toBe(hashText(q.text));
    for (const m of ["gemma", "llama-1b"])
      for (const q of RAG_QUESTIONS)
        for (const s of RAG_SETTINGS) {
          const a = fx.answers[`${m}|${q.id}|${s}`];
          expect(a, `${m}|${q.id}|${s}`).toBeTruthy();
          expect(a.h).toBe(hashText(ragPrompt(a.notes.map((i: number) => CHUNKS[i].text), q.text, !s.endsWith("loose"))));
        }
    expect(fs.statSync(path.join(__dirname, "../../public/ml/fixtures/rag.json")).size).toBeLessThan(300_000);
  });

  it("rag.json: retrieval from the stored vectors finds the answer note for each question", () => {
    const fx = fixture("rag");
    const V = CHUNKS.map((c) => decodeInt8(fx.chunks[c.id].v));
    for (const q of RAG_QUESTIONS) {
      const hits = topK(decodeInt8(fx.questions[q.id].v), V, 3).map((h) => h.i);
      expect(q.answer.some((a) => hits.includes(a)), q.id).toBe(true);
    }
  });

  it("cot.json: all models × puzzles with greedy + N samples, answers re-parse", () => {
    const fx = fixture("cot");
    for (const m of COT_MODELS)
      for (const p of PUZZLES) {
        const r = fx.runs[m.id][p.id];
        expect(r?.h, `${m.id}/${p.id}`).toBe(hashText(p.q));
        expect(r.c).toHaveLength(COT_SAMPLES);
        expect(r.d).toHaveLength(COT_SAMPLES);
        if (p.featured) for (const s of r.c) expect(parseAnswer(s.t)).toBe(s.a);
      }
  });

  it("agent.json: replaying the tools gives the recorded observations", () => {
    const fx = fixture("agent");
    for (const t of AGENT_TASKS)
      for (const sc of AGENT_SCENARIOS) {
        const tr = fx.traces[`${t.id}|${sc.id}`];
        expect(tr, `${t.id}|${sc.id}`).toBeTruthy();
        for (const s of tr.steps) {
          const a = parseAction(s.text);
          if (a.kind === "tool") expect(runTool(a, FACTS, sc.id).text).toBe(s.obs);
        }
      }
    expect(parseAction(fx.traces["picnic|normal"].steps.at(-1).text)).toMatchObject({ kind: "final" });
  });

  it("kit prompts: the CoT puzzle prompts match the puzzle file and the few-shot cards are recorded", () => {
    const ages = PUZZLES.find((p) => p.id === "ages")!;
    expect(KIT_PROMPTS["ages-direct"].text).toBe(directPrompt(ages.q));
    expect(KIT_PROMPTS["ages-cot"].text).toBe(cotPrompt(ages.q));
    const kit = fixture("kit").kit;
    for (const id of Object.keys(KIT_PROMPTS).filter((k) => /^(icl|mood|flip|ages)-/.test(k))) expect(kit[kitKey(id, "gemma", 1)], id).toBeTruthy();
  });
});
