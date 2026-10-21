import { afterEach, describe, expect, it, vi } from "vitest";
import curriculum from "@/content/curriculum.json";
import {
  KIT_PROMPTS,
  LIMITS,
  buildAskMessages,
  buildKitMessages,
  entropyBits,
  freeTextAllowed,
  guardSafe,
  lessonLookup,
  parseLogprobs,
  reweight,
  stripPII,
  validateCompare,
  validateEmbed,
  validateLlm,
  type AskRequest,
  type KitFixtures,
  type AskFixtures,
} from "@/lib/llm/shared";
import { handleApi, signSession, verifySession, type Deps } from "@/lib/llm/server";
import { ageForDepth, callLive, lessonIdFromPath, pickAskFixture, pickKitFixture, withFallback } from "@/lib/llm/client";

const lookup = lessonLookup(curriculum);
const KIDS = "sampling-decoding"; // L14, kids-tagged
const EARLY = "euler-formula"; // L4
const OPEN = "scaling-laws"; // L14, free text allowed

describe("lesson lookup + free-text policy", () => {
  it("knows real lessons and their hrefs", () => {
    const l = lookup(OPEN)!;
    expect(l.level).toBe("L14");
    expect(l.href).toBe("/learn/L14/llm-core/scaling-laws/");
    expect(lookup("nope")).toBeUndefined();
  });
  it("chips only for L0–L4 and kids-tagged lessons", () => {
    expect(freeTextAllowed(lookup(KIDS))).toBe(false);
    expect(freeTextAllowed(lookup(EARLY))).toBe(false);
    expect(freeTextAllowed(lookup("counting"))).toBe(false);
    expect(freeTextAllowed(lookup(OPEN))).toBe(true);
    expect(freeTextAllowed(undefined)).toBe(false);
  });
});

describe("validateLlm (allow-listing)", () => {
  it("accepts an allow-listed chip and defaults model/age", () => {
    const v = validateLlm({ kind: "ask", lessonId: KIDS, promptId: "simple" }, lookup);
    expect(v.ok && v.req).toMatchObject({ kind: "ask", promptId: "simple", model: "gemma", age: "kid" });
  });
  it("refuses unknown lessons, models, prompts and kinds", () => {
    expect(validateLlm({ kind: "ask", lessonId: "x", promptId: "simple" }, lookup)).toEqual({ ok: false, error: "unknown-lesson" });
    expect(validateLlm({ kind: "ask", lessonId: KIDS, promptId: "hack" }, lookup)).toEqual({ ok: false, error: "unknown-prompt" });
    expect(validateLlm({ kind: "kit", promptId: "cat", model: "gpt-5" }, lookup)).toEqual({ ok: false, error: "unknown-model" });
    expect(validateLlm({ kind: "shell", promptId: "cat" }, lookup)).toEqual({ ok: false, error: "bad-kind" });
    expect(validateLlm(null, lookup)).toEqual({ ok: false, error: "bad-body" });
  });
  it("blocks free text on kids/early lessons and when no lesson is given", () => {
    expect(validateLlm({ kind: "ask", lessonId: KIDS, userText: "hi" }, lookup)).toEqual({ ok: false, error: "free-text-not-allowed" });
    expect(validateLlm({ kind: "ask", lessonId: EARLY, userText: "hi" }, lookup)).toEqual({ ok: false, error: "free-text-not-allowed" });
    expect(validateLlm({ kind: "kit", userText: "hi" }, lookup)).toEqual({ ok: false, error: "free-text-not-allowed" });
    const v = validateLlm({ kind: "ask", lessonId: OPEN, userText: "  why power laws?  " }, lookup);
    expect(v.ok && v.req.userText).toBe("why power laws?");
  });
  it("clamps temperature, seed, topK and max tokens (≤ 300)", () => {
    const v = validateLlm({ kind: "kit", promptId: "cot", temperature: 9, seed: 99, topK: 50, maxTokens: 5000 }, lookup);
    expect(v.ok).toBe(true);
    if (v.ok && v.req.kind === "kit") {
      expect(v.req).toMatchObject({ temperature: 2, seed: 4, topK: LIMITS.topK });
      expect(v.req.maxTokens).toBeLessThanOrEqual(LIMITS.maxTokens);
    }
    const d = validateLlm({ kind: "kit", promptId: "cat" }, lookup);
    expect(d.ok && d.req.kind === "kit" && d.req.maxTokens).toBe(KIT_PROMPTS.cat.maxTokens);
  });
  it("truncates long free text", () => {
    const v = validateLlm({ kind: "ask", lessonId: OPEN, userText: "a".repeat(5000) }, lookup);
    expect(v.ok && v.req.userText!.length).toBe(LIMITS.userText);
  });
  it("compare and embed validation", () => {
    const c = validateCompare({ promptId: "cat", models: ["gemma", "evil", "gemma"] }, lookup);
    expect(c.ok && c.req.models).toEqual(["gemma"]);
    const all = validateCompare({ promptId: "cat" }, lookup);
    expect(all.ok && all.req.models).toEqual(["gemma", "nemotron", "groq-oss"]);
    expect(validateEmbed({ lessonId: KIDS, texts: ["a"] }, lookup)).toEqual({ ok: false, error: "free-text-not-allowed" });
    expect(validateEmbed({ lessonId: OPEN, texts: Array(17).fill("a") }, lookup)).toEqual({ ok: false, error: "bad-texts" });
    const e = validateEmbed({ lessonId: OPEN, texts: ["mail me at a@b.co"] }, lookup);
    expect(e.ok && e.req.texts).toEqual(["mail me at [email]"]);
  });
});

describe("stripPII", () => {
  it.each([
    ["write to kid.name+1@school.org please", "write to [email] please"],
    ["call 555-123-4567", "call [phone]"],
    ["call (555) 123 4567 now", "call [phone] now"],
    ["card 4111 1111 1111 1111", "card [number]"],
    ["see https://evil.example/x?y=1", "see [link]"],
    ["my ip is 192.168.0.12", "my ip is [ip]"],
    ["follow @dotfan", "follow [handle]"],
    ["I live at 12 Baker Street", "I live at [place]"],
    ["Hi, my name is Priya Sharma and I'm 9", "Hi, my name is [name] and I'm 9"],
  ])("%s", (input, out) => expect(stripPII(input)).toBe(out));
  it("leaves maths alone", () => {
    expect(stripPII("What is 17 + 25? and e^{iπ} = -1")).toBe("What is 17 + 25? and e^{iπ} = -1");
  });
});

describe("prompt building", () => {
  const lesson = lookup(KIDS)!;
  it("Dot's system prompt carries the lesson, the audience and the rules", () => {
    const [sys, user] = buildAskMessages({ kind: "ask", lesson, promptId: "analogy", age: "kid", model: "gemma" });
    expect(sys.role).toBe("system");
    expect(sys.content).toContain(`"${lesson.title}"`);
    expect(sys.content).toContain("8 to 11 years old");
    expect(sys.content).toContain("at most 90 words");
    expect(sys.content).toMatch(/Never ask for, guess or repeat personal information/);
    expect(user.content).toMatch(/analogy/);
  });
  it("adult band allows formulas and more words", () => {
    const [sys] = buildAskMessages({ kind: "ask", lesson, promptId: "simple", age: "adult", model: "gemma" });
    expect(sys.content).toContain("at most 160 words");
  });
  it("free text is PII-stripped before it is sent", () => {
    const r: AskRequest = { kind: "ask", lesson: lookup(OPEN)!, userText: "I'm Sam, email sam@x.com — why loss curves?", age: "teen", model: "gemma" };
    expect(buildAskMessages(r)[1].content).toBe("I'm Sam, email [email] — why loss curves?");
  });
  it("kit prompts send the canned text to continue", () => {
    const m = buildKitMessages({ promptId: "cat" });
    expect(m[1].content).toBe("The cat sat on the");
  });
});

describe("log-probs", () => {
  it("parses OpenAI-style content and drops chat-template tokens", () => {
    const tokens = parseLogprobs([
      { token: "mat", logprob: -0.0001, top_logprobs: [{ token: "mat", logprob: -0.0001 }, { token: "rug", logprob: -9.2 }] },
      { token: "<turn|>", logprob: 0, top_logprobs: [] },
      { token: "<|im_end|>", logprob: 0, top_logprobs: [] },
    ]);
    expect(tokens).toEqual([{ t: "mat", lp: -0, top: [["mat", -0], ["rug", -9.2]] }]);
    expect(parseLogprobs("nope")).toEqual([]);
  });
  it("temperature re-weighting: T→0 is greedy, T=1 is the softmax, larger T is flatter", () => {
    const top: [string, number][] = [["a", Math.log(0.6)], ["b", Math.log(0.3)], ["c", Math.log(0.1)]];
    expect(reweight(top, 0)).toEqual([1, 0, 0]);
    reweight(top, 1).forEach((p, i) => expect(p).toBeCloseTo([0.6, 0.3, 0.1][i], 10));
    expect(entropyBits(reweight(top, 2))).toBeGreaterThan(entropyBits(reweight(top, 1)));
    // recorded at T₀ = 0.5 and viewed at 0.5 → unchanged distribution
    const at05: [string, number][] = top.map(([t, lp]) => [t, lp / 0.5]);
    const back = reweight(at05, 0.5, 0.5);
    const direct = reweight(at05, 1, 1);
    back.forEach((p, i) => expect(p).toBeCloseTo(direct[i], 10));
    expect(entropyBits([0.5, 0.5])).toBeCloseTo(1, 12);
  });
  it("Llama Guard verdicts", () => {
    expect(guardSafe("\n\nsafe")).toBe(true);
    expect(guardSafe("unsafe\nS1")).toBe(false);
    expect(guardSafe(undefined)).toBe(false);
  });
});

// ---------------- Worker logic with mocks ----------------
const SECRET = "test-secret";
const NOW = Date.UTC(2026, 9, 21, 12);

type Mock = { deps: Deps; ai: ReturnType<typeof vi.fn>; fetch: ReturnType<typeof vi.fn>; budgetAdd: ReturnType<typeof vi.fn>; store: Map<string, Response> };
function mock(over: Partial<Deps> = {}, ai?: (model: string, input: Record<string, unknown>) => unknown): Mock {
  const aiFn = vi.fn(async (model: string, input: Record<string, unknown>) => {
    if (ai) return ai(model, input);
    if (model.includes("llama-guard")) return { response: "safe", usage: { neurons: 9 } };
    return {
      choices: [{ message: { content: "mat." }, logprobs: { content: [{ token: "mat", logprob: -0.01, top_logprobs: [{ token: "mat", logprob: -0.01 }, { token: "rug", logprob: -5 }] }] } }],
      usage: { neurons: 0.3 },
    };
  });
  const fetchFn = vi.fn(async (url: string) => {
    if (String(url).includes("siteverify")) return Response.json({ success: true });
    return Response.json({ choices: [{ message: { content: "Groq says hi" } }] });
  });
  const store = new Map<string, Response>();
  const budgetAdd = vi.fn(async () => {});
  return {
    ai: aiFn,
    fetch: fetchFn,
    budgetAdd,
    store,
    deps: {
      ai: { run: aiFn },
      fetch: fetchFn as unknown as typeof fetch,
      lookup,
      budget: { check: async () => ({ ok: true, groq: true }), add: budgetAdd },
      limiter: { limit: async () => ({ success: true }) },
      cache: {
        match: async (k) => store.get(k.url)?.clone(),
        put: async (k, r) => void store.set(k.url, r),
      },
      groqKey: "gk",
      turnstileSecret: "ts",
      sessionSecret: SECRET,
      enabled: true,
      now: () => NOW,
      ...over,
    },
  };
}
const post = async (path: string, body: unknown, cookie?: string, headers: Record<string, string> = {}) =>
  new Request(`https://mathmotion.gorantla.dev${path}`, {
    method: "POST",
    headers: { "content-type": "application/json", ...(cookie ? { cookie } : {}), ...headers },
    body: JSON.stringify(body),
  });
const cookie = async () => `mm_llm=${await signSession(SECRET, NOW + 60_000)}`;

describe("handleApi", () => {
  afterEach(() => vi.restoreAllMocks());

  it("session cookies are signed, expire and resist tampering", async () => {
    const c = await cookie();
    expect(await verifySession(SECRET, c, NOW)).toBe(true);
    expect(await verifySession(SECRET, c, NOW + 120_000)).toBe(false);
    expect(await verifySession("other", c, NOW)).toBe(false);
    expect(await verifySession(SECRET, c.replace(/\d{5}\./, "99999."), NOW)).toBe(false);
  });

  it("Turnstile verify → Set-Cookie", async () => {
    const m = mock();
    const res = await handleApi(await post("/api/session", { token: "tok" }), m.deps);
    expect(res.status).toBe(200);
    expect(res.headers.get("set-cookie")).toMatch(/^mm_llm=\d+\.[\w-]+; Path=\/api; HttpOnly; Secure; SameSite=Strict/);
    const bad = mock({ fetch: (async () => Response.json({ success: false })) as unknown as typeof fetch });
    expect((await handleApi(await post("/api/session", { token: "tok" }), bad.deps)).status).toBe(403);
  });

  it("asks for a challenge without a session; answers with one", async () => {
    const m = mock({ cache: undefined });
    const body = { kind: "kit", promptId: "cat", model: "gemma", temperature: 1 };
    const noCookie = await handleApi(await post("/api/llm", body), m.deps);
    expect(noCookie.status).toBe(401);
    expect(await noCookie.json()).toEqual({ error: "challenge" });
    const ok = await handleApi(await post("/api/llm", body, await cookie()), m.deps);
    const data = await ok.json();
    expect(ok.status).toBe(200);
    expect(data).toMatchObject({ text: "mat.", model: "gemma", provider: "workers-ai", lpTemp: 1 });
    expect(data.tokens[0]).toEqual({ t: "mat", lp: -0.01, top: [["mat", -0.01], ["rug", -5]] });
    const call = m.ai.mock.calls.find(([model]) => model.includes("gemma"))!;
    expect(call[1]).toMatchObject({ max_tokens: KIT_PROMPTS.cat.maxTokens, logprobs: true, top_logprobs: 5, chat_template_kwargs: { enable_thinking: false } });
    expect(m.budgetAdd).toHaveBeenCalledWith(9.3, 0);
  });

  it("falls back Workers AI → Groq, then errors (client shows a fixture)", async () => {
    const m = mock({ cache: undefined }, (model) => {
      if (model.includes("llama-guard")) return { response: "safe" };
      throw new Error("capacity");
    });
    const res = await handleApi(await post("/api/llm", { kind: "ask", lessonId: KIDS, promptId: "simple" }, await cookie()), m.deps);
    expect(await res.json()).toMatchObject({ text: "Groq says hi", provider: "groq", model: "groq-oss", sources: [{ href: "/learn/L14/llm-core/sampling-decoding/" }] });
    const groqBody = JSON.parse(m.fetch.mock.calls.find(([u]) => String(u).includes("groq"))![1].body);
    expect(groqBody).toMatchObject({ model: "openai/gpt-oss-20b", max_completion_tokens: 300, include_reasoning: false });

    const down = mock({ cache: undefined, fetch: (async () => new Response("no", { status: 503 })) as unknown as typeof fetch }, (model) => {
      if (model.includes("llama-guard")) return { response: "safe" };
      throw new Error("capacity");
    });
    const log = vi.spyOn(console, "log").mockImplementation(() => {});
    const r2 = await handleApi(await post("/api/llm", { kind: "ask", lessonId: OPEN, userText: "my secret question about scaling" }, await cookie()), down.deps);
    expect(r2.status).toBe(502);
    expect(await r2.json()).toEqual({ error: "unavailable" });
    // privacy: the error log never contains prompt text
    expect(log.mock.calls.flat().join(" ")).not.toContain("secret question");
  });

  it("Llama Guard blocks unsafe input before generation and unsafe output after", async () => {
    let calls = 0;
    const m = mock({ cache: undefined }, (model) => {
      if (model.includes("llama-guard")) return { response: calls++ === 0 ? "unsafe\nS1" : "safe" };
      return { choices: [{ message: { content: "x" } }] };
    });
    const res = await handleApi(await post("/api/llm", { kind: "ask", lessonId: OPEN, userText: "bad words" }, await cookie()), m.deps);
    expect((await res.json()).text).toMatch(/keep our questions about this lesson/);
    expect(m.ai.mock.calls.some(([model]) => model.includes("gemma"))).toBe(false);

    const out = mock({ cache: undefined }, (model) => (model.includes("llama-guard") ? { response: "unsafe\nS10" } : { choices: [{ message: { content: "nasty" } }] }));
    const r2 = await handleApi(await post("/api/llm", { kind: "kit", promptId: "cat" }, await cookie()), out.deps);
    const d2 = await r2.json();
    expect(d2.text).not.toContain("nasty");
    expect(d2.tokens).toBeUndefined();
  });

  it("canned answers are cached and replayed without a challenge; free text is never cached", async () => {
    const m = mock();
    const body = { kind: "ask", lessonId: KIDS, promptId: "why", age: "kid" };
    await handleApi(await post("/api/llm", body, await cookie()), m.deps);
    expect(m.store.size).toBe(1);
    const again = await handleApi(await post("/api/llm", body), m.deps);
    expect(again.status).toBe(200);
    expect((await again.json()).cached).toBe(true);
    await handleApi(await post("/api/llm", { kind: "ask", lessonId: OPEN, userText: "why?" }, await cookie()), m.deps);
    expect(m.store.size).toBe(1);
  });

  it("kill switch, budget, rate limit, origin and size checks", async () => {
    const body = { kind: "kit", promptId: "cat" };
    expect((await handleApi(await post("/api/llm", body, await cookie()), mock({ enabled: false }).deps)).status).toBe(503);
    const broke = mock({ cache: undefined, budget: { check: async () => ({ ok: false, reason: "budget" }), add: async () => {} } });
    expect(await (await handleApi(await post("/api/llm", body, await cookie()), broke.deps)).json()).toEqual({ error: "budget" });
    const perIp = mock({ cache: undefined, budget: { check: async () => ({ ok: false, reason: "ip-daily" }), add: async () => {} } });
    expect((await handleApi(await post("/api/llm", body, await cookie()), perIp.deps)).status).toBe(429);
    const limited = mock({ cache: undefined, limiter: { limit: async () => ({ success: false }) } });
    expect((await handleApi(await post("/api/llm", body, await cookie()), limited.deps)).status).toBe(429);
    expect((await handleApi(await post("/api/llm", body, await cookie(), { origin: "https://evil.example" }), mock().deps)).status).toBe(403);
    expect((await handleApi(await post("/api/llm", { kind: "kit", promptId: "cat", pad: "x".repeat(30_000) }, await cookie()), mock().deps)).status).toBe(400);
    expect((await handleApi(new Request("https://mathmotion.gorantla.dev/api/llm"), mock().deps)).status).toBe(405);
    expect(await (await handleApi(new Request("https://mathmotion.gorantla.dev/api/status"), mock().deps)).json()).toMatchObject({ enabled: true });
  });

  it("compare runs every model without cross-fallback; embed returns vectors", async () => {
    const m = mock({ cache: undefined });
    const res = await handleApi(await post("/api/compare", { promptId: "capital", temperature: 0.7 }, await cookie()), m.deps);
    const { results } = await res.json();
    expect(results.map((r: { model: string }) => r.model)).toEqual(["gemma", "nemotron", "groq-oss"]);
    expect(results[2]).toMatchObject({ provider: "groq", text: "Groq says hi" });

    const e = mock({ cache: undefined }, () => ({ data: [[0.123456789, 1], [0, 0]], meta: { neurons: 0.01 } }));
    const er = await handleApi(await post("/api/embed", { lessonId: OPEN, texts: ["a", "b"] }, await cookie()), e.deps);
    expect(await er.json()).toEqual({ model: "bge-m3", dim: 2, vectors: [[0.12346, 1], [0, 0]] });
  });
});

// ---------------- Browser client ----------------
describe("client fallback logic", () => {
  const kit: KitFixtures = {
    recordedAt: "2026-10-21",
    kit: {
      "cat|gemma|1.0|0": { text: "mat.", model: "gemma", provider: "workers-ai" },
      "cat|gemma|0.0|0": { text: "mat!", model: "gemma", provider: "workers-ai" },
      "cat|nemotron|1.0|0": { text: "mat, purring", model: "nemotron", provider: "workers-ai" },
    },
  };
  it("picks the nearest recording", () => {
    expect(pickKitFixture(kit, "cat", "gemma", 1)?.text).toBe("mat.");
    expect(pickKitFixture(kit, "cat", "gemma", 0.2)?.text).toBe("mat!");
    expect(pickKitFixture(kit, "cat", "nemotron", 0.3)?.text).toBe("mat, purring");
    expect(pickKitFixture(kit, "cat", "groq-oss", 1)?.model).toBe("gemma");
    expect(pickKitFixture(kit, "robot", "gemma", 1)).toBeUndefined();
    expect(pickKitFixture(null, "cat", "gemma", 1)).toBeUndefined();
  });
  it("Ask Dot recordings fall back across age bands", () => {
    const ask: AskFixtures = { recordedAt: "x", ask: { "k-means|simple|teen": { text: "teen", model: "gemma", provider: "workers-ai" } } };
    expect(pickAskFixture(ask, "k-means", "simple", "kid")?.text).toBe("teen");
    expect(pickAskFixture(ask, "k-means", "quiz", "kid")).toBeUndefined();
  });
  it("withFallback: live, then recorded, then none", async () => {
    expect(await withFallback(async () => ({ ok: true, data: 1 }), async () => 2)).toEqual({ source: "live", data: 1 });
    expect(await withFallback(async () => ({ ok: false, reason: "offline" }), async () => 2)).toEqual({ source: "recorded", data: 2, reason: "offline" });
    expect(await withFallback(async () => ({ ok: false, reason: "off" }), async () => undefined)).toEqual({ source: "none", reason: "off" });
  });
  it("callLive: flag off, offline, challenge without a widget, success", async () => {
    expect(await callLive("/api/llm", {})).toEqual({ ok: false, reason: "off" });
    const offline = (async () => {
      throw new TypeError("network");
    }) as unknown as typeof fetch;
    expect(await callLive("/api/llm", {}, { force: true, fetchImpl: offline })).toEqual({ ok: false, reason: "offline" });
    const challenge = (async () => Response.json({ error: "challenge" }, { status: 401 })) as unknown as typeof fetch;
    expect(await callLive("/api/llm", {}, { force: true, fetchImpl: challenge, challenge: () => null })).toEqual({ ok: false, reason: "challenge" });
    const budget = (async () => Response.json({ error: "budget" }, { status: 503 })) as unknown as typeof fetch;
    expect(await callLive("/api/llm", {}, { force: true, fetchImpl: budget })).toEqual({ ok: false, reason: "budget" });
    const ok = (async () => Response.json({ text: "hi" })) as unknown as typeof fetch;
    expect(await callLive("/api/llm", {}, { force: true, fetchImpl: ok })).toEqual({ ok: true, data: { text: "hi" } });
  });
  it("times out slow requests", async () => {
    const slow = ((_: string, init: RequestInit) =>
      new Promise((_r, rej) => init.signal!.addEventListener("abort", () => rej(new DOMException("aborted", "AbortError"))))) as unknown as typeof fetch;
    expect(await callLive("/api/llm", {}, { force: true, fetchImpl: slow, timeoutMs: 20 })).toEqual({ ok: false, reason: "offline" });
  });
  it("lesson id from the URL and age from depth", () => {
    expect(lessonIdFromPath("/learn/L14/llm-core/sampling-decoding/")).toBe("sampling-decoding");
    expect(lessonIdFromPath("/components/")).toBeUndefined();
    expect(ageForDepth("intuition")).toBe("kid");
    expect(ageForDepth("student")).toBe("teen");
    expect(ageForDepth("rigorous")).toBe("adult");
  });
});
