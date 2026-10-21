// The /api/* logic of the Cloudflare Worker (worker/index.ts), written against small injected
// interfaces so Vitest can drive it with mocks. Privacy: prompt and answer text are never logged;
// only error kinds are. See docs/AI-PLAN.md "Free LLMs" for the design.
import {
  GROQ_URL,
  GUARD_MODEL,
  EMBED_MODEL,
  LIMITS,
  MODELS,
  buildAskMessages,
  buildKitMessages,
  guardSafe,
  kitText,
  parseLogprobs,
  validateCompare,
  validateEmbed,
  validateLlm,
  type CompareRequest,
  type LessonLookup,
  type LlmRequest,
  type LlmResult,
  type ModelId,
  type Msg,
} from "./shared";

/** Workers AI binding (env.AI), narrowed to what we call. */
export type AiLike = { run(model: string, input: Record<string, unknown>): Promise<unknown> };
/** Per-day global budget + per-IP daily counter (a Durable Object in production). */
export type BudgetLike = {
  check(ipHash: string): Promise<{ ok: boolean; reason?: string; groq?: boolean }>;
  add(neurons: number, groqCalls: number): Promise<void>;
};
export type CacheLike = { match(k: Request): Promise<Response | undefined>; put(k: Request, r: Response): Promise<void> };

export type Deps = {
  ai: AiLike;
  fetch: typeof fetch;
  lookup: LessonLookup;
  budget: BudgetLike;
  /** Rate Limiting binding: burst limit per hashed IP. */
  limiter?: { limit(o: { key: string }): Promise<{ success: boolean }> };
  cache?: CacheLike;
  groqKey?: string;
  turnstileSecret: string;
  /** HMAC key for the session cookie and IP hashes (defaults to the Turnstile secret). */
  sessionSecret: string;
  /** Kill switch: false → every generation endpoint answers 503 and clients use fixtures. */
  enabled: boolean;
  waitUntil?: (p: Promise<unknown>) => void;
  now?: () => number;
  timeoutMs?: number;
};

const COOKIE = "mm_llm";
const SESSION_MS = 60 * 60 * 1000;
const CACHE_TTL = 7 * 24 * 3600;

const json = (data: unknown, status = 200, headers: Record<string, string> = {}) =>
  new Response(JSON.stringify(data), { status, headers: { "content-type": "application/json; charset=utf-8", "cache-control": "no-store", ...headers } });
const fail = (error: string, status: number) => json({ error }, status);

const enc = new TextEncoder();
const b64url = (buf: ArrayBuffer) => btoa(String.fromCharCode(...new Uint8Array(buf))).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
async function hmac(key: string, msg: string) {
  const k = await crypto.subtle.importKey("raw", enc.encode(key), { name: "HMAC", hash: "SHA-256" }, false, ["sign"]);
  return b64url(await crypto.subtle.sign("HMAC", k, enc.encode(msg)));
}
async function sha(msg: string) {
  return b64url(await crypto.subtle.digest("SHA-256", enc.encode(msg)));
}

/** Signed "exp.mac" cookie value; valid until exp (ms since epoch). */
export async function signSession(secret: string, exp: number) {
  return `${exp}.${await hmac(secret, `session.${exp}`)}`;
}
export async function verifySession(secret: string, cookieHeader: string | null, now: number) {
  const m = cookieHeader?.match(new RegExp(`(?:^|;\\s*)${COOKIE}=(\\d+)\\.([\\w-]+)`));
  if (!m) return false;
  const exp = Number(m[1]);
  if (!(exp > now) || exp - now > SESSION_MS) return false;
  return (await hmac(secret, `session.${exp}`)) === m[2];
}

/** Day-salted keyed hash of the client IP: unlinkable across days, never stored raw. */
export async function hashIp(secret: string, ip: string, now: number) {
  const day = new Date(now).toISOString().slice(0, 10);
  return (await hmac(secret, `ip.${day}.${ip}`)).slice(0, 22);
}

function withTimeout<T>(p: Promise<T>, ms: number): Promise<T> {
  return new Promise((res, rej) => {
    const id = setTimeout(() => rej(new Error("timeout")), ms);
    p.then(
      (v) => (clearTimeout(id), res(v)),
      (e) => (clearTimeout(id), rej(e)),
    );
  });
}

type Usage = { neurons: number; groq: number };
type GenOpts = { maxTokens: number; temperature: number; seed: number; topK: number };
type Gen = { text: string; provider: "workers-ai" | "groq"; model: ModelId; tokens?: LlmResult["tokens"]; lpTemp?: number };

const cleanText = (s: unknown) =>
  typeof s === "string"
    ? s
        .replace(/<think>[\s\S]*?<\/think>/g, "")
        .replace(/<\|?[\w|/-]+\|?>/g, "")
        .trim()
    : "";
const neuronsOf = (out: unknown) => {
  const n = (out as { usage?: { neurons?: unknown } })?.usage?.neurons;
  return typeof n === "number" && Number.isFinite(n) ? n : 0;
};

async function runWorkersAi(d: Deps, model: ModelId, messages: Msg[], o: GenOpts, u: Usage): Promise<Gen> {
  const spec = MODELS[model];
  const out = await withTimeout(
    d.ai.run(spec.id, {
      messages,
      max_tokens: Math.min(o.maxTokens, LIMITS.maxTokens),
      temperature: o.temperature,
      seed: o.seed,
      ...(spec.logprobs && o.topK > 0 ? { logprobs: true, top_logprobs: o.topK } : {}),
      // Gemma 4 / Nemotron 3 otherwise spend the token budget on hidden reasoning.
      chat_template_kwargs: { enable_thinking: false },
    }),
    d.timeoutMs ?? 20_000,
  );
  u.neurons += neuronsOf(out);
  const choice = (out as { choices?: { message?: { content?: unknown }; logprobs?: { content?: unknown } }[] })?.choices?.[0];
  const text = cleanText(choice?.message?.content ?? (out as { response?: unknown })?.response);
  if (!text) throw new Error("empty");
  const tokens = spec.logprobs && o.topK > 0 ? parseLogprobs(choice?.logprobs?.content, o.topK) : undefined;
  return tokens?.length ? { text, provider: "workers-ai", model, tokens, lpTemp: o.temperature } : { text, provider: "workers-ai", model };
}

async function runGroq(d: Deps, messages: Msg[], o: GenOpts, u: Usage): Promise<Gen> {
  if (!d.groqKey) throw new Error("no-groq");
  u.groq += 1;
  const res = await withTimeout(
    d.fetch(GROQ_URL, {
      method: "POST",
      headers: { authorization: `Bearer ${d.groqKey}`, "content-type": "application/json" },
      body: JSON.stringify({
        model: MODELS["groq-oss"].id,
        messages,
        // gpt-oss reasons before answering; its (hidden) reasoning shares this cap.
        max_completion_tokens: LIMITS.maxTokens,
        temperature: o.temperature,
        seed: o.seed,
        reasoning_effort: "low",
        include_reasoning: false,
      }),
    }),
    d.timeoutMs ?? 20_000,
  );
  if (!res.ok) throw new Error(`groq-${res.status}`);
  const out = (await res.json()) as { choices?: { message?: { content?: unknown } }[] };
  const text = cleanText(out.choices?.[0]?.message?.content);
  if (!text) throw new Error("empty");
  return { text, provider: "groq", model: "groq-oss" };
}

/**
 * Provider chain: Workers AI (the requested model) → Groq gpt-oss-20b → throw (the client then
 * shows a recorded fixture). Asking for "groq-oss" directly goes to Groq only.
 */
export async function generate(d: Deps, model: ModelId, messages: Msg[], o: GenOpts, u: Usage, allowGroq = true, fallback = true): Promise<Gen> {
  if (MODELS[model].provider === "groq") return runGroq(d, messages, o, u);
  try {
    return await runWorkersAi(d, model, messages, o, u);
  } catch (e) {
    if (!fallback || !allowGroq || !d.groqKey) throw e;
    return runGroq(d, messages, o, u);
  }
}

/** Llama Guard 3: true when the conversation is safe. Fails closed (errors propagate). */
export async function moderate(d: Deps, user: string, assistant: string | undefined, u: Usage): Promise<boolean> {
  const messages: Msg[] = [{ role: "user", content: user }];
  if (assistant !== undefined) messages.push({ role: "assistant", content: assistant });
  const out = await withTimeout(d.ai.run(GUARD_MODEL, { messages }), d.timeoutMs ?? 20_000);
  u.neurons += neuronsOf(out);
  return guardSafe((out as { response?: unknown })?.response);
}

const REFUSAL: Record<string, string> = {
  input: "Let's keep our questions about this lesson. Try asking about the picture above!",
  output: "Hmm, I'd better not answer that one. Let's get back to the lesson: try one of the buttons!",
};

/** Stable, privacy-safe cache key for canned requests (free text is never cached). */
async function cacheKey(path: string, r: unknown) {
  return new Request(`https://llm-cache.mathmotion.internal${path}/${await sha(JSON.stringify(r))}`);
}
const cacheShape = (r: LlmRequest | CompareRequest) => ({ ...r, lesson: r.lesson?.id });

async function readBody(req: Request, max: number): Promise<unknown> {
  const text = await req.text();
  if (text.length > max) throw new Error("too-big");
  return JSON.parse(text);
}

type Gate = { ok: true; ipHash: string; groq: boolean } | { ok: false; res: Response };
/** Session cookie → burst rate limit → daily per-IP and global budget. */
async function gate(req: Request, d: Deps, now: number): Promise<Gate> {
  if (!(await verifySession(d.sessionSecret, req.headers.get("cookie"), now))) return { ok: false, res: fail("challenge", 401) };
  const ipHash = await hashIp(d.sessionSecret, req.headers.get("cf-connecting-ip") ?? "local", now);
  if (d.limiter && !(await d.limiter.limit({ key: ipHash })).success) return { ok: false, res: fail("rate-limited", 429) };
  const b = await d.budget.check(ipHash).catch(() => ({ ok: false, reason: "budget" }) as { ok: boolean; reason?: string; groq?: boolean });
  if (!b.ok) return { ok: false, res: fail(b.reason ?? "budget", b.reason === "ip-daily" ? 429 : 503) };
  return { ok: true, ipHash, groq: b.groq !== false };
}

async function handleLlm(r: LlmRequest, d: Deps, g: { groq: boolean }, u: Usage): Promise<LlmResult> {
  const messages = r.kind === "ask" ? buildAskMessages(r) : buildKitMessages(r);
  const asked = messages[messages.length - 1].content;
  if (r.userText && !(await moderate(d, asked, undefined, u))) return { text: REFUSAL.input, model: r.model, provider: "workers-ai" };
  const o: GenOpts =
    r.kind === "ask" ? { maxTokens: LIMITS.maxTokens, temperature: 0.6, seed: 0, topK: 0 } : { maxTokens: r.maxTokens, temperature: r.temperature, seed: r.seed, topK: r.topK };
  const out = await generate(d, r.model, messages, o, u, g.groq);
  if (!(await moderate(d, asked, out.text, u))) return { text: REFUSAL.output, model: out.model, provider: out.provider };
  return {
    ...out,
    ...(r.kind === "ask" ? { sources: [{ title: r.lesson.title, href: r.lesson.href }] } : {}),
  };
}

async function handleCompare(r: CompareRequest, d: Deps, g: { groq: boolean }, u: Usage) {
  const messages = buildKitMessages(r);
  const asked = kitText(r);
  if (r.userText && !(await moderate(d, asked, undefined, u))) return { results: [], error: "unsafe-input" };
  const o: GenOpts = { maxTokens: r.maxTokens, temperature: r.temperature, seed: r.seed, topK: r.topK };
  const settled = await Promise.allSettled(
    r.models.map(async (m) => {
      const out = await generate(d, m, messages, o, u, g.groq, false);
      if (!(await moderate(d, asked, out.text, u))) return { text: REFUSAL.output, model: m, provider: out.provider };
      return out;
    }),
  );
  return {
    results: settled.map((s, i) => (s.status === "fulfilled" ? s.value : { model: r.models[i], error: "unavailable" })),
  };
}

/** Entry point for every /api/* request. */
export async function handleApi(req: Request, d: Deps): Promise<Response> {
  const url = new URL(req.url);
  const now = (d.now ?? Date.now)();
  const path = url.pathname.replace(/\/+$/, "");

  if (path === "/api/status") return json({ enabled: d.enabled, models: Object.keys(MODELS) });
  if (req.method !== "POST") return fail("method", 405);
  const origin = req.headers.get("origin");
  if (origin && new URL(origin).host !== url.host) return fail("origin", 403);

  let body: unknown;
  try {
    body = await readBody(req, LIMITS.body);
  } catch {
    return fail("bad-body", 400);
  }

  if (path === "/api/session") {
    const token = (body as { token?: unknown })?.token;
    if (typeof token !== "string" || token.length > 2048) return fail("bad-token", 400);
    const form = { secret: d.turnstileSecret, response: token, remoteip: req.headers.get("cf-connecting-ip") ?? undefined };
    let ok = false;
    try {
      const v = await d.fetch("https://challenges.cloudflare.com/turnstile/v0/siteverify", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(form),
      });
      ok = !!((await v.json()) as { success?: boolean }).success;
    } catch {
      ok = false;
    }
    if (!ok) return fail("turnstile", 403);
    const exp = now + SESSION_MS;
    const secure = url.protocol === "https:" ? " Secure;" : "";
    return json({ ok: true, expires: exp }, 200, {
      "set-cookie": `${COOKIE}=${await signSession(d.sessionSecret, exp)}; Path=/api; HttpOnly;${secure} SameSite=Strict; Max-Age=${SESSION_MS / 1000}`,
    });
  }

  if (path !== "/api/llm" && path !== "/api/compare" && path !== "/api/embed") return fail("not-found", 404);
  if (!d.enabled) return fail("disabled", 503);

  const v = path === "/api/llm" ? validateLlm(body, d.lookup) : path === "/api/compare" ? validateCompare(body, d.lookup) : validateEmbed(body, d.lookup);
  if (!v.ok) return fail(v.error, 400);

  // Canned requests are answered from the Cache API before any challenge or budget is spent.
  const canned = path !== "/api/embed" && !(v.req as LlmRequest).userText;
  const key = canned && d.cache ? await cacheKey(path, cacheShape(v.req as LlmRequest)) : undefined;
  if (key) {
    const hit = await d.cache!.match(key).catch(() => undefined);
    if (hit) {
      const data = (await hit.json()) as Record<string, unknown>;
      return json({ ...data, cached: true });
    }
  }

  const g = await gate(req, d, now);
  if (!g.ok) return g.res;

  const u: Usage = { neurons: 0, groq: 0 };
  try {
    let data: unknown;
    if (path === "/api/embed") {
      const texts = (v.req as { texts: string[] }).texts;
      const out = (await withTimeout(d.ai.run(EMBED_MODEL, { text: texts }), d.timeoutMs ?? 20_000)) as { data?: number[][]; shape?: number[] };
      u.neurons += Number((out as { meta?: { neurons?: number } })?.meta?.neurons ?? neuronsOf(out)) || 0;
      if (!Array.isArray(out?.data)) throw new Error("embed");
      data = { model: "bge-m3", dim: out.data[0]?.length ?? 0, vectors: out.data.map((row) => row.map((x) => Math.round(x * 1e5) / 1e5)) };
    } else if (path === "/api/compare") {
      data = await handleCompare(v.req as CompareRequest, d, g, u);
    } else {
      data = await handleLlm(v.req as LlmRequest, d, g, u);
    }
    if (key && !(data as { error?: string }).error) {
      const store = d.cache!.put(key, new Response(JSON.stringify(data), { headers: { "content-type": "application/json", "cache-control": `max-age=${CACHE_TTL}` } })).catch(() => {});
      if (d.waitUntil) d.waitUntil(store);
      else await store;
    }
    return json(data);
  } catch (e) {
    console.log(JSON.stringify({ llm: "error", path, kind: e instanceof Error ? e.message.slice(0, 40) : "unknown" }));
    return fail("unavailable", 502);
  } finally {
    if (u.neurons || u.groq) {
      const p = d.budget.add(u.neurons, u.groq).catch(() => {});
      if (d.waitUntil) d.waitUntil(p);
      else await p;
    }
  }
}

