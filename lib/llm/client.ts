// Browser side of the free-LLM feature: calls /api/* on the same origin with a timeout, solves a
// Turnstile challenge only when the Worker asks for one (script loaded lazily), and falls back to
// recorded fixtures (public/ml/fixtures/*.json) whenever the API is off, absent or failing, so the
// static site and the offline PWA keep working. Off unless the build sets NEXT_PUBLIC_LLM=1.
import {
  AGE_BANDS,
  askKey,
  kitKey,
  type AgeBand,
  type AskFixtures,
  type KitFixtures,
  type LlmResult,
  type ModelId,
} from "./shared";

/** Build-time feature flag (inlined by Next). Off → only recordings are shown. */
export const llmEnabled = () => process.env.NEXT_PUBLIC_LLM === "1";

export const TURNSTILE_SITEKEY = "0x4AAAAAAFew3SjNHpKhDmu1";
/** Cloudflare's documented always-pass test sitekey (pairs with secret 1x0000…AA in .dev.vars). */
export const TURNSTILE_TEST_SITEKEY = "1x00000000000000000000AA";
export const turnstileSitekey = (host: string) =>
  process.env.NEXT_PUBLIC_TURNSTILE_SITEKEY || (host === "mathmotion.gorantla.dev" ? TURNSTILE_SITEKEY : TURNSTILE_TEST_SITEKEY);

/** What a learner is looking at: a live model answer, a recording of one, or nothing. */
export type Outcome<T> = { source: "live"; data: T } | { source: "recorded"; data: T; reason: string } | { source: "none"; reason: string };
type Live<T> = { ok: true; data: T } | { ok: false; reason: string };

export type ClientOpts = {
  fetchImpl?: typeof fetch;
  timeoutMs?: number;
  /** Where to draw a Turnstile widget if the Worker asks for a challenge. */
  challenge?: () => HTMLElement | null;
  /** Ignore the build flag (tests, the fixture recorder). */
  force?: boolean;
};

/** POST JSON with a timeout. Network errors and timeouts come back as status 0. */
export async function postJson(path: string, body: unknown, o: ClientOpts = {}): Promise<{ status: number; data: Record<string, unknown> }> {
  const ctl = new AbortController();
  const id = setTimeout(() => ctl.abort(), o.timeoutMs ?? 15_000);
  try {
    const res = await (o.fetchImpl ?? fetch)(path, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
      credentials: "same-origin",
      signal: ctl.signal,
    });
    const data = (await res.json().catch(() => ({}))) as Record<string, unknown>;
    return { status: res.status, data };
  } catch {
    return { status: 0, data: { error: "offline" } };
  } finally {
    clearTimeout(id);
  }
}

type TurnstileApi = {
  render(el: HTMLElement, o: Record<string, unknown>): string;
  remove(id: string): void;
};
let turnstileScript: Promise<TurnstileApi> | null = null;
/** Loads challenges.cloudflare.com/turnstile only the first time a challenge is needed. */
function loadTurnstile(): Promise<TurnstileApi> {
  const w = window as unknown as { turnstile?: TurnstileApi };
  if (w.turnstile) return Promise.resolve(w.turnstile);
  turnstileScript ??= new Promise((res, rej) => {
    const s = document.createElement("script");
    s.src = "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit";
    s.async = true;
    s.onload = () => (w.turnstile ? res(w.turnstile) : rej(new Error("turnstile")));
    s.onerror = () => {
      turnstileScript = null;
      rej(new Error("turnstile"));
    };
    document.head.appendChild(s);
  });
  return turnstileScript;
}

async function turnstileToken(el: HTMLElement): Promise<string> {
  const ts = await loadTurnstile();
  return new Promise((res, rej) => {
    const timer = setTimeout(() => rej(new Error("turnstile-timeout")), 60_000);
    const done = (fn: () => void) => {
      clearTimeout(timer);
      fn();
      setTimeout(() => ts.remove(id), 0);
    };
    const id = ts.render(el, {
      sitekey: turnstileSitekey(location.hostname),
      appearance: "interaction-only",
      callback: (token: string) => done(() => res(token)),
      "error-callback": () => done(() => rej(new Error("turnstile"))),
      "timeout-callback": () => done(() => rej(new Error("turnstile-timeout"))),
    });
  });
}

let session: Promise<boolean> | null = null;
/** One Turnstile solve per session cookie (1 h); concurrent callers share it. */
async function ensureSession(o: ClientOpts): Promise<boolean> {
  const el = o.challenge?.();
  if (!el) return false;
  session ??= turnstileToken(el)
    .then((token) => postJson("/api/session", { token }, o))
    .then((r) => r.status === 200)
    .catch(() => false)
    .finally(() => setTimeout(() => (session = null), 0));
  return session;
}

/** Calls the Worker; on a 401 challenge it solves Turnstile once and retries. */
export async function callLive<T>(path: string, body: unknown, o: ClientOpts = {}): Promise<Live<T>> {
  if (!o.force && !llmEnabled()) return { ok: false, reason: "off" };
  let r = await postJson(path, body, o);
  if (r.status === 401 && r.data.error === "challenge") {
    if (!(await ensureSession(o))) return { ok: false, reason: "challenge" };
    r = await postJson(path, body, o);
  }
  if (r.status === 200 && !r.data.error) return { ok: true, data: r.data as T };
  return { ok: false, reason: String(r.data.error ?? `http-${r.status}`) };
}

/** Live first, then a recording; `none` if neither exists. */
export async function withFallback<T>(live: () => Promise<Live<T>>, recorded: () => Promise<T | undefined>): Promise<Outcome<T>> {
  const l = await live();
  if (l.ok) return { source: "live", data: l.data };
  const r = await recorded().catch(() => undefined);
  return r ? { source: "recorded", data: r, reason: l.reason } : { source: "none", reason: l.reason };
}

const fixtureCache = new Map<string, Promise<unknown>>();
/** public/ml/fixtures/<name>.json (memoised; the service worker keeps it for offline use). */
export function loadFixtures<T>(name: "kit" | "askdot", fetchImpl: typeof fetch = fetch): Promise<T | null> {
  if (!fixtureCache.has(name))
    fixtureCache.set(
      name,
      fetchImpl(`/ml/fixtures/${name}.json`)
        .then((r) => (r.ok ? r.json() : null))
        .catch(() => {
          fixtureCache.delete(name);
          return null;
        }),
    );
  return fixtureCache.get(name) as Promise<T | null>;
}

/** Closest recording for a kit prompt: same model and seed at the nearest temperature, then any model. */
export function pickKitFixture(fx: KitFixtures | null, promptId: string, model: ModelId, temperature: number, seed = 0) {
  if (!fx) return undefined;
  const exact = fx.kit[kitKey(promptId, model, temperature, seed)];
  if (exact) return exact;
  const cands = Object.entries(fx.kit)
    .map(([k, v]) => {
      const [p, m, t, s] = k.split("|");
      return { p, m, t: Number(t), s: Number(s), v };
    })
    .filter((c) => c.p === promptId);
  const score = (c: (typeof cands)[number]) => (c.m === model ? 0 : 100) + Math.abs(c.t - temperature) * 10 + (c.s === seed ? 0 : 1);
  return cands.sort((a, b) => score(a) - score(b))[0]?.v;
}

/** Recording for an Ask Dot chip: the same age band first, then the nearest other band. */
export function pickAskFixture(fx: AskFixtures | null, lessonId: string, promptId: string, age: AgeBand) {
  if (!fx) return undefined;
  const order = [age, ...AGE_BANDS.filter((a) => a !== age)];
  for (const a of order) {
    const hit = fx.ask[askKey(lessonId, promptId, a)];
    if (hit) return hit;
  }
  return undefined;
}

export type AskInput = { lessonId: string; promptId?: string; userText?: string; age: AgeBand };
export function askDot(q: AskInput, o: ClientOpts = {}): Promise<Outcome<LlmResult>> {
  return withFallback(
    () => callLive<LlmResult>("/api/llm", { kind: "ask", ...q }, o),
    async () => (q.promptId && !q.userText ? pickAskFixture(await loadFixtures<AskFixtures>("askdot", o.fetchImpl), q.lessonId, q.promptId, q.age) : undefined),
  );
}

export type KitInput = { lessonId?: string; promptId?: string; userText?: string; model: ModelId; temperature: number; seed?: number; topK?: number };
export function kitGenerate(q: KitInput, o: ClientOpts = {}): Promise<Outcome<LlmResult>> {
  return withFallback(
    () => callLive<LlmResult>("/api/llm", { kind: "kit", ...q }, o),
    async () => (q.promptId && !q.userText ? pickKitFixture(await loadFixtures<KitFixtures>("kit", o.fetchImpl), q.promptId, q.model, q.temperature, q.seed) : undefined),
  );
}

export type CompareRow = (LlmResult & { source: "live" | "recorded" }) | { model: ModelId; error: string; source: "none" };
/** Same prompt on every model; columns the Worker could not fill are taken from recordings. */
export async function kitCompare(q: Omit<KitInput, "model"> & { models: ModelId[] }, o: ClientOpts = {}): Promise<CompareRow[]> {
  const live = await callLive<{ results: (LlmResult | { model: ModelId; error: string })[] }>("/api/compare", q, o);
  const fx = q.promptId && !q.userText ? await loadFixtures<KitFixtures>("kit", o.fetchImpl) : null;
  return q.models.map((m) => {
    const row = live.ok ? live.data.results.find((r) => r.model === m) : undefined;
    if (row && !("error" in row)) return { ...row, source: "live" as const };
    const rec = q.promptId ? pickKitFixture(fx, q.promptId, m, q.temperature, q.seed) : undefined;
    return rec && rec.model === m ? { ...rec, source: "recorded" as const } : { model: m, error: live.ok ? "unavailable" : live.reason, source: "none" as const };
  });
}

/** bge-m3 embeddings (live only: there is no meaningful recording of arbitrary text). */
export function embed(lessonId: string, texts: string[], o: ClientOpts = {}) {
  return callLive<{ model: string; dim: number; vectors: number[][] }>("/api/embed", { lessonId, texts }, o);
}

/** "/learn/L14/llms/sampling-decoding/" → "sampling-decoding" (undefined off lesson pages). */
export const lessonIdFromPath = (p: string | null | undefined) => p?.match(/^\/learn\/L\d+\/[^/]+\/([^/]+)\/?$/)?.[1];

/** Lesson depth toggle → Dot's audience. */
export const ageForDepth = (d: string): AgeBand => (d === "rigorous" ? "adult" : d === "student" ? "teen" : "kid");
