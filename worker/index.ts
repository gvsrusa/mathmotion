// MathMotion Worker: serves the static export (./out) and, only for /api/* (assets.run_worker_first),
// the free-LLM endpoints in lib/llm/server.ts. Everything else never reaches this script.
// Types are declared locally (no @cloudflare/workers-types) so the root tsconfig can check this file.
import curriculum from "../content/curriculum.json";
import { handleApi, type AiLike, type BudgetLike } from "../lib/llm/server";
import { lessonLookup } from "../lib/llm/shared";

type DOStub = { fetch(url: string, init?: RequestInit): Promise<Response> };
type DONamespace = { idFromName(name: string): unknown; get(id: unknown): DOStub };
type DOStorage = {
  get<T>(key: string): Promise<T | undefined>;
  put(key: string, value: unknown): Promise<void>;
  getAlarm(): Promise<number | null>;
  setAlarm(t: number): Promise<void>;
  deleteAll(): Promise<void>;
};
type Ctx = { waitUntil(p: Promise<unknown>): void };

export interface Env {
  ASSETS: { fetch(req: Request): Promise<Response> };
  AI: AiLike;
  BUDGET: DONamespace;
  LLM_RL?: { limit(o: { key: string }): Promise<{ success: boolean }> };
  TURNSTILE_SECRET?: string;
  SESSION_SECRET?: string;
  GROQ_API_KEY?: string;
  /** Kill switch: "1" serves live answers, anything else → 503 (clients fall back to fixtures). */
  LLM_ENABLED?: string;
  LLM_DAILY_NEURONS?: string;
  LLM_DAILY_PER_IP?: string;
  LLM_DAILY_GROQ?: string;
  LLM_DEV_NO_BUDGET?: string;
}

const lookup = lessonLookup(curriculum);
const day = (now: number) => new Date(now).toISOString().slice(0, 10);

/** Budget client: one Durable Object per UTC day holds the totals and that day's IP hashes. */
function budgetFor(env: Env, now: number): BudgetLike {
  // Only for `wrangler dev --remote` smoke tests (which cannot run Durable Objects): no budget at all.
  if (!env.BUDGET && env.LLM_DEV_NO_BUDGET === "1") return { check: async () => ({ ok: true }), add: async () => {} };
  const stub = env.BUDGET.get(env.BUDGET.idFromName(day(now)));
  const limits = {
    neurons: Number(env.LLM_DAILY_NEURONS ?? 8000),
    perIp: Number(env.LLM_DAILY_PER_IP ?? 60),
    groq: Number(env.LLM_DAILY_GROQ ?? 800),
  };
  const call = async (path: string, body: unknown) => (await stub.fetch(`https://budget${path}`, { method: "POST", body: JSON.stringify(body) })).json();
  return {
    check: (ipHash) => call("/check", { ipHash, ...limits }) as Promise<{ ok: boolean; reason?: string; groq?: boolean }>,
    add: async (neurons, groq) => void (await call("/add", { neurons, groq })),
  };
}

/**
 * Daily budget Durable Object (SQLite-backed). Keys: "neurons", "groq", "ip:<hash>". An alarm at
 * the next UTC midnight deletes everything, so IP hashes never live longer than 24 hours.
 */
export class LlmBudget {
  constructor(private state: { storage: DOStorage }) {}

  async fetch(req: Request): Promise<Response> {
    const s = this.state.storage;
    const path = new URL(req.url).pathname;
    const b = (await req.json()) as { ipHash?: string; neurons: number; perIp?: number; groq: number };
    if (!(await s.getAlarm())) {
      const t = new Date();
      await s.setAlarm(Date.UTC(t.getUTCFullYear(), t.getUTCMonth(), t.getUTCDate() + 1));
    }
    const neurons = (await s.get<number>("neurons")) ?? 0;
    const groq = (await s.get<number>("groq")) ?? 0;
    if (path === "/add") {
      await s.put("neurons", neurons + (Number(b.neurons) || 0));
      await s.put("groq", groq + (Number(b.groq) || 0));
      return Response.json({ ok: true });
    }
    if (neurons >= b.neurons) return Response.json({ ok: false, reason: "budget" });
    const k = `ip:${b.ipHash}`;
    const n = (await s.get<number>(k)) ?? 0;
    if (n >= (b.perIp ?? 60)) return Response.json({ ok: false, reason: "ip-daily" });
    await s.put(k, n + 1);
    return Response.json({ ok: true, groq: groq < b.groq });
  }

  async alarm() {
    await this.state.storage.deleteAll();
  }
}

const worker = {
  async fetch(req: Request, env: Env, ctx: Ctx): Promise<Response> {
    const url = new URL(req.url);
    if (!url.pathname.startsWith("/api/")) return env.ASSETS.fetch(req);
    const now = Date.now();
    const secret = env.SESSION_SECRET || env.TURNSTILE_SECRET;
    if (!secret) return Response.json({ error: "disabled" }, { status: 503 });
    return handleApi(req, {
      ai: env.AI,
      fetch: (input, init) => fetch(input, init),
      lookup,
      budget: budgetFor(env, now),
      limiter: env.LLM_RL,
      cache: (globalThis as unknown as { caches?: { default?: import("../lib/llm/server").CacheLike } }).caches?.default,
      groqKey: env.GROQ_API_KEY,
      turnstileSecret: env.TURNSTILE_SECRET ?? "",
      sessionSecret: secret,
      enabled: env.LLM_ENABLED === "1",
      waitUntil: (p) => ctx.waitUntil(p),
      now: () => now,
    });
  },
};

export default worker;
