#!/usr/bin/env node
// Records real model outputs (with top log-probs) for the canned LLM prompts into
// public/ml/fixtures/{kit,askdot}.json. Lessons show these as "recorded" whenever the live API
// is off, offline or failing. Uses exactly the prompts the Worker builds (lib/llm/shared.ts).
//
//   node scripts/ml/record-fixtures.mjs                 # Workers AI via the Cloudflare REST API
//   node scripts/ml/record-fixtures.mjs --only kit      # just the LiveLLM kit prompts
//   node scripts/ml/record-fixtures.mjs --worker http://localhost:8787   # also groq-oss, through a running Worker
//
// Auth: CLOUDFLARE_API_TOKEN (Workers AI: Read/Run) or the wrangler OAuth login (`wrangler auth token`).
// groq-oss rows need GROQ_API_KEY in the environment or --worker (whose secrets hold the key).
// Every output goes through Llama Guard; unsafe ones are skipped. Existing entries are kept
// unless --fresh. Cost: roughly 1.5k neurons for the full starter set.
import fs from "node:fs";
import path from "node:path";
import { execSync } from "node:child_process";
import {
  ASK_PROMPTS, GROQ_URL, GUARD_MODEL, KIT_PROMPTS, LIMITS, MODELS,
  askKey, buildAskMessages, buildKitMessages, guardSafe, kitKey, kitText, lessonLookup, parseLogprobs,
} from "../../lib/llm/shared.ts";

const root = path.resolve(import.meta.dirname, "../..");
const args = process.argv.slice(2);
const flag = (n) => args.includes(`--${n}`);
const opt = (n) => (args.includes(`--${n}`) ? args[args.indexOf(`--${n}`) + 1] : undefined);
const ACCOUNT = process.env.CLOUDFLARE_ACCOUNT_ID ?? "7f8050dd377f1393949290ff569b6569";
const only = opt("only");
const worker = opt("worker");

// Starter set. Kit: every canned prompt; log-probs recorded at T = 1 (the bars re-weight from there).
const KIT_RUNS = [
  { model: "gemma", temperature: 1 },
  { model: "gemma", temperature: 0 },
  { model: "nemotron", temperature: 1 },
  { model: "groq-oss", temperature: 1 },
];
const ASK_LESSONS = ["sampling-decoding", "perceptron", "k-means", "intelligent-agents", "euler-formula"];
const ASK_CHIPS = ["simple", "analogy", "why", "quiz"];
const ASK_AGES = ["kid", "teen"];
const TOP_TOKENS = 40; // keep alternatives for the first 40 tokens only (file size)

function token() {
  if (process.env.CLOUDFLARE_API_TOKEN) return process.env.CLOUDFLARE_API_TOKEN;
  const out = execSync("npx wrangler auth token --json", { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] });
  return JSON.parse(out.slice(out.indexOf("{"))).token;
}
const TOKEN = worker ? null : token();

async function cf(model, input) {
  const r = await fetch(`https://api.cloudflare.com/client/v4/accounts/${ACCOUNT}/ai/run/${model}`, {
    method: "POST",
    headers: { authorization: `Bearer ${TOKEN}`, "content-type": "application/json" },
    body: JSON.stringify(input),
  });
  const j = await r.json();
  if (!j.success) throw new Error(`${model}: ${JSON.stringify(j.errors).slice(0, 200)}`);
  return j.result;
}

let cookie = "";
async function viaWorker(p, body) {
  if (!cookie) {
    // Works with Cloudflare's test secret (1x0000…AA) in .dev.vars, which accepts the dummy token.
    const s = await fetch(`${worker}/api/session`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ token: "XXXX.DUMMY.TOKEN.XXXX" }) });
    cookie = (s.headers.get("set-cookie") ?? "").split(";")[0];
    if (!cookie) throw new Error("worker session failed (is TURNSTILE_SECRET the test secret?)");
  }
  const r = await fetch(`${worker}${p}`, { method: "POST", headers: { "content-type": "application/json", cookie }, body: JSON.stringify(body) });
  const j = await r.json();
  if (!r.ok || j.error) throw new Error(`${p}: ${r.status} ${j.error}`);
  return j;
}

const clean = (s) => String(s ?? "").replace(/<think>[\s\S]*?<\/think>/g, "").replace(/<\|?[\w|/-]+\|?>/g, "").trim();
const trimTokens = (tokens) => tokens?.map((t, i) => (i < TOP_TOKENS ? t : { ...t, top: [] }));

async function generate(model, messages, o) {
  const spec = MODELS[model];
  if (spec.provider === "groq") {
    const key = process.env.GROQ_API_KEY;
    if (!key) throw new Error("no GROQ_API_KEY (use --worker)");
    const r = await fetch(GROQ_URL, {
      method: "POST",
      headers: { authorization: `Bearer ${key}`, "content-type": "application/json" },
      body: JSON.stringify({ model: spec.id, messages, max_completion_tokens: LIMITS.maxTokens, temperature: o.temperature, seed: 0, reasoning_effort: "low", include_reasoning: false }),
    });
    const j = await r.json();
    return { text: clean(j.choices?.[0]?.message?.content), model, provider: "groq" };
  }
  const out = await cf(spec.id, {
    messages,
    max_tokens: o.maxTokens,
    temperature: o.temperature,
    seed: 0,
    ...(o.topK ? { logprobs: true, top_logprobs: o.topK } : {}),
    chat_template_kwargs: { enable_thinking: false },
  });
  const c = out.choices?.[0];
  const tokens = o.topK ? parseLogprobs(c?.logprobs?.content, o.topK) : [];
  return { text: clean(c?.message?.content ?? out.response), model, provider: "workers-ai", ...(tokens.length ? { tokens: trimTokens(tokens), lpTemp: o.temperature } : {}) };
}

async function safe(user, assistant) {
  if (worker) return true; // the Worker already moderated it
  const out = await cf(GUARD_MODEL, { messages: [{ role: "user", content: user }, { role: "assistant", content: assistant }] });
  return guardSafe(out.response);
}

const file = (n) => path.join(root, "public/ml/fixtures", `${n}.json`);
const load = (n) => (!flag("fresh") && fs.existsSync(file(n)) ? JSON.parse(fs.readFileSync(file(n), "utf8")) : null);
const save = (n, data) => {
  fs.mkdirSync(path.dirname(file(n)), { recursive: true });
  fs.writeFileSync(file(n), JSON.stringify(data) + "\n");
  console.log(`✓ ${path.relative(root, file(n))} (${(fs.statSync(file(n)).size / 1024).toFixed(1)} KB, ${Object.keys(data.kit ?? data.ask).length} entries)`);
};
const today = new Date().toISOString().slice(0, 10);

if (!only || only === "kit") {
  const fx = load("kit") ?? { recordedAt: today, kit: {} };
  for (const id of Object.keys(KIT_PROMPTS))
    for (const run of KIT_RUNS) {
      const k = kitKey(id, run.model, run.temperature, 0);
      if (fx.kit[k]) continue;
      if (MODELS[run.model].provider === "groq" && !worker && !process.env.GROQ_API_KEY) continue;
      try {
        const o = { maxTokens: KIT_PROMPTS[id].maxTokens, temperature: run.temperature, topK: MODELS[run.model].logprobs ? LIMITS.topK : 0 };
        const res = worker
          ? await viaWorker("/api/llm", { kind: "kit", promptId: id, model: run.model, temperature: run.temperature, seed: 0, topK: o.topK })
          : await generate(run.model, buildKitMessages({ promptId: id }), o);
        delete res.cached;
        if (res.tokens) res.tokens = trimTokens(res.tokens);
        if (!res.text || !(await safe(kitText({ promptId: id }), res.text))) throw new Error("empty or unsafe");
        fx.kit[k] = res;
        console.log(`  kit ${k}: ${JSON.stringify(res.text.slice(0, 60))}`);
      } catch (e) {
        console.warn(`  ✗ kit ${k}: ${e.message}`);
      }
    }
  fx.recordedAt = today;
  save("kit", fx);
}

if (!only || only === "askdot") {
  const lookup = lessonLookup(JSON.parse(fs.readFileSync(path.join(root, "content/curriculum.json"), "utf8")));
  const fx = load("askdot") ?? { recordedAt: today, ask: {} };
  for (const lessonId of ASK_LESSONS)
    for (const promptId of ASK_CHIPS)
      for (const age of ASK_AGES) {
        const k = askKey(lessonId, promptId, age);
        if (fx.ask[k]) continue;
        const lesson = lookup(lessonId);
        if (!lesson || !(promptId in ASK_PROMPTS)) throw new Error(`bad starter entry ${k}`);
        try {
          const messages = buildAskMessages({ kind: "ask", lesson, promptId, age, model: "gemma" });
          const res = worker
            ? await viaWorker("/api/llm", { kind: "ask", lessonId, promptId, age })
            : await generate("gemma", messages, { maxTokens: LIMITS.maxTokens, temperature: 0.6, topK: 0 });
          delete res.cached;
          delete res.sources;
          if (!res.text || !(await safe(messages[1].content, res.text))) throw new Error("empty or unsafe");
          fx.ask[k] = res;
          console.log(`  ask ${k}: ${JSON.stringify(res.text.slice(0, 60))}…`);
        } catch (e) {
          console.warn(`  ✗ ask ${k}: ${e.message}`);
        }
      }
  fx.recordedAt = today;
  save("askdot", fx);
}
