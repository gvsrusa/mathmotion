#!/usr/bin/env node
// Records real model outputs (with top log-probs) for the canned LLM prompts into
// public/ml/fixtures/{kit,askdot}.json. Lessons show these as "recorded" whenever the live API
// is off, offline or failing. Uses exactly the prompts the Worker builds (lib/llm/shared.ts).
//
//   node scripts/ml/record-fixtures.mjs                 # Workers AI via the Cloudflare REST API
//   node scripts/ml/record-fixtures.mjs --only kit      # just the LiveLLM kit prompts
//   node scripts/ml/record-fixtures.mjs --worker http://localhost:8787   # also groq-oss, through a running Worker
//   node scripts/ml/record-fixtures.mjs --only rag      # bge-m3 vectors of the Gridville notes + grounded answers (rag.json)
//   node scripts/ml/record-fixtures.mjs --only cot      # direct vs chain-of-thought samples on 3 model sizes (cot.json)
//   node scripts/ml/record-fixtures.mjs --only agent    # ReAct traces in the Gridville toy world (agent.json)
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
import { AGENT_SCENARIOS, AGENT_TASKS, CHUNKS, FACTS, RAG_QUESTIONS, agentPrompt, ragPrompt } from "../../lib/ml/gridville.ts";
import { COT_MODELS, COT_SAMPLES, COT_TEMPERATURE, PUZZLES, cotPrompt, directPrompt } from "../../lib/ml/cotPuzzles.ts";
import { encodeInt8, hashText, parseAction, parseAnswer, rankBySimilarity, runTool } from "../../lib/ml/llmapps.ts";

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
const ASK_LESSONS = ["sampling-decoding", "perceptron", "k-means", "intelligent-agents", "euler-formula", "prompting-icl", "chain-of-thought-reasoning", "rag", "vector-search", "agents-tools"];
// Few-shot card prompts only need the T = 1 log-probs (greedy is their argmax), so skip the T = 0 run.
const SKIP_GREEDY = /^(icl|mood|flip)-/;
const ASK_CHIPS = ["simple", "analogy", "why", "quiz"];
const ASK_AGES = ["kid", "teen"];
const TOP_TOKENS = 40; // keep alternatives for the first 40 tokens only (file size)

function token() {
  if (process.env.CLOUDFLARE_API_TOKEN) return process.env.CLOUDFLARE_API_TOKEN;
  const out = execSync("npx wrangler auth token --json", { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] });
  return JSON.parse(out.slice(out.indexOf("{"))).token;
}
const TOKEN = worker ? null : token();

async function cf(model, input, tries = 3) {
  let r;
  try {
    r = await fetch(`https://api.cloudflare.com/client/v4/accounts/${ACCOUNT}/ai/run/${model}`, {
      method: "POST",
      headers: { authorization: `Bearer ${TOKEN}`, "content-type": "application/json" },
      body: JSON.stringify(input),
    });
  } catch (e) {
    if (tries > 1) return cf(model, input, tries - 1); // network hiccup: retry
    throw e;
  }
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
      if (run.temperature === 0 && SKIP_GREEDY.test(id)) continue;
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

// ---------------------------------------------------------------------------------------------
// L14 llm-apps (package g-llm3). Text-only recordings; Llama Guard checks each batch of outputs.
const kitSystem = buildKitMessages({ userText: "x" })[0];
const chat = async (model, user, o) => {
  const out = await cf(model, {
    messages: [kitSystem, { role: "user", content: user }],
    max_tokens: o.maxTokens,
    temperature: o.temperature,
    seed: (o.seed ?? 0) + 1, // Llama models need seed >= 1
    ...(model.includes("gemma") || model.includes("nemotron") ? { chat_template_kwargs: { enable_thinking: false } } : {}),
  });
  const c = out.choices?.[0];
  return { text: clean(c?.message?.content ?? out.response), n: out.usage?.completion_tokens ?? 0 };
};
// One Llama Guard call per batch; if the batch is flagged, every text is checked on its own.
const guardBatch = async (user, texts) => {
  if (await safe(user.slice(0, 2000), texts.join("\n---\n").slice(0, 6000))) return true;
  for (const t of texts) if (!(await safe(user.slice(0, 2000), t))) return console.warn(`    unsafe: ${JSON.stringify(t.slice(0, 120))}`), false;
  return true;
};

// RAG answers from a big and a tiny model (the tiny one shows what weak grounding looks like).
const RAG_MODELS = [["gemma", MODELS.gemma.id], ["llama-1b", "@cf/meta/llama-3.2-1b-instruct"]];
if (only === "rag") {
  const fx = load("rag") ?? { recordedAt: today, model: "bge-m3", chunks: {}, questions: {}, answers: {} };
  const need = CHUNKS.filter((c) => fx.chunks[c.id]?.h !== hashText(c.text));
  for (let i = 0; i < need.length; i += LIMITS.embedBatch) {
    const batch = need.slice(i, i + LIMITS.embedBatch);
    const out = await cf("@cf/baai/bge-m3", { text: batch.map((c) => c.text) });
    batch.forEach((c, j) => (fx.chunks[c.id] = { h: hashText(c.text), v: encodeInt8(out.data[j]) }));
    console.log(`  embedded ${batch.length} notes (${out.data[0].length} dims)`);
  }
  const qs = RAG_QUESTIONS.filter((q) => fx.questions[q.id]?.h !== hashText(q.text));
  if (qs.length) {
    const out = await cf("@cf/baai/bge-m3", { text: qs.map((q) => q.text) });
    qs.forEach((q, j) => (fx.questions[q.id] = { h: hashText(q.text), v: encodeInt8(out.data[j]) }));
  }
  // retrieval with the stored (int8) vectors, exactly as the browser will do it
  const { decodeInt8 } = await import("../../lib/ml/llmapps.ts");
  const vecs = CHUNKS.map((c) => decodeInt8(fx.chunks[c.id].v));
  for (const q of RAG_QUESTIONS) {
    const qv = decodeInt8(fx.questions[q.id].v);
    const settings = { k0: [], k1: rankBySimilarity(qv, vecs).slice(0, 1), k3: rankBySimilarity(qv, vecs).slice(0, 3), miss3: rankBySimilarity(qv, vecs, q.answer).slice(0, 3) };
    settings.miss3loose = settings.miss3;
    for (const [mid, model] of RAG_MODELS) {
      const made = [];
      for (const [s, hits] of Object.entries(settings)) {
        const key = `${mid}|${q.id}|${s}`;
        const notes = hits.map((h) => CHUNKS[h.i].text);
        const prompt = ragPrompt(notes, q.text, !s.endsWith("loose"));
        if (fx.answers[key]?.h === hashText(prompt)) continue;
        const r = await chat(model, prompt, { maxTokens: 80, temperature: 0 });
        fx.answers[key] = { h: hashText(prompt), notes: hits.map((h) => h.i), text: r.text };
        made.push(r.text);
        console.log(`  rag ${key} [${hits.map((h) => h.i)}]: ${JSON.stringify(r.text.slice(0, 80))}`);
      }
      if (made.length && !(await guardBatch(q.text, made))) {
        console.warn(`  ✗ rag ${mid}/${q.id}: unsafe, dropped`);
        for (const s of Object.keys(settings)) delete fx.answers[`${mid}|${q.id}|${s}`];
      }
    }
  }
  fx.recordedAt = today;
  const out = path.join(root, "public/ml/fixtures/rag.json");
  fs.writeFileSync(out, JSON.stringify(fx) + "\n");
  console.log(`✓ public/ml/fixtures/rag.json (${(fs.statSync(out).size / 1024).toFixed(1)} KB)`);
}

if (only === "cot") {
  const fx = load("cot") ?? { recordedAt: today, temperature: COT_TEMPERATURE, samples: COT_SAMPLES, runs: {} };
  for (const m of COT_MODELS) {
    fx.runs[m.id] ??= {};
    for (const p of PUZZLES) {
      const h = hashText(p.q);
      if (fx.runs[m.id][p.id]?.h === h) continue;
      const keep = (r) => ({ a: parseAnswer(r.text), n: r.n, ...(p.featured ? { t: r.text } : {}) });
      const seeds = Array.from({ length: COT_SAMPLES }, (_, s) => s + 1);
      const [d0, c0, d, c] = await Promise.all([
        chat(m.cf, directPrompt(p.q), { maxTokens: 8, temperature: 0 }),
        chat(m.cf, cotPrompt(p.q), { maxTokens: 300, temperature: 0 }),
        Promise.all(seeds.map((seed) => chat(m.cf, directPrompt(p.q), { maxTokens: 8, temperature: COT_TEMPERATURE, seed }))),
        Promise.all(seeds.map((seed) => chat(m.cf, cotPrompt(p.q), { maxTokens: 300, temperature: COT_TEMPERATURE, seed }))),
      ]);
      const all = [d0, c0, ...d, ...c].map((r) => r.text);
      if (!(await guardBatch(cotPrompt(p.q), all))) {
        console.warn(`  ✗ cot ${m.id}/${p.id}: unsafe, skipped`);
        continue;
      }
      fx.runs[m.id][p.id] = { h, d0: keep(d0), c0: keep(c0), d: d.map(keep), c: c.map(keep) };
      fs.writeFileSync(path.join(root, "public/ml/fixtures/cot.json"), JSON.stringify(fx) + "\n"); // resumable
      const ok = (r) => (parseAnswer(r.text) === p.answer ? "✓" : "✗");
      console.log(`  cot ${m.id}/${p.id}: direct ${ok(d0)} ${d.map(ok).join("")} · cot ${ok(c0)} ${c.map(ok).join("")}`);
    }
  }
  fx.recordedAt = today;
  const out = path.join(root, "public/ml/fixtures/cot.json");
  fs.writeFileSync(out, JSON.stringify(fx) + "\n");
  console.log(`✓ public/ml/fixtures/cot.json (${(fs.statSync(out).size / 1024).toFixed(1)} KB)`);
}

if (only === "agent") {
  const fx = load("agent") ?? { recordedAt: today, model: "gemma", traces: {} };
  const MAX = 12;
  for (const task of AGENT_TASKS)
    for (const sc of AGENT_SCENARIOS) {
      const key = `${task.id}|${sc.id}`;
      const h = hashText(agentPrompt(task.goal) + JSON.stringify(FACTS));
      if (fx.traces[key]?.h === h) continue;
      const messages = [{ role: "system", content: agentPrompt(task.goal) }, { role: "user", content: "Begin." }];
      const steps = [];
      for (let i = 0; i < MAX; i++) {
        // Gemma sometimes opens a hidden "thought" channel and returns only that word; resample then.
        let text = "";
        for (let attempt = 0; attempt < 4; attempt++) {
          const out = await cf(MODELS.gemma.id, { messages, max_tokens: 120, temperature: attempt ? 0.5 : 0, seed: attempt, chat_template_kwargs: { enable_thinking: false } });
          text = clean(out.choices?.[0]?.message?.content ?? out.response);
          if (parseAction(text).kind !== "none") break;
        }
        // keep the step up to its first Action line (the model may try to write the Observation itself)
        const a = parseAction(text);
        const cut = text.search(/\n\s*observation\s*:/i);
        if (cut > 0) text = text.slice(0, cut).trim();
        if (a.kind === "tool") {
          const m = text.match(/action\s*:\s*(lookup|calculator)\s*\[[^\]\n]*\]/i);
          if (m) text = text.slice(0, (m.index ?? 0) + m[0].length);
          const obs = runTool(a, FACTS, sc.id);
          steps.push({ text, obs: obs.text });
          messages.push({ role: "assistant", content: text }, { role: "user", content: `Observation: ${obs.text}` });
        } else if (/^(thought\s*)*$/i.test(text)) {
          continue; // an empty "thought" glitch is not a step: ask again
        } else {
          steps.push({ text });
          if (a.kind === "final") break;
          messages.push({ role: "assistant", content: text }, { role: "user", content: "Write the next Thought and Action, or the Final Answer." });
        }
      }
      const all = steps.map((s) => s.text + (s.obs ? `\nObservation: ${s.obs}` : ""));
      if (!(await guardBatch(task.goal, all))) {
        console.warn(`  ✗ agent ${key}: unsafe, skipped`);
        continue;
      }
      fx.traces[key] = { h, steps };
      console.log(`  agent ${key}: ${steps.length} steps\n    ${all.join("\n    ").replace(/\n(?!    )/g, "\n    ")}`);
    }
  fx.recordedAt = today;
  const out = path.join(root, "public/ml/fixtures/agent.json");
  fs.writeFileSync(out, JSON.stringify(fx) + "\n");
  console.log(`✓ public/ml/fixtures/agent.json (${(fs.statSync(out).size / 1024).toFixed(1)} KB)`);
}
