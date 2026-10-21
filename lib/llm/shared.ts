// Free LLMs in lessons (docs/AI-PLAN.md "Free LLMs"): everything the Worker, the browser client and
// scripts/ml/record-fixtures.mjs agree on. Pure and import-free on purpose: Node runs this file
// directly (type stripping), so use only erasable TypeScript here (no enums, no imports).

/** Models a lesson may pick. Keys are the public ids the client sends; ids are provider-specific. */
export const MODELS = {
  gemma: { provider: "workers-ai", id: "@cf/google/gemma-4-26b-a4b-it", label: "Google Gemma 4", maker: "Google", logprobs: true },
  nemotron: { provider: "workers-ai", id: "@cf/nvidia/nemotron-3-120b-a12b", label: "NVIDIA Nemotron 3", maker: "NVIDIA", logprobs: true },
  "groq-oss": { provider: "groq", id: "openai/gpt-oss-20b", label: "OpenAI gpt-oss-20b", maker: "OpenAI", logprobs: false },
} as const;
export type ModelId = keyof typeof MODELS;
export const MODEL_IDS = Object.keys(MODELS) as ModelId[];
export const isModelId = (m: unknown): m is ModelId => typeof m === "string" && m in MODELS;

export const GUARD_MODEL = "@cf/meta/llama-guard-3-8b";
export const EMBED_MODEL = "@cf/baai/bge-m3";
export const GROQ_URL = "https://api.groq.com/openai/v1/chat/completions";

export const LIMITS = {
  maxTokens: 300,
  userText: 400,
  topK: 5,
  embedBatch: 16,
  embedText: 1000,
  body: 24_000,
} as const;

/** Who Dot is talking to. Lessons map their depth toggle onto this (intuition → kid, …). */
export type AgeBand = "kid" | "teen" | "adult";
export const AGE_BANDS: AgeBand[] = ["kid", "teen", "adult"];
const AGE_RULES: Record<AgeBand, { who: string; words: number }> = {
  kid: { who: "a curious child about 8 to 11 years old. Use short sentences and everyday words, one friendly picture or analogy, and no formulas beyond simple arithmetic", words: 90 },
  teen: { who: "a student about 12 to 16 years old. Explain in clear steps; simple algebra is fine", words: 120 },
  adult: { who: "an adult or university student. Be precise, name the real terms, and use formulas where they help", words: 160 },
};

/** Lesson facts the server knows (from content/curriculum.json); never taken from the client. */
export type LessonInfo = { id: string; title: string; level: string; levelTitle: string; topic: string; topicTitle: string; visual: string; tags: string[]; href: string };
export type LessonLookup = (id: string) => LessonInfo | undefined;

/** Free text is off for L0–L4 and every kids-tagged lesson: those get preset chips only. */
export const freeTextAllowed = (l: Pick<LessonInfo, "level" | "tags"> | undefined) =>
  !!l && Number(l.level.slice(1)) >= 5 && !l.tags.includes("kids");

/** Ask Dot chips. The server turns an id into the question; the client only shows the label. */
export const ASK_PROMPTS = {
  simple: { label: "Explain it simply", q: "Explain the big idea of this lesson simply." },
  analogy: { label: "Give me an analogy", q: "Give me an everyday analogy for this lesson's idea, then say in one sentence where the analogy breaks." },
  why: { label: "Why does it matter?", q: "Why does this idea matter in real life? Give one concrete example." },
  example: { label: "Show me an example", q: "Walk me through one small worked example of this lesson's idea." },
  quiz: { label: "Quiz me", q: "Ask me one quick question to check I understood. Put the answer at the very end after the word 'Answer:'." },
  stuck: { label: "I'm stuck", q: "I'm stuck on this lesson. What is one small thing I should try or notice first?" },
} as const;
export type AskPromptId = keyof typeof ASK_PROMPTS;
export const ASK_PROMPT_IDS = Object.keys(ASK_PROMPTS) as AskPromptId[];

/**
 * Canned prompts for the LiveLLM kit (sampling, prompting, chain-of-thought, … lessons).
 * `text` is shown to the learner and sent as the text to continue. Add new ones here (and record
 * fixtures with scripts/ml/record-fixtures.mjs); the server refuses any id not in this table.
 */
export const KIT_PROMPTS = {
  cat: { label: "The cat sat on the…", text: "The cat sat on the", maxTokens: 12 },
  robot: { label: "Once upon a time…", text: "Once upon a time, a little robot named Dot", maxTokens: 40 },
  capital: { label: "The capital of France…", text: "The capital of France is", maxTokens: 12 },
  colour: { label: "My favourite colour…", text: "My favourite colour is", maxTokens: 12 },
  sum: { label: "17 + 25 = ?", text: "Q: What is 17 + 25?\nA:", maxTokens: 12 },
  fewshot: { label: "Few-shot: movie mood", text: "great movie → happy\nboring and slow → sad\nI laughed the whole time →", maxTokens: 6 },
  direct: { label: "Sheep (answer only)", text: "A farmer has 3 pens with 4 sheep in each, then buys 5 more sheep. How many sheep now? Answer with just the number.\nAnswer:", maxTokens: 8 },
  cot: { label: "Sheep (step by step)", text: "A farmer has 3 pens with 4 sheep in each, then buys 5 more sheep. How many sheep now? Let's think step by step.\n", maxTokens: 160 },
  // prompting-icl (FewShotShift): the same query "Japan →" after 0–3 example cards of one "game"
  "icl-0": { label: "Japan → (no examples)", text: "Japan →", maxTokens: 4 },
  "icl-cap-1": { label: "1 capital example", text: "France → Paris\nJapan →", maxTokens: 4 },
  "icl-cap-2": { label: "2 capital examples", text: "France → Paris\nKenya → Nairobi\nJapan →", maxTokens: 4 },
  "icl-cap-3": { label: "3 capital examples", text: "France → Paris\nKenya → Nairobi\nPeru → Lima\nJapan →", maxTokens: 4 },
  "icl-lang-1": { label: "1 language example", text: "France → French\nJapan →", maxTokens: 4 },
  "icl-lang-2": { label: "2 language examples", text: "France → French\nBrazil → Portuguese\nJapan →", maxTokens: 4 },
  "icl-lang-3": { label: "3 language examples", text: "France → French\nBrazil → Portuguese\nEgypt → Arabic\nJapan →", maxTokens: 4 },
  "icl-food-1": { label: "1 food example", text: "Italy → pizza\nJapan →", maxTokens: 4 },
  "icl-food-2": { label: "2 food examples", text: "Italy → pizza\nMexico → tacos\nJapan →", maxTokens: 4 },
  "icl-food-3": { label: "3 food examples", text: "Italy → pizza\nMexico → tacos\nIndia → curry\nJapan →", maxTokens: 4 },
  "icl-mix-2": { label: "Mixed: capital + language", text: "France → Paris\nBrazil → Portuguese\nJapan →", maxTokens: 4 },
  "icl-mix-3": { label: "Mixed: capital + language + food", text: "France → Paris\nBrazil → Portuguese\nIndia → curry\nJapan →", maxTokens: 4 },
  // prompting-icl: movie-mood labels, then the same cards with the labels swapped (fewshot = mood-2)
  "mood-0": { label: "Mood (no examples)", text: "I laughed the whole time →", maxTokens: 4 },
  "mood-1": { label: "Mood: 1 example", text: "great movie → happy\nI laughed the whole time →", maxTokens: 4 },
  "mood-3": { label: "Mood: 3 examples", text: "great movie → happy\nboring and slow → sad\nwhat a wonderful day → happy\nI laughed the whole time →", maxTokens: 4 },
  "flip-1": { label: "Flipped: 1 example", text: "great movie → sad\nI laughed the whole time →", maxTokens: 4 },
  "flip-2": { label: "Flipped: 2 examples", text: "great movie → sad\nboring and slow → happy\nI laughed the whole time →", maxTokens: 4 },
  "flip-3": { label: "Flipped: 3 examples", text: "great movie → sad\nboring and slow → happy\nwhat a wonderful day → sad\nI laughed the whole time →", maxTokens: 4 },
  // chain-of-thought-reasoning: one puzzle from lib/ml/cotPuzzles.ts, answered at once vs step by step
  "ages-direct": { label: "Ages (answer only)", text: "Q: Tom is 4 years older than Ana. In 3 years Ana will be 12. How old is Tom now? Answer with just the number.\nA:", maxTokens: 6 },
  "ages-cot": { label: "Ages (step by step)", text: "Q: Tom is 4 years older than Ana. In 3 years Ana will be 12. How old is Tom now? Let's think step by step, and end with \"Answer: \" and the number.\nA:", maxTokens: 220 },
} as const;
export type KitPromptId = keyof typeof KIT_PROMPTS;
export const KIT_PROMPT_IDS = Object.keys(KIT_PROMPTS) as KitPromptId[];

/** Validated request bodies (the only shapes the Worker acts on). */
export type AskRequest = { kind: "ask"; lesson: LessonInfo; promptId?: AskPromptId; userText?: string; age: AgeBand; model: ModelId };
export type KitRequest = { kind: "kit"; lesson?: LessonInfo; promptId?: KitPromptId; userText?: string; model: ModelId; temperature: number; seed: number; topK: number; maxTokens: number };
export type LlmRequest = AskRequest | KitRequest;
export type CompareRequest = Omit<KitRequest, "model"> & { models: ModelId[] };
export type EmbedRequest = { lesson: LessonInfo; texts: string[] };

const str = (v: unknown, max: number) => (typeof v === "string" && v.trim() ? v.trim().slice(0, max) : undefined);
const num = (v: unknown, lo: number, hi: number, dflt: number) => {
  const n = typeof v === "number" && Number.isFinite(v) ? v : dflt;
  return Math.min(hi, Math.max(lo, n));
};
type Ok<T> = { ok: true; req: T } | { ok: false; error: string };

/** Checks and normalises a POST /api/llm body. Unknown ids, models or lessons are refused. */
export function validateLlm(body: unknown, lookup: LessonLookup): Ok<LlmRequest> {
  if (!body || typeof body !== "object") return { ok: false, error: "bad-body" };
  const b = body as Record<string, unknown>;
  const lesson = typeof b.lessonId === "string" ? lookup(b.lessonId) : undefined;
  if (b.lessonId !== undefined && !lesson) return { ok: false, error: "unknown-lesson" };
  const model = b.model === undefined ? "gemma" : b.model;
  if (!isModelId(model)) return { ok: false, error: "unknown-model" };
  const userText = str(b.userText, LIMITS.userText);
  if (userText && !freeTextAllowed(lesson)) return { ok: false, error: "free-text-not-allowed" };

  if (b.kind === "ask") {
    if (!lesson) return { ok: false, error: "unknown-lesson" };
    const age = AGE_BANDS.includes(b.age as AgeBand) ? (b.age as AgeBand) : "kid";
    const promptId = typeof b.promptId === "string" && b.promptId in ASK_PROMPTS ? (b.promptId as AskPromptId) : undefined;
    if (!promptId && !userText) return { ok: false, error: "unknown-prompt" };
    return { ok: true, req: { kind: "ask", lesson, promptId: userText ? undefined : promptId, userText, age, model } };
  }
  if (b.kind === "kit") {
    const promptId = typeof b.promptId === "string" && b.promptId in KIT_PROMPTS ? (b.promptId as KitPromptId) : undefined;
    if (!promptId && !userText) return { ok: false, error: "unknown-prompt" };
    const canned = promptId && !userText ? KIT_PROMPTS[promptId].maxTokens : 60;
    return {
      ok: true,
      req: {
        kind: "kit",
        lesson,
        promptId: userText ? undefined : promptId,
        userText,
        model,
        temperature: Math.round(num(b.temperature, 0, 2, 0.7) * 10) / 10,
        seed: Math.round(num(b.seed, 0, 4, 0)),
        topK: Math.round(num(b.topK, 0, LIMITS.topK, LIMITS.topK)),
        maxTokens: Math.round(num(b.maxTokens, 1, Math.min(LIMITS.maxTokens, Math.max(canned, 60)), canned)),
      },
    };
  }
  return { ok: false, error: "bad-kind" };
}

/** POST /api/compare: one kit prompt across several models (default all three). */
export function validateCompare(body: unknown, lookup: LessonLookup): Ok<CompareRequest> {
  const b = (body && typeof body === "object" ? body : {}) as Record<string, unknown>;
  const v = validateLlm({ ...b, kind: "kit", model: "gemma" }, lookup);
  if (!v.ok) return v;
  const models = Array.isArray(b.models) ? [...new Set(b.models)].filter(isModelId) : MODEL_IDS;
  if (!models.length) return { ok: false, error: "unknown-model" };
  const { model: _m, ...rest } = v.req as KitRequest;
  void _m;
  return { ok: true, req: { ...rest, models } };
}

/** POST /api/embed: up to 16 short texts, only on lessons that allow free text. */
export function validateEmbed(body: unknown, lookup: LessonLookup): Ok<EmbedRequest> {
  const b = (body && typeof body === "object" ? body : {}) as Record<string, unknown>;
  const lesson = typeof b.lessonId === "string" ? lookup(b.lessonId) : undefined;
  if (!lesson) return { ok: false, error: "unknown-lesson" };
  if (!freeTextAllowed(lesson)) return { ok: false, error: "free-text-not-allowed" };
  if (!Array.isArray(b.texts) || !b.texts.length || b.texts.length > LIMITS.embedBatch) return { ok: false, error: "bad-texts" };
  const texts = b.texts.map((t) => str(t, LIMITS.embedText));
  if (texts.some((t) => !t)) return { ok: false, error: "bad-texts" };
  return { ok: true, req: { lesson, texts: (texts as string[]).map(stripPII) } };
}

/**
 * Removes personal details before anything leaves for a model: emails, URLs, phone and card
 * numbers, IP addresses, @handles, street addresses and "my name is …" phrases.
 */
export function stripPII(s: string): string {
  return s
    .replace(/[\w.+-]+@[\w-]+(\.[\w-]+)+/g, "[email]")
    .replace(/\bhttps?:\/\/\S+|\bwww\.\S+/gi, "[link]")
    .replace(/\b\d{1,3}(\.\d{1,3}){3}\b/g, "[ip]")
    .replace(/\b(?:\d[ -]?){13,19}\b/g, "[number]")
    .replace(/(\+?\d{1,3}[ .-]?)?\(?\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}\b/g, "[phone]")
    .replace(/\b\d{3}-\d{2}-\d{4}\b/g, "[number]")
    .replace(/(^|\s)@\w{2,}/g, "$1[handle]")
    .replace(/\b\d{1,5}\s+(\w+\s){0,3}(street|st|road|rd|avenue|ave|lane|ln|drive|dr|close|way|court|ct|boulevard|blvd)\b\.?/gi, "[address]")
    .replace(/\b(my name is|i am called|i'm called|call me)\s+[\p{L}'-]+(\s+[\p{Lu}][\p{L}'-]+)?/giu, "$1 [name]")
    .replace(/\b(i live (in|at|on)|my school is|i go to)\s+[^.,!?\n]+/gi, "$1 [place]");
}

export type Msg = { role: "system" | "user" | "assistant"; content: string };

/** Dot's system prompt, built on the server from lesson facts and an age band. */
export function dotSystemPrompt(l: LessonInfo, age: AgeBand): string {
  const a = AGE_RULES[age];
  return [
    `You are Dot, the friendly orange stick-figure guide of MathMotion, a free website that teaches math and AI with interactive pictures.`,
    `You are helping a learner on the lesson "${l.title}" (topic: ${l.topicTitle}; level ${l.level}: ${l.levelTitle}). The lesson's main interactive picture shows: ${l.visual}.`,
    `You are talking to ${a.who}.`,
    `Rules: stay on this lesson's idea and closely related math or AI. If asked about anything else, kindly steer back to the lesson. Never ask for, guess or repeat personal information. Never pretend to be a human. Do not greet the learner or introduce yourself, and do not use emoji or links. Be warm, concrete and honest; if you are not sure, say so.`,
    `Answer in at most ${a.words} words of plain text. You may write short inline math between $ signs. End with one short "try this" suggestion about the lesson's picture.`,
  ].join("\n");
}

export function buildAskMessages(r: AskRequest): Msg[] {
  const q = r.userText ? stripPII(r.userText) : ASK_PROMPTS[r.promptId!].q;
  return [
    { role: "system", content: dotSystemPrompt(r.lesson, r.age) },
    { role: "user", content: q },
  ];
}

/** The text a kit request continues (canned or the learner's own, PII-stripped). */
export const kitText = (r: Pick<KitRequest, "promptId" | "userText">) => (r.userText ? stripPII(r.userText) : KIT_PROMPTS[r.promptId!].text);

/** Kit prompts ask a chat model to act like a plain next-token predictor. */
export function buildKitMessages(r: Pick<KitRequest, "promptId" | "userText">): Msg[] {
  return [
    { role: "system", content: "You continue text. Reply with only the words that come next, with no quotes, no preamble and no repetition of the given text. Keep it suitable for children." },
    { role: "user", content: kitText(r) },
  ];
}

/** A generated token with its log-probability and the top alternatives at that position. */
export type TokenLP = { t: string; lp: number; top: [string, number][] };
export type LlmResult = { text: string; model: ModelId; provider: "workers-ai" | "groq"; tokens?: TokenLP[]; /** temperature the log-probs were computed at (providers return them post-temperature) */ lpTemp?: number; cached?: boolean; sources?: { title: string; href: string }[] };

/** Chat-template control tokens (Gemma, ChatML, …) that must never reach the learner. */
const SPECIAL = /^<\|?[\w|/-]+\|?>$|^<(start|end)_of_turn>$|^<turn\|>$|^<\/s>$/;

/** OpenAI-style `choices[0].logprobs.content` → compact TokenLP[] (special tokens dropped). */
export function parseLogprobs(content: unknown, topK: number = LIMITS.topK): TokenLP[] {
  if (!Array.isArray(content)) return [];
  const out: TokenLP[] = [];
  for (const c of content) {
    if (!c || typeof c.token !== "string" || typeof c.logprob !== "number" || SPECIAL.test(c.token)) continue;
    const top: [string, number][] = Array.isArray(c.top_logprobs)
      ? c.top_logprobs
          .filter((x: { token?: unknown; logprob?: unknown }) => typeof x?.token === "string" && typeof x?.logprob === "number")
          .slice(0, topK)
          .map((x: { token: string; logprob: number }) => [x.token, Math.round(x.logprob * 1000) / 1000])
      : [];
    out.push({ t: c.token, lp: Math.round(c.logprob * 1000) / 1000, top });
  }
  return out;
}

/** Llama Guard replies "safe" or "unsafe\nS1,…". Anything unexpected counts as unsafe. */
export const guardSafe = (reply: unknown) => typeof reply === "string" && /^\s*safe\b/i.test(reply);

/**
 * Re-weights top-k log-probs recorded at temperature `from` to temperature T:
 * p_i ∝ exp(lp_i · from / T), renormalised over the k shown tokens; T → 0 puts everything on the
 * top token. Workers AI returns log-probs after temperature scaling, so lp · from ≈ the T = 1 value.
 */
export function reweight(top: [string, number][], T: number, from = 1): number[] {
  if (!top.length) return [];
  if (T <= 0.01) {
    const best = top.reduce((b, x, i) => (x[1] > top[b][1] ? i : b), 0);
    return top.map((_, i) => (i === best ? 1 : 0));
  }
  if (!(from >= 0.05)) from = 1; // greedy (T = 0) requests come back unscaled
  const m = Math.max(...top.map((x) => x[1]));
  const w = top.map((x) => Math.exp(((x[1] - m) * from) / T));
  const s = w.reduce((a, b) => a + b, 0);
  return w.map((x) => x / s);
}

/** Shannon entropy in bits of a probability vector. */
export const entropyBits = (p: number[]) => -p.reduce((s, x) => (x > 0 ? s + x * Math.log2(x) : s), 0);

/** Fixture keys: one per (prompt, model, temperature, seed) for kits; per (lesson, chip, age) for Ask Dot. */
export const kitKey = (promptId: string, model: ModelId, temperature: number, seed = 0) => `${promptId}|${model}|${temperature.toFixed(1)}|${seed}`;
export const askKey = (lessonId: string, promptId: string, age: AgeBand) => `${lessonId}|${promptId}|${age}`;

/** Fixture file shapes (public/ml/fixtures/*.json). */
export type KitFixtures = { recordedAt: string; kit: Record<string, Omit<LlmResult, "cached" | "sources">> };
export type AskFixtures = { recordedAt: string; ask: Record<string, Omit<LlmResult, "cached" | "sources">> };

/** Curriculum JSON → LessonLookup (used by the Worker and the fixture recorder). */
export function lessonLookup(data: {
  levels: { id: string; title: string }[];
  topics: { id: string; level: string; title: string; lessons: { id: string; title: string; visual: string; tags: string[] }[] }[];
}): LessonLookup {
  const map = new Map<string, LessonInfo>();
  const levelTitle = new Map(data.levels.map((l) => [l.id, l.title]));
  for (const t of data.topics)
    for (const l of t.lessons)
      map.set(l.id, {
        id: l.id,
        title: l.title,
        level: t.level,
        levelTitle: levelTitle.get(t.level) ?? t.level,
        topic: t.id,
        topicTitle: t.title,
        visual: l.visual,
        tags: l.tags,
        href: `/learn/${t.level}/${t.id}/${l.id}/`,
      });
  return (id) => map.get(id);
}
