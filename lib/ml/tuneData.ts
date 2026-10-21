// Seeded, original training texts for the L14 fine-tuning lessons. Same tiny world as the TinyGPT
// pretraining corpus (scripts/ml/make-corpus.mjs: invented names, animals, colours, counting,
// echo games), so the tuned model only has to learn a *change*, not a new language.
//
// - dotStyle():        stories whose hero is always "dot" and that end with Dot's catchphrase.
//                      Used live in the browser by TuneTinyGPT (LoRA fine-tuning).
// - generalProbe:      plain pretraining-style stories, to measure forgetting.
// - instructions():    "you: … / dot: …" instruction → response pairs for supervised fine-tuning.
// - preferencePairs(): one prompt, a chosen (kind) and a rejected (grumpy) answer, for DPO.
// Self-contained and erasable TypeScript so scripts/ml/tune-gpt.mjs can import it with Node.

function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export const ANIMALS = ["fox", "cat", "dog", "owl", "frog", "bear", "duck", "mouse", "hen", "goat", "bee", "fish", "crab", "pig", "cow", "bird", "rabbit"];
export const COLOURS = ["red", "blue", "green", "yellow", "orange", "pink", "purple", "white", "black", "brown", "gold", "grey"];
export const PLACES = ["hill", "pond", "park", "forest", "garden", "beach", "farm", "town", "river", "cave", "field", "lake"];
export const THINGS = ["hat", "ball", "kite", "box", "cup", "boat", "drum", "book", "shell", "apple", "star", "sock", "bell", "leaf", "cake", "key"];
export const NUMBERS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"];
const NAMES = ["pim", "zola", "bilo", "tamu", "nell", "koko", "ravi", "suki", "jun", "lulu", "fen", "tibo", "mira", "wren"];
const CONS = "bdfgklmnprstvz", VOW = "aeiou";
const art = (w: string) => (/^[aeiou]/.test(w) ? "an " : "a ") + w;

export const CATCHPHRASE = "dot did a happy flip!";

/** Stories in "Dot's style": the hero is always named dot, and every story ends with the catchphrase. */
export function dotStyle(n = 40, seed = 3): string[] {
  const r = rng(seed);
  const pick = <T,>(a: T[]) => a[Math.floor(r() * a.length)];
  const out: string[] = [];
  for (let i = 0; i < n; i++) {
    // ≤ 64 characters, so the whole story (and its catchphrase) fits TinyGPT's context window
    let s = "";
    do s = `once there was ${art(pick(COLOURS))} ${pick(ANIMALS)} named dot. ${CATCHPHRASE}\n\n`;
    while (s.length > 65);
    out.push(s);
  }
  return out;
}

/** Prompts used to show before/after behaviour of the style fine-tune. */
export const DOT_PROBES = ["once there was a green frog named ", "once there was a pink owl named ", "once there was a blue bear named "];

/** Pretraining-style text (never contains "dot"): loss here going up = forgetting. */
export const GENERAL_PROBE = [
  "once there was a red fox named bilo. bilo lived near the pond.",
  "pim the cat went to the park. pim saw three blue kites.",
  "nell counted them: one, two, three, four, five.",
  "tavi made up a secret code: \"zemo.\" suki said it back: \"zemo.\"",
  "\"where is my gold key?\" asked ravi. \"is it at the farm?\"",
];

/** Old-style stories mixed into training when "replay" is on (different from GENERAL_PROBE). */
export const REPLAY = [
  "once there was a gold duck named koko. koko lived near the lake.",
  "suki the goat went to the farm. suki saw two red apples.",
  "fen counted them: one, two, three, four.",
  "ravi said, \"bomi.\" jun said it back: \"bomi.\"",
  "\"where is my blue cup?\" asked mira. \"is it at the cave?\"",
  "once there was a white hen named tibo. tibo found a green box.",
  "lulu the owl sang a little song. \"la la pip, la la pip!\"",
  "in the morning, wren the frog woke up. wren ate two plums.",
];

// ---------------------------------------------------------------------------------------------
// Instruction tuning

export type Instruction = { task: string; prompt: string; response: string };
/** The chat format: the response follows "dot: " and ends with a newline. */
export const chat = (prompt: string) => `you: ${prompt}\ndot: `;

/** Instruction → response pairs over six task families. `split`: "train" or "test" (held-out words/numbers). */
export function instructions(n: number, seed: number, split: "train" | "test" = "train"): Instruction[] {
  const r = rng(seed + (split === "test" ? 1000 : 0));
  const pick = <T,>(a: T[]) => a[Math.floor(r() * a.length)];
  const fresh = () => {
    let s = "";
    for (let i = 0, k = 2 + Math.floor(r() * 2); i < k; i++) s += pick([...CONS]) + pick([...VOW]);
    return s;
  };
  // held-out counting targets: train counts to 2–4, 6, 8; test counts to 5 and 7
  const countTo = split === "train" ? [2, 3, 4, 6, 8] : [5, 7];
  const out: Instruction[] = [];
  for (let i = 0; i < n; i++) {
    const kind = i % 6;
    if (kind === 0) {
      const k = pick(countTo);
      out.push({ task: "count", prompt: `count to ${NUMBERS[k]}.`, response: NUMBERS.slice(1, k + 1).join(", ") + "." });
    } else if (kind === 1) {
      const w = fresh();
      out.push({ task: "echo", prompt: `say "${w}" back.`, response: `"${w}."` });
    } else if (kind === 2) {
      const c = pick(COLOURS), th = pick(THINGS);
      out.push({ task: "colour", prompt: `what colour is the ${c} ${th}?`, response: `it is ${c}.` });
    } else if (kind === 3) {
      const nm = split === "train" && r() < 0.5 ? pick(NAMES) : fresh();
      out.push({ task: "greet", prompt: `say hello to ${nm}.`, response: `"hello, ${nm}!"` });
    } else if (kind === 4) {
      const k = 1 + Math.floor(r() * 8);
      out.push({ task: "next", prompt: `what comes after ${NUMBERS[k]}?`, response: `${NUMBERS[k + 1]}.` });
    } else {
      const an = pick(ANIMALS), nm = fresh(), pl = pick(PLACES);
      out.push({ task: "story", prompt: `tell a story about a ${an}.`, response: `once there was a ${an} named ${nm}. ${nm} lived near the ${pl}.` });
    }
  }
  return out;
}

/** Exact-match check used for held-out scoring: the model's reply up to the newline equals the response. */
export const instructionCorrect = (ins: Instruction, reply: string) => {
  const got = reply.split("\n")[0].trim();
  return ins.task === "story" ? got.startsWith(`once there was a ${ins.prompt.match(/about a (\w+)/)?.[1]} named`) : got === ins.response;
};

// ---------------------------------------------------------------------------------------------
// Preferences (DPO / RLHF): same request, a kind answer and a grumpy one

const ASKS: [string, string, string][] = [
  ["can i play with your ball?", "yes! here is my ball.", "no. go away."],
  ["can i have the red cake?", "yes! the red cake is for you.", "no. it is my cake."],
  ["do you want to play?", "yes! let us play.", "not now. i am cold."],
  ["can you help me find my hat?", "yes! let us look at the park.", "no. find it."],
  ["can i come to the beach?", "yes! come with me.", "no. stay home."],
  ["will you sing with me?", "yes! la la la.", "no. i am sleepy."],
  ["can i see your kite?", "yes! look at my kite.", "no. it is my kite."],
  ["can we share the apples?", "yes! one for you, one for me.", "no. they are my apples."],
];

export type PrefPairText = { prompt: string; chosen: string; rejected: string };
/** `train` uses the first six requests, `test` the last two (to check that kindness generalises). */
export function preferencePairs(split: "train" | "test" | "all" = "train"): PrefPairText[] {
  const rows = split === "all" ? ASKS : split === "train" ? ASKS.slice(0, 6) : ASKS.slice(6);
  return rows.map(([prompt, chosen, rejected]) => ({ prompt, chosen, rejected }));
}

/** Instruction-tuning data also teaches both kinds of answer (50/50), so the SFT model is undecided. */
export function sftPreferenceMix(): Instruction[] {
  return ASKS.flatMap(([p, c, r]) => [
    { task: "ask", prompt: p, response: c },
    { task: "ask", prompt: p, response: r },
  ]);
}

/** Kind (true), grumpy (false) or neither (null) for a sampled answer. */
export function isKind(reply: string): boolean | null {
  const s = reply.trim();
  if (s.startsWith("yes")) return true;
  if (s.startsWith("no") || s.startsWith("not now")) return false;
  return null;
}
