// Seeded generator for the TinyGPT training corpus: short, original, kid-friendly mini-stories
// built from a small grammar (characters with invented names, animals, colours, places, counting
// and simple dialogue). Nothing here is copied from any book, song or rhyme — every sentence is
// assembled from the word lists and templates below.
//
// Why templates? A 100k-parameter character model can only learn a small world. Keeping the
// vocabulary tiny and the sentence shapes regular lets it learn real words and grammar, and the
// constant re-use of each story's (often freshly invented) names gives an attention head a reason
// to learn copying: to predict the second "z-o-l-a" it must look back at the first one. That is
// the job of a previous-token head plus an induction head.
//
// Usage:  node scripts/ml/make-corpus.mjs [--seed 7] [--kb 420] [--out scripts/ml/corpus/corpus.txt]
// Import: import { makeCorpus } from "./make-corpus.mjs"   (used by train-gpt.mjs)
// Output is lower-case ASCII: a–z, space, newline and . , ! ? ' " :

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const ANIMALS = ["fox", "cat", "dog", "owl", "frog", "bear", "duck", "mouse", "hen", "goat", "bee", "fish", "crab", "pig", "cow", "bird", "snail", "rabbit"];
const PLURAL = { mouse: "mice", fish: "fish", fox: "foxes" };
const COLOURS = ["red", "blue", "green", "yellow", "orange", "pink", "purple", "white", "black", "brown", "gold", "grey"];
const PLACES = ["hill", "pond", "park", "forest", "garden", "beach", "farm", "town", "river", "cave", "field", "lake"];
const THINGS = ["hat", "ball", "kite", "box", "cup", "boat", "drum", "book", "shell", "apple", "star", "sock", "bell", "leaf", "cake", "key"];
const NUMBERS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"];
const FEELINGS = ["happy", "sleepy", "silly", "brave", "hungry", "curious", "proud", "cold", "glad"];
const VERBS = ["ran", "hopped", "walked", "danced", "skipped", "swam", "rolled", "jumped"];
const SOUNDS = ["la", "da", "bum", "pip", "tok", "zoo", "ding", "hum", "boo", "tra"];
// A pool of invented names that recur across stories (so names look like names), plus fresh ones
// built from syllables (so the model must copy them from context rather than remember them).
const POOL = ["pim", "zola", "bilo", "tamu", "nell", "koko", "ravi", "suki", "momo", "jun", "lulu", "fen", "tibo", "mira", "ozzy", "pax", "wren", "dani", "yuri", "bex"];
const CONS = "bdfgklmnprstvzj", VOW = "aeiou";

export function makeCorpus({ seed = 7, kb = 420 } = {}) {
  const rng = mulberry32(seed);
  const pick = (a) => a[Math.floor(rng() * a.length)];
  const chance = (p) => rng() < p;
  const int = (lo, hi) => lo + Math.floor(rng() * (hi - lo + 1));
  const plural = (w) => PLURAL[w] ?? w + "s";
  const art = (w) => (/^[aeiou]/.test(w) ? "an " : "a ") + w;
  const freshName = () => {
    let s = "";
    for (let i = 0, n = int(2, 3); i < n; i++) s += pick(CONS) + pick(VOW);
    return chance(0.3) ? s + pick("nlmrs") : s;
  };
  const name = () => (chance(0.35) ? pick(POOL) : freshName());
  const twoNames = () => {
    const a = name();
    let b = name();
    while (b === a) b = name();
    return [a, b];
  };
  const countUp = (n) => NUMBERS.slice(1, n + 1).join(", ");
  const others = (list, ...not) => {
    let x = pick(list);
    while (not.includes(x)) x = pick(list);
    return x;
  };

  const stories = [
    // 1. a finding story
    () => {
      const [a, b] = twoNames();
      const an = pick(ANIMALS), bn = others(ANIMALS, an), c = pick(COLOURS), c2 = others(COLOURS, c);
      const th = pick(THINGS), pl = pick(PLACES), pl2 = others(PLACES, pl);
      const s = [`once there was ${art(c)} ${an} named ${a}.`, `${a} lived near the ${pl}.`];
      s.push(`one day ${a} found ${art(c2)} ${th}.`);
      s.push(`"look!" said ${a}. "${art(c2)} ${th}!"`);
      s.push(`${a} met ${b} the ${bn}.`);
      s.push(`"hello, ${b}," said ${a}. "do you want to play with my ${th}?"`);
      s.push(chance(0.7) ? `"yes!" said ${b}.` : `"not now," said ${b}. "i am ${pick(FEELINGS)}."`);
      if (chance(0.6)) s.push(`${a} and ${b} ${pick(VERBS)} to the ${pl2}.`);
      s.push(`${a} was ${pick(FEELINGS)}. ${b} was ${pick(FEELINGS)} too.`);
      return s;
    },
    // 2. a counting story
    () => {
      const a = name(), an = pick(ANIMALS), th = pick(THINGS), c = pick(COLOURS), pl = pick(PLACES);
      const n = int(2, 7);
      const s = [`${a} the ${an} went to the ${pl}.`, `at the ${pl}, ${a} saw ${NUMBERS[n]} ${c} ${plural(th)}.`];
      s.push(`${a} counted them: ${countUp(n)}.`);
      s.push(`"${NUMBERS[n]} ${plural(th)}!" said ${a}.`);
      if (chance(0.6)) {
        const m = int(1, n - 1);
        s.push(`then ${NUMBERS[m]} ${m === 1 ? th : plural(th)} rolled away.`);
        s.push(`now ${a} had ${NUMBERS[n - m]}.`);
      }
      s.push(`${a} took the ${plural(th)} home.`);
      return s;
    },
    // 3. a colour story
    () => {
      const [a, b] = twoNames();
      const an = pick(ANIMALS), th = pick(THINGS);
      const cs = [pick(COLOURS)];
      while (cs.length < 3) cs.push(others(COLOURS, ...cs));
      const s = [`${a} had three ${plural(th)}: ${art(cs[0])} one, ${art(cs[1])} one and ${art(cs[2])} one.`];
      s.push(`${b} the ${an} asked, "can i have the ${cs[1]} ${th}?"`);
      s.push(chance(0.6) ? `"yes, ${b}," said ${a}. "the ${cs[1]} ${th} is for you."` : `"you can have the ${cs[2]} ${th}," said ${a}.`);
      s.push(`${b} said, "thank you, ${a}!"`);
      return s;
    },
    // 4. an echo game: a made-up word is said, then repeated (pure copying)
    () => {
      const [a, b] = twoNames();
      const w = freshName();
      const s = [`${a} and ${b} played the echo game.`];
      s.push(`${a} said, "${w}."`);
      s.push(`${b} said it back: "${w}."`);
      const w2 = freshName();
      s.push(`then ${b} said, "${w2} ${w2}."`);
      s.push(`${a} said it back: "${w2} ${w2}."`);
      s.push(`they laughed and laughed.`);
      return s;
    },
    // 5. a song made of sounds (repetition)
    () => {
      const a = name(), an = pick(ANIMALS);
      const x = pick(SOUNDS), y = others(SOUNDS, x);
      const line = `${x} ${x} ${y}, ${x} ${x} ${y}`;
      return [`${a} the ${an} sang a little song.`, `"${line}!"`, `${a} sang it again: "${line}!"`, `the ${plural(pick(ANIMALS))} at the ${pick(PLACES)} sang too.`];
    },
    // 6. where is it? (questions and places)
    () => {
      const [a, b] = twoNames();
      const th = pick(THINGS), c = pick(COLOURS), pl = pick(PLACES), pl2 = others(PLACES, pl);
      return [
        `"where is my ${c} ${th}?" asked ${a}.`,
        `"is it at the ${pl}?" said ${b}.`,
        `${a} and ${b} looked at the ${pl}. no ${th}.`,
        `they looked at the ${pl2}. there it was!`,
        `"my ${c} ${th}!" said ${a}. "thank you, ${b}."`,
      ];
    },
    // 7. a secret code: a phrase of made-up words, said back (copying a longer span)
    () => {
      const [a, b] = twoNames();
      const code = Array.from({ length: int(2, 3) }, freshName).join(" ");
      return [`${a} made up a secret code: "${code}."`, `${b} said it back: "${code}."`, `"yes!" said ${a}. "you got it, ${b}!"`];
    },
    // 8. a day in a list
    () => {
      const a = name(), an = pick(ANIMALS);
      const s = [`in the morning, ${a} the ${an} woke up.`];
      s.push(`${a} ate ${NUMBERS[int(1, 5)]} ${pick(["apples", "seeds", "cakes", "plums", "nuts"])}.`);
      s.push(`then ${a} ${pick(VERBS)} to the ${pick(PLACES)}.`);
      s.push(`at night, ${a} was ${pick(["sleepy", "tired", "happy"])}.`);
      s.push(`"good night," said ${a}.`);
      return s;
    },
  ];

  // story index list: the two copying games (echo, secret code) appear twice as often
  const WEIGHTED = [0, 1, 2, 3, 3, 4, 5, 6, 6, 7];
  const target = kb * 1024;
  let out = "";
  while (out.length < target) {
    const s = stories[pick(WEIGHTED)]();
    out += s.join(" ") + (chance(0.25) ? " the end." : "") + "\n\n";
  }
  return out;
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  const arg = (k, d) => {
    const i = process.argv.indexOf(k);
    return i > 0 ? process.argv[i + 1] : d;
  };
  const here = path.dirname(fileURLToPath(import.meta.url));
  const out = arg("--out", path.join(here, "corpus", "corpus.txt"));
  const text = makeCorpus({ seed: +arg("--seed", 7), kb: +arg("--kb", 420) });
  fs.mkdirSync(path.dirname(out), { recursive: true });
  fs.writeFileSync(out, text);
  console.log(`${out}: ${(text.length / 1024).toFixed(0)} KB, chars: ${JSON.stringify([...new Set(text)].sort().join(""))}`);
}
