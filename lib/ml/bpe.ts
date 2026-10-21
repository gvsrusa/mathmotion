// Tiny byte-pair-encoding (BPE) tokenizer (Sennrich et al. 2016; the GPT-2 flavour keeps a word's
// leading space inside its first token). Training records every merge and encoding records every
// step, so a visual can animate characters fusing into tokens.
//
// Words are split before merging (a word = optional leading space + letters/digits, or a single
// other character), so merges never cross word boundaries. The base alphabet is printable ASCII
// plus newline, so any ASCII text round-trips: decode(encode(s)) === s.

export type Merge = { a: string; b: string; token: string; count: number };

export type BPEModel = {
  /** Token strings; id = index. Base characters first, then one token per merge, in merge order. */
  vocab: string[];
  merges: Merge[];
};

const BASE = ["\n", ...Array.from({ length: 95 }, (_, i) => String.fromCharCode(32 + i))];

/** Split text into words: " cat", "cat", "!", "\n" … (concatenation gives the text back). */
export function preTokenize(text: string): string[] {
  return text.match(/ ?[A-Za-z0-9']+| ?[^A-Za-z0-9'\s]|\s/gu) ?? [];
}

/**
 * Learn `numMerges` merges from `text`: repeatedly fuse the most frequent adjacent pair
 * (ties → the pair seen first). Stops early when no pair occurs twice.
 */
export function trainBPE(text: string, numMerges: number): BPEModel {
  const counts = new Map<string, number>();
  for (const w of preTokenize(text)) counts.set(w, (counts.get(w) ?? 0) + 1);
  const words = [...counts.entries()].map(([w, n]) => ({ parts: [...w], n }));
  const extra = [...new Set([...text])].filter((ch) => !BASE.includes(ch)).sort();
  const vocab = [...BASE, ...extra];
  const merges: Merge[] = [];
  for (let m = 0; m < numMerges; m++) {
    const pairs = new Map<string, { a: string; b: string; n: number; first: number }>();
    let order = 0;
    for (const w of words)
      for (let i = 0; i + 1 < w.parts.length; i++) {
        const key = w.parts[i] + "\u0000" + w.parts[i + 1];
        const p = pairs.get(key);
        if (p) p.n += w.n;
        else pairs.set(key, { a: w.parts[i], b: w.parts[i + 1], n: w.n, first: order++ });
      }
    let best: { a: string; b: string; n: number; first: number } | null = null;
    for (const p of pairs.values()) if (!best || p.n > best.n || (p.n === best.n && p.first < best.first)) best = p;
    if (!best || best.n < 2) break;
    const token = best.a + best.b;
    merges.push({ a: best.a, b: best.b, token, count: best.n });
    if (!vocab.includes(token)) vocab.push(token);
    for (const w of words) w.parts = mergeParts(w.parts, best.a, best.b);
  }
  return { vocab, merges };
}

function mergeParts(parts: string[], a: string, b: string) {
  const out: string[] = [];
  for (let i = 0; i < parts.length; i++) {
    if (i + 1 < parts.length && parts[i] === a && parts[i + 1] === b) {
      out.push(a + b);
      i++;
    } else out.push(parts[i]);
  }
  return out;
}

export type EncodeStep = { merge: Merge; rank: number; tokens: string[] };

export type Encoding = {
  ids: number[];
  tokens: string[];
  /** Characters first, then the token list after each merge that changed something. */
  trace: EncodeStep[];
  chars: string[];
};

/**
 * Encode text: start from characters and apply merges in the order they were learned (lowest
 * rank first), as GPT-2 does. Characters outside the vocab get id −1.
 */
export function encodeBPE(model: BPEModel, text: string): Encoding {
  const rankOf = new Map(model.merges.map((m, i) => [m.a + "\u0000" + m.b, i]));
  const idOf = new Map(model.vocab.map((t, i) => [t, i]));
  const words = preTokenize(text).map((w) => [...w]);
  const chars = words.flat();
  const trace: EncodeStep[] = [];
  for (;;) {
    let best = Infinity;
    for (const w of words)
      for (let i = 0; i + 1 < w.length; i++) {
        const r = rankOf.get(w[i] + "\u0000" + w[i + 1]);
        if (r !== undefined && r < best) best = r;
      }
    if (best === Infinity) break;
    const m = model.merges[best];
    for (let k = 0; k < words.length; k++) words[k] = mergeParts(words[k], m.a, m.b);
    trace.push({ merge: m, rank: best, tokens: words.flat() });
  }
  const tokens = words.flat();
  return { ids: tokens.map((t) => idOf.get(t) ?? -1), tokens, trace, chars };
}

export const decodeBPE = (model: BPEModel, ids: number[]) => ids.map((i) => model.vocab[i] ?? "").join("");
