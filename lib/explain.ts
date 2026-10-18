import { freeSymbols, latexToMath } from "@/lib/math/expr";
import { search } from "@/lib/search";
import { byId, type Node } from "@/lib/curriculum";

// Recognisable formulas → the lesson that explains them. First match wins.
const PATTERNS: [RegExp, string][] = [
  [/e\^?\{?\(?i\s*(\\pi|π|pi|\\theta|θ|theta|x)/i, "euler-formula"],
  [/a\^?\{?2\}?\s*\+\s*b\^?\{?2\}?\s*=\s*c/i, "pythagoras"],
  [/\\int|∫|integral/i, "integrals"],
  [/d\/dx|\\frac\{d\}\{dx\}|f'|derivative|\\lim/i, "derivatives"],
  [/\\sum|Σ|taylor|maclaurin|n!/i, "taylor-series"],
  [/i\^?\{?2\}?\s*=\s*-1|\bi\s*\*\s*i\b|imaginary/i, "complex-rotation"],
  [/y\s*=\s*m\s*\*?\s*x\s*\+\s*b|slope/i, "linear-functions"],
  [/\\theta\s*=\s*s\s*\/\s*r|radian/i, "radians-unit-circle"],
  [/sin|cos|tan/i, "sine-cosine-waves"],
  [/\\frac\{\d+\}\{\d+\}|^\s*\d+\s*\/\s*\d+\s*$|percent|%/i, "fractions"],
  [/^\s*-\s*\d+|negative/i, "negative-numbers"],
];

export type Explanation = { plot?: string; lesson?: Node };

/** Turn a typed formula into a plot (if it's a function of x) and/or the nearest lesson. */
export function explain(input: string): Explanation {
  const src = input.trim();
  if (!src) return {};
  const out: Explanation = {};
  const id = PATTERNS.find(([re]) => re.test(src))?.[1];
  if (id) out.lesson = byId.get(id);
  try {
    const expr = latexToMath(src);
    const syms = freeSymbols(expr);
    if (syms.length === 1 && syms[0] === "x" && !/=/.test(expr)) out.plot = expr;
  } catch {
    // not parseable as an expression: fall back to search below
  }
  if (!out.lesson) {
    const hit = search(src).find((h) => h.kind === "lesson");
    const nid = hit?.href.split("/").filter(Boolean).at(-1);
    if (nid) out.lesson = byId.get(nid);
  }
  return out;
}
