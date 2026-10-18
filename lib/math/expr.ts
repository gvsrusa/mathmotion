import { compile, parse } from "mathjs";
import type { Fn } from "./calculus";

/** Plain-ish LaTeX → mathjs syntax. Covers what learners type; anything else passes through. */
export function latexToMath(src: string): string {
  let s = src.trim().replace(/^\$+|\$+$/g, "");
  for (let i = 0; i < 5; i++) {
    s = s
      .replace(/\\frac\{([^{}]*)\}\{([^{}]*)\}/g, "(($1)/($2))")
      .replace(/\\sqrt\{([^{}]*)\}/g, "sqrt($1)")
      .replace(/\^\{([^{}]*)\}/g, "^($1)");
  }
  return s
    .replace(/\\left|\\right/g, "")
    .replace(/\\(cdot|times)/g, "*")
    .replace(/\\pi/g, "pi")
    .replace(/\\theta/g, "theta")
    .replace(/\\(sin|cos|tan|ln|log|exp)/g, "$1")
    .replace(/[{}]/g, (b) => (b === "{" ? "(" : ")"))
    .replace(/π/g, "pi")
    .replace(/θ/g, "theta")
    .replace(/−/g, "-")
    .replace(/·|×/g, "*")
    .replace(/^\s*(y|f\(x\))\s*=\s*/, "");
}

/** Free symbols of an expression (excluding known constants/functions). */
export function freeSymbols(expr: string): string[] {
  const known = new Set(["pi", "e", "i", "sin", "cos", "tan", "sqrt", "log", "ln", "exp", "abs"]);
  const out = new Set<string>();
  parse(expr).traverse((node, _path, parent) => {
    const n = node as unknown as { isSymbolNode?: boolean; name?: string };
    const p = parent as unknown as { isFunctionNode?: boolean; fn?: unknown } | null;
    if (n.isSymbolNode && n.name && !known.has(n.name) && !(p?.isFunctionNode && p.fn === node))
      out.add(n.name);
  });
  return [...out];
}

/** Compile "x^2 + a" into f(x); extra scope (e.g. sliders) is bound per call. Returns null on bad input. */
export function toFn(expr: string, scope: Record<string, number> = {}): Fn | null {
  try {
    const code = compile(latexToMath(expr));
    const f: Fn = (x) => {
      const v = code.evaluate({ ...scope, x, ln: Math.log });
      return typeof v === "number" ? v : NaN;
    };
    f(0.5); // throws early on unknown symbols
    return f;
  } catch {
    return null;
  }
}
