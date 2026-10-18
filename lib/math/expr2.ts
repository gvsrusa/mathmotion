import { compile } from "mathjs";
import { latexToMath } from "./expr";

/** f(a, b) of two variables (default x, y). */
export type Fn2 = (a: number, b: number) => number;

/**
 * Compile an expression in two variables (default "x", "y"; GridWarp uses "u", "v") into a fast
 * function. `scope` binds extra symbols (slider params, `t`, …). Returns null on bad input.
 */
export function toFn2(expr: string, vars: [string, string] = ["x", "y"], scope: Record<string, number> = {}): Fn2 | null {
  try {
    const code = compile(latexToMath(expr));
    const s: Record<string, unknown> = { ...scope, ln: Math.log };
    const f: Fn2 = (a, b) => {
      s[vars[0]] = a;
      s[vars[1]] = b;
      const v = code.evaluate(s);
      return typeof v === "number" ? v : NaN;
    };
    f(0.37, 0.53); // throws early on unknown symbols
    return f;
  } catch {
    return null;
  }
}
