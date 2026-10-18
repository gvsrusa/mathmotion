// Compile a mathjs expression in z (complex) into a fast f(z) on {re, im} pairs.
// mathjs is only used to parse; evaluation walks a closure tree (~50× faster than mathjs'
// complex evaluate, which matters for colouring ~10⁵ pixels).
import { parse, type MathNode } from "mathjs";
import { c } from "./complex";
import { cabs, cadd, carg, ccos, ccosh, cdiv, cexp, clog, cmul, conj, cpow, csin, csinh, csqrt, csub, ctan, zeta, type CFn, type Complex } from "./complexfn";

type Node = MathNode & { type: string; name?: string; value?: unknown; op?: string; fn?: { name?: string }; args?: MathNode[]; content?: MathNode };

const FUNS: Record<string, (a: Complex) => Complex> = {
  exp: cexp,
  log: clog,
  ln: clog,
  sin: csin,
  cos: ccos,
  tan: ctan,
  sinh: csinh,
  cosh: ccosh,
  sqrt: csqrt,
  conj,
  zeta,
  abs: (a) => c(cabs(a), 0),
  arg: (a) => c(carg(a), 0),
  re: (a) => c(a.re, 0),
  im: (a) => c(a.im, 0),
};

/** Normalise what learners type: ², ·, −, π, and a leading "f(z) =" / "w =". */
export function normalizeComplexExpr(src: string): string {
  return src
    .trim()
    .replace(/^\s*(w|f\(z\))\s*=\s*/, "")
    .replace(/−/g, "-")
    .replace(/[·×]/g, "*")
    .replace(/π/g, "pi")
    .replace(/²/g, "^2")
    .replace(/³/g, "^3");
}

function build(n: Node): (z: Complex) => Complex {
  switch (n.type) {
    case "ParenthesisNode":
      return build(n.content as Node);
    case "ConstantNode": {
      const v = c(Number(n.value), 0);
      if (!Number.isFinite(v.re)) throw new Error("bad constant");
      return () => v;
    }
    case "SymbolNode": {
      const s = n.name;
      if (s === "z") return (z) => z;
      if (s === "x") return (z) => c(z.re, 0);
      if (s === "y") return (z) => c(z.im, 0);
      if (s === "i") return () => c(0, 1);
      if (s === "pi") return () => c(Math.PI, 0);
      if (s === "e") return () => c(Math.E, 0);
      throw new Error(`unknown symbol ${s}`);
    }
    case "OperatorNode": {
      const args = (n.args ?? []).map((a) => build(a as Node));
      const op = n.op;
      if (args.length === 1) {
        const [a] = args;
        if (op === "-") return (z) => {
          const v = a(z);
          return c(-v.re, -v.im);
        };
        if (op === "+") return a;
        throw new Error(`unknown operator ${op}`);
      }
      const [a, b] = args;
      if (op === "+") return (z) => cadd(a(z), b(z));
      if (op === "-") return (z) => csub(a(z), b(z));
      if (op === "*") return (z) => cmul(a(z), b(z));
      if (op === "/") return (z) => cdiv(a(z), b(z));
      if (op === "^") return (z) => cpow(a(z), b(z));
      throw new Error(`unknown operator ${op}`);
    }
    case "FunctionNode": {
      const name = n.fn?.name ?? "";
      const g = FUNS[name];
      if (!g || (n.args ?? []).length !== 1) throw new Error(`unknown function ${name}`);
      const a = build((n.args ?? [])[0] as Node);
      return (z) => g(a(z));
    }
    default:
      throw new Error(`unsupported ${n.type}`);
  }
}

/** f(z) from e.g. "(z^2 - 1)/(z^2 + 1)", "exp(z)", "sin(z)", "1/z". Returns null on bad input. */
export function toComplexFn(expr: string): CFn | null {
  try {
    const f = build(parse(normalizeComplexExpr(expr)) as Node);
    f(c(0.31, 0.47)); // throws early on anything odd
    return f;
  } catch {
    return null;
  }
}
