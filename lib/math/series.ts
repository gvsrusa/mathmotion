import { add, c, mul, scale, type Complex } from "./complex";

export function factorial(n: number): number {
  let f = 1;
  for (let k = 2; k <= n; k++) f *= k;
  return f;
}

/** Terms zⁿ/n! for n = 0..count-1, built iteratively (no overflow from n!). */
export function expTerms(z: Complex, count: number): Complex[] {
  const terms: Complex[] = [];
  let t = c(1);
  for (let n = 0; n < count; n++) {
    terms.push(t);
    t = scale(mul(t, z), 1 / (n + 1));
  }
  return terms;
}

/** Partial sums S₀..S_{count-1} of Σ zⁿ/n!; S_k → e^z. */
export function expPartialSums(z: Complex, count: number): Complex[] {
  let s = c(0);
  return expTerms(z, count).map((t) => (s = add(s, t)));
}

/** Maclaurin polynomial of sin, cos or exp with `degree`, evaluated at real x. */
export function maclaurin(fn: "sin" | "cos" | "exp", degree: number, x: number): number {
  let sum = 0;
  for (let n = 0; n <= degree; n++) {
    const term = x ** n / factorial(n);
    if (fn === "exp") sum += term;
    else if (fn === "sin" && n % 2 === 1) sum += ((n - 1) / 2) % 2 === 0 ? term : -term;
    else if (fn === "cos" && n % 2 === 0) sum += (n / 2) % 2 === 0 ? term : -term;
  }
  return sum;
}
