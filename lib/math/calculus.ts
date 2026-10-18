export type Fn = (x: number) => number;
export type RiemannMode = "left" | "right" | "mid";

export function riemannRects(f: Fn, a: number, b: number, n: number, mode: RiemannMode) {
  const dx = (b - a) / n;
  const offset = mode === "left" ? 0 : mode === "right" ? 1 : 0.5;
  return Array.from({ length: n }, (_, i) => {
    const x = a + i * dx;
    return { x, width: dx, height: f(x + offset * dx) };
  });
}

export const riemannSum = (f: Fn, a: number, b: number, n: number, mode: RiemannMode) =>
  riemannRects(f, a, b, n, mode).reduce((s, r) => s + r.width * r.height, 0);

/** Slope of the secant through (x, f(x)) and (x+h, f(x+h)). */
export const secantSlope = (f: Fn, x: number, h: number) => (f(x + h) - f(x)) / h;

/** Central-difference derivative. */
export const derivative = (f: Fn, x: number, h = 1e-5) => (f(x + h) - f(x - h)) / (2 * h);
