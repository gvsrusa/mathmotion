export function gcd(a: number, b: number): number {
  a = Math.abs(a);
  b = Math.abs(b);
  while (b) [a, b] = [b, a % b];
  return a;
}

export function simplify(n: number, d: number): [number, number] {
  const g = gcd(n, d) || 1;
  const sign = d < 0 ? -1 : 1;
  return [(sign * n) / g, (sign * d) / g];
}

/** Line through two points: y = m x + b. Vertical lines return null. */
export function lineThrough(p: [number, number], q: [number, number]) {
  if (p[0] === q[0]) return null;
  const m = (q[1] - p[1]) / (q[0] - p[0]);
  return { m, b: p[1] - m * p[0] };
}

export const hypotenuse = (a: number, b: number) => Math.hypot(a, b);
export const degToRad = (d: number) => (d * Math.PI) / 180;
export const radToDeg = (r: number) => (r * 180) / Math.PI;
