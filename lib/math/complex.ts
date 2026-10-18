export type Complex = { re: number; im: number };

export const c = (re: number, im = 0): Complex => ({ re, im });
export const add = (a: Complex, b: Complex): Complex => c(a.re + b.re, a.im + b.im);
export const mul = (a: Complex, b: Complex): Complex =>
  c(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
export const scale = (a: Complex, k: number): Complex => c(a.re * k, a.im * k);
export const abs = (a: Complex) => Math.hypot(a.re, a.im);
export const arg = (a: Complex) => Math.atan2(a.im, a.re);
/** e^{iθ} = cos θ + i sin θ */
export const expI = (theta: number): Complex => c(Math.cos(theta), Math.sin(theta));
export const fromPolar = (r: number, theta: number): Complex => scale(expI(theta), r);
