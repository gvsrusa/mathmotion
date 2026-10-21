// Exact math for the generative-model lessons (L15): diffusion, flow matching, guidance,
// Langevin dynamics, planar normalizing flows and FID.
//
// The key trick: the data distribution is a Gaussian mixture (an empirical set of points, each
// blurred by a small Gaussian). Noising a Gaussian mixture with Gaussian noise gives another
// Gaussian mixture, so the noised density, its score ∇log p_t and the ideal denoiser E[x₀ | x_t]
// are all available in closed form. Every sampler in the lessons therefore runs exactly in the
// browser, with no trained network. (A trained network only approximates these quantities.)
import { makeRng, type Rng } from "@/lib/math/probability";

export type Pt = [number, number];

// ───────────────────────────── Gaussian mixtures ─────────────────────────────

/** Mixture Σ wᵢ N(μᵢ, s²ᵢ I) in 2-D. `cls` optionally labels each component with a class. */
export type Mixture = {
  n: number;
  /** means, interleaved x,y */
  mu: Float64Array;
  /** per-component variance s²ᵢ */
  s2: Float64Array;
  /** normalised log-weights log wᵢ */
  logw: Float64Array;
  /** class label per component (0 or 1) */
  cls?: Uint8Array;
};

export function makeMixture(points: readonly Pt[], s2: number | readonly number[], weights?: readonly number[], cls?: readonly number[]): Mixture {
  const n = points.length;
  const mu = new Float64Array(2 * n);
  const v = new Float64Array(n);
  const lw = new Float64Array(n);
  let tot = 0;
  for (let i = 0; i < n; i++) tot += weights ? weights[i] : 1;
  for (let i = 0; i < n; i++) {
    mu[2 * i] = points[i][0];
    mu[2 * i + 1] = points[i][1];
    v[i] = typeof s2 === "number" ? s2 : s2[i];
    lw[i] = Math.log((weights ? weights[i] : 1) / tot);
  }
  return { n, mu, s2: v, logw: lw, cls: cls ? Uint8Array.from(cls) : undefined };
}

/**
 * Posterior quantities of the Gaussian path x = a·x₁ + b·ε, x₁ ~ mixture, ε ~ N(0, I).
 * The marginal of x is Σ wᵢ N(a μᵢ, vᵢ I) with vᵢ = a² s²ᵢ + b².
 * Writes into `out`: [0,1] = ideal denoiser D(x) = E[x₁ | x], [2,3] = score ∇ₓ log p(x),
 * [4] = log p(x). With `cls` ≥ 0 only components of that class are used (the conditional
 * p(x | c)); with `cls` = -1 all components are used.
 * Online log-sum-exp: one pass, no allocation.
 */
export function posterior(m: Mixture, x: number, y: number, a: number, b: number, out: Float64Array | number[], cls = -1) {
  const b2 = b * b;
  let mx = -Infinity;
  let S = 0; // Σ r̃ᵢ
  let dX = 0, dY = 0, sX = 0, sY = 0; // Σ r̃ᵢ·E[x₁|x,i], Σ r̃ᵢ·scoreᵢ
  const { mu, s2, logw } = m;
  const lab = m.cls;
  for (let i = 0; i < m.n; i++) {
    if (cls >= 0 && lab && lab[i] !== cls) continue;
    const ux = mu[2 * i], uy = mu[2 * i + 1];
    const v = a * a * s2[i] + b2;
    const ex = x - a * ux, ey = y - a * uy;
    const l = logw[i] - (ex * ex + ey * ey) / (2 * v) - Math.log(2 * Math.PI * v);
    let r: number;
    if (l > mx) {
      const sc = Math.exp(mx - l);
      S *= sc; dX *= sc; dY *= sc; sX *= sc; sY *= sc;
      mx = l;
      r = 1;
    } else r = Math.exp(l - mx);
    S += r;
    const k = (a * s2[i]) / v;
    dX += r * (ux + k * ex);
    dY += r * (uy + k * ey);
    sX -= (r * ex) / v;
    sY -= (r * ey) / v;
  }
  out[0] = dX / S;
  out[1] = dY / S;
  out[2] = sX / S;
  out[3] = sY / S;
  out[4] = mx + Math.log(S);
  return out;
}

/** log p(x) of the mixture itself (a = 1, b = 0). */
export function logDensity(m: Mixture, x: number, y: number, cls = -1) {
  return posterior(m, x, y, 1, 0, _tmp, cls)[4];
}
const _tmp = new Float64Array(5);

/** Draw n samples from a mixture. */
export function sampleMixture(m: Mixture, nSamples: number, rng: Rng, cls = -1): Float64Array {
  const out = new Float64Array(2 * nSamples);
  const idx: number[] = [];
  const cw: number[] = [];
  let acc = 0;
  for (let i = 0; i < m.n; i++) {
    if (cls >= 0 && m.cls && m.cls[i] !== cls) continue;
    acc += Math.exp(m.logw[i]);
    idx.push(i);
    cw.push(acc);
  }
  for (let j = 0; j < nSamples; j++) {
    const u = rng.next() * acc;
    let lo = 0, hi = cw.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (cw[mid] < u) lo = mid + 1;
      else hi = mid;
    }
    const i = idx[lo];
    const s = Math.sqrt(m.s2[i]);
    out[2 * j] = m.mu[2 * i] + s * rng.normal();
    out[2 * j + 1] = m.mu[2 * i + 1] + s * rng.normal();
  }
  return out;
}

/** Index of the component with the largest responsibility for x (at a = 1, b = 0). */
export function nearestComponent(m: Mixture, x: number, y: number) {
  let best = -Infinity, bi = 0;
  for (let i = 0; i < m.n; i++) {
    const ex = x - m.mu[2 * i], ey = y - m.mu[2 * i + 1];
    const l = m.logw[i] - (ex * ex + ey * ey) / (2 * m.s2[i]) - Math.log(m.s2[i]);
    if (l > best) {
      best = l;
      bi = i;
    }
  }
  return bi;
}

// ───────────────────────────── diffusion (VP) ─────────────────────────────

/** Cosine noise schedule (Nichol & Dhariwal 2021): ᾱ(t), t ∈ [0, 1], t = 0 is clean data. */
export function alphaBar(t: number, s = 0.008) {
  const f = (u: number) => Math.cos(((u + s) / (1 + s)) * (Math.PI / 2)) ** 2;
  return Math.min(1, Math.max(0, f(Math.min(1, Math.max(0, t))) / f(0)));
}

/** Forward noising q(x_t | x₀): x_t = √ᾱ x₀ + √(1−ᾱ) ε, for whole particle arrays. */
export function noiseTo(x0: Float64Array, eps: Float64Array, t: number, out: Float64Array) {
  const ab = alphaBar(t);
  const a = Math.sqrt(ab), b = Math.sqrt(1 - ab);
  for (let i = 0; i < x0.length; i++) out[i] = a * x0[i] + b * eps[i];
  return out;
}

export type Guidance = { cls: number; w: number };

/**
 * Guided ideal denoiser at noise level (a, b). Without guidance: D(x) = E[x₀ | x].
 * Classifier-free guidance (Ho & Salimans 2022) mixes scores s̃ = s_u + w(s_c − s_u);
 * because the score is affine in D, that is the same as D̃ = D_u + w(D_c − D_u).
 */
export function guidedDenoise(m: Mixture, x: number, y: number, a: number, b: number, g: Guidance | null, out: Float64Array) {
  posterior(m, x, y, a, b, out, -1);
  if (!g || g.w === 0) return out;
  const ux = out[0], uy = out[1];
  posterior(m, x, y, a, b, out, g.cls);
  out[0] = ux + g.w * (out[0] - ux);
  out[1] = uy + g.w * (out[1] - uy);
  return out;
}

/**
 * One DDIM step from time t to s < t (Song, Meng & Ermon 2021) using the exact denoiser.
 * η = 0: deterministic (the probability-flow ODE, discretised). η = 1: the ancestral DDPM step
 * of Ho et al. 2020, i.e. a sample from q(x_s | x_t, x̂₀).
 */
export function ddimStep(m: Mixture, xs: Float64Array, t: number, s: number, eta: number, rng: Rng, g: Guidance | null = null) {
  const at = alphaBar(t), as = alphaBar(s);
  const a = Math.sqrt(at), b = Math.sqrt(1 - at);
  const sig = eta > 0 && at < 1 ? eta * Math.sqrt(Math.max(0, ((1 - as) / (1 - at)) * (1 - at / Math.max(as, 1e-12)))) : 0;
  const c = Math.sqrt(Math.max(0, 1 - as - sig * sig));
  const o = _d;
  for (let i = 0; i < xs.length; i += 2) {
    const x = xs[i], y = xs[i + 1];
    guidedDenoise(m, x, y, a, b, g, o);
    const ex = b > 1e-9 ? (x - a * o[0]) / b : 0;
    const ey = b > 1e-9 ? (y - a * o[1]) / b : 0;
    let nx = Math.sqrt(as) * o[0] + c * ex;
    let ny = Math.sqrt(as) * o[1] + c * ey;
    if (sig > 0) {
      nx += sig * rng.normal();
      ny += sig * rng.normal();
    }
    xs[i] = nx;
    xs[i + 1] = ny;
  }
  return xs;
}
const _d = new Float64Array(5);

/** Run a full reverse process from pure noise with `steps` equal steps in t. */
export function sampleDiffusion(m: Mixture, nSamples: number, steps: number, eta: number, seed = 1, g: Guidance | null = null) {
  const rng = makeRng(seed);
  const xs = new Float64Array(2 * nSamples);
  for (let i = 0; i < xs.length; i++) xs[i] = rng.normal();
  for (let k = steps; k >= 1; k--) ddimStep(m, xs, k / steps, (k - 1) / steps, eta, rng, g);
  return xs;
}

// ───────────────────────────── flow matching ─────────────────────────────

/**
 * Probability paths in the flow-matching convention: τ = 0 is noise, τ = 1 is data,
 * x_τ = α(τ) x₁ + β(τ) ε.
 * "ot": α = τ, β = 1 − τ (conditional optimal transport / rectified flow, Lipman et al. 2023,
 *       Liu et al. 2023).
 * "vp": α = sin(πτ/2), β = cos(πτ/2) (a variance-preserving diffusion path).
 */
export type PathKind = "ot" | "vp";
export function pathCoef(kind: PathKind, t: number) {
  if (kind === "ot") return { a: t, b: 1 - t, da: 1, db: -1 };
  const h = Math.PI / 2;
  return { a: Math.sin(h * t), b: Math.cos(h * t), da: h * Math.cos(h * t), db: -h * Math.sin(h * t) };
}

/** Exact marginal velocity u(x, τ) = α̇ E[x₁|x] + β̇ E[ε|x] (the field flow matching regresses onto). */
export function pathVelocity(m: Mixture, kind: PathKind, x: number, y: number, t: number, out: Float64Array) {
  const { a, b, da, db } = pathCoef(kind, t);
  posterior(m, x, y, a, b, out);
  const ex = (x - a * out[0]) / b, ey = (y - a * out[1]) / b;
  out[0] = da * out[0] + db * ex;
  out[1] = da * out[1] + db * ey;
  return out;
}

/** Euler step of the flow ODE from τ to τ + h, in place. */
export function flowEulerStep(m: Mixture, kind: PathKind, xs: Float64Array, t: number, h: number) {
  const o = _d;
  for (let i = 0; i < xs.length; i += 2) {
    pathVelocity(m, kind, xs[i], xs[i + 1], t, o);
    xs[i] += h * o[0];
    xs[i + 1] += h * o[1];
  }
  return xs;
}

/** Integrate τ: 0 → 1 with n Euler steps; optionally record every intermediate state. */
export function integrateFlow(m: Mixture, kind: PathKind, x0: Float64Array, n: number, record = false) {
  const xs = Float64Array.from(x0);
  const traj: Float64Array[] = record ? [Float64Array.from(xs)] : [];
  for (let k = 0; k < n; k++) {
    flowEulerStep(m, kind, xs, k / n, 1 / n);
    if (record) traj.push(Float64Array.from(xs));
  }
  return { xs, traj };
}

/** Mean of (path length ÷ straight-line distance) over particles; 1 = perfectly straight. */
export function straightness(traj: readonly Float64Array[]) {
  if (traj.length < 2) return 1;
  const first = traj[0], last = traj[traj.length - 1];
  let tot = 0, cnt = 0;
  for (let i = 0; i < first.length; i += 2) {
    let L = 0;
    for (let k = 1; k < traj.length; k++) L += Math.hypot(traj[k][i] - traj[k - 1][i], traj[k][i + 1] - traj[k - 1][i + 1]);
    const c = Math.hypot(last[i] - first[i], last[i + 1] - first[i + 1]);
    if (c > 1e-6) {
      tot += L / c;
      cnt++;
    }
  }
  return cnt ? tot / cnt : 1;
}

// ───────────────────────────── Langevin dynamics ─────────────────────────────

/**
 * Unadjusted Langevin step x ← x + η ∇log p_σ(x) + √(2ηT) z, where p_σ is the mixture blurred
 * by N(0, σ²I) (σ = 0: the mixture itself). T is a temperature (T = 1 samples p_σ).
 */
export function langevinStep(m: Mixture, xs: Float64Array, eta: number, temp: number, sigma: number, rng: Rng) {
  const o = _d;
  const k = Math.sqrt(2 * eta * temp);
  for (let i = 0; i < xs.length; i += 2) {
    posterior(m, xs[i], xs[i + 1], 1, sigma, o);
    xs[i] += eta * o[2] + (k > 0 ? k * rng.normal() : 0);
    xs[i + 1] += eta * o[3] + (k > 0 ? k * rng.normal() : 0);
  }
  return xs;
}

/** Geometric noise levels σ₁ > … > σ_L for annealed Langevin (Song & Ermon 2019). */
export function noiseLevels(hi: number, lo: number, L: number) {
  return Array.from({ length: L }, (_, i) => hi * (lo / hi) ** (L > 1 ? i / (L - 1) : 0));
}

/** Fraction of particles whose nearest component is each component (index → share). */
export function shares(m: Mixture, xs: Float64Array) {
  const c = new Array(m.n).fill(0);
  const P = xs.length / 2;
  for (let i = 0; i < xs.length; i += 2) c[nearestComponent(m, xs[i], xs[i + 1])]++;
  return c.map((v) => v / P);
}

/** Total-variation distance between two discrete distributions. */
export const tv = (p: readonly number[], q: readonly number[]) => 0.5 * p.reduce((s, v, i) => s + Math.abs(v - q[i]), 0);

// ───────────────────────────── planar normalizing flows ─────────────────────────────

/** Planar layer f(z) = z + û tanh(wᵀz + b) (Rezende & Mohamed 2015). Raw params: u, w, b. */
export type Planar = { u: Pt; w: Pt; b: number };

const softplus = (x: number) => (x > 30 ? x : Math.log1p(Math.exp(x)));
const sigm = (x: number) => 1 / (1 + Math.exp(-x));

/** û = u + (m(wᵀu) − wᵀu) w/|w|², m(r) = −1 + softplus(r): guarantees ûᵀw > −1, so f is invertible. */
export function uHat(l: Planar): Pt {
  const r = l.w[0] * l.u[0] + l.w[1] * l.u[1];
  const ww = l.w[0] * l.w[0] + l.w[1] * l.w[1] + 1e-12;
  const c = (-1 + softplus(r) - r) / ww;
  return [l.u[0] + c * l.w[0], l.u[1] + c * l.w[1]];
}

/** Push z through the layers. Returns the image and Σ log|det J| (per point). */
export function flowForward(layers: readonly Planar[], z: Pt, upto = layers.length): { x: Pt; logdet: number } {
  let x = z[0], y = z[1], ld = 0;
  for (let k = 0; k < upto; k++) {
    const l = layers[k];
    const uh = uHat(l);
    const act = l.w[0] * x + l.w[1] * y + l.b;
    const th = Math.tanh(act);
    const hp = 1 - th * th;
    ld += Math.log(Math.abs(1 + hp * (uh[0] * l.w[0] + uh[1] * l.w[1])));
    x += uh[0] * th;
    y += uh[1] * th;
  }
  return { x: [x, y], logdet: ld };
}

/** Exact 2×2 Jacobian of the whole flow at z (product of layer Jacobians I + û h'(a) wᵀ). */
export function flowJacobian(layers: readonly Planar[], z: Pt, upto = layers.length): [number, number, number, number] {
  let x = z[0], y = z[1];
  let J = [1, 0, 0, 1]; // row-major [j00 j01; j10 j11]
  for (let k = 0; k < upto; k++) {
    const l = layers[k];
    const uh = uHat(l);
    const act = l.w[0] * x + l.w[1] * y + l.b;
    const th = Math.tanh(act);
    const hp = 1 - th * th;
    const L = [1 + uh[0] * hp * l.w[0], uh[0] * hp * l.w[1], uh[1] * hp * l.w[0], 1 + uh[1] * hp * l.w[1]];
    J = [L[0] * J[0] + L[1] * J[2], L[0] * J[1] + L[1] * J[3], L[2] * J[0] + L[3] * J[2], L[2] * J[1] + L[3] * J[3]];
    x += uh[0] * th;
    y += uh[1] * th;
  }
  return J as [number, number, number, number];
}

export const stdNormalLogPdf = (x: number, y: number) => -(x * x + y * y) / 2 - Math.log(2 * Math.PI);

/**
 * Reverse KL(q ‖ p) estimated on fixed base samples z (interleaved), and its exact gradient
 * with respect to every raw parameter (backprop through the planar layers and the û
 * reparametrisation). q is the flow's push-forward of N(0, I); p is the mixture `target`.
 * KL = E_z[ log N(z) − Σ log det Jₖ − log p(f(z)) ] ≥ 0.
 * Gradient layout: per layer [u₀, u₁, w₀, w₁, b].
 */
export function flowKL(layers: readonly Planar[], target: Mixture, zs: Float64Array, wantGrad = true) {
  const K = layers.length;
  const P = zs.length / 2;
  const grad = new Float64Array(5 * K);
  const uh = layers.map(uHat);
  const psi = layers.map((l, k) => uh[k][0] * l.w[0] + uh[k][1] * l.w[1]);
  const gU = new Float64Array(2 * K); // dL/dû accumulated
  const zx = new Float64Array(K + 1), zy = new Float64Array(K + 1), acts = new Float64Array(K);
  const o = new Float64Array(5);
  let kl = 0;
  for (let p = 0; p < P; p++) {
    zx[0] = zs[2 * p];
    zy[0] = zs[2 * p + 1];
    let ld = 0;
    for (let k = 0; k < K; k++) {
      const l = layers[k];
      const a = l.w[0] * zx[k] + l.w[1] * zy[k] + l.b;
      acts[k] = a;
      const th = Math.tanh(a);
      ld += Math.log(1 + (1 - th * th) * psi[k]);
      zx[k + 1] = zx[k] + uh[k][0] * th;
      zy[k + 1] = zy[k] + uh[k][1] * th;
    }
    posterior(target, zx[K], zy[K], 1, 0, o);
    kl += stdNormalLogPdf(zx[0], zy[0]) - ld - o[4];
    if (!wantGrad) continue;
    // backward: g = dL/dz_k
    let gx = -o[2], gy = -o[3];
    for (let k = K - 1; k >= 0; k--) {
      const l = layers[k];
      const th = Math.tanh(acts[k]);
      const hp = 1 - th * th;
      const hpp = -2 * th * hp;
      const D = 1 + psi[k] * hp;
      const gu = gx * uh[k][0] + gy * uh[k][1];
      const dA = gu * hp - (psi[k] * hpp) / D; // dL/da
      const dPsi = -hp / D;
      // û gets g·h(a) from the shift and dPsi·w from ψ = ûᵀw
      gU[2 * k] += gx * th + dPsi * l.w[0];
      gU[2 * k + 1] += gy * th + dPsi * l.w[1];
      // w gets dA·z_{k} and dPsi·û (direct part; the û(w) part is added below)
      grad[5 * k + 2] += dA * zx[k] + dPsi * uh[k][0];
      grad[5 * k + 3] += dA * zy[k] + dPsi * uh[k][1];
      grad[5 * k + 4] += dA;
      gx += dA * l.w[0];
      gy += dA * l.w[1];
    }
  }
  kl /= P;
  if (wantGrad) {
    for (let k = 0; k < K; k++) {
      const l = layers[k];
      const Gx = gU[2 * k] / P, Gy = gU[2 * k + 1] / P;
      grad[5 * k + 2] /= P;
      grad[5 * k + 3] /= P;
      grad[5 * k + 4] /= P;
      // û = u + c·w/|w|², c = m(r) − r, r = wᵀu, dc/dr = σ(r) − 1
      const r = l.w[0] * l.u[0] + l.w[1] * l.u[1];
      const ww = l.w[0] * l.w[0] + l.w[1] * l.w[1] + 1e-12;
      const c = -1 + softplus(r) - r;
      const dc = sigm(r) - 1;
      const Gw = Gx * l.w[0] + Gy * l.w[1];
      grad[5 * k] = Gx + (Gw / ww) * dc * l.w[0];
      grad[5 * k + 1] = Gy + (Gw / ww) * dc * l.w[1];
      grad[5 * k + 2] += c * (Gx / ww - (2 * Gw * l.w[0]) / (ww * ww)) + (Gw / ww) * dc * l.u[0];
      grad[5 * k + 3] += c * (Gy / ww - (2 * Gw * l.w[1]) / (ww * ww)) + (Gw / ww) * dc * l.u[1];
    }
  }
  return { kl, grad };
}

/** Adam optimiser state for a flat parameter vector. */
export type Adam = { m: Float64Array; v: Float64Array; t: number };
export const makeAdam = (n: number): Adam => ({ m: new Float64Array(n), v: new Float64Array(n), t: 0 });

export function packFlow(layers: readonly Planar[]) {
  const p = new Float64Array(5 * layers.length);
  layers.forEach((l, k) => p.set([l.u[0], l.u[1], l.w[0], l.w[1], l.b], 5 * k));
  return p;
}
export function unpackFlow(p: Float64Array): Planar[] {
  const out: Planar[] = [];
  for (let k = 0; k < p.length / 5; k++) out.push({ u: [p[5 * k], p[5 * k + 1]], w: [p[5 * k + 2], p[5 * k + 3]], b: p[5 * k + 4] });
  return out;
}

/** One Adam step on the flow's reverse KL. Returns the new layers and the KL before the step. */
export function trainFlowStep(layers: readonly Planar[], target: Mixture, zs: Float64Array, opt: Adam, lr = 0.02) {
  const { kl, grad } = flowKL(layers, target, zs);
  const p = packFlow(layers);
  opt.t++;
  const b1 = 0.9, b2 = 0.999;
  for (let i = 0; i < p.length; i++) {
    const g = Math.max(-50, Math.min(50, grad[i]));
    opt.m[i] = b1 * opt.m[i] + (1 - b1) * g;
    opt.v[i] = b2 * opt.v[i] + (1 - b2) * g * g;
    const mh = opt.m[i] / (1 - b1 ** opt.t), vh = opt.v[i] / (1 - b2 ** opt.t);
    p[i] -= (lr * mh) / (Math.sqrt(vh) + 1e-8);
  }
  return { layers: unpackFlow(p), kl };
}

/**
 * Small random initial flow, close to the identity. With the û reparametrisation, u = r*·w/|w|²
 * (r* = ln(e − 1), so m(r*) = 0) gives û ≈ 0; a little noise perpendicular to w breaks symmetry.
 */
export function initFlow(K: number, seed = 3): Planar[] {
  const rng = makeRng(seed);
  const rStar = Math.log(Math.E - 1);
  return Array.from({ length: K }, () => {
    const th = rng.next() * 2 * Math.PI;
    const w: Pt = [Math.cos(th) * 1.2, Math.sin(th) * 1.2];
    const ww = w[0] * w[0] + w[1] * w[1];
    const e = rng.normal() * 0.05;
    return { w, u: [(rStar * w[0]) / ww - e * w[1], (rStar * w[1]) / ww + e * w[0]] as Pt, b: rng.normal() * 0.5 };
  });
}

// ───────────────────────────── FID and friends ─────────────────────────────

/** Mean and unbiased covariance of 2-D points (interleaved). */
export function meanCov(xs: ArrayLike<number>) {
  const n = xs.length / 2;
  let mx = 0, my = 0;
  for (let i = 0; i < xs.length; i += 2) {
    mx += xs[i];
    my += xs[i + 1];
  }
  mx /= n;
  my /= n;
  let cxx = 0, cxy = 0, cyy = 0;
  for (let i = 0; i < xs.length; i += 2) {
    const dx = xs[i] - mx, dy = xs[i + 1] - my;
    cxx += dx * dx;
    cxy += dx * dy;
    cyy += dy * dy;
  }
  const d = Math.max(1, n - 1);
  return { mu: [mx, my] as Pt, cov: [cxx / d, cxy / d, cxy / d, cyy / d] as [number, number, number, number] };
}

/**
 * Fréchet distance between N(μ₁, Σ₁) and N(μ₂, Σ₂) in 2-D (Heusel et al. 2017):
 * ‖μ₁ − μ₂‖² + Tr(Σ₁ + Σ₂ − 2(Σ₁Σ₂)^{1/2}). In 2-D, Σ₁Σ₂ has non-negative eigenvalues λ₁, λ₂,
 * so Tr((Σ₁Σ₂)^{1/2}) = √λ₁ + √λ₂ = √(Tr(Σ₁Σ₂) + 2√det(Σ₁Σ₂)).
 */
export function frechet2(mu1: Pt, c1: readonly number[], mu2: Pt, c2: readonly number[]) {
  const dm = (mu1[0] - mu2[0]) ** 2 + (mu1[1] - mu2[1]) ** 2;
  const trP = c1[0] * c2[0] + c1[1] * c2[2] + c1[2] * c2[1] + c1[3] * c2[3];
  const det1 = c1[0] * c1[3] - c1[1] * c1[2], det2 = c2[0] * c2[3] - c2[1] * c2[2];
  const trSqrt = Math.sqrt(Math.max(0, trP + 2 * Math.sqrt(Math.max(0, det1 * det2))));
  const shape = c1[0] + c1[3] + c2[0] + c2[3] - 2 * trSqrt;
  return { fid: dm + Math.max(0, shape), mean: dm, shape: Math.max(0, shape) };
}

/** FID between two 2-D point sets (interleaved). */
export function fidOf(a: ArrayLike<number>, b: ArrayLike<number>) {
  const A = meanCov(a), B = meanCov(b);
  return { ...frechet2(A.mu, A.cov, B.mu, B.cov), A, B };
}

/** Distance from each point of `q` to its k-th nearest neighbour in `ref` (skipping itself if same set). */
function kthDist(ref: ArrayLike<number>, x: number, y: number, k: number, skipSelf: number) {
  const best: number[] = [];
  for (let j = 0; j < ref.length; j += 2) {
    if (j / 2 === skipSelf) continue;
    const d = (ref[j] - x) ** 2 + (ref[j + 1] - y) ** 2;
    if (best.length < k) {
      best.push(d);
      best.sort((p, q) => p - q);
    } else if (d < best[k - 1]) {
      best[k - 1] = d;
      best.sort((p, q) => p - q);
    }
  }
  return Math.sqrt(best[best.length - 1] ?? Infinity);
}

/**
 * Improved precision & recall (Kynkäänniemi et al. 2019) with k-NN balls.
 * precision = share of generated points inside some real point's k-NN ball;
 * recall = share of real points inside some generated point's k-NN ball.
 */
export function precisionRecall(real: ArrayLike<number>, gen: ArrayLike<number>, k = 3) {
  const radii = (S: ArrayLike<number>) => {
    const r = new Float64Array(S.length / 2);
    for (let i = 0; i < S.length; i += 2) r[i / 2] = kthDist(S, S[i], S[i + 1], k, i / 2);
    return r;
  };
  const inside = (S: ArrayLike<number>, R: Float64Array, Q: ArrayLike<number>) => {
    let c = 0;
    for (let i = 0; i < Q.length; i += 2) {
      for (let j = 0; j < S.length; j += 2) {
        const d = (S[j] - Q[i]) ** 2 + (S[j + 1] - Q[i + 1]) ** 2;
        if (d <= R[j / 2] ** 2) {
          c++;
          break;
        }
      }
    }
    return c / (Q.length / 2);
  };
  const rr = radii(real), rg = radii(gen);
  return { precision: inside(real, rr, gen), recall: inside(gen, rg, real) };
}

/** Mean distance from each sample to the nearest data point (how far off the shape samples land). */
export function offShape(data: Mixture, xs: ArrayLike<number>) {
  let tot = 0;
  for (let i = 0; i < xs.length; i += 2) {
    let best = Infinity;
    for (let j = 0; j < data.n; j++) {
      const d = (data.mu[2 * j] - xs[i]) ** 2 + (data.mu[2 * j + 1] - xs[i + 1]) ** 2;
      if (d < best) best = d;
    }
    tot += Math.sqrt(best);
  }
  return tot / (xs.length / 2);
}

/** Share of samples within `r` of a training point (memorised copies). */
export function copyRate(data: Mixture, xs: ArrayLike<number>, r = 0.01) {
  let c = 0;
  const r2 = r * r;
  for (let i = 0; i < xs.length; i += 2) {
    for (let j = 0; j < data.n; j++) {
      if ((data.mu[2 * j] - xs[i]) ** 2 + (data.mu[2 * j + 1] - xs[i + 1]) ** 2 <= r2) {
        c++;
        break;
      }
    }
  }
  return c / (xs.length / 2);
}

/** Share of data points (optionally of one class) that have a sample within r: coverage / variety. */
export function coverage(data: Mixture, xs: ArrayLike<number>, r: number, cls = -1) {
  let hit = 0, tot = 0;
  const r2 = r * r;
  for (let j = 0; j < data.n; j++) {
    if (cls >= 0 && data.cls && data.cls[j] !== cls) continue;
    tot++;
    for (let i = 0; i < xs.length; i += 2) {
      if ((data.mu[2 * j] - xs[i]) ** 2 + (data.mu[2 * j + 1] - xs[i + 1]) ** 2 <= r2) {
        hit++;
        break;
      }
    }
  }
  return tot ? hit / tot : 0;
}

/** Mean classifier probability p(c | x) under the clean mixture (how much samples "look like" class c). */
export function classProb(data: Mixture, xs: ArrayLike<number>, cls: number) {
  const o = new Float64Array(5);
  let tot = 0;
  for (let i = 0; i < xs.length; i += 2) {
    const lc = posterior(data, xs[i], xs[i + 1], 1, 0, o, cls)[4];
    const lu = posterior(data, xs[i], xs[i + 1], 1, 0, o, -1)[4];
    // p(c|x) = p(x|c)p(c)/p(x); with posterior() the class-c part keeps unnormalised weights,
    // so exp(lc − lu) is already p(c | x).
    tot += Math.min(1, Math.exp(lc - lu));
  }
  return tot / (xs.length / 2);
}

// ───────────────────────────── 2-D toy shapes ─────────────────────────────

/** Evenly spaced points along polylines (by arc length). */
export function strokePoints(lines: readonly (readonly Pt[])[], n: number): Pt[] {
  const segs: { a: Pt; b: Pt; len: number }[] = [];
  for (const L of lines) for (let i = 1; i < L.length; i++) segs.push({ a: L[i - 1], b: L[i], len: Math.hypot(L[i][0] - L[i - 1][0], L[i][1] - L[i - 1][1]) });
  const total = segs.reduce((s, q) => s + q.len, 0);
  const out: Pt[] = [];
  if (!total || n <= 0) return out;
  const step = total / n;
  let acc = step / 2, si = 0, base = 0;
  while (out.length < n && si < segs.length) {
    const sg = segs[si];
    if (acc <= base + sg.len) {
      const f = sg.len ? (acc - base) / sg.len : 0;
      out.push([sg.a[0] + f * (sg.b[0] - sg.a[0]), sg.a[1] + f * (sg.b[1] - sg.a[1])]);
      acc += step;
    } else {
      base += sg.len;
      si++;
    }
  }
  return out;
}

/** Filled disc with Vogel's sunflower spiral (even, deterministic). */
export function discPoints(c: Pt, r: number, n: number): Pt[] {
  const g = Math.PI * (3 - Math.sqrt(5));
  return Array.from({ length: n }, (_, i) => {
    const rr = r * Math.sqrt((i + 0.5) / n);
    return [c[0] + rr * Math.cos(i * g), c[1] + rr * Math.sin(i * g)] as Pt;
  });
}

const arc = (c: Pt, r: number, a0: number, a1: number, k = 48): Pt[] =>
  Array.from({ length: k + 1 }, (_, i) => {
    const a = a0 + ((a1 - a0) * i) / k;
    return [c[0] + r * Math.cos(a), c[1] + r * Math.sin(a)] as Pt;
  });

export type ShapeName = "swiss" | "smiley" | "dot" | "heart" | "moons" | "ring" | "two" | "eight";

/** Dot the mascot (cheering pose), in world units, head up. */
function dotFigure(n: number): Pt[] {
  const S = 0.045, cy = -16;
  const P = (x: number, y: number): Pt => [x * S, -(y - cy) * S];
  const limb = (f: Pt, t: Pt, bend: number): Pt[] => {
    const mx = (f[0] + t[0]) / 2, my = (f[1] + t[1]) / 2;
    const dx = t[0] - f[0], dy = t[1] - f[1];
    const len = Math.hypot(dx, dy) || 1;
    return [P(f[0], f[1]), P(mx - (dy / len) * bend, my + (dx / len) * bend), P(t[0], t[1])];
  };
  const sh: Pt = [0, -30], hip: Pt = [0, -6];
  const lines = [
    [P(0, -36), P(0, -6)],
    limb(sh, [-16, -54], -4),
    limb(sh, [16, -54], 4),
    limb(hip, [-13, 20], 3),
    limb(hip, [13, 20], -3),
  ];
  const head = Math.round(n * 0.34);
  return [...discPoints(P(0, -45), 9 * S, head), ...strokePoints(lines, n - head)];
}

/** Deterministic toy datasets, roughly inside [-2.2, 2.2] × [-1.8, 1.8]. */
export function shapePoints(name: ShapeName, n: number): Pt[] {
  switch (name) {
    case "swiss": {
      const t0 = 1.5 * Math.PI, t1 = 4.4 * Math.PI;
      return Array.from({ length: n }, (_, i) => {
        const t = Math.sqrt(t0 * t0 + ((t1 * t1 - t0 * t0) * (i + 0.5)) / n);
        return [(t * Math.cos(t)) / 7.6, (t * Math.sin(t)) / 7.6] as Pt;
      });
    }
    case "smiley": {
      const face = Math.round(n * 0.46), eye = Math.round(n * 0.09);
      return [
        ...strokePoints([arc([0, 0], 1.65, 0, 2 * Math.PI, 96)], face),
        ...discPoints([-0.6, 0.5], 0.2, eye),
        ...discPoints([0.6, 0.5], 0.2, eye),
        ...strokePoints([arc([0, 0.15], 1.0, Math.PI * 1.15, Math.PI * 1.85)], n - face - 2 * eye),
      ];
    }
    case "dot":
      return dotFigure(n);
    case "heart": {
      const k = 160;
      const L: Pt[] = Array.from({ length: k + 1 }, (_, i) => {
        const t = (2 * Math.PI * i) / k;
        return [(16 * Math.sin(t) ** 3) / 9.5, (13 * Math.cos(t) - 5 * Math.cos(2 * t) - 2 * Math.cos(3 * t) - Math.cos(4 * t)) / 9.5 + 0.25] as Pt;
      });
      return strokePoints([L], n);
    }
    case "moons": {
      const h = Math.floor(n / 2);
      return [...strokePoints([arc([-0.6, -0.25], 1.1, 0, Math.PI)], h), ...strokePoints([arc([0.6, 0.25], 1.1, Math.PI, 2 * Math.PI)], n - h)];
    }
    case "ring":
      return strokePoints([arc([0, 0], 1.3, 0, 2 * Math.PI, 96)], n);
    case "two": {
      const h = Math.floor(n / 2);
      return [...discPoints([-1.5, 0], 0.45, h), ...discPoints([1.5, 0], 0.45, n - h)];
    }
    case "eight":
      return Array.from({ length: n }, (_, i) => {
        const a = (2 * Math.PI * (i % 8)) / 8;
        return [1.5 * Math.cos(a), 1.5 * Math.sin(a)] as Pt;
      });
  }
}

/** Resample a freehand stroke list to at most `max` evenly spaced points. */
export function resampleDrawing(strokes: readonly (readonly Pt[])[], max: number, spacing = 0.06): Pt[] {
  let len = 0;
  for (const L of strokes) for (let i = 1; i < L.length; i++) len += Math.hypot(L[i][0] - L[i - 1][0], L[i][1] - L[i - 1][1]);
  const n = Math.min(max, Math.max(strokes.length ? 1 : 0, Math.round(len / spacing)));
  const pts = strokePoints(strokes.filter((s) => s.length > 1), n);
  for (const L of strokes) if (L.length === 1) pts.push([L[0][0], L[0][1]]);
  return pts.slice(0, max);
}
