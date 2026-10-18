// Pure numerics for multivariable & vector calculus visuals (Surface3D, VectorField, GridWarp).
// Everything is plain functions of numbers so it is easy to unit-test and reuse
// (ODE phase portraits, gradient descent, PDE surfaces …).

export type Vec2 = [number, number];
export type Range = [number, number];
/** Scalar field z = f(x, y). */
export type Fn2 = (x: number, y: number) => number;
/** Vector field F(x, y) = (P, Q). */
export type Field = (x: number, y: number) => Vec2;
/** A map (u, v) → (x, y). */
export type Map2 = (u: number, v: number) => Vec2;

const H = 1e-4;

// ---------- derivatives ----------
/** ∂f/∂x by central difference. */
export const partialX = (f: Fn2, x: number, y: number, h = H) => (f(x + h, y) - f(x - h, y)) / (2 * h);
/** ∂f/∂y by central difference. */
export const partialY = (f: Fn2, x: number, y: number, h = H) => (f(x, y + h) - f(x, y - h)) / (2 * h);
/** ∇f = (f_x, f_y). */
export const gradient = (f: Fn2, x: number, y: number, h = H): Vec2 => [partialX(f, x, y, h), partialY(f, x, y, h)];
/** Directional derivative D_u f with u = (cos φ, sin φ). */
export const directional = (f: Fn2, x: number, y: number, phi: number, h = H) => {
  const [gx, gy] = gradient(f, x, y, h);
  return gx * Math.cos(phi) + gy * Math.sin(phi);
};

/** div F = P_x + Q_y. */
export const divergence = (F: Field, x: number, y: number, h = H) =>
  (F(x + h, y)[0] - F(x - h, y)[0]) / (2 * h) + (F(x, y + h)[1] - F(x, y - h)[1]) / (2 * h);
/** Scalar curl (z-component) Q_x − P_y. Positive = counter-clockwise spin. */
export const curl = (F: Field, x: number, y: number, h = H) =>
  (F(x + h, y)[1] - F(x - h, y)[1]) / (2 * h) - (F(x, y + h)[0] - F(x, y - h)[0]) / (2 * h);

/** Jacobian matrix [[x_u, x_v], [y_u, y_v]] of a map and its determinant. */
export function jacobian(m: Map2, u: number, v: number, h = H) {
  const [xu1, yu1] = m(u + h, v);
  const [xu0, yu0] = m(u - h, v);
  const [xv1, yv1] = m(u, v + h);
  const [xv0, yv0] = m(u, v - h);
  const J = [
    [(xu1 - xu0) / (2 * h), (xv1 - xv0) / (2 * h)],
    [(yu1 - yu0) / (2 * h), (yv1 - yv0) / (2 * h)],
  ];
  return { J, det: J[0][0] * J[1][1] - J[0][1] * J[1][0] };
}

/** Signed area of a polygon (shoelace); positive when counter-clockwise. */
export function polygonArea(pts: Vec2[]) {
  let a = 0;
  for (let i = 0; i < pts.length; i++) {
    const [x1, y1] = pts[i];
    const [x2, y2] = pts[(i + 1) % pts.length];
    a += x1 * y2 - x2 * y1;
  }
  return a / 2;
}

// ---------- gradient descent ----------
/**
 * Gradient descent p ← p − lr·∇f(p) (optional momentum `beta`). Stops early when the step is tiny or the point
 * leaves `bound` (|x|,|y| > bound) / becomes non-finite, which is reported as `diverged`.
 */
export function descentPath(f: Fn2, start: Vec2, lr: number, steps: number, bound = 1e3, beta = 0) {
  const pts: Vec2[] = [start];
  let [x, y] = start;
  let vx = 0;
  let vy = 0;
  let diverged = false;
  for (let i = 0; i < steps; i++) {
    const [gx, gy] = gradient(f, x, y);
    // heavy-ball momentum (β = 0 is plain descent): v ← βv − lr∇f, p ← p + v
    vx = beta * vx - lr * gx;
    vy = beta * vy - lr * gy;
    x += vx;
    y += vy;
    if (!Number.isFinite(x) || !Number.isFinite(y) || Math.abs(x) > bound || Math.abs(y) > bound) {
      diverged = true;
      break;
    }
    pts.push([x, y]);
  }
  return { pts, diverged };
}

// ---------- grids, contours ----------
/** Sample f on an (n+1)×(n+1) grid. values[j*(n+1)+i] = f(x_i, y_j). Non-finite → NaN. */
export function sampleGrid(f: Fn2, xr: Range, yr: Range, n: number) {
  const values = new Float64Array((n + 1) * (n + 1));
  let min = Infinity;
  let max = -Infinity;
  for (let j = 0; j <= n; j++)
    for (let i = 0; i <= n; i++) {
      const v = f(xr[0] + ((xr[1] - xr[0]) * i) / n, yr[0] + ((yr[1] - yr[0]) * j) / n);
      const z = Number.isFinite(v) ? v : NaN;
      values[j * (n + 1) + i] = z;
      if (z < min) min = z;
      if (z > max) max = z;
    }
  if (!Number.isFinite(min)) min = max = 0;
  return { values, n, min, max };
}

/** `count` evenly spaced levels strictly inside (min, max). */
export function contourLevels(min: number, max: number, count: number) {
  return Array.from({ length: count }, (_, k) => min + ((max - min) * (k + 1)) / (count + 1));
}

/** Marching squares: segments [x1, y1, x2, y2] (in x/y units) where the sampled grid crosses `level`. */
export function contourSegments(grid: { values: Float64Array; n: number }, xr: Range, yr: Range, level: number) {
  const { values, n } = grid;
  const out: [number, number, number, number][] = [];
  const dx = (xr[1] - xr[0]) / n;
  const dy = (yr[1] - yr[0]) / n;
  const at = (i: number, j: number) => values[j * (n + 1) + i] - level;
  for (let j = 0; j < n; j++)
    for (let i = 0; i < n; i++) {
      const c = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
      if (c.some((v) => Number.isNaN(v))) continue;
      const x0 = xr[0] + i * dx;
      const y0 = yr[0] + j * dy;
      // edge k goes from corner k to corner k+1 (0: bottom, 1: right, 2: top, 3: left)
      const corner: Vec2[] = [
        [x0, y0],
        [x0 + dx, y0],
        [x0 + dx, y0 + dy],
        [x0, y0 + dy],
      ];
      const hits: Vec2[] = [];
      for (let k = 0; k < 4; k++) {
        const a = c[k];
        const b = c[(k + 1) % 4];
        if ((a < 0) !== (b < 0)) {
          const t = a / (a - b);
          const [ax, ay] = corner[k];
          const [bx, by] = corner[(k + 1) % 4];
          hits.push([ax + t * (bx - ax), ay + t * (by - ay)]);
        }
      }
      if (hits.length === 2) out.push([hits[0][0], hits[0][1], hits[1][0], hits[1][1]]);
      else if (hits.length === 4) {
        out.push([hits[0][0], hits[0][1], hits[1][0], hits[1][1]]);
        out.push([hits[2][0], hits[2][1], hits[3][0], hits[3][1]]);
      }
    }
  return out;
}

// ---------- double integrals ----------
export type Column = { x: number; y: number; w: number; h: number; z: number };
/** n×n Riemann columns over a rectangle, height sampled at each cell's midpoint (or lower-left corner). */
export function riemann2(f: Fn2, xr: Range, yr: Range, n: number, mode: "mid" | "corner" = "mid") {
  const w = (xr[1] - xr[0]) / n;
  const h = (yr[1] - yr[0]) / n;
  const off = mode === "mid" ? 0.5 : 0;
  const cells: Column[] = [];
  let sum = 0;
  for (let j = 0; j < n; j++)
    for (let i = 0; i < n; i++) {
      const x = xr[0] + i * w;
      const y = yr[0] + j * h;
      const z = f(x + off * w, y + off * h);
      cells.push({ x, y, w, h, z });
      if (Number.isFinite(z)) sum += z * w * h;
    }
  return { cells, sum };
}

/** ∬ f dA over a rectangle (midpoint rule, n×n). Optional mask keeps only points inside a region. */
export function integrate2(f: Fn2, xr: Range, yr: Range, n = 200, mask?: (x: number, y: number) => boolean) {
  const w = (xr[1] - xr[0]) / n;
  const h = (yr[1] - yr[0]) / n;
  let s = 0;
  for (let j = 0; j < n; j++)
    for (let i = 0; i < n; i++) {
      const x = xr[0] + (i + 0.5) * w;
      const y = yr[0] + (j + 0.5) * h;
      if (mask && !mask(x, y)) continue;
      const z = f(x, y);
      if (Number.isFinite(z)) s += z;
    }
  return s * w * h;
}

// ---------- ODEs / trajectories ----------
/** One classical Runge–Kutta step for p' = F(p). */
export function rk4(F: Field, [x, y]: Vec2, dt: number): Vec2 {
  const [k1x, k1y] = F(x, y);
  const [k2x, k2y] = F(x + (dt / 2) * k1x, y + (dt / 2) * k1y);
  const [k3x, k3y] = F(x + (dt / 2) * k2x, y + (dt / 2) * k2y);
  const [k4x, k4y] = F(x + dt * k3x, y + dt * k3y);
  return [x + (dt / 6) * (k1x + 2 * k2x + 2 * k3x + k4x), y + (dt / 6) * (k1y + 2 * k2y + 2 * k3y + k4y)];
}

/**
 * RK4 trajectory from p0 (use negative dt to go backwards in time). Stops when it leaves the
 * box `bounds` (expanded by 10%), becomes non-finite, or stops moving (a rest point).
 */
export function trajectory(F: Field, p0: Vec2, { dt = 0.02, steps = 600, bounds }: { dt?: number; steps?: number; bounds?: { x: Range; y: Range } } = {}) {
  const pts: Vec2[] = [p0];
  let p = p0;
  const bx = bounds ? (bounds.x[1] - bounds.x[0]) * 0.1 : 0;
  const by = bounds ? (bounds.y[1] - bounds.y[0]) * 0.1 : 0;
  for (let i = 0; i < steps; i++) {
    const q = rk4(F, p, dt);
    if (!Number.isFinite(q[0]) || !Number.isFinite(q[1])) break;
    if (bounds && (q[0] < bounds.x[0] - bx || q[0] > bounds.x[1] + bx || q[1] < bounds.y[0] - by || q[1] > bounds.y[1] + by)) {
      pts.push(q);
      break;
    }
    pts.push(q);
    if (Math.hypot(q[0] - p[0], q[1] - p[1]) < 1e-7) break;
    p = q;
  }
  return pts;
}

// ---------- paths & line integrals ----------
/**
 * A curve for line integrals. Closed shapes run counter-clockwise (positive orientation).
 *  - circle: center c, radius r          - rect: corner c (lower-left), width w, height h
 *  - line:   from a to b                 - arc: center c, radius r, angles from..to (radians)
 */
export type PathSpec =
  | { kind: "circle"; c: Vec2; r: number }
  | { kind: "rect"; c: Vec2; w: number; h: number }
  | { kind: "line"; a: Vec2; b: Vec2 }
  | { kind: "arc"; c: Vec2; r: number; from: number; to: number };

export const isClosed = (p: PathSpec) => p.kind === "circle" || p.kind === "rect";

/** Sample a path into `n` segments (n+1 points; closed paths repeat the first point at the end). */
export function pathPoints(p: PathSpec, n = 240): Vec2[] {
  const pts: Vec2[] = [];
  if (p.kind === "circle" || p.kind === "arc") {
    const [a, b] = p.kind === "circle" ? [0, 2 * Math.PI] : [p.from, p.to];
    for (let i = 0; i <= n; i++) {
      const t = a + ((b - a) * i) / n;
      pts.push([p.c[0] + p.r * Math.cos(t), p.c[1] + p.r * Math.sin(t)]);
    }
  } else if (p.kind === "line") {
    for (let i = 0; i <= n; i++) pts.push([p.a[0] + ((p.b[0] - p.a[0]) * i) / n, p.a[1] + ((p.b[1] - p.a[1]) * i) / n]);
  } else {
    const [x0, y0] = p.c;
    const corners: Vec2[] = [
      [x0, y0],
      [x0 + p.w, y0],
      [x0 + p.w, y0 + p.h],
      [x0, y0 + p.h],
      [x0, y0],
    ];
    const per = Math.max(1, Math.round(n / 4));
    for (let k = 0; k < 4; k++)
      for (let i = 0; i < per; i++) {
        const [ax, ay] = corners[k];
        const [bx, by] = corners[k + 1];
        pts.push([ax + ((bx - ax) * i) / per, ay + ((by - ay) * i) / per]);
      }
    pts.push([x0, y0]);
  }
  return pts;
}

/**
 * Line integrals along a polyline (midpoint rule per segment):
 *  work = ∫ F · dr = ∫ P dx + Q dy  (circulation when closed)
 *  flux = ∫ F · n ds = ∫ P dy − Q dx (outward flux for a counter-clockwise closed curve)
 *  running[i] = work accumulated up to point i; length = arc length.
 */
export function lineIntegral(F: Field, pts: Vec2[]) {
  let work = 0;
  let flux = 0;
  let length = 0;
  const running = [0];
  for (let i = 0; i + 1 < pts.length; i++) {
    const [x1, y1] = pts[i];
    const [x2, y2] = pts[i + 1];
    const [P, Q] = F((x1 + x2) / 2, (y1 + y2) / 2);
    const dx = x2 - x1;
    const dy = y2 - y1;
    work += P * dx + Q * dy;
    flux += P * dy - Q * dx;
    length += Math.hypot(dx, dy);
    running.push(work);
  }
  return { work, flux, length, running };
}

/** Membership test for the region enclosed by a closed path. */
export function insidePath(p: PathSpec): ((x: number, y: number) => boolean) | null {
  if (p.kind === "circle") return (x, y) => (x - p.c[0]) ** 2 + (y - p.c[1]) ** 2 <= p.r * p.r;
  if (p.kind === "rect") return (x, y) => x >= p.c[0] && x <= p.c[0] + p.w && y >= p.c[1] && y <= p.c[1] + p.h;
  return null;
}

/** Bounding box of a closed path's region. */
export function pathBox(p: PathSpec): { x: Range; y: Range } {
  if (p.kind === "rect") return { x: [p.c[0], p.c[0] + p.w], y: [p.c[1], p.c[1] + p.h] };
  if (p.kind === "line") return { x: [Math.min(p.a[0], p.b[0]), Math.max(p.a[0], p.b[0])], y: [Math.min(p.a[1], p.b[1]), Math.max(p.a[1], p.b[1])] };
  return { x: [p.c[0] - p.r, p.c[0] + p.r], y: [p.c[1] - p.r, p.c[1] + p.r] };
}

/** ∬ g dA over a disk (polar midpoint rule — accurate for smooth g, no jagged edge). */
export function integrateDisk(g: Fn2, c: Vec2, r: number, nr = 40, nt = 96) {
  let s = 0;
  const dr = r / nr;
  const dt = (2 * Math.PI) / nt;
  for (let i = 0; i < nr; i++) {
    const rho = (i + 0.5) * dr;
    for (let j = 0; j < nt; j++) {
      const t = (j + 0.5) * dt;
      const v = g(c[0] + rho * Math.cos(t), c[1] + rho * Math.sin(t));
      if (Number.isFinite(v)) s += v * rho;
    }
  }
  return s * dr * dt;
}

/** ∬ (curl F) dA and ∬ (div F) dA over the region inside a closed path (Green's theorem's right-hand sides). */
export function regionIntegrals(F: Field, p: PathSpec, n = 80) {
  const cg: Fn2 = (x, y) => curl(F, x, y);
  const dg: Fn2 = (x, y) => divergence(F, x, y);
  if (p.kind === "circle") return { curl: integrateDisk(cg, p.c, p.r), div: integrateDisk(dg, p.c, p.r) };
  const box = pathBox(p);
  return { curl: integrate2(cg, box.x, box.y, n), div: integrate2(dg, box.x, box.y, n) };
}

/** Split a rectangle into k×k cells; each cell's own counter-clockwise circulation. Their sum = the big loop's. */
export function cellCirculations(F: Field, rect: { c: Vec2; w: number; h: number }, k: number, per = 40) {
  const cw = rect.w / k;
  const ch = rect.h / k;
  const cells: { x: number; y: number; w: number; h: number; circ: number }[] = [];
  for (let j = 0; j < k; j++)
    for (let i = 0; i < k; i++) {
      const c: Vec2 = [rect.c[0] + i * cw, rect.c[1] + j * ch];
      const circ = lineIntegral(F, pathPoints({ kind: "rect", c, w: cw, h: ch }, per)).work;
      cells.push({ x: c[0], y: c[1], w: cw, h: ch, circ });
    }
  return cells;
}

// ---------- maps ----------
/** Polar map (r, θ) → (r cos θ, r sin θ); |J| = r. */
export const polarMap: Map2 = (r, t) => [r * Math.cos(t), r * Math.sin(t)];
/** Blend identity → map: (1−t)(u,v) + t·m(u,v). */
export const morphMap = (m: Map2, t: number): Map2 => (u, v) => {
  const [x, y] = m(u, v);
  return [(1 - t) * u + t * x, (1 - t) * v + t * y];
};
