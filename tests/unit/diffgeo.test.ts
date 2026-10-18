import { describe, expect, it } from "vitest";
import {
  curvatureFD, exactK, frenet, haversineKm, helix, holonomy, latitudeLoop, lune, planeCurve, planeFrame, stereoN,
  stereoNInv, stereoS, stereo3N, stereo3NInv, stereo3S, surface, surfaceCurvature, transition3, transitionNS, wrapPi,
  type SurfaceName,
} from "@/lib/math/diffgeo";

describe("plane curves", () => {
  it("a circle of radius r has curvature 1/r everywhere", () => {
    for (const r of [0.5, 1, 2, 3]) {
      const c = planeCurve("circle", r);
      for (const t of [0, 0.7, 2, 4]) {
        expect(planeFrame(c, t).k).toBeCloseTo(1 / r, 12);
        expect(planeFrame(c, t).radius).toBeCloseTo(r, 12);
        const ctr = planeFrame(c, t).center!;
        expect(Math.hypot(ctr[0], ctr[1])).toBeLessThan(1e-12); // osculating circle = the circle itself
      }
    }
  });
  it("parabola y = x²/(2a) has κ = 1/a at the vertex; ellipse & cycloid match finite differences", () => {
    expect(planeFrame(planeCurve("parabola", 2), 0).k).toBeCloseTo(0.5, 12);
    expect(planeFrame(planeCurve("parabola", 1), 1).k).toBeCloseTo(1 / 2 ** 1.5, 12);
    for (const name of ["ellipse", "cycloid", "sine"] as const) {
      const c = planeCurve(name, 1);
      for (const t of [0.4, 1.3, 2.5]) expect(planeFrame(c, t).k).toBeCloseTo(curvatureFD(c.r, t), 5);
    }
    // ellipse with semi-axes 2, 1: κ = 2 at (2, 0) and 1/4 at (0, 1)
    expect(planeFrame(planeCurve("ellipse", 1), 0).k).toBeCloseTo(2, 12);
    expect(planeFrame(planeCurve("ellipse", 1), Math.PI / 2).k).toBeCloseTo(0.25, 12);
    // cycloid: κ = 1/(4a sin(t/2)) in absolute value (curves downward → negative)
    expect(Math.abs(planeFrame(planeCurve("cycloid", 1), Math.PI).k)).toBeCloseTo(0.25, 12);
  });
  it("helix: κ = a/(a²+b²), τ = b/(a²+b²), Frenet frame orthonormal", () => {
    const [a, b] = [1, 0.5];
    const h = helix(a, b);
    const f = frenet(h.d1(1), h.d2(1), h.d3(1));
    expect(f.kappa).toBeCloseTo(a / (a * a + b * b), 12);
    expect(f.tau).toBeCloseTo(b / (a * a + b * b), 12);
    const d = (u: number[], v: number[]) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    expect(d(f.T, f.N)).toBeCloseTo(0, 12);
    expect(d(f.N, f.B)).toBeCloseTo(0, 12);
    expect(d(f.B, f.B)).toBeCloseTo(1, 12);
  });
});

describe("surfaces", () => {
  it("Gaussian curvature of a sphere of radius R is 1/R², mean curvature ±1/R", () => {
    for (const R of [0.5, 1, 2]) {
      const S = surface("sphere", R);
      for (const [u, v] of [[0.5, 0.3], [1.5, 2], [2.4, 5]]) {
        const c = surfaceCurvature(S.X, u, v);
        expect(c.K).toBeCloseTo(1 / (R * R), 4);
        expect(Math.abs(c.H)).toBeCloseTo(1 / R, 4);
      }
    }
  });
  it("matches the closed forms for every preset", () => {
    const names: SurfaceName[] = ["cylinder", "plane", "torus", "helicoid", "catenoid", "saddle", "paraboloid"];
    for (const name of names) {
      const S = surface(name, 1);
      for (const u of [-0.6, 0.3, 0.9]) {
        const uu = name === "torus" ? u + 1 : u;
        expect(surfaceCurvature(S.X, uu, 0.0).K).toBeCloseTo(exactK(name, 1, uu), 4);
      }
    }
    // saddle z = x² − y² (a = ½): K = −4 at the origin
    expect(surfaceCurvature(surface("saddle", 0.5).X, 0, 0).K).toBeCloseTo(-4, 4);
  });
  it("minimal surfaces (helicoid, catenoid) have H = 0; developable cylinder has K = 0", () => {
    for (const name of ["helicoid", "catenoid"] as const) expect(surfaceCurvature(surface(name, 1).X, 0.4, 1.1).H).toBeCloseTo(0, 4);
    expect(surfaceCurvature(surface("cylinder", 2).X, 0.3, 1).K).toBeCloseTo(0, 6);
  });
});

describe("charts", () => {
  it("circle stereographic charts: inverse and transition s = 1/t", () => {
    for (const t of [-3, -0.5, 0.2, 1, 4]) {
      const p = stereoNInv(t);
      expect(Math.hypot(...p)).toBeCloseTo(1, 12);
      expect(stereoN(p)).toBeCloseTo(t, 12);
      expect(stereoS(p)).toBeCloseTo(transitionNS(t), 12);
    }
  });
  it("sphere stereographic charts: transition w ↦ w/|w|²", () => {
    for (const w of [[0.5, 0.2], [-1, 2], [3, -0.1]] as [number, number][]) {
      const p = stereo3NInv(w);
      expect(Math.hypot(...p)).toBeCloseTo(1, 12);
      const s = stereo3S(p), tr = transition3(stereo3N(p));
      expect(s[0]).toBeCloseTo(tr[0], 12);
      expect(s[1]).toBeCloseTo(tr[1], 12);
    }
  });
});

describe("geodesics & parallel transport on the unit sphere", () => {
  it("transport around a latitude circle rotates by the enclosed area 2π(1 − cos θ₀) (mod 2π)", () => {
    for (const colat of [0.3, Math.PI / 3, Math.PI / 2, 2]) {
      const hol = holonomy(latitudeLoop(colat, 4000));
      expect(Math.abs(wrapPi(hol - 2 * Math.PI * (1 - Math.cos(colat))))).toBeLessThan(2e-3);
    }
  });
  it("geodesic triangle with angle α at the pole: holonomy = area = α", () => {
    for (const a of [Math.PI / 6, Math.PI / 2, 2]) expect(holonomy(lune(a, 400))).toBeCloseTo(a, 6);
  });
  it("haversine distances", () => {
    expect(haversineKm(0, 0, 0, 90)).toBeCloseTo((Math.PI / 2) * 6371, 6);
    // London → New York ≈ 5570 km
    expect(Math.abs(haversineKm(51.5074, -0.1278, 40.7128, -74.006) - 5570)).toBeLessThan(15);
  });
});
