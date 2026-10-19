import { describe, expect, it } from "vitest";
import {
  addVelocities,
  angMom,
  boost,
  boostMatrix,
  circlePoly,
  circularSpeed,
  contractedLength,
  deflection,
  gammaOf,
  hamFlow,
  hamStep,
  hamiltonian,
  integrateOrbit,
  interval,
  intervalKind,
  lagrangian,
  lightDeflection,
  orbitEnergy,
  pendulumPeriod,
  perihelionAdvance,
  perihelionShift,
  polygonArea,
  properTime,
  rapidity,
  refinePoly,
  stepJacobianDet,
  type OrbitState,
  type P2,
} from "@/lib/math/physics";

describe("Hamiltonian mechanics", () => {
  it("H = T + V, L = T − V", () => {
    expect(hamiltonian("oscillator", 1, 0, 2)).toBeCloseTo(2);
    expect(hamiltonian("pendulum", Math.PI, 0, 1)).toBeCloseTo(2);
    expect(lagrangian("oscillator", 1, 2, 1)).toBeCloseTo(2 - 0.5);
  });

  it("leapfrog conserves energy over a long run (no drift)", () => {
    for (const sys of ["oscillator", "pendulum"] as const) {
      const run = hamFlow(sys, 2, 0, 0.05, 200_000); // 10 000 time units ≈ 1500 periods
      const E0 = hamiltonian(sys, 2, 0);
      let maxErr = 0;
      for (let i = 0; i < run.length; i += 50) maxErr = Math.max(maxErr, Math.abs(hamiltonian(sys, run[i][0], run[i][1]) - E0));
      expect(maxErr / E0).toBeLessThan(2e-3);
      const last = run[run.length - 1];
      expect(Math.abs(hamiltonian(sys, last[0], last[1]) - E0) / E0).toBeLessThan(2e-3);
    }
  });

  it("explicit Euler pumps energy into the oscillator", () => {
    const run = hamFlow("oscillator", 1, 0, 0.05, 2000, 1, "euler");
    const last = run[run.length - 1];
    // each step multiplies H by exactly 1 + dt²
    expect(hamiltonian("oscillator", last[0], last[1])).toBeCloseTo(0.5 * (1 + 0.0025) ** 2000, 6);
  });

  it("leapfrog step has Jacobian determinant 1 (symplectic); Euler does not", () => {
    for (const [q, p] of [[0.3, 0.1], [2.5, -1], [-1, 1.7]] as P2[]) {
      expect(stepJacobianDet("pendulum", q, p, 0.1)).toBeCloseTo(1, 7);
      expect(stepJacobianDet("oscillator", q, p, 0.1)).toBeCloseTo(1, 7);
    }
    expect(stepJacobianDet("oscillator", 1, 0, 0.1, 1, "euler")).toBeCloseTo(1.01, 7);
  });

  it("leapfrog preserves the area of a blob carried by the pendulum flow", () => {
    let poly = circlePoly(1, 0.5, 0.4, 200);
    const A0 = polygonArea(poly);
    expect(A0).toBeCloseTo(Math.PI * 0.16, 2);
    for (let k = 0; k < 400; k++) {
      poly = refinePoly(poly, 0.05, 20000).map(([q, p]) => hamStep("pendulum", q, p, 0.02));
    }
    expect(Math.abs(polygonArea(poly) / A0 - 1)).toBeLessThan(5e-3);
  });

  it("Euler grows the oscillator blob area by (1 + dt²)ⁿ", () => {
    let poly = circlePoly(0, 0, 0.5, 64);
    const A0 = polygonArea(poly);
    for (let k = 0; k < 300; k++) poly = poly.map(([q, p]) => hamStep("oscillator", q, p, 0.05, 1, "euler"));
    expect(polygonArea(poly) / A0).toBeCloseTo(1.0025 ** 300, 6);
  });

  it("pendulum period → 2π for small swings and grows with amplitude", () => {
    expect(pendulumPeriod(1e-4)).toBeCloseTo(2 * Math.PI, 6);
    expect(pendulumPeriod(Math.PI / 2)).toBeCloseTo(7.4163, 3);
  });
});

describe("special relativity", () => {
  it("γ and rapidity", () => {
    expect(gammaOf(0.6)).toBeCloseTo(1.25);
    expect(gammaOf(0.8)).toBeCloseTo(5 / 3);
    expect(Math.tanh(rapidity(0.5))).toBeCloseTo(0.5);
  });

  it("boost preserves the interval t² − x²", () => {
    const events = [{ t: 3, x: 1 }, { t: 1, x: 4 }, { t: -2, x: 2 }, { t: 5, x: 5 }];
    for (const v of [-0.95, -0.3, 0.2, 0.6, 0.99]) {
      for (const e of events) expect(interval(boost(v, e))).toBeCloseTo(interval(e), 9);
    }
    expect(intervalKind({ t: 3, x: 1 })).toBe("timelike");
    expect(intervalKind({ t: 1, x: 4 })).toBe("spacelike");
    expect(intervalKind({ t: 5, x: 5 })).toBe("lightlike");
  });

  it("matrix has determinant 1 and matches boost()", () => {
    const m = boostMatrix(0.6);
    expect(m[0][0] * m[1][1] - m[0][1] * m[1][0]).toBeCloseTo(1);
    const e = boost(0.6, { t: 2, x: 1 });
    expect(e.t).toBeCloseTo(m[0][0] * 2 + m[0][1] * 1);
    expect(e.x).toBeCloseTo(m[1][0] * 2 + m[1][1] * 1);
  });

  it("two boosts compose into one boost at the relativistic sum", () => {
    const e = { t: 1.7, x: -0.4 };
    for (const [u, v] of [[0.5, 0.5], [0.9, 0.9], [0.3, -0.7]]) {
      const two = boost(v, boost(u, e));
      const one = boost(addVelocities(u, v), e);
      expect(two.t).toBeCloseTo(one.t, 9);
      expect(two.x).toBeCloseTo(one.x, 9);
      expect(rapidity(addVelocities(u, v))).toBeCloseTo(rapidity(u) + rapidity(v), 9);
    }
    expect(addVelocities(0.5, 0.5)).toBeCloseTo(0.8);
    expect(addVelocities(0.9, 1)).toBeCloseTo(1);
  });

  it("simultaneity, time dilation and length contraction", () => {
    const A = boost(0.6, { t: 2, x: -2 });
    const B = boost(0.6, { t: 2, x: 2 });
    expect(A.t - B.t).toBeCloseTo(1.25 * 0.6 * 4); // 3
    expect(properTime(10, 0.6)).toBeCloseTo(8);
    expect(contractedLength(10, 0.8)).toBeCloseTo(6);
    // a clock at rest in the moving frame: its tick at t' = 1 happens at lab time γ
    const tick = boost(-0.6, { t: 1, x: 0 });
    expect(tick.t).toBeCloseTo(1.25);
    expect(tick.x).toBeCloseTo(0.75);
  });
});

describe("orbits & geodesics", () => {
  const start = (r: number, v: number, angle = Math.PI / 2): OrbitState => ({ x: r, y: 0, vx: v * Math.cos(angle), vy: v * Math.sin(angle) });

  it("Newtonian and Schwarzschild orbits conserve energy and angular momentum", () => {
    for (const g of ["newton", "gr"] as const) {
      const s0 = start(20, 0.25);
      const { states, captured } = integrateOrbit(g, s0, 1, 0.05, 100_000);
      expect(captured).toBe(false);
      const E0 = orbitEnergy(g, s0, 1);
      const L0 = angMom(s0);
      let dE = 0;
      let dL = 0;
      for (let i = 0; i < states.length; i += 97) {
        dE = Math.max(dE, Math.abs(orbitEnergy(g, states[i], 1) - E0));
        dL = Math.max(dL, Math.abs(angMom(states[i]) - L0));
      }
      expect(dE / Math.abs(E0)).toBeLessThan(1e-3);
      expect(dL).toBeLessThan(1e-9);
    }
  });

  it("circular orbits stay circular", () => {
    for (const g of ["newton", "gr"] as const) {
      const r = 12;
      const { pts } = integrateOrbit(g, start(r, circularSpeed(g, 1, r)), 1, 0.02, 20000);
      for (const [x, y] of pts) expect(Math.abs(Math.hypot(x, y) - r)).toBeLessThan(1e-3);
    }
  });

  it("GR perihelion advances by ≈ 6πM²/L² per orbit; Newton does not precess", () => {
    const s0 = start(300, 0.05); // aphelion start of a bound, mildly eccentric, weak-field orbit
    const L = angMom(s0);
    const perihelia = (g: "newton" | "gr") => {
      const { pts } = integrateOrbit(g, s0, 1, 0.2, 300_000);
      const out: number[] = [];
      const r = pts.map(([x, y]) => Math.hypot(x, y));
      for (let i = 1; i < r.length - 1; i++) if (r[i] < r[i - 1] && r[i] <= r[i + 1]) out.push(Math.atan2(pts[i][1], pts[i][0]));
      return out;
    };
    const unwrap = (a: number) => Math.atan2(Math.sin(a), Math.cos(a));
    const pn = perihelia("newton");
    expect(Math.abs(unwrap(pn[1] - pn[0]))).toBeLessThan(2e-3);
    const pg = perihelia("gr");
    const adv = unwrap(pg[1] - pg[0]);
    const pred = perihelionAdvance(1, L);
    expect(Math.abs(adv - pred) / pred).toBeLessThan(0.08);
  });

  it("perihelionShift agrees with the weak-field formula and does not fold shifts above 180°", () => {
    const s0 = start(300, 0.05);
    const { pts } = integrateOrbit("gr", s0, 1, 0.2, 300_000);
    const pred = perihelionAdvance(1, angMom(s0));
    expect(Math.abs(perihelionShift(pts) - pred) / pred).toBeLessThan(0.08);
    // synthetic rosette r = 2 − cos(kφ) with k = 0.5: pericentres 4π apart → shift 2π (360°)
    const ros: [number, number][] = Array.from({ length: 4000 }, (_, i) => {
      const phi = (i / 4000) * 10 * Math.PI;
      const r = 2 - Math.cos(0.5 * phi);
      return [r * Math.cos(phi), r * Math.sin(phi)];
    });
    expect(perihelionShift(ros)).toBeCloseTo(2 * Math.PI, 2);
    expect(perihelionShift([[1, 0], [0, 1], [-1, 0]])).toBeNaN();
  });

  it("light bends by 4M/b in GR, half of that for a Newtonian corpuscle", () => {
    const b = 60;
    const s0: OrbitState = { x: -3000, y: b, vx: 1, vy: 0 };
    for (const g of ["newton", "gr"] as const) {
      const { states } = integrateOrbit(g, s0, 1, 0.5, 20000, { light: true, rMax: 3200 });
      const d = Math.abs(deflection(states));
      expect(Math.abs(d - lightDeflection(g, 1, b)) / lightDeflection(g, 1, b)).toBeLessThan(0.06);
    }
  });

  it("light aimed inside the photon sphere is captured", () => {
    const s0: OrbitState = { x: -200, y: 4, vx: 1, vy: 0 }; // b = 4 < 3√3
    const r = integrateOrbit("gr", s0, 1, 0.05, 20000, { light: true });
    expect(r.captured).toBe(true);
  });
});
