// Heat-grid simulation state shared by the Web Worker (heat.worker.ts) and the main-thread fallback.
// Not a visual (no .tsx, no @visual line).
import { heatStep1D, heatStep2D, total, type HeatBC } from "@/lib/math/pde";

export type HeatMsg =
  | { cmd: "init"; w: number; h: number; u: Float64Array; bc: HeatBC; edge: number; r: number }
  | { cmd: "cfg"; bc: HeatBC; edge: number }
  | { cmd: "paint"; x: number; y: number; rad: number; v: number }
  | { cmd: "set"; u: Float64Array }
  | { cmd: "step"; n: number };
export type HeatSnap = { u: Float32Array; steps: number; total: number; min: number; max: number; worker?: boolean };

export class HeatEngine {
  w = 1;
  h = 1;
  u = new Float64Array(1);
  tmp = new Float64Array(1);
  bc: HeatBC = "insulated";
  edge = 0;
  r = 0.24;
  steps = 0;

  handle(m: HeatMsg): HeatSnap {
    if (m.cmd === "init") {
      this.w = m.w;
      this.h = m.h;
      this.u = Float64Array.from(m.u);
      this.tmp = new Float64Array(m.u.length);
      this.bc = m.bc;
      this.edge = m.edge;
      this.r = m.r;
      this.steps = 0;
    } else if (m.cmd === "cfg") {
      this.bc = m.bc;
      this.edge = m.edge;
    } else if (m.cmd === "set") {
      this.u = Float64Array.from(m.u);
      this.steps = 0;
    } else if (m.cmd === "paint") this.paint(m.x, m.y, m.rad, m.v);
    else if (m.cmd === "step") for (let s = 0; s < m.n; s++) this.step();
    return this.snap();
  }

  /** Blend cells within `rad` of (x, y) towards temperature v (soft edge). */
  paint(x: number, y: number, rad: number, v: number) {
    const r2 = rad * rad;
    for (let j = Math.max(0, Math.floor(y - rad)); j <= Math.min(this.h - 1, Math.ceil(y + rad)); j++)
      for (let i = Math.max(0, Math.floor(x - rad)); i <= Math.min(this.w - 1, Math.ceil(x + rad)); i++) {
        const d2 = (i - x) ** 2 + (this.h === 1 ? 0 : (j - y) ** 2);
        if (d2 > r2) continue;
        const k = 1 - Math.sqrt(d2) / (rad + 1e-9);
        const a = Math.min(1, 0.35 + k);
        const idx = j * this.w + i;
        this.u[idx] = this.u[idx] * (1 - a) + v * a;
      }
  }

  step() {
    if (this.h === 1) heatStep1D(this.u, this.r, this.bc, this.edge, this.tmp);
    else heatStep2D(this.u, this.w, this.h, this.r, this.bc, this.edge, undefined, this.tmp);
    [this.u, this.tmp] = [this.tmp, this.u];
    this.steps++;
  }

  snap(): HeatSnap {
    let min = Infinity;
    let max = -Infinity;
    for (let i = 0; i < this.u.length; i++) {
      if (this.u[i] < min) min = this.u[i];
      if (this.u[i] > max) max = this.u[i];
    }
    return { u: Float32Array.from(this.u), steps: this.steps, total: total(this.u), min, max };
  }
}
