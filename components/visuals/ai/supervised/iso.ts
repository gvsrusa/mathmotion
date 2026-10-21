// Shared helper for the supervised visuals (not a visual itself): a tiny orthographic "3D" projection for
// wireframe surfaces drawn in SVG (RegressionBowl's loss bowl, SigmoidSurface's probability ramp).

export type Iso = {
  /** project data (u, v, z) → SVG (x, y) */
  p: (u: number, v: number, z: number) => [number, number];
};

/**
 * Orthographic camera. (u, v) live in the box ur × vr and are normalised to [−1, 1]; z is normalised by zr.
 * `yaw` turns the floor (radians), `tilt` is the camera elevation (radians). The picture is centred in W×H.
 */
export function makeIso(ur: [number, number], vr: [number, number], zr: [number, number], W: number, H: number, yaw: number, tilt = 0.55, zScale = 0.75): Iso {
  const cu = (ur[0] + ur[1]) / 2;
  const cv = (vr[0] + vr[1]) / 2;
  const hu = (ur[1] - ur[0]) / 2;
  const hv = (vr[1] - vr[0]) / 2;
  const co = Math.cos(yaw);
  const si = Math.sin(yaw);
  const ct = Math.cos(tilt);
  const st = Math.sin(tilt);
  const S = Math.min(W / 2.9, H / (2 * st * 1.42 + 2 * zScale * ct + 0.2));
  const zMid = zScale * ct;
  return {
    p: (u, v, z) => {
      const a = (u - cu) / hu;
      const b = (v - cv) / hv;
      const X = a * co - b * si;
      const Y = a * si + b * co;
      const zn = ((Math.min(Math.max(z, zr[0]), zr[1]) - zr[0]) / (zr[1] - zr[0])) * 2 - 1;
      return [W / 2 + S * X, H / 2 + S * (-Y * st - zn * zScale * ct + zMid * 0.15)];
    },
  };
}

/** Wireframe of z = f(u, v): `n` lines in each direction, `m` samples per line, as one SVG path string per family. */
export function wireframe(f: (u: number, v: number) => number, ur: [number, number], vr: [number, number], iso: Iso, n = 16, m = 28): [string, string] {
  const fam = (alongU: boolean) => {
    let d = "";
    for (let i = 0; i <= n; i++) {
      const t = i / n;
      for (let j = 0; j <= m; j++) {
        const s = j / m;
        const u = alongU ? ur[0] + s * (ur[1] - ur[0]) : ur[0] + t * (ur[1] - ur[0]);
        const v = alongU ? vr[0] + t * (vr[1] - vr[0]) : vr[0] + s * (vr[1] - vr[0]);
        const [x, y] = iso.p(u, v, f(u, v));
        d += `${j ? "L" : "M"}${x.toFixed(1)} ${y.toFixed(1)}`;
      }
    }
    return d;
  };
  return [fam(true), fam(false)];
}
