"use client";
import { useDeferredValue, useMemo, useState } from "react";
import { compile, complex, type Complex as MComplex } from "mathjs";
import { Frame } from "@/components/visuals/shared";

const N = 13;
const SPAN = 2;

/** Apply f(z) to a square grid and draw where the grid lines go (conformal maps keep right angles). */
export function ComplexMapper() {
  const [src, setSrc] = useState("z^2");
  const expr = useDeferredValue(src);
  const lines = useMemo(() => {
    let f: (x: number, y: number) => [number, number];
    try {
      const code = compile(expr.replace(/π/g, "pi"));
      f = (x, y) => {
        const v = code.evaluate({ z: complex(x, y) }) as MComplex | number;
        return typeof v === "number" ? [v, 0] : [v.re, v.im];
      };
      f(0.3, 0.2);
    } catch {
      return null;
    }
    const out: { d: string; dir: "h" | "v" }[] = [];
    for (let i = 0; i < N; i++) {
      const c = -SPAN + (2 * SPAN * i) / (N - 1);
      for (const dir of ["h", "v"] as const) {
        const pts: string[] = [];
        for (let j = 0; j <= 80; j++) {
          const s = -SPAN + (2 * SPAN * j) / 80;
          const [u, v] = dir === "h" ? f(s, c) : f(c, s);
          if (Number.isFinite(u) && Number.isFinite(v) && Math.abs(u) < 50 && Math.abs(v) < 50) pts.push(`${(u * 50).toFixed(1)},${(-v * 50).toFixed(1)}`);
        }
        if (pts.length > 1) out.push({ d: "M" + pts.join(" L"), dir });
      }
    }
    return out;
  }, [expr]);

  return (
    <section aria-labelledby="cmap-h">
      <h2 id="cmap-h" className="text-xl font-semibold">Complex-plane mapper</h2>
      <label className="mt-2 flex items-center gap-2 font-mono">
        <span>f(z) =</span>
        <input value={src} onChange={(e) => setSrc(e.target.value)} aria-label="f of z" className="flex-1 rounded-lg border border-line bg-surface px-3 py-2" />
      </label>
      <p className="mt-1 text-sm text-muted">Try z^2, exp(z), 1/z, z^3 - z, sin(z), i*z. Blue = horizontal lines, green = vertical lines of the square −2…2.</p>
      <Frame title={`Image of a grid under f(z) = ${expr}`} desc="Grid lines of the square from −2 to 2, after applying f.">
        {lines ? (
          <svg viewBox="-260 -260 520 520" className="mx-auto w-full max-w-lg">
            <line x1={-260} x2={260} y1={0} y2={0} stroke="var(--line)" />
            <line y1={-260} y2={260} x1={0} x2={0} stroke="var(--line)" />
            {lines.map((l, i) => (
              <path key={i} d={l.d} fill="none" stroke={l.dir === "h" ? "var(--link-1)" : "var(--link-2)"} strokeWidth={1.3} strokeOpacity={0.85} />
            ))}
          </svg>
        ) : (
          <p className="text-bad">Could not read that function of z.</p>
        )}
      </Frame>
    </section>
  );
}
