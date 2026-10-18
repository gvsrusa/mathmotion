import type { LevelId } from "@/lib/curriculum";

/** Polyline through f(t) for t in [a, b], in the emblem's 64×64 box. */
const curve = (f: (t: number) => [number, number], a: number, b: number, n = 80) =>
  Array.from({ length: n + 1 }, (_, i) => f(a + ((b - a) * i) / n))
    .map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`)
    .join("");

const ink = { fill: "none", stroke: "currentColor", strokeWidth: 2, strokeLinecap: "round", strokeLinejoin: "round" } as const;
const hot = { ...ink, stroke: "var(--accent)" };

/** One drawn idea per level: dots, number line, parabola, wave, spiral, shear, bell, butterfly, knot, qubit. */
const ART: Record<LevelId, React.ReactNode> = {
  L0: (
    <>
      {[[18, 24], [30, 18], [24, 34]].map(([x, y]) => <circle key={x} cx={x} cy={y} r={5} fill="currentColor" />)}
      {[[42, 38], [50, 48]].map(([x, y]) => <circle key={x} cx={x} cy={y} r={5} fill="var(--accent)" />)}
    </>
  ),
  L1: (
    <>
      <path d="M6,38H58" {...ink} />
      {[10, 20, 30, 40, 50].map((x) => <path key={x} d={`M${x},34V42`} {...ink} />)}
      <path d="M10,30Q25,10 40,30" {...hot} />
      <path d="M36,27L40,30L41,25" {...hot} />
    </>
  ),
  L2: (
    <>
      <path d="M6,54H58M32,6V58" {...ink} strokeOpacity={0.35} />
      <path d={curve((t) => [32 + t * 24, 50 - t * t * 40], -1, 1)} {...hot} />
    </>
  ),
  L3: (
    <>
      <circle cx={18} cy={32} r={12} {...ink} />
      <path d="M18,32L26.5,23.5" {...hot} />
      <path d={curve((t) => [30 + t * 28, 32 - 12 * Math.sin(t * 2 * Math.PI)], 0, 1)} {...hot} />
    </>
  ),
  L4: <path d={curve((t) => [32 + 2.2 * t * Math.cos(t), 32 - 2.2 * t * Math.sin(t)], 0, 4 * Math.PI, 160)} {...hot} />,
  L5: (
    <>
      {[0, 1, 2, 3].map((i) => (
        <path key={i} d={`M${10 + i * 12},50L${22 + i * 12},14M${10 + i * 4},${50 - i * 12}L${46 + i * 4},${50 - i * 12}`} {...ink} strokeOpacity={0.5} />
      ))}
      <path d="M10,50L22,14" {...hot} />
      <path d="M10,50L46,50" {...hot} />
    </>
  ),
  L6: (
    <>
      {[-2, -1, 0, 1, 2].map((k) => {
        const h = 36 * Math.exp((-k * k) / 2);
        return <rect key={k} x={27 + k * 10} y={54 - h} width={8} height={h} fill="currentColor" opacity={0.3} />;
      })}
      <path d={curve((t) => [32 + t * 10, 54 - 36 * Math.exp((-t * t) / 2)], -2.6, 2.6)} {...hot} />
    </>
  ),
  L7: <path d={curve((t) => [32 + 24 * Math.sin(t), 32 + 14 * Math.sin(2 * t) * Math.cos(t * 0.5) ** 2], 0, 2 * Math.PI, 160)} {...hot} />,
  L8: <path d={curve((t) => [32 + 9 * (Math.sin(t) + 2 * Math.sin(2 * t)), 32 + 9 * (Math.cos(t) - 2 * Math.cos(2 * t))], 0, 2 * Math.PI, 200)} {...hot} />,
  L9: (
    <>
      <circle cx={32} cy={32} r={22} {...ink} />
      <ellipse cx={32} cy={32} rx={22} ry={7} {...ink} strokeOpacity={0.45} />
      <path d="M32,32L44,16" {...hot} />
      <circle cx={44} cy={16} r={3.5} fill="var(--accent)" />
    </>
  ),
};

/** Small generative emblem for a level (decorative; pair it with visible text). */
export function Emblem({ level, size = 56, className }: { level: LevelId; size?: number; className?: string }) {
  return (
    <svg width={size} height={size} viewBox="0 0 64 64" aria-hidden className={className}>
      {ART[level]}
    </svg>
  );
}
