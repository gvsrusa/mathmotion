import type { LevelId } from "@/lib/curriculum";

/** Polyline through f(t) for t in [a, b], in the emblem's 64×64 box. */
const curve = (f: (t: number) => [number, number], a: number, b: number, n = 80) =>
  Array.from({ length: n + 1 }, (_, i) => f(a + ((b - a) * i) / n))
    .map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`)
    .join("");

const ink = { fill: "none", stroke: "currentColor", strokeWidth: 2, strokeLinecap: "round", strokeLinejoin: "round" } as const;
const hot = { ...ink, stroke: "var(--accent)" };

/** Seeded scatter for the emblems (deterministic so server and client agree). */
const scatter = (n: number, seed: number) => {
  let s = seed;
  const r = () => ((s = (s * 16807) % 2147483647) / 2147483647);
  return Array.from({ length: n }, () => [8 + r() * 48, 8 + r() * 48] as const);
};

/**
 * One drawn idea per level: dots, number line, parabola, wave, spiral, shear, bell, butterfly, knot, qubit;
 * then the AI levels: search tree, fitted line, network, attention arcs, chat bubble, noise → shape.
 */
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
  // L10 Classical AI: a search tree, the found path in accent
  L10: (
    <>
      <path d="M32,10L16,30M32,10L48,30M16,30L9,52M16,30L23,52M48,30L41,52M48,30L55,52" {...ink} strokeOpacity={0.45} />
      <path d="M32,10L48,30L41,52" {...hot} />
      {[[32, 10], [16, 30], [9, 52], [23, 52], [55, 52]].map(([x, y]) => <circle key={`${x}${y}`} cx={x} cy={y} r={3.5} fill="currentColor" />)}
      {[[48, 30], [41, 52]].map(([x, y]) => <circle key={`${x}${y}`} cx={x} cy={y} r={4} fill="var(--accent)" />)}
    </>
  ),
  // L11 Machine Learning: noisy points and the line learned from them
  L11: (
    <>
      {[[10, 48], [17, 44], [22, 38], [28, 39], [34, 31], [40, 30], [46, 22], [53, 19]].map(([x, y], i) => (
        <circle key={x} cx={x} cy={y + (i % 2 ? 4 : -3)} r={2.8} fill="currentColor" />
      ))}
      <path d="M6,50L58,15" {...hot} />
    </>
  ),
  // L12 Neural Networks: a 3-4-2 network, one path lit
  L12: (
    <>
      {[16, 32, 48].flatMap((a) => [11, 25, 39, 53].map((b) => <path key={`${a}-${b}`} d={`M10,${a}L32,${b}`} {...ink} strokeWidth={1} strokeOpacity={0.35} />))}
      {[11, 25, 39, 53].flatMap((a) => [22, 42].map((b) => <path key={`${a}+${b}`} d={`M32,${a}L54,${b}`} {...ink} strokeWidth={1} strokeOpacity={0.35} />))}
      <path d="M10,32L32,25L54,42" {...hot} />
      {[16, 32, 48].map((y) => <circle key={`i${y}`} cx={10} cy={y} r={3.5} fill="currentColor" />)}
      {[11, 25, 39, 53].map((y) => <circle key={`h${y}`} cx={32} cy={y} r={3.5} fill={y === 25 ? "var(--accent)" : "currentColor"} />)}
      {[22, 42].map((y) => <circle key={`o${y}`} cx={54} cy={y} r={3.5} fill={y === 42 ? "var(--accent)" : "currentColor"} />)}
    </>
  ),
  // L13 Vision & Language: a row of tokens and the attention arcs between them
  L13: (
    <>
      {[6, 20, 34, 48].map((x) => <rect key={x} x={x} y={42} width={10} height={10} rx={2} {...ink} />)}
      <path d="M53,42Q32,10 11,42" {...hot} />
      <path d="M53,42Q46,24 39,42" {...hot} strokeOpacity={0.6} />
      <path d="M53,42Q39,18 25,42" {...hot} strokeOpacity={0.35} />
    </>
  ),
  // L14 LLMs: a speech bubble, the next token arriving
  L14: (
    <>
      <path d="M10,12H54Q58,12 58,16V40Q58,44 54,44H26L16,54V44H10Q6,44 6,40V16Q6,12 10,12Z" {...ink} />
      <path d="M14,22H48M14,30H40" {...ink} strokeOpacity={0.5} />
      <path d="M14,38H28" {...ink} strokeOpacity={0.5} />
      <rect x={31} y={34} width={9} height={7} rx={1.5} fill="var(--accent)" />
    </>
  ),
  // L15 Generative, RL & Safety: noise settling into a shape (diffusion)
  L15: (
    <>
      {scatter(14, 7).map(([x, y]) => <circle key={`${x}`} cx={x} cy={y} r={1.8} fill="currentColor" opacity={0.45} />)}
      {Array.from({ length: 12 }, (_, i) => {
        const a = (i / 12) * 2 * Math.PI;
        return <circle key={i} cx={32 + 16 * Math.cos(a)} cy={32 + 16 * Math.sin(a)} r={2.8} fill="var(--accent)" />;
      })}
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
