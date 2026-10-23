import { forceCollide, forceLink, forceManyBody, forceRadial, forceSimulation, type SimulationNodeDatum } from "d3-force";
import { nodes, ringRadius as ringOf, topics } from "@/lib/curriculum";

export type Pos = { id: string; x: number; y: number };
export type TopicLabel = { id: string; title: string; level: string; x: number; y: number };

const GAP = 0.4; // half-angle (rad) kept free at 12 o'clock for the ring labels
const UP = -Math.PI / 2;

/**
 * Galaxy layout: L0 at the core, each level a ring further out; topics get an angular sector
 * so related lessons cluster; prerequisite edges pull gently. Deterministic (d3-force uses a
 * seeded LCG), computed once at build time.
 */
export function computeLayout(): { pos: Pos[]; topicLabels: TopicLabel[] } {
  const angleOf = new Map<string, number>();
  const byLevel = new Map<string, string[]>();
  for (const t of topics) byLevel.set(t.level, [...(byLevel.get(t.level) ?? []), t.id]);
  for (const [, ids] of byLevel) ids.forEach((id, i) => angleOf.set(id, UP + GAP + ((i + 0.5) / ids.length) * (2 * Math.PI - 2 * GAP)));

  type N = SimulationNodeDatum & { id: string; level: string; topic: string };
  const sim: N[] = nodes.map((n, i) => {
    const a = angleOf.get(n.topic)! + (i % 5) * 0.03;
    const r = ringOf(n.level);
    return { id: n.id, level: n.level, topic: n.topic, x: r * Math.cos(a), y: r * Math.sin(a) };
  });
  const links = nodes.flatMap((n) => n.prerequisites.map((p) => ({ source: p, target: n.id })));

  forceSimulation(sim)
    .force("radial", forceRadial<N>((d) => ringOf(d.level)).strength(0.9))
    .force("link", forceLink<N, { source: string; target: string }>(links).id((d) => d.id).distance(60).strength(0.04))
    .force("charge", forceManyBody().strength(-40))
    .force("collide", forceCollide(16))
    .stop()
    .tick(400);

  // each level becomes a clean orbit: keep the simulated angular order (topic clusters,
  // prerequisite pull), space evenly, and leave the 12 o'clock wedge free for the label
  const ring = new Map<string, { d: N; a: number }[]>();
  for (const d of sim) {
    const a = (Math.atan2(d.y!, d.x!) - UP - GAP + 4 * Math.PI) % (2 * Math.PI);
    ring.set(d.level, [...(ring.get(d.level) ?? []), { d, a }]);
  }
  for (const [level, ds] of ring) {
    const r = ringOf(level);
    ds.sort((p, q) => p.a - q.a).forEach(({ d }, i) => {
      const a = UP + GAP + ((i + 0.5) / ds.length) * (2 * Math.PI - 2 * GAP);
      d.x = r * Math.cos(a);
      d.y = r * Math.sin(a);
    });
  }

  const pos = sim.map((d) => ({ id: d.id, x: Math.round(d.x!), y: Math.round(d.y!) }));
  const topicLabels = topics.map((t) => {
    const ps = sim.filter((d) => d.topic === t.id);
    return {
      id: t.id,
      title: t.title,
      level: t.level,
      x: Math.round(ps.reduce((s, d) => s + d.x!, 0) / ps.length),
      y: Math.round(ps.reduce((s, d) => s + d.y!, 0) / ps.length),
    };
  });
  return { pos, topicLabels };
}

