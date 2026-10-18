import { forceCollide, forceLink, forceManyBody, forceRadial, forceSimulation, type SimulationNodeDatum } from "d3-force";
import { nodes, ringRadius as ringOf, topics } from "@/lib/curriculum";

export type Pos = { id: string; x: number; y: number };
export type TopicLabel = { id: string; title: string; level: string; x: number; y: number };


/**
 * Galaxy layout: L0 at the core, each level a ring further out; topics get an angular sector
 * so related lessons cluster; prerequisite edges pull gently. Deterministic (d3-force uses a
 * seeded LCG), computed once at build time.
 */
export function computeLayout(): { pos: Pos[]; topicLabels: TopicLabel[] } {
  const angleOf = new Map<string, number>();
  const byLevel = new Map<string, string[]>();
  for (const t of topics) byLevel.set(t.level, [...(byLevel.get(t.level) ?? []), t.id]);
  for (const [, ids] of byLevel) ids.forEach((id, i) => angleOf.set(id, (i / ids.length) * 2 * Math.PI + ids.length * 0.37));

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

