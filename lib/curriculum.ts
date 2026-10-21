import data from "@/content/curriculum.json";
import { BUILT_IDS } from "@/lib/built.gen";

export type LevelId =
  | "L0" | "L1" | "L2" | "L3" | "L4" | "L5" | "L6" | "L7" | "L8" | "L9"
  // AI levels (docs/AI-PLAN.md): classical AI, ML, neural nets, vision & language, LLMs, generative/RL/safety
  | "L10" | "L11" | "L12" | "L13" | "L14" | "L15";
export type Level = { id: LevelId; title: string; blurb: string };
export type Topic = { id: string; level: LevelId; title: string };
export type Node = {
  id: string;
  title: string;
  level: LevelId;
  topic: string;
  topicTitle: string;
  prerequisites: string[];
  visual: string;
  tags: string[];
  phase: 1 | 2 | 3 | 4 | 5;
  built: boolean;
};

/** Lessons that have MDX content (generated from content/**.mdx). */
export const BUILT = new Set(BUILT_IDS);

function phaseOf(level: LevelId, tags: string[], id: string): Node["phase"] {
  if (BUILT.has(id)) return 1;
  const n = Number(level.slice(1));
  if (n <= 5) return 2;
  if (n === 6 && ["probability", "statistics"].some((t) => tags.includes(t))) return 2;
  if (n >= 10) return 5; // AI levels (Phase 5)
  return n <= 8 ? 3 : 4;
}

export const levels = data.levels as Level[];
export const topics: Topic[] = data.topics.map(({ id, level, title }) => ({ id, level: level as LevelId, title }));

export const nodes: Node[] = data.topics.flatMap((t) =>
  t.lessons.map((l) => {
    const tags = t.id === "probability" || t.id === "statistics" ? [...l.tags, t.id] : l.tags;
    return {
      id: l.id,
      title: l.title,
      level: t.level as LevelId,
      topic: t.id,
      topicTitle: t.title,
      prerequisites: l.pre,
      visual: l.visual,
      tags,
      phase: phaseOf(t.level as LevelId, tags, l.id),
      built: BUILT.has(l.id),
    };
  }),
);

export const byId = new Map(nodes.map((n) => [n.id, n]));
export const lessonHref = (n: Pick<Node, "level" | "topic" | "id">) => `/learn/${n.level}/${n.topic}/${n.id}/`;

/** Nodes that list `id` as a prerequisite. */
export const successors = (id: string, all = nodes) => all.filter((n) => n.prerequisites.includes(id));

/** Returns a cycle as a list of ids, or null if the prerequisite graph is a DAG. */
export function findCycle(all: Pick<Node, "id" | "prerequisites">[]): string[] | null {
  const pre = new Map(all.map((n) => [n.id, n.prerequisites]));
  const state = new Map<string, 1 | 2>(); // 1 = on stack, 2 = done
  const stack: string[] = [];
  const visit = (id: string): string[] | null => {
    if (state.get(id) === 2) return null;
    if (state.get(id) === 1) return [...stack.slice(stack.indexOf(id)), id];
    state.set(id, 1);
    stack.push(id);
    for (const p of pre.get(id) ?? []) {
      const cyc = visit(p);
      if (cyc) return cyc;
    }
    stack.pop();
    state.set(id, 2);
    return null;
  };
  for (const n of all) {
    const cyc = visit(n.id);
    if (cyc) return cyc;
  }
  return null;
}

/** Every prerequisite needed to reach `target`, in a valid learning order, skipping `done`. */
export function pathTo(target: string, done: Set<string> = new Set(), all = nodes): string[] {
  const pre = new Map(all.map((n) => [n.id, n.prerequisites]));
  const order: string[] = [];
  const seen = new Set<string>();
  const visit = (id: string) => {
    if (seen.has(id) || done.has(id)) return;
    seen.add(id);
    for (const p of pre.get(id) ?? []) visit(p);
    order.push(id);
  };
  visit(target);
  return order;
}

/** True for the AI levels L10–L15 (the outer rings of the map). */
export const isAiLevel = (level: string) => Number(level.slice(1)) >= 10;

/**
 * Knowledge-map galaxy: radius of a level's ring (L0 at the core). Math rings L0–L9 are 128 apart;
 * the AI rings L10–L15 continue outward a little tighter (their circumference is already large).
 */
export const ringRadius = (level: string) => {
  const n = Number(level.slice(1));
  return 80 + Math.min(n, 9) * 128 + Math.max(0, n - 9) * 110;
};
