import { levels, nodes, type LevelId, type Node } from "./curriculum";
import { streak, type Progress } from "./progress";

export type LevelStat = { id: LevelId; title: string; done: number; total: number };

/** Completed vs built lessons per level. */
export function levelStats(done: Set<string>, all: Node[] = nodes): LevelStat[] {
  return levels.map((l) => {
    const ls = all.filter((n) => n.level === l.id && n.built);
    return { id: l.id, title: l.title, done: ls.filter((n) => done.has(n.id)).length, total: ls.length };
  });
}

/** Built lessons not yet done whose every prerequisite is done, in curriculum order. */
export function readyNext(done: Set<string>, all: Node[] = nodes, limit = 6): Node[] {
  return all.filter((n) => n.built && !done.has(n.id) && n.prerequisites.every((p) => done.has(p))).slice(0, limit);
}

export type Badge = { id: string; icon: string; label: string; earned: boolean };

/** Badges are derived from progress — nothing extra is stored. */
export function badges(p: Progress, all: Node[] = nodes, now?: string): Badge[] {
  const done = new Set(p.completed);
  const n = p.completed.length;
  const s = streak(p.days, now);
  const lv = levelStats(done, all);
  return [
    { id: "first", icon: "●", label: "First lesson", earned: n >= 1 },
    { id: "ten", icon: "10", label: "10 lessons", earned: n >= 10 },
    { id: "fifty", icon: "50", label: "50 lessons", earned: n >= 50 },
    { id: "all", icon: "∞", label: "Every lesson", earned: lv.every((l) => l.done === l.total) },
    { id: "streak3", icon: "3d", label: "3-day streak", earned: s >= 3 },
    { id: "streak7", icon: "7d", label: "7-day streak", earned: s >= 7 },
    { id: "review10", icon: "↺", label: "10 reviews", earned: p.reviewed >= 10 },
    { id: "review100", icon: "↺↺", label: "100 reviews", earned: p.reviewed >= 100 },
    { id: "xp1000", icon: "1k", label: "1000 XP", earned: p.xp >= 1000 },
    ...lv.map((l) => ({ id: `level-${l.id}`, icon: l.id, label: `${l.title} complete`, earned: l.total > 0 && l.done === l.total })),
  ];
}
