import type { Card } from "./progress";
import type { FigureSpec } from "@/components/lesson/Figure";

/** One `<Exercise>` extracted from lesson MDX by scripts/gen.mjs (id = `<lesson>#<n>`). */
export type Ex = {
  id: string;
  lesson: string;
  prompt: string;
  hint?: string;
  explain?: string;
  figure?: FigureSpec;
} & ({ kind: "number"; answer: number; tolerance?: number; unit?: string } | { kind: "choice"; choices: string[]; answer: number });

/** Days until the next review, by Leitner box 1–5. */
const INTERVALS = [1, 2, 4, 8, 16];

export const addDays = (day: string, n: number) => {
  const d = new Date(day + "T00:00:00Z");
  d.setUTCDate(d.getUTCDate() + n);
  return d.toISOString().slice(0, 10);
};

/** Correct → up one box (longer gap); wrong → back to box 1 (see it tomorrow). */
export function grade(card: Card | undefined, ok: boolean, now: string): Card {
  const box = ok ? Math.min(5, (card?.box ?? 0) + 1) : 1;
  return { box, due: addDays(now, INTERVALS[box - 1]) };
}

/**
 * Due cards from completed lessons, interleaved round-robin across lessons so consecutive
 * questions need different methods. Seen cards (lowest box first) come before new ones.
 */
export function dueQueue(bank: Ex[], completed: string[], cards: Record<string, Card>, now: string, limit = 10): Ex[] {
  const done = new Set(completed);
  const rank = (e: Ex) => cards[e.id]?.box ?? 9;
  const byLesson = new Map<string, Ex[]>();
  for (const e of bank) {
    if (!done.has(e.lesson) || (cards[e.id] && cards[e.id].due > now)) continue;
    byLesson.set(e.lesson, [...(byLesson.get(e.lesson) ?? []), e]);
  }
  const lanes = [...byLesson.values()].map((l) => l.sort((a, b) => rank(a) - rank(b))).sort((a, b) => rank(a[0]) - rank(b[0]));
  const out: Ex[] = [];
  for (let i = 0; out.length < limit && lanes.some((l) => i < l.length); i++)
    for (const l of lanes) if (i < l.length && out.length < limit) out.push(l[i]);
  return out;
}

/** Same exercise all day for a given pool (FNV-1a hash of the date). */
export function daily(bank: Ex[], day: string): Ex {
  let h = 2166136261;
  for (const c of day) h = Math.imul(h ^ c.charCodeAt(0), 16777619) >>> 0;
  return bank[h % bank.length];
}
