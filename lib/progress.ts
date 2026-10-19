"use client";
import { useSyncExternalStore } from "react";

/** Leitner box (1–5) and next due day of one review card (an exercise id). */
export type Card = { box: number; due: string };
export type Progress = {
  completed: string[];
  xp: number;
  days: string[];
  /** Last lesson opened, for "Continue". */
  last?: string;
  review: Record<string, Card>;
  /** Total review answers given (for badges). */
  reviewed: number;
  /** Day the daily challenge was last solved. */
  daily?: string;
};
const KEY = "mm:progress";
const EMPTY: Progress = { completed: [], xp: 0, days: [], review: {}, reviewed: 0 };
const listeners = new Set<() => void>();
let cache: { raw: string | null; value: Progress } = { raw: null, value: EMPTY };

function read(): Progress {
  let raw: string | null = null;
  try {
    raw = localStorage.getItem(KEY);
  } catch {}
  if (raw !== cache.raw) {
    try {
      cache = { raw, value: raw ? { ...EMPTY, ...JSON.parse(raw) } : EMPTY };
    } catch {
      cache = { raw, value: EMPTY };
    }
  }
  return cache.value;
}

function write(p: Progress) {
  try {
    localStorage.setItem(KEY, JSON.stringify(p));
  } catch {}
  listeners.forEach((l) => l());
}

export const today = () => new Date().toISOString().slice(0, 10);

/** Consecutive days ending today (or yesterday) on which the learner earned XP. */
export function streak(days: string[], now = today()): number {
  const set = new Set(days);
  const d = new Date(now + "T00:00:00Z");
  if (!set.has(now)) d.setUTCDate(d.getUTCDate() - 1);
  let n = 0;
  while (set.has(d.toISOString().slice(0, 10))) {
    n++;
    d.setUTCDate(d.getUTCDate() - 1);
  }
  return n;
}

export function addXp(amount: number) {
  const p = read();
  const days = p.days.includes(today()) ? p.days : [...p.days, today()].slice(-120);
  write({ ...p, xp: p.xp + amount, days });
}

export function completeLesson(id: string) {
  const p = read();
  if (p.completed.includes(id)) return;
  write({ ...p, completed: [...p.completed, id] });
  addXp(50);
}

export function visitLesson(id: string) {
  const p = read();
  if (p.last !== id) write({ ...p, last: id });
}

export function saveCard(id: string, card: Card) {
  const p = read();
  write({ ...p, review: { ...p.review, [id]: card }, reviewed: p.reviewed + 1 });
}

export function solveDaily() {
  const p = read();
  if (p.daily !== today()) write({ ...p, daily: today() });
}

export function useProgress(): Progress {
  return useSyncExternalStore(
    (l) => {
      listeners.add(l);
      const onStorage = (e: StorageEvent) => e.key === KEY && l();
      window.addEventListener("storage", onStorage);
      return () => {
        listeners.delete(l);
        window.removeEventListener("storage", onStorage);
      };
    },
    read,
    () => EMPTY,
  );
}

const noSubscribe = () => () => {};
/** Today's UTC date on the client, "" while prerendering/hydrating (the build date would mismatch). */
export function useToday(): string {
  return useSyncExternalStore(noSubscribe, today, () => "");
}
