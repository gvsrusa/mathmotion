"use client";
import { useEffect, useId } from "react";
import { useLesson } from "./LessonContext";
import { MathText } from "./MathText";

/** Solved when value ≈ target (± tolerance), or value ≥ atLeast, or value ≤ atMost. */
export type TaskSpec = { prompt: string; target?: number; tolerance?: number; atLeast?: number; atMost?: number };

export function taskDone(task: TaskSpec, value: number) {
  if (!Number.isFinite(value)) return false;
  if (task.atLeast !== undefined) return value >= task.atLeast;
  if (task.atMost !== undefined) return value <= task.atMost;
  return Math.abs(value - (task.target ?? 0)) <= (task.tolerance ?? 1e-6);
}

/** Drag/construct exercise embedded in a visual: solved when `value` hits the target. */
export function useTask(task: TaskSpec | undefined, value: number) {
  const id = useId();
  const { solve } = useLesson();
  const done = !!task && taskDone(task, value);
  useEffect(() => {
    if (done) solve(id);
  }, [done, id, solve]);
  return done;
}

export function TaskBanner({ task, done }: { task?: TaskSpec; done: boolean }) {
  if (!task) return null;
  return (
    <p
      data-testid="task"
      data-done={done}
      className={`mb-2 rounded-lg border px-3 py-2 text-sm ${done ? "border-ok text-ok" : "border-line text-ink"}`}
    >
      <span className="mr-1">{done ? "✓" : "◎"}</span>
      <MathText>{task.prompt}</MathText>
    </p>
  );
}
