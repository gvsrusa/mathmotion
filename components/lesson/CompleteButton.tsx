"use client";
import { completeLesson, useProgress } from "@/lib/progress";
import { useLesson } from "./LessonContext";
import { t } from "@/lib/i18n";

export function CompleteButton({ id }: { id: string }) {
  const done = useProgress().completed.includes(id);
  const { react } = useLesson();
  return (
    <button
      type="button"
      disabled={done}
      onClick={() => {
        completeLesson(id);
        react("cheer", "Lesson complete! +50 XP");
      }}
      className="rounded-lg bg-accent px-5 py-2.5 font-semibold text-accent-ink disabled:bg-transparent disabled:text-ok disabled:ring-1 disabled:ring-ok"
    >
      {done ? t("lesson.completed") : t("lesson.complete")}
    </button>
  );
}
