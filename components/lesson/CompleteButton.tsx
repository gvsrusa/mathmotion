"use client";
import { useEffect, useState } from "react";
import { completeLesson, useProgress, visitLesson } from "@/lib/progress";
import { useLesson } from "./LessonContext";
import { t } from "@/lib/i18n";

/** Records the lesson as "last opened" (for Continue). */
export function TrackVisit({ id }: { id: string }) {
  useEffect(() => visitLesson(id), [id]);
  return null;
}

const SPARKS = Array.from({ length: 14 }, (_, i) => (i / 14) * 2 * Math.PI);

export function CompleteButton({ id }: { id: string }) {
  const done = useProgress().completed.includes(id);
  const { react } = useLesson();
  const [burst, setBurst] = useState(false);
  return (
    <span className="relative inline-block">
      <button
        type="button"
        disabled={done}
        onClick={() => {
          completeLesson(id);
          setBurst(true);
          react("cheer", t("lesson.celebrate"));
        }}
        className="rounded-lg bg-accent px-5 py-2.5 font-semibold text-accent-ink disabled:bg-transparent disabled:text-ok disabled:ring-1 disabled:ring-ok"
      >
        {done ? t("lesson.completed") : t("lesson.complete")}
      </button>
      {burst && (
        <span aria-hidden className="pointer-events-none absolute left-1/2 top-1/2" onAnimationEnd={() => setBurst(false)}>
          {SPARKS.map((a, i) => (
            <span
              key={i}
              className="spark absolute h-2 w-2 rounded-full"
              style={{ "--dx": `${Math.cos(a) * (60 + (i % 3) * 18)}px`, "--dy": `${Math.sin(a) * (44 + (i % 3) * 14)}px`, background: i % 4 ? "var(--accent)" : "var(--link-3)" } as React.CSSProperties}
            />
          ))}
        </span>
      )}
    </span>
  );
}
