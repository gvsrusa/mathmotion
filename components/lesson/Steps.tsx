"use client";
import { DEPTHS, useLesson, type Depth as DepthLevel } from "./LessonContext";
import { Mascot, type Pose } from "@/components/visuals/Mascot";
import { t } from "@/lib/i18n";

import { STEPS, type StepId } from "@/lib/lesson";

function Step({ id, children }: { id: StepId; children: React.ReactNode }) {
  const label = t(`lesson.${id}`);
  return (
    <section id={id} aria-labelledby={`${id}-h`} className="scroll-mt-28 border-t border-line py-10 first:border-t-0">
      <h2 id={`${id}-h`} className="mb-4 font-mono text-xs uppercase tracking-[0.25em] text-accent">
        {String(STEPS.indexOf(id as never) + 1 || 6).padStart(2, "0")} · {label}
      </h2>
      <div className="prose-mm space-y-4">{children}</div>
    </section>
  );
}

type C = { children: React.ReactNode };
export const Hook = ({ children }: C) => <Step id="hook">{children}</Step>;
export const Play = ({ children }: C) => <Step id="play">{children}</Step>;
export const See = ({ children }: C) => <Step id="see">{children}</Step>;
export const NameIt = ({ children }: C) => <Step id="name">{children}</Step>;
export const Try = ({ children }: C) => <Step id="try">{children}</Step>;
export const ConnectStep = ({ children }: C) => <Step id="connect">{children}</Step>;

/** Content shown only at this depth or deeper (Intuition < Student < Rigorous). */
export function Depth({ level, children }: { level: DepthLevel; children: React.ReactNode }) {
  const { depth } = useLesson();
  if (DEPTHS.indexOf(depth) < DEPTHS.indexOf(level)) return null;
  return (
    <div className={level === "intuition" ? "" : "border-l-2 border-line pl-4"}>
      {level !== "intuition" && (
        <p className="mb-1 font-mono text-[10px] uppercase tracking-widest text-muted">{t(`lesson.depth.${level}`)}</p>
      )}
      {children}
    </div>
  );
}

export function DepthToggle() {
  const { depth, setDepth } = useLesson();
  return (
    <div role="radiogroup" aria-label={t("lesson.depth")} className="inline-flex rounded-full border border-line p-0.5 text-xs">
      {DEPTHS.map((d) => (
        <button
          key={d}
          role="radio"
          aria-checked={depth === d}
          onClick={() => setDepth(d)}
          className={`rounded-full px-3 py-1 ${depth === d ? "bg-accent text-accent-ink" : "text-muted"}`}
        >
          {t(`lesson.depth.${d}`)}
        </button>
      ))}
    </div>
  );
}

/** Inline mascot line inside lesson prose. */
export function Dot({ pose = "point", say }: { pose?: Pose; say: string }) {
  return (
    <div className="flex items-end gap-3">
      <Mascot pose={pose} size={44} />
      <p className="mb-3 rounded-xl border border-line bg-surface px-3 py-2 text-sm">{say}</p>
    </div>
  );
}

/** Floating mascot that reacts to the learner (driven by LessonContext). */
export function LessonMascot() {
  const { mascot } = useLesson();
  return (
    <div className="pointer-events-none fixed right-3 bottom-[calc(env(safe-area-inset-bottom,0px)+0.75rem)] z-30 hidden sm:block" aria-live="polite">
      <Mascot pose={mascot.pose} say={mascot.say} size={56} />
    </div>
  );
}
