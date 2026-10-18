"use client";
import Link from "next/link";
import { useEffect, useState } from "react";
import { Exercise } from "@/components/lesson/Exercise";
import { LessonProvider } from "@/components/lesson/LessonContext";
import { MathText } from "@/components/lesson/MathText";
import { Mascot } from "@/components/visuals/Mascot";
import { byId, lessonHref } from "@/lib/curriculum";
import { saveCard, solveDaily, today, useProgress } from "@/lib/progress";
import { daily, dueQueue, grade, type Ex } from "@/lib/review";
import { readyNext } from "@/lib/stats";
import { t } from "@/lib/i18n";

const answerText = (e: Ex) => (e.kind === "choice" ? e.choices[e.answer] : `${e.answer}${e.unit ? ` ${e.unit}` : ""}`);

function Source({ e }: { e: Ex }) {
  const n = byId.get(e.lesson);
  return n ? (
    <p className="text-xs text-muted">
      {t("review.from")} <Link href={lessonHref(n)} className="text-accent underline">{n.title}</Link>
    </p>
  ) : null;
}

function Card({ e, onResult }: { e: Ex; onResult: (ok: boolean) => void }) {
  const [reveal, setReveal] = useState(false);
  return (
    <div>
      <Source e={e} />
      <Exercise {...e} onResult={onResult} />
      <button type="button" className="text-sm text-accent underline" aria-expanded={reveal} onClick={() => setReveal((r) => !r)}>
        {t("review.show")}
      </button>
      {reveal && (
        <p className="mt-1 text-sm">
          <MathText>{answerText(e)}</MathText>
          {e.explain && <span className="text-muted"> — <MathText>{e.explain}</MathText></span>}
        </p>
      )}
    </div>
  );
}

export function ReviewSession() {
  const p = useProgress();
  const [bank, setBank] = useState<Ex[] | null>(null);
  const [queue, setQueue] = useState<Ex[] | null>(null);
  const [i, setI] = useState(0);
  const [graded, setGraded] = useState<Record<string, boolean>>({});

  useEffect(() => {
    import("@/lib/exercises.gen.json").then((m) => setBank(m.default as Ex[]));
  }, []);
  // Freeze the session's queue once the bank and stored progress are both in, so it doesn't reshuffle mid-session.
  useEffect(() => {
    if (bank && !queue) setQueue(dueQueue(bank, p.completed, p.review, today())); // eslint-disable-line react-hooks/set-state-in-effect
  }, [bank, queue, p]);

  if (!bank || !queue) return <p className="text-muted">{t("review.loading")}</p>;
  // Daily challenge comes from lessons the learner has done or can start now, so it is never out of reach.
  const reach = new Set([...p.completed, ...readyNext(new Set(p.completed), undefined, Infinity).map((n) => n.id)]);
  const pool = bank.filter((e) => reach.has(e.lesson));
  const day = daily(pool.length ? pool : bank, today());
  const card = queue[i];
  const right = Object.values(graded).filter(Boolean).length;

  const first = (e: Ex) => (ok: boolean) => {
    if (e.id in graded) return;
    setGraded((g) => ({ ...g, [e.id]: ok }));
    saveCard(e.id, grade(p.review[e.id], ok, today()));
  };

  return (
    <LessonProvider>
      <div className="space-y-12">
        <section aria-labelledby="daily-h" className="rounded-2xl border border-accent/50 bg-surface p-5">
          <h2 id="daily-h" className="font-mono text-xs uppercase tracking-[0.25em] text-accent">{t("review.daily")}</h2>
          {p.daily === today() ? (
            <p className="mt-2 text-ok">{t("review.dailyDone")}</p>
          ) : (
            <div className="mt-2">
              <Source e={day} />
              <Exercise key={day.id} {...day} onResult={(ok) => ok && solveDaily()} />
            </div>
          )}
        </section>

        <section aria-labelledby="queue-h" className="space-y-3">
          <h2 id="queue-h" className="font-mono text-xs uppercase tracking-[0.25em] text-accent">
            {t("review.session")}
          </h2>
          {!p.completed.length ? (
            <p className="text-muted">{t("review.none")} <Link href="/me/" className="text-accent underline">{t("review.pick")}</Link></p>
          ) : !queue.length ? (
            <p className="text-muted">{t("review.caughtUp")}</p>
          ) : card ? (
            <>
              <p className="font-mono text-sm text-muted" aria-live="polite">{t("review.count", { i: i + 1, n: queue.length })}</p>
              <Card key={card.id} e={card} onResult={first(card)} />
              {card.id in graded && (
                <button type="button" onClick={() => setI(i + 1)} className="rounded-lg bg-accent px-4 py-2 font-semibold text-accent-ink">
                  {i + 1 < queue.length ? t("ui.next") : t("review.finish")}
                </button>
              )}
            </>
          ) : (
            <div className="flex items-end gap-4">
              <Mascot pose="cheer" size={72} />
              <p className="rounded-xl border border-line bg-surface p-4">{t("review.done", { right, n: queue.length })}</p>
            </div>
          )}
        </section>
      </div>
    </LessonProvider>
  );
}
