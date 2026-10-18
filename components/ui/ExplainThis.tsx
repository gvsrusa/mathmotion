"use client";
import Link from "next/link";
import { useDeferredValue, useState } from "react";
import { explain } from "@/lib/explain";
import { lessonHref } from "@/lib/curriculum";
import { FunctionPlot } from "@/components/visuals";
import { t } from "@/lib/i18n";

/** Type any formula → a live graph if it's a function of x, plus the nearest lesson. */
export function ExplainThis({ initial = "" }: { initial?: string }) {
  const [q, setQ] = useState(initial);
  const dq = useDeferredValue(q);
  const ex = explain(dq);
  return (
    <section aria-labelledby="explain-h" className="rounded-2xl border border-line bg-surface p-4 sm:p-6">
      <h2 id="explain-h" className="font-mono text-xs uppercase tracking-[0.25em] text-accent">
        {t("explain.title")}
      </h2>
      <input
        value={q}
        onChange={(e) => setQ(e.target.value)}
        placeholder={t("explain.placeholder")}
        aria-label={t("explain.title")}
        className="mt-3 w-full rounded-lg border border-line bg-bg px-4 py-3 font-mono text-lg"
      />
      <div aria-live="polite" className="mt-3 space-y-2 text-sm">
        {ex.lesson && (
          <p>
            {t("explain.lesson")}{" "}
            <Link href={lessonHref(ex.lesson)} className="font-semibold text-accent underline">
              {ex.lesson.title}
            </Link>
            {!ex.lesson.built && <span className="text-muted"> (coming soon)</span>}
          </p>
        )}
        {dq && !ex.lesson && !ex.plot && <p className="text-muted">{t("explain.none")}</p>}
      </div>
      {ex.plot && <FunctionPlot key={ex.plot} exprs={[ex.plot]} title={`y = ${ex.plot}`} height={280} />}
    </section>
  );
}
