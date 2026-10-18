"use client";
import Link from "next/link";
import { byId, lessonHref } from "@/lib/curriculum";
import { useProgress } from "@/lib/progress";
import { t } from "@/lib/i18n";

/** "Continue: <lesson>" + review link for returning learners; renders nothing on a first visit. */
export function ContinueBanner() {
  const p = useProgress();
  const last = p.last ? byId.get(p.last) : undefined;
  if (!last) return null;
  return (
    <div className="mt-6 flex flex-wrap justify-center gap-3 text-sm">
      <Link href={lessonHref(last)} className="rounded-full border border-accent px-4 py-1.5 hover:bg-accent hover:text-accent-ink">
        {t("home.continue", { title: last.title })} →
      </Link>
      <Link href="/review/" className="rounded-full border border-line px-4 py-1.5 hover:border-accent">{t("review.daily")} · {t("nav.review")}</Link>
      <Link href="/me/" className="rounded-full border border-line px-4 py-1.5 hover:border-accent">{t("nav.me")}</Link>
    </div>
  );
}
