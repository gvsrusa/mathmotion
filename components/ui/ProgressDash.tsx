"use client";
import Link from "next/link";
import { byId, lessonHref } from "@/lib/curriculum";
import { streak, useProgress, useToday } from "@/lib/progress";
import { addDays } from "@/lib/review";
import { badges, levelStats, readyNext } from "@/lib/stats";
import { Emblem } from "./Emblem";
import { Thumb } from "./Thumb";
import { t } from "@/lib/i18n";

const H2 = ({ id, children }: { id: string; children: React.ReactNode }) => (
  <h2 id={id} className="font-mono text-xs uppercase tracking-[0.25em] text-accent">{children}</h2>
);

function Ring({ done, total }: { done: number; total: number }) {
  const C = 2 * Math.PI * 30;
  return (
    <svg width="76" height="76" viewBox="0 0 76 76" aria-hidden className="absolute inset-0">
      <circle cx="38" cy="38" r="30" fill="none" stroke="var(--line)" strokeWidth="5" />
      {done > 0 && (
        <circle cx="38" cy="38" r="30" fill="none" stroke="var(--accent)" strokeWidth="5" strokeLinecap="round"
          strokeDasharray={`${(C * done) / total} ${C}`} transform="rotate(-90 38 38)" />
      )}
    </svg>
  );
}

/** 12 weeks × 7 days, columns are weeks ending this week (UTC days, like the streak). */
function Heatmap({ days }: { days: string[] }) {
  const set = new Set(days);
  const now = useToday();
  if (!now) return <figure style={{ height: 7 * 16 + 20 }} />;
  const dow = new Date(now + "T00:00:00Z").getUTCDay();
  const start = addDays(now, -(11 * 7 + dow));
  const cells = Array.from({ length: 84 }, (_, i) => addDays(start, i)).filter((d) => d <= now);
  const active = cells.filter((d) => set.has(d)).length;
  return (
    <figure>
      <svg width={12 * 16} height={7 * 16} role="img" aria-label={t("me.heatmap", { n: active })}>
        {cells.map((d, i) => (
          <rect key={d} x={Math.floor(i / 7) * 16} y={(i % 7) * 16} width={13} height={13} rx={3}
            fill={set.has(d) ? "var(--accent)" : "var(--surface-2)"} stroke="var(--line)" strokeWidth={0.5}>
            <title>{d}</title>
          </rect>
        ))}
      </svg>
      <figcaption className="mt-1 text-xs text-muted">{t("me.heatmap", { n: active })}</figcaption>
    </figure>
  );
}

export function ProgressDash() {
  const p = useProgress();
  const done = new Set(p.completed);
  const lv = levelStats(done);
  const next = readyNext(done);
  const last = p.last ? byId.get(p.last) : undefined;
  const total = lv.reduce((a, l) => a + l.total, 0);
  const bs = badges(p);
  const stats = [
    [t("me.lessons"), `${p.completed.length}/${total}`],
    ["XP", p.xp],
    [t("me.streak"), streak(p.days)],
    [t("me.reviews"), p.reviewed],
  ] as const;

  return (
    <div className="space-y-12">
      <dl className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        {stats.map(([k, v]) => (
          <div key={k} className="rounded-xl border border-line bg-surface p-4">
            <dt className="text-sm text-muted">{k}</dt>
            <dd className="font-mono text-2xl font-bold">{v}</dd>
          </div>
        ))}
      </dl>

      <section aria-labelledby="next-h" className="space-y-3">
        <H2 id="next-h">{t("me.next")}</H2>
        {last && (
          <Link href={lessonHref(last)} className="flex items-center gap-3 rounded-xl border border-accent bg-surface p-4">
            <Emblem level={last.level} size={40} />
            <span>
              <span className="block text-sm text-muted">{t("me.continue")}</span>
              <span className="font-semibold">{last.title}</span>
            </span>
          </Link>
        )}
        <ul className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {next.map((n) => (
            <li key={n.id}>
              <Link href={lessonHref(n)} className="block h-full rounded-xl border border-line bg-surface p-4 hover:border-accent">
                <Thumb id={n.id} className="mb-3 aspect-video" />
                <span className="font-mono text-xs text-muted">{n.level} · {n.topicTitle}</span>
                <span className="mt-1 block font-semibold">{n.title}</span>
              </Link>
            </li>
          ))}
        </ul>
        <Link href="/review/" className="inline-block rounded-lg bg-accent px-4 py-2 font-semibold text-accent-ink">{t("me.toReview")}</Link>
      </section>

      <section aria-labelledby="lv-h" className="space-y-3">
        <H2 id="lv-h">{t("me.levels")}</H2>
        <ol className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
          {lv.map((l) => (
            <li key={l.id} className="flex flex-col items-center rounded-xl border border-line bg-surface p-4 text-center">
              <div className="relative grid h-[76px] w-[76px] place-items-center">
                <Ring done={l.done} total={l.total} />
                <Emblem level={l.id} size={36} />
              </div>
              <span className="mt-2 text-sm font-semibold">{l.id} {l.title}</span>
              <span className="font-mono text-xs text-muted">{l.done}/{l.total}</span>
            </li>
          ))}
        </ol>
      </section>

      <section aria-labelledby="act-h" className="space-y-3">
        <H2 id="act-h">{t("me.activity")}</H2>
        <Heatmap days={p.days} />
      </section>

      <section aria-labelledby="bdg-h" className="space-y-3">
        <H2 id="bdg-h">{t("me.badges", { n: bs.filter((b) => b.earned).length, total: bs.length })}</H2>
        <ul className="grid grid-cols-3 gap-3 sm:grid-cols-5 lg:grid-cols-7">
          {bs.map((b) => (
            <li key={b.id} className={`flex flex-col items-center gap-1 rounded-xl border p-3 text-center ${b.earned ? "border-accent" : "border-dashed border-line text-muted"}`}>
              <span aria-hidden className={`grid h-11 w-11 place-items-center rounded-full font-mono text-sm font-bold ${b.earned ? "bg-accent text-accent-ink" : "bg-surface-2 text-muted"}`}>{b.icon}</span>
              <span className="text-xs">{b.label}<span className="sr-only">{b.earned ? ` — ${t("me.earned")}` : ` — ${t("me.locked")}`}</span></span>
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
}
