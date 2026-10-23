import Link from "next/link";
import { HeroScene } from "@/components/ui/HeroScene";
import { ContinueBanner } from "@/components/ui/ContinueBanner";
import { Emblem } from "@/components/ui/Emblem";
import { Thumb } from "@/components/ui/Thumb";
import { LazyExplain as ExplainThis } from "@/components/ui/LazyExplain";
import { isAiLevel, lessonHref, levels, nodes } from "@/lib/curriculum";
import { t } from "@/lib/i18n";

export default function Home() {
  const built = nodes.filter((n) => n.built);
  const first = built[0];
  return (
    <div className="mx-auto max-w-6xl px-4">
      <section className="pt-8 text-center sm:pt-12">
        <h1 className="font-mono text-3xl font-bold sm:text-6xl">
          Why does <span className="text-accent">e<sup>iπ</sup> = −1</span>?
        </h1>
        <p className="mx-auto mt-4 max-w-2xl text-lg text-muted">{t("hero.sub")}</p>
        <ContinueBanner />
        <HeroScene />
        <div className="mt-2 flex flex-wrap justify-center gap-3">
          <Link href={lessonHref(first)} className="rounded-xl bg-accent px-6 py-3 font-semibold text-accent-ink">
            {t("hero.start")}
          </Link>
          <Link href="/map/" className="rounded-xl border border-line px-6 py-3 font-semibold hover:border-accent">
            {t("hero.map")}
          </Link>
          <Link href="/learn/L4/euler/euler-formula/" className="rounded-xl px-6 py-3 text-accent underline">
            {t("hero.flagship")}
          </Link>
        </div>
      </section>

      {[
        { id: "levels-h", label: "From counting to quantum", ls: levels.filter((l) => !isAiLevel(l.id)) },
        { id: "ai-levels-h", label: "Then: artificial intelligence", ls: levels.filter((l) => isAiLevel(l.id)) },
      ].map((g, gi) => (
        <section key={g.id} aria-labelledby={g.id} className={gi ? "mt-10" : "mt-20"}>
          <h2 id={g.id} className="font-mono text-xs uppercase tracking-[0.25em] text-accent">
            {g.label}
          </h2>
          <ol className={`mt-4 grid gap-3 sm:grid-cols-2 ${gi ? "lg:grid-cols-3" : "lg:grid-cols-5"}`}>
            {g.ls.map((l) => {
              const count = nodes.filter((n) => n.level === l.id).length;
              const start = built.find((n) => n.level === l.id);
              return (
                <li key={l.id}>
                  <Link href={start ? lessonHref(start) : `/map/?level=${l.id}`} className="group relative block h-full overflow-hidden rounded-xl border border-line bg-surface p-4 hover:border-accent">
                    <Emblem level={l.id} size={64} className="absolute -right-2 -top-2 text-muted opacity-40 transition-opacity duration-(--dur) group-hover:opacity-100" />
                    <span className="font-mono text-accent">{l.id}</span>
                    <span className="mt-1 block font-semibold">{l.title}</span>
                    <span className="mt-1 block text-sm text-muted">{l.blurb}</span>
                    <span className="mt-2 block font-mono text-xs text-muted">{count} lessons</span>
                  </Link>
                </li>
              );
            })}
          </ol>
        </section>
      ))}

      <section aria-labelledby="built-h" className="mt-16">
        <h2 id="built-h" className="font-mono text-xs uppercase tracking-[0.25em] text-accent">
          Every lesson, by level
        </h2>
        <div className="mt-4 space-y-3">
          {levels.map((l, i) => {
            const ls = built.filter((n) => n.level === l.id);
            if (!ls.length) return null; // a level with nothing built yet (lessons still show on the map)
            return (
              <details key={l.id} open={i === 0} className="rounded-xl border border-line">
                <summary className="cursor-pointer p-4 font-semibold">
                  <span className="font-mono text-accent">{l.id}</span> {l.title}{" "}
                  <span className="font-mono text-xs font-normal text-muted">{ls.length} lessons</span>
                </summary>
                <ul className="grid gap-3 px-4 pb-4 sm:grid-cols-2 lg:grid-cols-3">
                  {ls.map((n) => (
                    <li key={n.id}>
                      <Link href={lessonHref(n)} className="block rounded-xl border border-line bg-surface p-4 hover:border-accent">
                        <Thumb id={n.id} className="mb-3 aspect-video" />
                        <span className="font-mono text-xs text-muted">{n.topicTitle}</span>
                        <span className="mt-1 block font-semibold">{n.title.replace("e^{iπ}", "e^iπ")}</span>
                        <span className="mt-1 block text-sm text-muted">{n.visual}</span>
                      </Link>
                    </li>
                  ))}
                </ul>
              </details>
            );
          })}
        </div>
      </section>

      <div className="my-16">
        <ExplainThis />
      </div>
    </div>
  );
}
