import Link from "next/link";
import { notFound } from "next/navigation";
import type { Metadata } from "next";
import { byId, lessonHref, levels, nodes, successors, type Node } from "@/lib/curriculum";
import { loadLesson } from "@/lib/content";
import { LessonProvider } from "@/components/lesson/LessonContext";
import { DepthToggle, LessonMascot } from "@/components/lesson/Steps";
import { STEPS } from "@/lib/lesson";
import { CompleteButton, TrackVisit } from "@/components/lesson/CompleteButton";
import { Mascot } from "@/components/visuals/Mascot";
import { tex } from "@/components/lesson/MathText";
import { t } from "@/lib/i18n";
import { AnchorLink, BackButton } from "@/components/ui/ScrollNav";

type Params = { level: string; topic: string; lesson: string };

export const dynamicParams = false;
export function generateStaticParams(): Params[] {
  return nodes.map((n) => ({ level: n.level, topic: n.topic, lesson: n.id }));
}

function resolve(p: Params) {
  const n = byId.get(p.lesson);
  if (!n || n.level !== p.level || n.topic !== p.topic) notFound();
  return n;
}

/** Titles can carry inline math like e^{iπ}; render it with KaTeX when present. */
const TitleMath = ({ title }: { title: string }) =>
  /[\^{}]/.test(title) ? <span dangerouslySetInnerHTML={{ __html: title.replace(/(\S*\^\{[^}]*\}\S*)/g, (m) => tex(m)) }} /> : <>{title}</>;

export async function generateMetadata({ params }: { params: Promise<Params> }): Promise<Metadata> {
  const n = resolve(await params);
  return { title: n.title, description: `Interactive lesson: ${n.title}. Visual: ${n.visual}.` };
}

function NodeLinks({ ids, label, h = "h3" }: { ids: string[]; label: string; h?: "h2" | "h3" }) {
  const H = h;
  const list = ids.map((id) => byId.get(id)).filter(Boolean) as Node[];
  if (!list.length) return null;
  return (
    <div>
      <H className="mb-2 text-sm font-semibold text-muted">{label}</H>
      <ul className="flex flex-wrap gap-2">
        {list.map((n) => (
          <li key={n.id}>
            <Link href={lessonHref(n)} className={`inline-block rounded-full border px-3 py-1 text-sm ${n.built ? "border-accent text-ink" : "border-line text-muted"}`}>
              {n.title}
              {!n.built && <span className="sr-only"> (coming soon)</span>}
            </Link>
          </li>
        ))}
      </ul>
    </div>
  );
}

export default async function LessonPage({ params }: { params: Promise<Params> }) {
  const n = resolve(await params);
  const level = levels.find((l) => l.id === n.level)!;
  const crumbs = (
    <>
    <BackButton />
    <nav aria-label="Breadcrumb" className="mb-3 font-mono text-xs text-muted">
      <Link href="/map/" className="hover:text-accent">{t("map.title")}</Link> › {n.level} {level.title} › {n.topicTitle}
    </nav>
    </>
  );
  const after = [...new Set([...successors(n.id).map((s) => s.id)])];

  if (!n.built)
    return (
      <article className="mx-auto max-w-3xl px-4 py-10">
        {crumbs}
        <h1 className="text-3xl font-bold sm:text-4xl"><TitleMath title={n.title} /></h1>
        <div className="mt-6 flex items-end gap-4">
          <Mascot pose="think" size={64} />
          <div className="rounded-xl border border-line bg-surface p-4">
            <p>{t("lesson.stub", { phase: n.phase })}</p>
            <p className="mt-1 text-muted">{t("lesson.stubVisual", { visual: n.visual })}</p>
          </div>
        </div>
        <div className="mt-8 space-y-6">
          <NodeLinks ids={n.prerequisites} label={t("lesson.before")} h="h2" />
          <NodeLinks ids={after} label={t("lesson.after")} h="h2" />
          <Link href={`/map/?target=${n.id}`} className="inline-block rounded-lg bg-accent px-4 py-2 font-semibold text-accent-ink">
            {t("map.pathTo")} {n.title}
          </Link>
        </div>
      </article>
    );

  const { content, frontmatter: fm } = await loadLesson(n);
  return (
    <LessonProvider>
      <TrackVisit id={n.id} />
      <article className="mx-auto max-w-3xl px-4 pb-24 pt-8">
        <header className="mb-2">
          {crumbs}
          <h1 className="text-3xl font-bold sm:text-5xl"><TitleMath title={fm.title} /></h1>
          {fm.summary && <p className="mt-3 text-lg text-muted">{fm.summary}</p>}
          <div className="sticky top-[calc(env(safe-area-inset-top,0px)+6.5rem)] z-20 mt-5 flex flex-wrap items-center gap-3 rounded-xl border border-line bg-bg/90 px-3 py-2 backdrop-blur md:top-[calc(env(safe-area-inset-top,0px)+3.75rem)]">
            <nav aria-label="Lesson steps" className="flex flex-wrap gap-1 font-mono text-xs">
              {[...STEPS, "connect" as const].map((s, i) => (
                <AnchorLink key={s} id={s} className="rounded px-2 py-1 text-muted hover:text-accent">
                  {i + 1}. {t(`lesson.${s}`)}
                </AnchorLink>
              ))}
            </nav>
            <div className="ml-auto"><DepthToggle /></div>
          </div>
        </header>
        {content}
        <section id="connect" aria-labelledby="connect-h" className="scroll-mt-28 border-t border-line py-10">
          <h2 id="connect-h" className="mb-4 font-mono text-xs uppercase tracking-[0.25em] text-accent">06 · {t("lesson.connect")}</h2>
          <div className="space-y-6">
            <div className="rounded-2xl border border-accent/40 bg-surface p-5">
              <h3 className="font-semibold text-accent">{t("lesson.why")}</h3>
              <p className="mt-1">{fm.realWorld}</p>
            </div>
            <NodeLinks ids={fm.prerequisites} label={t("lesson.before")} />
            <NodeLinks ids={[...new Set([...(fm.next ?? []), ...after])]} label={t("lesson.after")} />
            <CompleteButton id={n.id} />
            {fm.sources?.length > 0 && (
              <details className="text-sm text-muted">
                <summary className="cursor-pointer">{t("lesson.sources")}</summary>
                <ul className="mt-2 list-disc pl-5">
                  {fm.sources.map((s) => <li key={s}>{s}</li>)}
                </ul>
              </details>
            )}
          </div>
        </section>
      </article>
      <LessonMascot />
    </LessonProvider>
  );
}
