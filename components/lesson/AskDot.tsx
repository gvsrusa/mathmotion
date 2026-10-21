"use client";
import { useEffect, useMemo, useRef, useState } from "react";
import { usePathname } from "next/navigation";
import { useLesson } from "./LessonContext";
import { MathText } from "./MathText";
import { Mascot } from "@/components/visuals/Mascot";
import { LlmBadge } from "@/components/visuals/ai/llm/LlmBadge";
import { byId } from "@/lib/curriculum";
import { t } from "@/lib/i18n";
import { ageForDepth, askDot, lessonIdFromPath, llmEnabled, loadFixtures, type Outcome } from "@/lib/llm/client";
import { ASK_PROMPTS, ASK_PROMPT_IDS, LIMITS, freeTextAllowed, type AgeBand, type AskFixtures, type AskPromptId, type LlmResult } from "@/lib/llm/shared";

type Props = {
  /** lesson id (default: read from the URL) */
  lesson?: string;
  /** which chips to offer (default simple, analogy, why, quiz) */
  chips?: AskPromptId[];
  /** fix Dot's audience instead of following the depth toggle (intuition → kid, student → teen, rigorous → adult) */
  age?: AgeBand;
};

/**
 * Ask Dot: the lesson mascot answers questions about *this* lesson with a free LLM (Workers AI Gemma 4,
 * Groq gpt-oss as fallback), moderated both ways by Llama Guard. L0–L4 and kids-tagged lessons get preset
 * chips only; other lessons also get a free-text box. The prompt is built on the server from the lesson's
 * id, so answers stay on topic. With NEXT_PUBLIC_LLM off, or offline, it shows recordings
 * (public/ml/fixtures/askdot.json) and hides itself on lessons that have none.
 * MDX: <AskDot />, <AskDot chips={["simple", "quiz"]} />, <AskDot age="kid" />.
 */
export function AskDot({ lesson, chips, age }: Props) {
  const pathname = usePathname();
  const lessonId = lesson ?? lessonIdFromPath(pathname);
  const info = lessonId ? byId.get(lessonId) : undefined;
  const { depth, react } = useLesson();
  const live = llmEnabled();
  const free = live && freeTextAllowed(info);
  const band: AgeBand = age ?? (info && !freeTextAllowed(info) ? "kid" : ageForDepth(depth));
  const [recorded, setRecorded] = useState<AskFixtures | null>(null);
  const [answer, setAnswer] = useState<(Outcome<LlmResult> & { q: string }) | null>(null);
  const [busy, setBusy] = useState(false);
  const [text, setText] = useState("");
  const challengeRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    loadFixtures<AskFixtures>("askdot").then(setRecorded);
  }, []);

  const offered = useMemo(() => {
    const ids = (chips?.length ? chips : (["simple", "analogy", "why", "quiz"] as AskPromptId[])).filter((c) => ASK_PROMPT_IDS.includes(c));
    if (live) return ids;
    return ids.filter((c) => recorded && Object.keys(recorded.ask).some((k) => k.startsWith(`${lessonId}|${c}|`)));
  }, [chips, live, recorded, lessonId]);

  if (!info || (!live && !offered.length)) return null;

  async function ask(q: { promptId?: AskPromptId; userText?: string }, label: string) {
    setBusy(true);
    react("think", t("llm.thinking"));
    const out = await askDot({ lessonId: lessonId!, age: band, ...q }, { challenge: () => challengeRef.current });
    setAnswer({ ...out, q: label });
    setBusy(false);
    react(out.source === "none" ? "oops" : "point");
  }

  const res = answer && answer.source !== "none" ? answer.data : null;
  return (
    <aside aria-labelledby="askdot-h" className="not-prose my-6 rounded-2xl border border-accent/40 bg-surface p-4" data-testid="askdot">
      <div className="flex items-center gap-3">
        <Mascot pose={busy ? "think" : "wave"} size={40} />
        <h3 id="askdot-h" className="font-semibold text-accent">
          {t("askdot.title")}
        </h3>
      </div>
      <div role="group" aria-label={t("askdot.chips")} className="mt-3 flex flex-wrap gap-2">
        {offered.map((c) => (
          <button
            key={c}
            type="button"
            disabled={busy}
            onClick={() => ask({ promptId: c }, ASK_PROMPTS[c].label)}
            className="min-h-11 rounded-full border border-line px-3 py-1.5 text-sm hover:border-accent disabled:opacity-50"
          >
            {ASK_PROMPTS[c].label}
          </button>
        ))}
      </div>
      {free && (
        <form
          className="mt-3 flex flex-wrap gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            const q = text.trim();
            if (q && !busy) ask({ userText: q }, q);
          }}
        >
          <input
            value={text}
            maxLength={LIMITS.userText}
            onChange={(e) => setText(e.target.value)}
            aria-label={t("askdot.placeholder")}
            placeholder={t("askdot.placeholder")}
            className="min-h-11 min-w-0 flex-1 basis-60 rounded-lg border border-line bg-bg px-3 py-2 text-sm"
          />
          <button type="submit" disabled={busy} className="min-h-11 rounded-lg bg-accent px-4 py-2 text-sm font-semibold text-accent-ink disabled:opacity-50">
            {t("askdot.send")}
          </button>
        </form>
      )}
      <div aria-live="polite" className="mt-3 space-y-2 text-sm">
        {busy && <p className="text-muted">{t("llm.thinking")}</p>}
        {!busy && answer && (
          <>
            <p className="font-medium">{answer.q}</p>
            {res ? (
              <>
                {res.text.split(/\n{2,}/).map((para, i) => (
                  <p key={i} className="whitespace-pre-line">
                    <MathText>{para}</MathText>
                  </p>
                ))}
                <div className="flex flex-wrap items-center gap-2 pt-1 text-xs text-muted">
                  <LlmBadge source={answer.source} model={res.model} provider={res.provider} date={answer.source === "recorded" ? recorded?.recordedAt : undefined} />
                  <span>{t("askdot.source", { title: info.title })}</span>
                </div>
                <p className="text-xs text-muted">{t("llm.aiNote")}</p>
              </>
            ) : (
              <p className="text-muted">{t("llm.none")}</p>
            )}
          </>
        )}
      </div>
      <div ref={challengeRef} className="mt-2 empty:hidden" />
    </aside>
  );
}
