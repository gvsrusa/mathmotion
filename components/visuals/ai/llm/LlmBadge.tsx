"use client";
// "Live" / "Recorded" badge shared by LiveLLM and <AskDot> (not a visual itself).
import { t } from "@/lib/i18n";
import { MODELS, type ModelId } from "@/lib/llm/shared";

export function LlmBadge({ source, model, provider, date }: { source: "live" | "recorded" | "none"; model?: ModelId; provider?: string; date?: string }) {
  if (source === "none") return null;
  const live = source === "live";
  const name = model ? MODELS[model].label : "";
  const via = provider === "groq" ? " · Groq" : provider === "workers-ai" ? " · Workers AI" : "";
  return (
    <span
      data-testid="llm-badge"
      data-source={source}
      className={`inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 font-mono text-[11px] ${live ? "border-ok text-ok" : "border-line text-muted"}`}
    >
      <span aria-hidden>{live ? "●" : "◌"}</span>
      {live ? t("llm.live") : t("llm.recorded", { date: date ?? "" }).trim()}
      {name && (
        <span className="text-muted">
          · {name}
          {via}
        </span>
      )}
    </span>
  );
}
