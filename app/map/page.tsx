import type { Metadata } from "next";
import { computeLayout } from "@/lib/mapLayout";
import { KnowledgeMap } from "@/components/ui/KnowledgeMap";
import { t } from "@/lib/i18n";

export const metadata: Metadata = { title: t("map.title") };

export default function MapPage() {
  const layout = computeLayout();
  return (
    <div className="mx-auto max-w-7xl px-4 py-6">
      <h1 className="text-2xl font-bold sm:text-3xl">{t("map.title")}</h1>
      <p className="mt-1 text-muted">Every topic from counting (centre) out to quantum, then the AI levels on the outer rings (L10–L15). Lines are prerequisites. Scroll or pinch to zoom.</p>
      <KnowledgeMap {...layout} />
    </div>
  );
}
