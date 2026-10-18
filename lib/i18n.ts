import en from "@/locales/en.json";

// ponytail: single locale; add a locale switch + more JSON files when translations exist.
type Dict = Record<string, string>;
const dict: Dict = en;

/** t("hero.title", { name: "Dot" }) — looks up a key and fills {placeholders}. */
export function t(key: string, vars: Record<string, string | number> = {}): string {
  const s = dict[key] ?? key;
  return s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k] ?? `{${k}}`));
}
