"use client";
// Shared bits for the discrete-math visuals (not a visual itself: no @visual marker).
import { tryParse, type Prop } from "@/lib/math/discrete";

const NAMES: Record<string, string> = {
  "¬": "not", "∧": "and", "∨": "or", "→": "implies", "↔": "if and only if", "(": "open bracket", ")": "close bracket",
  "∪": "union", "∩": "intersection", "\\": "minus", "ᶜ": "complement",
};

/** Token keypad + display for building a formula. `tokens` are inserted as-is. */
export function TokenPad({
  src,
  setSrc,
  tokens,
  label = "Formula",
}: {
  src: string;
  setSrc: (s: string) => void;
  tokens: string[];
  label?: string;
}) {
  const parsed = tryParse(src);
  return (
    <div className="w-full">
      <div className="flex flex-wrap gap-1.5" role="group" aria-label={`${label} keypad`}>
        {tokens.map((t) => (
          <button
            key={t}
            type="button"
            aria-label={NAMES[t] ? `${NAMES[t]} (${t})` : t}
            onClick={() => setSrc(src + t)}
            className="min-h-11 min-w-11 rounded-lg border border-line px-2 py-1.5 font-mono text-base hover:border-accent"
          >
            {t}
          </button>
        ))}
        <button type="button" onClick={() => setSrc([...src].slice(0, -1).join(""))} className="min-h-11 rounded-lg border border-line px-2 py-1.5 text-sm hover:border-accent">
          ⌫ delete
        </button>
        <button type="button" onClick={() => setSrc("")} className="min-h-11 rounded-lg border border-line px-2 py-1.5 text-sm hover:border-accent">
          clear
        </button>
      </div>
      {!parsed.ok && src.length > 0 && <p className="mt-1 text-sm text-bad">Not finished yet: {parsed.error.toLowerCase()}.</p>}
    </div>
  );
}

/** Parse or return null (for memo use). */
export function parseOr(src: string): Prop | null {
  const r = tryParse(src);
  return r.ok ? r.p : null;
}

export const TF = (b: boolean) => (b ? "T" : "F");
