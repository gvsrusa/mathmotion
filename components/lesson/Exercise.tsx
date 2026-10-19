"use client";
import dynamic from "next/dynamic";
import { useId, useState } from "react";
import { useLesson } from "./LessonContext";
import { MathText } from "./MathText";
import { t } from "@/lib/i18n";
import type { FigureSpec } from "./Figure";

// Figures pull in mathjs for plots; load them only for exercises that have one.
const Figure = dynamic(() => import("./Figure"), { ssr: false });

/** "0.75", "3/4", "−1,5", "-2 1/2" → number (NaN if unreadable). */
export function parseAnswer(raw: string): number {
  const s = raw.trim().replace(/−/g, "-").replace(",", ".");
  const mixed = s.match(/^(-?)(\d+)\s+(\d+)\/(\d+)$/);
  if (mixed) return (mixed[1] ? -1 : 1) * (Number(mixed[2]) + Number(mixed[3]) / Number(mixed[4]));
  const frac = s.match(/^(-?[\d.]+)\/(-?[\d.]+)$/);
  if (frac) return Number(frac[1]) / Number(frac[2]);
  return s === "" ? NaN : Number(s);
}

const GREEK: Record<string, string> = { pi: "π", theta: "θ", alpha: "α", beta: "β", lambda: "λ", sigma: "σ", mu: "μ", infty: "∞", cdot: "·", times: "×" };

/** Rough plain-text reading of "$…$" strings for accessible names (KaTeX's MathML isn't used for button names). */
export function speakable(s: string) {
  return s
    .replace(/\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}/g, "$1 over $2")
    .replace(/\\[dt]?frac(\d)(\d)/g, "$1 over $2")
    .replace(/\\(\w+)/g, (_, w: string) => GREEK[w] ?? ` ${w} `)
    .replace(/[${}]/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

type Props = {
  prompt: string;
  hint?: string;
  /** Shown after a correct answer: the "why". */
  explain?: string;
  /** Static picture above the prompt (plots, points, shapes). */
  figure?: FigureSpec;
  /** Called on every check (review mode grades the first one). */
  onResult?: (ok: boolean) => void;
} & (
  | { kind: "number"; answer: number; tolerance?: number; unit?: string }
  | { kind: "choice"; choices: string[]; answer: number }
);

/** Compute / predict exercise with instant feedback. Strings may contain $inline math$. */
export function Exercise(props: Props) {
  const id = useId();
  const { solve, react } = useLesson();
  const [value, setValue] = useState("");
  const [picked, setPicked] = useState<number | null>(null);
  const [state, setState] = useState<"idle" | "ok" | "bad">("idle");
  const [showHint, setShowHint] = useState(false);

  function check(choice?: number) {
    let ok: boolean;
    if (props.kind === "number") {
      const v = parseAnswer(value);
      ok = Number.isFinite(v) && Math.abs(v - props.answer) <= (props.tolerance ?? 1e-6);
    } else {
      ok = choice === props.answer;
    }
    setState(ok ? "ok" : "bad");
    props.onResult?.(ok);
    if (ok) solve(id);
    else react("think", "Close! Peek at the hint?");
  }

  return (
    <div className="my-4 rounded-xl border border-line bg-surface p-4" data-testid="exercise">
      {props.figure && <Figure {...props.figure} />}
      <p className="font-medium" id={`${id}-q`}>
        <MathText>{props.prompt}</MathText>
      </p>
      {props.kind === "number" ? (
        <form
          className="mt-3 flex flex-wrap items-center gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            check();
          }}
        >
          <input
            inputMode="decimal"
            aria-label={speakable(props.prompt)}
            value={value}
            onChange={(e) => {
              setValue(e.target.value);
              setState("idle");
            }}
            className="w-32 rounded-lg border border-line bg-bg px-3 py-2 font-mono"
          />
          {props.unit && <span className="text-muted">{props.unit}</span>}
          <button className="rounded-lg bg-accent px-4 py-2 font-semibold text-accent-ink">{t("ui.check")}</button>
        </form>
      ) : (
        <div className="mt-3 flex flex-wrap gap-2" role="group" aria-labelledby={`${id}-q`}>
          {props.choices.map((c, i) => (
            <button
              key={i}
              type="button"
              aria-pressed={picked === i}
              onClick={() => {
                setPicked(i);
                check(i);
              }}
              className={`rounded-lg border px-3 py-2 text-left ${
                picked === i ? (state === "ok" ? "border-ok" : "border-bad") : "border-line"
              }`}
            >
              {/* KaTeX's MathML doesn't feed button names, so give screen readers a plain reading */}
              <span aria-hidden>
                <MathText>{c}</MathText>
              </span>
              <span className="sr-only">{speakable(c)}</span>
            </button>
          ))}
        </div>
      )}
      <div aria-live="polite" className="mt-2 min-h-6 text-sm">
        {state === "ok" && (
          <p className="text-ok">
            {t("ui.correct")} {props.explain && <MathText>{props.explain}</MathText>}
          </p>
        )}
        {state === "bad" && <p className="text-bad">{t("ui.tryAgain")}</p>}
      </div>
      {props.hint && (
        <div className="text-sm">
          <button type="button" className="text-accent underline" onClick={() => setShowHint((h) => !h)} aria-expanded={showHint}>
            {t("ui.hint")}
          </button>
          {showHint && (
            <p className="mt-1 text-muted">
              <MathText>{props.hint}</MathText>
            </p>
          )}
        </div>
      )}
    </div>
  );
}
