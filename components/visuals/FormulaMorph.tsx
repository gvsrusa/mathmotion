"use client";
// @visual ssr
import katex from "katex";
import { useEffect, useId, useMemo, useState } from "react";
import { AnimatePresence, LayoutGroup, motion } from "motion/react";
import { Button, Frame, PlayButton } from "./shared";
import { useReducedMotion } from "@/components/ui/Providers";

type Token = { key: string; html: string };

/**
 * Frames are token lists separated by " | ". Tokens with the same key glide to their new
 * place; others fade in/out — so `cos π + i sin π` visibly becomes `−1`. Optional explicit
 * keys: "k::\\pi". Default key is the TeX itself (plus occurrence count).
 */
export function parseFrame(frame: string): { key: string; tex: string }[] {
  const seen = new Map<string, number>();
  return frame.split(" | ").map((raw) => {
    const m = raw.match(/^([\w-]+)::([\s\S]*)$/);
    const tex = (m ? m[2] : raw).trim();
    const base = m ? m[1] : tex;
    const k = seen.get(base) ?? 0;
    seen.set(base, k + 1);
    return { key: `${base}#${k}`, tex };
  });
}

export type FormulaMorphProps = { frames: string[]; captions?: string[]; autoplay?: boolean; interval?: number; title?: string };

export function FormulaMorph({ frames, captions = [], autoplay = true, interval = 2200, title = "Watch it transform" }: FormulaMorphProps) {
  const [i, setI] = useState(0);
  const [playing, setPlaying] = useState(autoplay);
  const reduced = useReducedMotion();
  const group = useId();
  const parsed: Token[][] = useMemo(
    () => frames.map((f) => parseFrame(f).map((t) => ({ key: t.key, html: katex.renderToString(t.tex, { throwOnError: false, output: "html" }) }))),
    [frames],
  );
  const mathml = useMemo(() => frames.map((f) => katex.renderToString(f.replace(/[\w-]+::/g, "").split(" | ").join(" "), { throwOnError: false, output: "mathml" })), [frames]);

  useEffect(() => {
    if (!playing || reduced) return;
    const t = setInterval(() => setI((k) => (k + 1) % frames.length), interval);
    return () => clearInterval(t);
  }, [playing, reduced, interval, frames.length]);

  // Reduced motion: show every key frame statically, in order.
  if (reduced)
    return (
      <Frame title={title}>
        <ol className="space-y-2">
          {parsed.map((tokens, k) => (
            <li key={k} className="flex flex-wrap items-baseline gap-x-1 text-2xl">
              <span className="mr-2 font-mono text-xs text-muted">{k + 1}.</span>
              <span dangerouslySetInnerHTML={{ __html: mathml[k] }} />
              {captions[k] && <span className="ml-3 text-sm text-muted">{captions[k]}</span>}
            </li>
          ))}
        </ol>
      </Frame>
    );

  return (
    <Frame
      title={title}
      controls={
        <>
          <PlayButton playing={playing} onToggle={() => setPlaying((p) => !p)} />
          <Button onClick={() => { setPlaying(false); setI((k) => (k - 1 + frames.length) % frames.length); }}>←</Button>
          <Button onClick={() => { setPlaying(false); setI((k) => (k + 1) % frames.length); }}>→</Button>
          <span className="font-mono text-xs text-muted">{i + 1} / {frames.length}</span>
        </>
      }
    >
      <div className="sr-only" aria-live="polite" dangerouslySetInnerHTML={{ __html: mathml[i] + (captions[i] ? ` ${captions[i]}` : "") }} />
      <LayoutGroup id={group}>
        <div aria-hidden className="flex min-h-24 flex-wrap items-center justify-center gap-x-2 text-3xl sm:text-4xl">
          <AnimatePresence mode="popLayout" initial={false}>
            {parsed[i].map((t) => (
              <motion.span
                key={t.key}
                layoutId={t.key}
                initial={{ opacity: 0, scale: 0.6, filter: "blur(6px)" }}
                animate={{ opacity: 1, scale: 1, filter: "blur(0px)" }}
                exit={{ opacity: 0, scale: 0.6, filter: "blur(6px)" }}
                transition={{ type: "spring", stiffness: 180, damping: 22 }}
                dangerouslySetInnerHTML={{ __html: t.html }}
              />
            ))}
          </AnimatePresence>
        </div>
      </LayoutGroup>
      {captions[i] && <p className="mt-2 text-center text-sm text-muted">{captions[i]}</p>}
    </Frame>
  );
}

export const demo: FormulaMorphProps = { frames: ["\\cos\\pi | + | i | \\sin\\pi", "(-1) | + | i | \\cdot 0", "-1", "e^{i\\pi} | = | -1"] };
