"use client";
// @visual view
// @height 900
import { useMemo, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { Button, Frame, Slider, fmt } from "../../shared";
import { Mascot } from "../../Mascot";
import { useLink } from "@/components/lesson/LessonContext";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { nbPosterior, nbPrior, nbTrain, nbWordProb } from "@/lib/ml/kernels";

export type SpamFilterBayesProps = {
  /** starting message, words separated by spaces (unknown words are kept but ignored) */
  message?: string;
  /** additive smoothing α (default 1; slider 0–2) */
  alpha?: number;
  /** show the α slider and teach buttons (default true) */
  knobs?: boolean;
  title?: string;
  /** on: "spam" (P(spam | message)), "tokens" (words in the message), "docs" (training messages), "alpha", "logodds" (natural log) */
  task?: TaskSpec & { on?: "spam" | "tokens" | "docs" | "alpha" | "logodds" };
};

const VOCAB = ["free", "win", "prize", "money", "click", "now", "offer", "lunch", "meeting", "homework", "mum", "tomorrow", "thanks"];
const START: { text: string; label: number }[] = [
  { text: "win free prize now", label: 1 },
  { text: "free money click", label: 1 },
  { text: "click now win money", label: 1 },
  { text: "free offer click now", label: 1 },
  { text: "win prize money", label: 1 },
  { text: "lunch tomorrow thanks", label: 0 },
  { text: "meeting tomorrow", label: 0 },
  { text: "homework tomorrow thanks", label: 0 },
  { text: "mum says thanks", label: 0 },
  { text: "money for lunch", label: 0 },
  { text: "meeting now thanks", label: 0 },
];
const tok = (s: string) => s.toLowerCase().split(/\s+/).filter(Boolean);
const CLS = ["ham", "spam"];
const COL = ["var(--link-1)", "var(--accent)"];

/**
 * SpamFilterBayes — naive Bayes as two jars of words. Each jar (ham blue, spam orange) holds every word from the
 * messages it was taught; tap words to drop them into a new message. Every word is a weight on the balance: its
 * likelihood ratio P(word | spam) / P(word | ham), computed from the jars with add-α smoothing; the prior is the
 * share of messages in each jar. The beam tilts by the log-odds and the bar shows P(spam | message) exactly.
 * "Teach" files the current message into a jar (its words fly in) and everything re-counts. Break it: set α = 0
 * and one word never seen in spam vetoes spam completely; repeat "free" five times and the filter becomes
 * absurdly sure (it treats copies as independent evidence). Links: "prior" (3 yellow), "lik" (2 green, word
 * weights), "post" (5 accent, posterior bar).
 */
export function SpamFilterBayes({ message = "free lunch tomorrow", alpha: a0 = 1, knobs = true, title = "Two jars of words", task }: SpamFilterBayesProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const [docs, setDocs] = useState(START.map((d) => ({ tokens: tok(d.text), label: d.label })));
  const [msg, setMsg] = useState<{ w: string; id: number }[]>(() => tok(message).map((w, i) => ({ w, id: i })));
  const [nextId, setNextId] = useState(1000);
  const [alpha, setAlpha] = useState(a0);
  const [flash, setFlash] = useState<number | null>(null);
  const m = useMemo(() => nbTrain(docs, CLS, alpha, VOCAB), [docs, alpha]);
  const words = msg.map((t) => t.w);
  const post = nbPosterior(m, words);
  const pSpam = post.posterior[1];
  const logOdds = post.logScore[1] - post.logScore[0];
  const veto = post.logScore.map((v) => !Number.isFinite(v));
  const lr = (w: string) => {
    const i = VOCAB.indexOf(w);
    if (i < 0) return NaN;
    const ps = nbWordProb(m, 1, i);
    const ph = nbWordProb(m, 0, i);
    return ph === 0 ? (ps === 0 ? NaN : Infinity) : ps / ph;
  };
  const value = task?.on === "tokens" ? msg.length : task?.on === "docs" ? docs.length : task?.on === "alpha" ? alpha : task?.on === "logodds" ? logOdds : pSpam;
  const done = useTask(task, value);
  const lPrior = useLink("prior");
  const lLik = useLink("lik");
  const lPost = useLink("post");

  const add = (w: string) => {
    setMsg((s) => [...s, { w, id: nextId }]);
    setNextId((i) => i + 1);
  };
  const teach = (label: number) => {
    if (!words.length) return;
    setDocs((d) => [...d, { tokens: words, label }]);
    setFlash(label);
    setTimeout(() => setFlash(null), 900);
    announce(`Taught: "${words.join(" ")}" is ${CLS[label]}. ${docs.length + 1} training messages.`);
  };
  const tilt = Number.isNaN(logOdds) ? 0 : Math.max(-24, Math.min(24, (Number.isFinite(logOdds) ? logOdds : Math.sign(logOdds) * 99) * 8));

  const dot = veto[0] && veto[1]
    ? { pose: "oops" as const, say: "Both jars say “impossible!” (a zero count on each side). With α = 0 the filter has nothing left to go on." }
    : veto[1] || veto[0]
      ? { pose: "oops" as const, say: `Zero-count veto: one word never seen in the ${veto[1] ? "spam" : "ham"} jar makes that jar say 0%, whatever else the message says. Smoothing (α > 0) fixes it.` }
      : words.filter((w) => w === "free").length >= 4
        ? { pose: "think" as const, say: `${fmt(pSpam * 100, 1)}% spam! Naive Bayes counts every copy of “free” as brand-new evidence. Real words aren't that independent.` }
        : msg.length === 0
          ? { pose: "wave" as const, say: "Tap words to write a message. Each word tips the balance toward the jar where it's more common." }
          : { pose: "point" as const, say: `Each word is a weight: ×(how common in spam ÷ how common in ham). Together: ${Math.round(pSpam * 100)}% spam.` };

  const desc = `Message: ${words.join(" ") || "empty"}. Probability of spam ${fmt(pSpam * 100, 1)} percent, log-odds ${Number.isFinite(logOdds) ? fmt(logOdds, 2) : "infinite"}. Smoothing alpha ${fmt(alpha, 1)}. ${docs.length} training messages.`;

  const jar = (c: number) => {
    const counts = m.counts[c];
    const total = counts.reduce((s, v) => s + v, 0);
    return (
      <div className="min-w-0 flex-1">
        <div className="mb-1 text-center text-sm" style={{ color: COL[c] }}>
          {CLS[c]} jar · {m.docs[c]} msgs
        </div>
        <motion.div
          animate={flash === c && !reduced ? { scale: [1, 1.04, 1] } : { scale: 1 }}
          transition={{ duration: 0.5 }}
          className="relative mx-auto min-h-36 w-full max-w-[15rem] rounded-b-[2.2rem] rounded-t-lg border-2 border-t-[6px] px-2 pb-3 pt-2"
          style={{ borderColor: COL[c], background: `color-mix(in srgb, ${COL[c]} 7%, transparent)` }}
        >
          <div className="flex flex-wrap content-end justify-center gap-1">
            {VOCAB.map((w, i) =>
              counts[i] ? (
                <motion.span
                  key={`${w}-${counts[i]}`}
                  initial={reduced ? false : { y: -30, opacity: 0 }}
                  animate={{ y: 0, opacity: 1 }}
                  transition={{ type: "spring", stiffness: 260, damping: 16 }}
                  className="rounded-full border px-1.5 py-0.5 font-mono text-[11px]"
                  style={{ borderColor: COL[c] }}
                  title={`${w}: ${counts[i]}`}
                >
                  {w}
                  <sup className="ml-0.5 text-muted">{counts[i]}</sup>
                </motion.span>
              ) : null,
            )}
          </div>
          <div className="mt-1 text-center text-[11px] text-muted">{total} words</div>
        </motion.div>
      </div>
    );
  };

  return (
    <Frame
      title={title}
      desc={desc}
      controls={
        knobs ? (
          <>
            <Slider label="smoothing α" value={alpha} min={0} max={2} step={0.1} onChange={setAlpha} format={(v) => fmt(v, 1)} />
            <Button onClick={() => teach(1)}>Teach: this is spam</Button>
            <Button onClick={() => teach(0)}>Teach: this is ham</Button>
            <Button onClick={() => setDocs(START.map((d) => ({ tokens: tok(d.text), label: d.label })))}>Reset jars</Button>
          </>
        ) : undefined
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="flex gap-2 sm:gap-6">
        {jar(0)}
        {jar(1)}
      </div>

      <div className="mt-3" role="group" aria-label="Words you can add to the message">
        <div className="mb-1 text-[11px] uppercase tracking-wider text-muted">tap a word to add it</div>
        <div className="flex flex-wrap gap-1.5">
          {VOCAB.map((w) => (
            <button key={w} type="button" onClick={() => add(w)} className="min-h-9 rounded-md border border-line px-2 py-1 font-mono text-sm hover:border-accent">
              {w}
            </button>
          ))}
        </div>
      </div>

      <div className="mt-3 rounded-lg border border-line p-2">
        <div className="mb-1 flex items-center justify-between text-[11px] uppercase tracking-wider text-muted">
          <span>your message (tap a word to remove it)</span>
          {msg.length > 0 && (
            <button type="button" className="min-h-9 rounded border border-line px-2 normal-case tracking-normal hover:border-accent" onClick={() => setMsg([])}>
              clear
            </button>
          )}
        </div>
        <div className="flex min-h-14 flex-wrap items-end gap-1.5" {...lLik.props}>
          <AnimatePresence initial={false}>
            {msg.map((t) => {
              const r = lr(t.w);
              const known = Number.isFinite(r) || r === Infinity;
              const toward = r > 1 ? 1 : 0;
              return (
                <motion.button
                  key={t.id}
                  type="button"
                  layout={!reduced}
                  initial={reduced ? false : { y: -60, opacity: 0, rotate: -12 }}
                  animate={{ y: 0, opacity: 1, rotate: 0 }}
                  exit={reduced ? undefined : { y: 30, opacity: 0 }}
                  transition={{ type: "spring", stiffness: 320, damping: 18 }}
                  onClick={() => setMsg((s) => s.filter((q) => q.id !== t.id))}
                  aria-label={`${t.w}: ${known ? `${r === Infinity ? "infinitely" : fmt(r, 2) + " times"} as likely in spam as in ham` : "unknown word, ignored"}. Remove.`}
                  className="flex min-h-11 flex-col items-center rounded-md border-2 px-2 py-0.5"
                  style={{ borderColor: known ? COL[toward] : "var(--line)", outline: lLik.on ? "2px solid var(--link-2)" : undefined }}
                >
                  <span className="font-mono text-sm">{t.w}</span>
                  <span className="font-mono text-[11px] tabular-nums" style={{ color: known ? "var(--link-2)" : "var(--muted)" }}>
                    {!known ? "?" : r === Infinity ? "×∞" : r === 0 ? "×0" : `×${fmt(r, 2)}`}
                  </span>
                </motion.button>
              );
            })}
          </AnimatePresence>
          {msg.length === 0 && <span className="text-sm text-muted">empty</span>}
        </div>
      </div>

      <div className="mt-3 grid grid-cols-1 items-center gap-3 sm:grid-cols-[1fr_1.2fr]">
        <svg viewBox="0 -26 240 172" className="mx-auto w-full max-w-[260px]" role="img" aria-label={`Balance tilts toward ${pSpam > 0.5 ? "spam" : pSpam < 0.5 ? "ham" : "neither"}.`}>
          <path d="M120,62 l-16,46 h32z" fill="var(--line)" />
          <g transform={`rotate(${tilt} 120 62)`} style={{ transition: reduced ? undefined : "transform 0.45s cubic-bezier(.3,1.6,.5,1)" }}>
            <rect x={14} y={58} width={212} height={8} rx={4} fill="var(--ink)" opacity={0.85} />
            <g transform={`rotate(${-tilt} 30 62)`}>
              <path d="M10,62 l20,-36 l20,36" fill="none" stroke="var(--muted)" />
              <rect x={6} y={58} width={48} height={8} rx={3} fill="var(--link-1)" />
              <text x={30} y={86} textAnchor="middle" fontSize={13} fill="var(--link-1)">
                ham
              </text>
            </g>
            <g transform={`rotate(${-tilt} 210 62)`}>
              <path d="M190,62 l20,-36 l20,36" fill="none" stroke="var(--muted)" />
              <rect x={186} y={58} width={48} height={8} rx={3} fill="var(--accent)" />
              <text x={210} y={86} textAnchor="middle" fontSize={13} fill="var(--accent)">
                spam
              </text>
            </g>
          </g>
          <circle cx={120} cy={62} r={5} fill="var(--surface)" stroke="var(--ink)" strokeWidth={2} />
        </svg>
        <div>
          <div className="mb-1 flex justify-between text-sm" {...lPost.props}>
            <span style={{ color: "var(--link-1)" }}>ham {fmt((1 - pSpam) * 100, 1)}%</span>
            <span style={{ color: "var(--accent)" }}>spam {fmt(pSpam * 100, 1)}%</span>
          </div>
          <div className="flex h-6 overflow-hidden rounded-md border" style={{ borderColor: lPost.on ? "var(--accent)" : "var(--line)" }} {...lPost.props}>
            <div className="transition-[width] duration-300" style={{ width: `${(1 - pSpam) * 100}%`, background: "var(--link-1)" }} />
            <div className="transition-[width] duration-300" style={{ width: `${pSpam * 100}%`, background: "var(--accent)" }} />
          </div>
          <div className="mt-2 grid grid-cols-2 gap-1.5 text-sm">
            <div className="rounded-lg border px-2 py-1" style={{ borderColor: lPrior.on ? "var(--link-3)" : "var(--line)" }} {...lPrior.props}>
              <div className="text-[11px] text-muted">prior P(spam)</div>
              <div className="font-mono tabular-nums" style={{ color: "var(--link-3)" }}>
                {fmt(nbPrior(m, 1), 3)}
              </div>
            </div>
            <div className="rounded-lg border border-line px-2 py-1">
              <div className="text-[11px] text-muted">log-odds spam : ham</div>
              <div className="font-mono tabular-nums">{Number.isFinite(logOdds) ? fmt(logOdds, 2) : logOdds > 0 ? "+∞" : logOdds < 0 ? "−∞" : "undefined"}</div>
            </div>
          </div>
        </div>
      </div>
      <div className="mt-2">
        <Mascot pose={dot.pose} say={dot.say} size={48} />
      </div>
    </Frame>
  );
}

export const demo: SpamFilterBayesProps = { message: "free lunch tomorrow" };
