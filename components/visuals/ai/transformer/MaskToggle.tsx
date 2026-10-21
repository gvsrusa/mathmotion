"use client";
// @visual view
// @height 820
// BERT vs GPT is one matrix: the attention mask. Causal (GPT: see only the left), bidirectional
// (BERT: see both sides) or prefix (T5 / prefix LM). Two games: fill in the blank, and guess the
// next word. A small count-based word model (lib/ml/transformer.ts: trainWordModel, guessWord) plays
// with whatever the mask lets it see, on an original mini corpus.
import { useMemo, useState } from "react";
import { Button, Frame } from "../../shared";
import { Choice } from "../../fourier/kit";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { guessWord, maskCount, trainWordModel, wordMask } from "@/lib/ml/transformer";
import { WBar, heat } from "./kit";

type Mode = "causal" | "bidirectional" | "prefix";
export type MaskToggleProps = {
  /** Starting mask (default "causal"). */
  mode?: Mode;
  /** Masks offered (default causal and bidirectional). */
  modes?: Mode[];
  /** "blank" (fill in the blank, default) or "next" (guess the next word). */
  game?: "blank" | "next";
  /** Show the game switch (default true). */
  games?: boolean;
  /** Starting puzzle index (default 0). */
  puzzle?: number;
  title?: string;
  /**
   * on: "mode" (0 causal, 1 bidirectional, 2 prefix), "solved" (puzzles the model gets right with
   * this mask, in this game), "p" (probability of the right word, 2 dp), "visible" (cells the mask
   * lets through), "peek" (1 when the mask lets the model see the answer in the next-word game).
   */
  task?: TaskSpec & { on?: "mode" | "solved" | "p" | "visible" | "peek" };
};

export const MASK_CORPUS = [
  "the dog barked at the mailman", "the cat purred on the sofa", "the cow said moo to the farmer", "the duck said quack in the pond",
  "the bird sang in the tree", "the frog jumped into the pond", "the baby laughed at the clown", "the dog chased the ball",
  "the cat chased the mouse", "the cow ate the grass", "the bird built a nest", "a dog barked all night", "a cat purred softly",
  "the farmer milked the cow", "the children played in the park", "the sun rose over the hill", "the moon shone over the sea",
  "the fish swam in the sea", "the rain fell on the roof", "the snow fell on the hill", "we ate cake at the party",
  "we sang songs at the party", "she baked a cake for the party", "he read a book in bed",
];
/** [sentence, index of the hidden word]. */
export const MASK_PUZZLES: [string, number][] = [
  ["the dog barked at the mailman", 1],
  ["the duck said quack in the pond", 3],
  ["the cat purred on the sofa", 1],
  ["the farmer milked the cow", 1],
  ["the fish swam in the sea", 2],
  ["we sang songs at the party", 1],
];
const MODE_NUM: Record<Mode, number> = { causal: 0, bidirectional: 1, prefix: 2 };
const MODE_LABEL: Record<Mode, string> = { causal: "GPT: causal", bidirectional: "BERT: both sides", prefix: "T5: prefix" };

/** Which positions the hidden word's row can see; for "next" the hidden word is the next input. */
function solve(model: ReturnType<typeof trainWordModel>, words: string[], i: number, mode: Mode, game: "blank" | "next") {
  const T = words.length, prefix = Math.ceil(T / 2);
  const mask = wordMask(T, mode, prefix);
  if (game === "next") {
    // the model sits at word i − 1 and must say word i; can row i − 1 see column i?
    const peek = mask[i - 1][i];
    const guesses = peek ? [{ word: words[i], p: 1 }] : guessWord(model, words, i, "causal");
    return { mask, guesses, peek, row: i - 1 };
  }
  const seesRight = i + 1 < T && mask[i][i + 1];
  return { mask, guesses: guessWord(model, words, i, seesRight ? "bidirectional" : "causal"), peek: false, row: i };
}

/**
 * MaskToggle — a sentence, its word × word attention mask (row = the word asking, lit cell = it may
 * look at that column) and a word model that guesses the hidden word with only what the mask lets
 * it see. Blank game: the GPT mask sees only the left, the BERT mask both sides, the prefix mask
 * both sides inside the first half. Next-word game: with a BERT mask the row can see the answer
 * itself ("peeking"), which is why GPT-style training needs the causal mask. Scoreboard counts the
 * puzzles each mask solves. Links: "mask" (5 accent: lit cells), "row" (1 blue: the asking word),
 * "guess" (3 yellow: model guesses).
 */
export function MaskToggle({ mode: m0 = "causal", modes = ["causal", "bidirectional"], game: g0 = "blank", games = true, puzzle = 0, title, task }: MaskToggleProps) {
  const announce = useAnnounce();
  const model = useMemo(() => trainWordModel(MASK_CORPUS), []);
  const [mode, setMode] = useState<Mode>(m0);
  const [game, setGame] = useState(g0);
  const [pi, setPi] = useState(puzzle % MASK_PUZZLES.length);
  const [shown, setShown] = useState(false);
  const lm = useLink("mask"), lr = useLink("row"), lg = useLink("guess");

  const [sent, idx] = MASK_PUZZLES[pi];
  const words = sent.split(" ");
  const r = solve(model, words, idx, mode, game);
  const pRight = r.guesses.find((g) => g.word === words[idx])?.p ?? 0;
  const right = r.guesses[0].word === words[idx];
  const board = useMemo(
    () => (["causal", "bidirectional", "prefix"] as Mode[]).map((md) => ({ md, n: MASK_PUZZLES.filter(([s, i]) => { const w = s.split(" "); return solve(model, w, i, md, game).guesses[0].word === w[i]; }).length })),
    [model, game],
  );
  const solved = board.find((b) => b.md === mode)!.n;
  const value = { mode: MODE_NUM[mode], solved, p: Math.round(pRight * 100) / 100, visible: maskCount(r.mask), peek: r.peek ? 1 : 0 }[task?.on ?? "mode"];
  const done = useTask(task, value);

  const pick = (md: Mode) => {
    setMode(md);
    const nr = solve(model, words, idx, md, game);
    announce(`${MODE_LABEL[md]} mask. Model guesses ${nr.guesses[0].word}${nr.peek ? " by peeking at the answer" : ""}.`);
  };

  return (
    <Frame
      title={title ?? (game === "blank" ? "Fill in the blank: which mask can do it?" : "Guess the next word: which mask can cheat?")}
      desc={`${MODE_LABEL[mode]} mask, ${game === "blank" ? "fill-in-the-blank" : "next-word"} game. Sentence: ${words.map((w, i) => (i === idx ? "blank" : w)).join(" ")}. Model guesses ${r.guesses[0].word}, ${Math.round(r.guesses[0].p * 100)} percent${r.peek ? ", by peeking" : ""}.`}
      controls={
        <>
          <Choice label="mask" value={mode} options={modes.map((id) => ({ id, label: MODE_LABEL[id] }))} onChange={pick} />
          {games && <Choice label="game" value={game} options={[{ id: "blank", label: "fill the blank" }, { id: "next", label: "next word" }]} onChange={(v) => { setGame(v); setShown(false); }} />}
          <Button onClick={() => { setPi((pi + 1) % MASK_PUZZLES.length); setShown(false); }}>next sentence ↻</Button>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mb-3 flex flex-wrap items-center gap-1.5 text-lg" aria-label="Sentence">
        {words.map((w, i) => {
          const hidden = i === idx;
          const future = game === "next" && i > idx;
          const visible = r.mask[r.row][i];
          return (
            <span
              key={i}
              className="rounded-lg border px-2 py-1 font-mono"
              style={{
                borderColor: hidden ? "var(--accent)" : i === r.row ? "var(--link-1)" : "var(--line)",
                color: (future && !shown) || (!visible && !hidden) ? "var(--muted)" : undefined,
                textDecoration: !visible && !hidden ? "line-through" : undefined,
              }}
            >
              {hidden && !shown ? "___" : future && !shown ? "…" : w}
            </span>
          );
        })}
        <Button onClick={() => setShown(!shown)}>{shown ? "hide answer" : "show answer"}</Button>
      </div>
      <div className="flex flex-wrap items-start gap-4">
        <div className="overflow-x-auto" tabIndex={0} role="group" aria-label="Attention mask: rows ask, columns are looked at" {...lm.props}>
          <table className="border-separate border-spacing-0.5 font-mono text-[11px]">
            <tbody>
              <tr>
                <td />
                {words.map((w, j) => (
                  <td key={j} className="px-0.5 text-center text-muted">{j === idx && !shown ? "___" : w.slice(0, 5)}</td>
                ))}
              </tr>
              {words.map((w, i) => (
                <tr key={i} {...(i === r.row ? lr.props : {})}>
                  <td className="pr-1 text-right" style={{ color: i === r.row ? "var(--link-1)" : "var(--muted)", fontWeight: i === r.row && lr.on ? 700 : 400 }}>
                    {i === idx && !shown ? "___" : w.slice(0, 7)}
                  </td>
                  {r.mask[i].map((on, j) => (
                    <td key={j} className="h-6 w-9 rounded-sm text-center" style={{ background: on ? heat(lm.on ? 1 : i === r.row ? 0.85 : 0.35) : "transparent", border: on ? undefined : "1px dashed var(--line)", outline: i === r.row ? "1px solid var(--link-1)" : undefined }}>
                      {on ? "" : "·"}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-1 text-xs text-muted">lit = may look · blue row = the word making the guess</p>
        </div>
        <div className="min-w-0 flex-1 basis-56" {...lg.props}>
          <p className="mb-1 text-sm">
            Model’s guess for the {game === "blank" ? "blank" : "next word"}:{" "}
            {r.peek ? <b className="text-accent">peeking! The answer is in view.</b> : right ? <b style={{ color: "var(--ok)" }}>right</b> : <b style={{ color: "var(--bad)" }}>not sure / wrong</b>}
          </p>
          <div className="flex flex-col gap-1">
            {r.guesses.slice(0, 5).map((g) => (
              <WBar key={g.word} w={g.p} color="var(--link-3)" label={g.word} />
            ))}
          </div>
          <div className="mt-3 rounded-xl border border-line p-2 text-sm">
            <p className="mb-1 text-xs tracking-wider text-muted">SCOREBOARD · {MASK_PUZZLES.length} sentences, {game === "blank" ? "fill the blank" : "next word"}</p>
            {board.filter((b) => modes.includes(b.md)).map((b) => (
              <div key={b.md} className={`flex justify-between font-mono text-xs ${b.md === mode ? "text-accent" : ""}`}>
                <span>{MODE_LABEL[b.md]}</span>
                <span>
                  {b.n} / {MASK_PUZZLES.length}
                  {game === "next" && b.md !== "causal" && b.n === MASK_PUZZLES.length ? " (cheating)" : ""}
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </Frame>
  );
}

export const demo: MaskToggleProps = { modes: ["causal", "bidirectional", "prefix"] };
