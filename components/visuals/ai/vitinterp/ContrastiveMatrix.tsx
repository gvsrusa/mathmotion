"use client";
// @visual view
// @height 820
// CLIP in miniature: a tiny ViT image tower and a bag-of-words text tower trained live with the
// symmetric InfoNCE loss (lib/ml/interp.ts). Pictures and captions are invented procedurally.
// Written from scratch after Radford et al. 2021 (Fig. 1's similarity matrix and pseudocode).
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt } from "../../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { makeRng } from "@/lib/ml/nn";
import {
  ALL_CAPTIONS, CLIP_WORDS, COLOURS, HELD_OUT, SHAPES, captionIds, captionOf, clipBatch, isHeldOut, clipStep, createClip, embedImage, embedText, randomScene,
  renderScene, simMatrix, zeroShot, type Clip, type Scene,
} from "@/lib/ml/interp";
import { PixelCanvas, Stat, useBudgetLoop, useInView } from "./kit";
import { useWidth } from "../gptKit";

export type ContrastiveMatrixProps = {
  /** Pairs per batch (2–8; also the size of the matrix shown). Default 6. */
  batch?: number;
  /** Temperature τ (0.02–1). Default 0.1. */
  tau?: number;
  /** "train" (the matrix), "search" (zero-shot search on never-seen pairs), "both". Default "train". */
  mode?: "train" | "search" | "both";
  /** Start training when shown (default false; "search" mode always pre-trains). */
  autoplay?: boolean;
  /** Search box text for "search" mode. Default "a green fish". */
  query?: string;
  title?: string;
  /**
   * on: "matched" (rows whose best caption is the true one), "loss" (InfoNCE, smoothed), "steps",
   * "batch", "tau", "found" (1 when the search's best picture matches every word typed).
   */
  task?: TaskSpec & { on?: "matched" | "loss" | "steps" | "batch" | "tau" | "found" };
};

const PRETRAIN = 900;

/** A varied batch to look at: different shapes and colours where possible, never a held-out pair. */
function displayBatch(seed: number, n: number) {
  const r = makeRng(seed);
  const sh = shuffle([...SHAPES], r), co = shuffle([...COLOURS], r);
  const scenes: Scene[] = [];
  for (let i = 0; scenes.length < n; i++) {
    const shape = sh[i % sh.length], colour = co[(i + Math.floor(i / co.length)) % co.length];
    if (isHeldOut(shape, colour)) continue;
    scenes.push({ ...randomScene(r), shape, colour });
  }
  return { scenes, imgs: scenes.map((s) => renderScene(s)), caps: scenes.map(captionOf) };
}
function shuffle<T>(a: T[], r: () => number) {
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(r() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

/**
 * ContrastiveMatrix — CLIP's training picture, live. Rows are captions, columns are pictures;
 * each cell is the cosine similarity of the two embeddings (brighter = more alike). The true
 * pairs sit on the diagonal (dashed). Press Train: InfoNCE pulls every diagonal cell up and
 * pushes the rest of its row and column down, so the diagonal lights up. Batch-size and τ
 * sliders; ln N is the loss of a model that knows nothing. "search" mode: the trained model
 * scores pictures whose colour–shape pairs never appeared in training against any caption you
 * type — zero-shot retrieval and classification. Break it: a batch of 2 (one negative each)
 * trains a lazy model; τ = 1 makes the softmax too soft to care.
 * Links: "img" (1 blue: picture embeddings), "txt" (2 green: caption embeddings), "diag"
 * (5 accent: matching pairs), "neg" (4 pink: off-diagonal negatives), "tau" (3 yellow: τ).
 */
export function ContrastiveMatrix({ batch = 6, tau: tau0 = 0.1, mode = "train", autoplay = false, query = "a green fish", title, task }: ContrastiveMatrixProps) {
  const reduced = useReducedMotion();
  const [vref, inView] = useInView<HTMLDivElement>();
  const announce = useAnnounce();
  const [wrap, width] = useWidth<HTMLDivElement>();
  const [N, setN] = useState(Math.max(2, Math.min(8, batch)));
  const [tau, setTau] = useState(tau0);
  const [seed, setSeed] = useState(77);
  const search = mode !== "train";
  const [playing, setPlaying] = useState((autoplay || mode === "search") && !reduced);
  const [view, setView] = useState<{ clip: Clip | null; steps: number; loss: number }>({ clip: null, steps: 0, loss: 0 });
  const [q, setQ] = useState(query);
  const [testSeed, setTestSeed] = useState(5);
  const lImg = useLink("img"), lTxt = useLink("txt"), lDiag = useLink("diag"), lNeg = useLink("neg"), lTau = useLink("tau");

  const clipRef = useRef<Clip | null>(null);
  const rngRef = useRef(makeRng(4));
  const reset = useCallback(() => {
    clipRef.current = createClip(3);
    rngRef.current = makeRng(4);
    setView({ clip: clipRef.current, steps: 0, loss: Math.log(N) });
  }, [N]);
  useEffect(() => reset(), [reset]);

  const shown = useMemo(() => displayBatch(seed, N), [seed, N]);
  const target = mode === "search" ? PRETRAIN : 4000;
  const step = useCallback(() => {
    const c = clipRef.current;
    if (!c || c.steps >= target) return false;
    const b = clipBatch(rngRef.current, N);
    clipStep(c, b.imgs, b.caps, tau);
  }, [N, tau, target]);
  const paint = useCallback(() => {
    const c = clipRef.current;
    if (!c) return;
    setView({ clip: c, steps: c.steps, loss: c.loss });
    if (c.steps >= target) {
      setPlaying(false);
      announce(`Training paused after ${c.steps} steps.`);
    }
  }, [target, announce]);
  useBudgetLoop(inView && (playing), step, paint, 8);
  const burst = () => {
    for (let i = 0; i < (search ? PRETRAIN : 300); i++) if (step() === false) break;
    paint();
  };

  const S = useMemo(() => (view.clip ? simMatrix(view.clip.model, shown.imgs, shown.caps) : null), [view, shown]);
  const matched = S ? S.filter((row, i) => row.indexOf(Math.max(...row)) === i).length : 0;
  // matrix layout
  const w = width || 640;
  const labelW = w < 480 ? 92 : 132;
  const cell = Math.max(30, Math.min(64, Math.floor((w - labelW - 8) / N) - 2));

  // ---- search panel: pictures whose colour–shape pair was held out of training
  const tests = useMemo(() => {
    const r = makeRng(testSeed);
    return HELD_OUT.map(([shape, colour]) => {
      const s: Scene = { ...randomScene(r), shape, colour };
      return { scene: s, img: renderScene(s) };
    });
  }, [testSeed]);
  const words = q.toLowerCase().split(/\s+/).filter(Boolean);
  const unknown = words.filter((x) => !(CLIP_WORDS as readonly string[]).includes(x));
  const searchRes = useMemo(() => {
    if (!view.clip || !search || !captionIds(q).length) return null;
    const v = embedText(view.clip.model, q);
    const sims = tests.map((t) => {
      const u = embedImage(view.clip!.model, t.img);
      return u.reduce((s, x, k) => s + x * v[k], 0);
    });
    const guesses = tests.map((t) => zeroShot(view.clip!.model, t.img, ALL_CAPTIONS)[0].caption);
    return { sims, best: sims.indexOf(Math.max(...sims)), guesses };
  }, [view, tests, q, search]);
  const foundOk = (() => {
    if (!searchRes) return 0;
    const cap = captionOf(tests[searchRes.best].scene);
    const content = words.filter((x) => x !== "a");
    return content.length > 0 && content.every((x) => cap.split(" ").includes(x)) ? 1 : 0;
  })();
  const zsRight = searchRes ? searchRes.guesses.filter((g, i) => g === captionOf(tests[i].scene)).length : 0;

  const value = (() => {
    switch (task?.on) {
      case "loss": return view.loss;
      case "steps": return view.steps;
      case "batch": return N;
      case "tau": return tau;
      case "found": return foundOk;
      default: return matched;
    }
  })();
  const done = useTask(task, value);

  const heat = (s: number, diag: boolean) => {
    const t = Math.max(0, s);
    const pct = Math.round(6 + 88 * t * t);
    return `color-mix(in srgb, ${diag ? "var(--accent)" : "var(--link-4)"} ${pct}%, var(--surface))`;
  };
  const desc = `${N} pictures and ${N} captions. After ${view.steps} steps the loss is ${fmt(view.loss, 2)} (knowing nothing gives ln ${N} = ${fmt(Math.log(N), 2)}); ${matched} of ${N} captions pick their own picture.${search && searchRes ? ` Search "${q}": best match is ${captionOf(tests[searchRes.best].scene)}.` : ""}`;

  return (
    <Frame
      title={title ?? (mode === "search" ? "Search pictures it has never seen" : "Pull the matching pairs together")}
      desc={desc}
      controls={
        <>
          {reduced ? <Button onClick={burst}>Train {search ? PRETRAIN : 300} steps</Button> : <PlayButton playing={playing} onToggle={() => setPlaying((v) => !v)} />}
          <Button onClick={() => { setPlaying(false); reset(); }}>Reset</Button>
          {mode !== "search" && (
            <>
              <Button onClick={() => setSeed((s) => s + 1)}>New batch</Button>
              <Slider label="batch N" value={N} min={2} max={8} onChange={(v) => setN(v)} />
              <span {...lTau.props} className="contents">
                <Slider label="τ" value={tau} min={0.02} max={1} step={0.01} onChange={setTau} format={(v) => fmt(v, 2)} color="var(--link-3)" />
              </span>
            </>
          )}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div ref={vref}>
      <div ref={wrap} className="flex flex-col gap-3">
        <div className="flex flex-wrap gap-2">
          <Stat label="training steps" value={String(view.steps)} />
          <Stat label="loss" value={fmt(view.loss, 2)} color="var(--accent)" />
          <Stat label={`knowing nothing: ln ${N}`} value={fmt(Math.log(N), 2)} />
          {mode !== "search" && <Stat label="captions that find their picture" value={`${matched} / ${N}`} color="var(--accent)" />}
          {search && <Stat label="never-seen pictures named right" value={`${zsRight} / ${tests.length}`} color="var(--accent)" />}
          {search && view.steps < PRETRAIN && playing && <Stat label="warming up" value={`${Math.round((100 * view.steps) / PRETRAIN)}%`} />}
        </div>

        {mode !== "search" && S && (
          <div className="overflow-x-auto" tabIndex={0} aria-label="similarity matrix">
            <table className="border-separate" style={{ borderSpacing: 2 }}>
              <thead>
                <tr>
                  <th className="text-left align-bottom text-[11px] font-normal text-muted" style={{ width: labelW }}>
                    <span {...lTxt.props} style={{ color: "var(--link-2)", fontWeight: lTxt.on ? 700 : 400 }}>captions</span> ×{" "}
                    <span {...lImg.props} style={{ color: "var(--link-1)", fontWeight: lImg.on ? 700 : 400 }}>pictures</span>
                  </th>
                  {shown.imgs.map((im, j) => (
                    <th key={j} className="p-0" style={{ width: cell }}>
                      <span className="block rounded-md" style={{ outline: lImg.on ? "2px solid var(--link-1)" : undefined }}>
                        <PixelCanvas img={im} width={cell} label={`picture ${j + 1}: ${shown.caps[j]}`} />
                      </span>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {shown.caps.map((c, i) => {
                  const best = S[i].indexOf(Math.max(...S[i]));
                  return (
                    <tr key={i}>
                      <th scope="row" className="pr-1 text-right text-xs font-normal leading-tight" style={{ color: lTxt.on ? "var(--link-2)" : "var(--ink)", width: labelW }}>
                        {c}
                      </th>
                      {S[i].map((s, j) => {
                        const diag = i === j;
                        const lp = diag ? lDiag : lNeg;
                        return (
                          <td key={j} {...lp.props} className="relative p-0 text-center font-mono text-[10px] tabular-nums"
                            style={{ width: cell, height: Math.min(cell, 40), background: heat(s, diag), outline: diag ? `${lDiag.on ? 3 : 1.5}px dashed var(--accent)` : lNeg.on ? "1px solid var(--link-4)" : undefined, outlineOffset: -2, borderRadius: 4 }}>
                            {cell >= 40 ? fmt(s, 2) : ""}
                            {j === best && <span role="img" aria-label="best match" className="absolute right-0.5 top-0 text-[10px]" style={{ color: diag ? "var(--ok)" : "var(--bad)" }}>●</span>}
                          </td>
                        );
                      })}
                    </tr>
                  );
                })}
              </tbody>
            </table>
            <p className="mt-1 text-xs text-muted">Each row is one caption. ● = the picture it likes best (green when it is its own picture).</p>
          </div>
        )}

        {search && (
          <div className="rounded-lg border border-line p-2">
            <label className="flex flex-wrap items-center gap-2 text-sm">
              <span>Find:</span>
              <input value={q} onChange={(e) => setQ(e.target.value)} className="min-h-11 min-w-0 flex-1 rounded-lg border border-line bg-surface px-2 font-mono" aria-label="search words" />
            </label>
            <p className="mt-1 text-xs text-muted">
              Words it knows: {CLIP_WORDS.filter((x) => x !== "a").join(", ")}.{unknown.length > 0 && <span style={{ color: "var(--bad)" }}> Unknown: {unknown.join(", ")}.</span>}
            </p>
            <div className="mt-2 grid grid-cols-3 gap-2 sm:grid-cols-6">
              {tests.map((t, i) => {
                const s = searchRes?.sims[i] ?? 0;
                const isBest = searchRes?.best === i;
                return (
                  <figure key={i} className="flex flex-col items-center gap-1 rounded-lg border p-1" style={{ borderColor: isBest ? "var(--accent)" : "var(--line)", borderWidth: isBest ? 2 : 1 }}>
                    <PixelCanvas img={t.img} width={Math.min(84, Math.floor((w - 40) / (w < 640 ? 3 : 6)))} label={`never-seen picture: ${captionOf(t.scene)}`} />
                    <span className="h-1.5 w-full overflow-hidden rounded-full border border-line">
                      <span className="block h-full" style={{ width: `${Math.max(0, s) * 100}%`, background: "var(--accent)" }} />
                    </span>
                    <figcaption className="text-center text-[10px] leading-tight text-muted">
                      thinks: <span className={searchRes?.guesses[i] === captionOf(t.scene) ? "text-ink" : ""}>{searchRes?.guesses[i]?.slice(2) ?? "…"}</span>
                    </figcaption>
                  </figure>
                );
              })}
            </div>
            <div className="mt-2 flex flex-wrap gap-2">
              <Button onClick={() => setTestSeed((s) => s + 1)}>New test pictures</Button>
              <span className="self-center text-xs text-muted">None of these colour + shape pairs was ever in training.</span>
            </div>
          </div>
        )}
      </div>
    </div>
    </Frame>
  );
}

export const demo: ContrastiveMatrixProps = { batch: 6 };
