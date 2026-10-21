"use client";
// @visual view
// @height 700
// Live word2vec: skip-gram with negative sampling (Mikolov et al. 2013) trains in the browser on a
// tiny original corpus; words drift from a random cloud into meaning neighbourhoods, and vector
// arithmetic (king − man + woman) is drawn as arrows on the PCA map.
import { useMemo, useState } from "react";
import { Button, Frame, PlayButton, useRaf } from "../../shared";
import { Pills } from "../aiKit";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { ANIMALS, PEOPLE, analogy, dot, norm, createSGNS, makeWordCorpus, pcaProject, trainSGNS, trainSGNSFully, type SGNS } from "@/lib/ml/seq";

type Group = { name: string; color: string; words: string[] };
const GROUPS: Group[] = [
  { name: "royal people", color: "var(--accent)", words: PEOPLE.filter((p) => p[2]).map((p) => p[0]) },
  { name: "other people", color: "var(--link-1)", words: PEOPLE.filter((p) => !p[2]).map((p) => p[0]) },
  { name: "grown-up animals", color: "var(--link-2)", words: ANIMALS.map((a) => a[0]) },
  { name: "baby animals", color: "var(--link-4)", words: ANIMALS.map((a) => a[1]) },
];
const ALL = GROUPS.flatMap((g) => g.words);
const colorOf = (w: string) => GROUPS.find((g) => g.words.includes(w))?.color ?? "var(--ink)";
const PRESETS: [string, string, string][] = [
  ["king", "man", "woman"],
  ["kitten", "cat", "dog"],
  ["prince", "boy", "girl"],
  ["calf", "cow", "horse"],
];
const SPEED = 900; // stream positions per frame
const TRAINED = new Map<number, SGNS>();

export type WordMapProps = {
  /** Start already trained (default false: a random cloud — press Train). */
  trained?: boolean;
  /** The analogy a − b + c shown (default king − man + woman). */
  analogy?: [string, string, string];
  /** Vector length (default 16). */
  dim?: number;
  /** Map axes: principal components "12", "13", "23", or "sum" = the plane of the word sum (x along b → a,
   *  y along b → c), where the sum is a parallelogram (default "sum" when trained, else "12"). */
  axes?: "12" | "13" | "23" | "sum";
  title?: string;
  /**
   * on: "hit" = 1 when the best answer of the analogy equals `want`; "trained" = fraction of training done (0–1);
   * "sim" = cosine similarity of the best answer (2 dp).
   */
  task?: TaskSpec & { on?: "hit" | "trained" | "sim"; want?: string };
};

/**
 * WordMap — a tiny word2vec you can watch learn. Every word starts as 16 random numbers (a random
 * cloud). Press Train and skip-gram with negative sampling reads ~33,000 words of original
 * sentences, nudging words that share neighbours toward each other: people, grown-up animals, baby
 * animals, food and colours drift into their own neighbourhoods. The map is a PCA view of the
 * 16-number vectors (pick which components). Pick a − b + c (or tap a word to put it in the last
 * slot); the "sum plane" view lays the map flat on the plane through b, a and c: the dashed arrow b → a is the "difference" (for king − man: royal-ness); the solid arrow
 * copies it onto c and the ring shows the nearest real word. Links: "a" (5 accent: the difference
 * arrow), "c" (1 blue: the start word), "result" (2 green: the answer ring), "words" (4 pink, the cloud).
 */
export function WordMap({ trained = false, analogy: an0 = ["king", "man", "woman"], dim = 16, axes: ax0, title = "Teach the computer what words mean, then do maths with them", task }: WordMapProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const corpus = useMemo(() => makeWordCorpus(), []);
  const fresh = () => {
    if (!trained) return createSGNS(corpus, { dim, seed: 1 });
    // a finished model is never changed again, so every trained map on the page can share it
    let m = TRAINED.get(dim);
    if (!m) TRAINED.set(dim, (m = trainSGNSFully(createSGNS(corpus, { dim, seed: 1 }))));
    return m;
  };
  const [m, setM] = useState<SGNS>(fresh);
  const [tick, setTick] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [abc, setAbc] = useState<[string, string, string]>(an0);
  const [axes, setAxes] = useState(ax0 ?? (trained ? "sum" : "12"));
  const lA = useLink("a"), lC = useLink("c"), lR = useLink("result"), lWords = useLink("words");

  const doneFrac = Math.min(1, m.done / m.epochs);
  useRaf(playing, () => {
    trainSGNS(m, SPEED);
    setTick((t) => t + 1);
    if (m.done >= m.epochs) {
      setPlaying(false);
      const r = analogy(m, abc[0], abc[1], abc[2], 1, ALL).best[0];
      announce(`Training finished.${r ? ` ${abc[0]} minus ${abc[1]} plus ${abc[2]} is closest to ${r.word}.` : ""}`);
    }
  });

  const ids = useMemo(() => ALL.map((w) => m.index.get(w)!), [m]);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const proj = useMemo(() => pcaProject(m, ids, 3, 5, true), [m, ids, tick]);
  const [ix, iy] = axes === "13" ? [0, 2] : axes === "23" ? [1, 2] : [0, 1];
  // "sum" view: origin at b, x = unit(a − b), y = the part of (c − b) orthogonal to x
  const plane = useMemo(() => {
    const u = (w: string) => { const i = m.index.get(w)!; const v = Array.from(m.win.subarray(i * m.dim, (i + 1) * m.dim)); const n = norm(v) || 1; return v.map((x) => x / n); };
    const [va, vb, vc] = [u(abc[0]), u(abc[1]), u(abc[2])];
    const e1 = va.map((x, d) => x - vb[d]);
    const n1 = norm(e1) || 1;
    for (let d = 0; d < e1.length; d++) e1[d] /= n1;
    const cb = vc.map((x, d) => x - vb[d]);
    const pr = dot(cb, e1);
    const e2 = cb.map((x, d) => x - pr * e1[d]);
    const n2 = norm(e2) || 1;
    for (let d = 0; d < e2.length; d++) e2[d] /= n2;
    return ALL.map((w) => { const r = u(w).map((x, d) => x - vb[d]); return [dot(r, e1), dot(r, e2)] as const; });
  }, [m, abc, tick]); // eslint-disable-line react-hooks/exhaustive-deps
  const pt = (k: number) => (axes === "sum" ? plane[k] : ([proj.coords[k][ix], proj.coords[k][iy]] as const));
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const res = useMemo(() => analogy(m, abc[0], abc[1], abc[2], 4, ALL), [m, abc, tick]);
  const best = res.best[0];
  const describe = () => (best ? `${abc[0]} minus ${abc[1]} plus ${abc[2]} is closest to ${best.word}.` : "");

  const value = task?.on === "trained" ? Math.round(doneFrac * 100) / 100 : task?.on === "sim" ? Math.round((best?.sim ?? 0) * 100) / 100 : best && doneFrac > 0.999 && best.word === task?.want ? 1 : 0;
  const done = useTask(task, value);

  // scale to the view box
  const S = 400, PAD = 34;
  const at = (w: string) => pt(ALL.indexOf(w));
  const [pa, pb, pc] = [at(abc[0]), at(abc[1]), at(abc[2])];
  const tip = [pc[0] + pa[0] - pb[0], pc[1] + pa[1] - pb[1]] as const;
  // fit every point and the arrow tip, keeping one scale for both axes
  let x0 = tip[0], x1 = tip[0], y0 = tip[1], y1 = tip[1];
  ALL.forEach((_, k) => { const [x, y] = pt(k); x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); });
  const sc = (S - 2 * PAD) / Math.max(1e-9, x1 - x0, y1 - y0);
  const X = (v: number) => S / 2 + (v - (x0 + x1) / 2) * sc;
  const Y = (v: number) => S / 2 - (v - (y0 + y1) / 2) * sc;
  const bestIdx = best ? ALL.indexOf(best.word) : -1;

  const setSlot = (k: number, w: string) => {
    const n = abc.slice() as [string, string, string];
    n[k] = w;
    setAbc(n);
    const r = analogy(m, n[0], n[1], n[2], 1, ALL).best[0];
    if (r) announce(`${n[0]} minus ${n[1]} plus ${n[2]}: closest word ${r.word}.`);
  };
  const reset = () => {
    setM(createSGNS(corpus, { dim, seed: 1 }));
    setPlaying(false);
    setTick((t) => t + 1);
    announce("Words scrambled back to random numbers.");
  };

  const arrow = (x1: number, y1: number, x2: number, y2: number, dashed: boolean, on: boolean, color: string) => {
    const dx = X(x2) - X(x1), dy = Y(y2) - Y(y1);
    const L = Math.hypot(dx, dy) || 1;
    const ux = dx / L, uy = dy / L;
    const hx = X(x2) - ux * 10, hy = Y(y2) - uy * 10;
    return (
      <g>
        <line x1={X(x1)} y1={Y(y1)} x2={hx} y2={hy} stroke={color} strokeWidth={on ? 4 : 2.5} strokeDasharray={dashed ? "6 4" : undefined} />
        <path d={`M${X(x2)},${Y(y2)} L${hx - uy * 6},${hy + ux * 6} L${hx + uy * 6},${hy - ux * 6} Z`} fill={color} />
      </g>
    );
  };

  const sel = (k: number, label: string) => (
    <label className="flex items-center gap-1 text-sm">
      <span className="sr-only">{label}</span>
      <select value={abc[k]} onChange={(e) => setSlot(k, e.target.value)} className="min-h-11 rounded-lg border border-line bg-surface px-2 font-mono text-ink" style={{ color: k === 2 ? "var(--link-1)" : k === 0 ? "var(--accent)" : undefined }}>
        {ALL.map((w) => <option key={w} value={w}>{w}</option>)}
      </select>
    </label>
  );

  return (
    <Frame
      title={title}
      desc={`Training ${Math.round(doneFrac * 100)} percent done. ${describe()}`}
      controls={
        <>
          <PlayButton playing={playing} onToggle={() => { if (reduced) { trainSGNSFully(m); setTick(tick + 1); announce(`Trained. ${describe()}`); return; } if (m.done >= m.epochs) { reset(); setPlaying(true); return; } setPlaying(!playing); }} />
          <Button onClick={() => { trainSGNSFully(m); setPlaying(false); setTick(tick + 1); announce(`Trained. ${describe()}`); }}>skip to trained</Button>
          <Button onClick={reset}>scramble</Button>
          <Pills label="map axes" value={axes} options={[{ v: "sum", label: "sum plane" }, { v: "12", label: "PC1·PC2" }, { v: "13", label: "PC1·PC3" }, { v: "23", label: "PC2·PC3" }]} onChange={setAxes} />
          <div className="flex w-full flex-wrap items-center gap-2 font-mono" role="group" aria-label="Word arithmetic">
            {sel(0, "first word")} <span aria-hidden>−</span> {sel(1, "minus word")} <span aria-hidden>+</span> {sel(2, "plus word")} <span aria-hidden>≈</span>
            <span className="rounded-lg border-2 px-2 py-1 text-base" style={{ borderColor: "var(--link-2)" }} aria-live="polite">{best ? best.word : "?"}</span>
          </div>
          <div className="flex flex-wrap gap-2" role="group" aria-label="Example sums">
            {PRESETS.map((p) => (
              <Button key={p.join()} onClick={() => { setAbc(p); const r = analogy(m, ...p, 1, ALL).best[0]; if (r) announce(`${p[0]} minus ${p[1]} plus ${p[2]}: ${r.word}.`); }}>{`${p[0]} − ${p[1]} + ${p[2]}`}</Button>
            ))}
          </div>
          <p className="w-full font-mono text-sm tabular-nums text-muted">
            trained {Math.round(doneFrac * 100)}% · loss {m.loss.toFixed(2)} · next best: {res.best.slice(1).map((b) => `${b.word} ${b.sim.toFixed(2)}`).join(", ")}
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mb-2 h-1.5 w-full overflow-hidden rounded bg-[var(--line)]" aria-hidden>
        <div className="h-full bg-[var(--accent)]" style={{ width: `${doneFrac * 100}%` }} />
      </div>
      <svg viewBox={`0 0 ${S} ${S}`} className="mx-auto w-full max-w-xl" role="group" aria-label="Word map. Each word is a button: press it to put it in the plus slot.">
        {axes === "sum" ? (
          <>
            <text x={8} y={S - 10} fontSize={11} fill="var(--muted)">x: {abc[1]} → {abc[0]} · y: {abc[1]} → {abc[2]}</text>
          </>
        ) : (
          <>
            <text x={S - 8} y={S - 10} fontSize={11} textAnchor="end" fill="var(--muted)">→ PC{ix + 1} ({Math.round(proj.explained[ix] * 100)}%)</text>
            <text x={8} y={16} fontSize={11} fill="var(--muted)">↑ PC{iy + 1} ({Math.round(proj.explained[iy] * 100)}%)</text>
          </>
        )}
        <g {...lA.props}>{arrow(pb[0], pb[1], pa[0], pa[1], true, lA.on, "var(--accent)")}</g>
        <g {...lC.props}>{arrow(pc[0], pc[1], tip[0], tip[1], false, lC.on, "var(--link-1)")}</g>
        {bestIdx >= 0 && (
          <g {...lR.props}>
            <circle cx={X(pt(bestIdx)[0])} cy={Y(pt(bestIdx)[1])} r={lR.on ? 22 : 18} fill="none" stroke="var(--link-2)" strokeWidth={3} />
          </g>
        )}
        <g {...lWords.props}>
          {ALL.map((w, k) => {
            const [x, y] = pt(k);
            const inSum = abc.includes(w);
            const faded = axes === "sum" && !inSum && k !== bestIdx;
            return (
              <g
                key={w}
                role="button"
                tabIndex={0}
                aria-label={`${w}: put in the plus slot`}
                className="cursor-pointer outline-none [&:focus-visible>circle]:stroke-[var(--ink)]"
                onClick={() => setSlot(2, w)}
                onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); setSlot(2, w); } }}
                style={{ transform: `translate(${X(x)}px, ${Y(y)}px)`, transition: playing ? "none" : "transform 400ms", opacity: faded ? 0.5 : 1 }}
              >
                <circle r={inSum ? 6.5 : 4.5} fill={colorOf(w)} stroke="transparent" strokeWidth={2} />
                <text x={7} y={4} fontSize={inSum ? 16 : 13.5} fontWeight={inSum ? 700 : 400} fill={colorOf(w)} paintOrder="stroke" stroke="var(--surface)" strokeWidth={3}>{w}</text>
              </g>
            );
          })}
        </g>
        <circle cx={X(tip[0])} cy={Y(tip[1])} r={4} fill="var(--link-1)" />
      </svg>
      <ul className="mt-2 flex flex-wrap justify-center gap-x-4 gap-y-1 text-xs" aria-label="Colour key">
        {GROUPS.map((g) => (
          <li key={g.name} className="flex items-center gap-1"><span className="inline-block h-2.5 w-2.5 rounded-full" style={{ background: g.color }} />{g.name}</li>
        ))}
      </ul>
    </Frame>
  );
}

export const demo: WordMapProps = { trained: true };
