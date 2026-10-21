"use client";
// @visual view
// @height 860
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { initMF, makeTasteWorld, predict, rmse, sgdEpoch, shuffled, type Cell, type MF } from "@/lib/ml/trust";
import { makeRng } from "@/lib/math/probability";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type RatingsMatrixFillProps = {
  /** number of hidden tastes k (rank of the factorisation), 1–4 (default 2) */
  rank?: number;
  /** regularisation λ (default 0.05) */
  lambda?: number;
  /** start training immediately (default false) */
  autoplay?: boolean;
  /** show the latent taste map (default true) */
  map?: boolean;
  title?: string;
  /** on: "testRmse" (error on hidden true ratings), "trainRmse", "youRated" (cells rated in the You row), "epochs", "rank" */
  task?: TaskSpec & { on?: "testRmse" | "trainRmse" | "youRated" | "epochs" | "rank" };
};

const LR = 0.03;
type Trainer = { mf: MF; epochs: number; hist: [number, number][]; rng: ReturnType<typeof makeRng> };
type Snap = { mf: MF; epochs: number; hist: [number, number][] };
const publish = (t: Trainer): Snap => ({ mf: { ...t.mf, U: t.mf.U.map((r) => [...r]), V: t.mf.V.map((r) => [...r]) }, epochs: t.epochs, hist: [...t.hist] });
const MAX_EPOCHS = 1500;
const YOU = 7;

/**
 * RatingsMatrixFill — a recommender trained live. Eight people × eight snacks; about half the ratings (1–5) are
 * known. Matrix factorisation r̂ = μ + u·v (Funk-style SGD on observed cells with L2 penalty λ) fills in every "?" as it
 * trains; cell shade = predicted rating. Click any cell to rate it (cycles 1→5→blank) — the bottom row "You" starts
 * empty (cold start). The taste map plots the first two learned coordinates of every person (letters) and snack
 * (emoji): people sit near the snacks they like. Readouts: training error and error on hidden true ratings, with a
 * sparkline. Rank and λ sliders show under- and over-fitting. Links: "U" (1 blue, people/user vectors), "V" (2 green,
 * snacks/item vectors), "pred" (5 accent, predicted cells), "lambda" (3 yellow, the λ slider readout).
 */
export function RatingsMatrixFill({ rank: k0 = 2, lambda: lam0 = 0.05, autoplay = false, map = true, title = "Guess the missing ratings", task }: RatingsMatrixFillProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const world = useMemo(() => makeTasteWorld(), []);
  const [rank, setRank] = useState(k0);
  const [lambda, setLambda] = useState(lam0);
  const [cells, setCells] = useState<Cell[]>(() => world.train);
  const [playing, setPlaying] = useState(autoplay && !reduced);
  const [reveal, setReveal] = useState(false);
  const m = world.users.length;
  const n = world.items.length;
  const mu = cells.length ? cells.reduce((s, c) => s + c[2], 0) / cells.length : 3;
  // The trainer lives in a ref (mutated only by events and the frame loop); each change publishes a copy to render.
  const makeTrainer = (k: number): Trainer => ({ mf: initMF(m, n, k, mu, 3), epochs: 0, hist: [], rng: makeRng(5) });
  const box = useRef<Trainer | null>(null);
  const trainer = () => (box.current ??= makeTrainer(k0));
  const [snap, setSnap] = useState<Snap>(() => publish(makeTrainer(k0)));
  const fresh = (k = rank) => {
    box.current = makeTrainer(k);
    setSnap(publish(box.current));
  };
  const model: MF = { ...snap.mf, mu };

  const train = (count: number) => {
    const t = trainer();
    t.mf.mu = mu;
    const order = shuffled(cells.length, t.rng);
    for (let e = 0; e < count && t.epochs < MAX_EPOCHS; e++) {
      sgdEpoch(t.mf, cells, LR, lambda, order);
      t.epochs++;
      if (t.epochs % 10 === 0) t.hist.push([rmse(t.mf, cells), rmse(t.mf, world.test)]);
    }
    setSnap(publish(t));
    if (t.epochs >= MAX_EPOCHS && playing) {
      setPlaying(false);
      announce(`Training finished. Error on hidden ratings ${fmt(rmse(t.mf, world.test), 2)}.`);
    }
  };
  useRaf(playing, () => train(6));

  const known = new Map(cells.map((c) => [c[0] * 100 + c[1], c[2]]));
  const testKey = new Set(world.test.map((c) => c[0] * 100 + c[1]));
  const clickCell = (i: number, j: number) => {
    const key = i * 100 + j;
    const cur = known.get(key);
    const next = cur === undefined ? 1 : cur >= 5 ? undefined : cur + 1;
    const rest = cells.filter((c) => c[0] * 100 + c[1] !== key);
    setCells(next === undefined ? rest : [...rest, [i, j, next]]);
    const t = trainer();
    if (t.epochs >= MAX_EPOCHS) t.epochs = MAX_EPOCHS - 300; // keep learning after an edit
    if (!playing && !reduced) setPlaying(true);
    announce(`${world.users[i]} rates ${world.items[j].name}: ${next ?? "no rating"}.`);
  };

  const trainE = rmse(model, cells);
  const testE = rmse(model, world.test);
  const youRated = cells.filter((c) => c[0] === YOU).length;
  const value = (() => {
    switch (task?.on) {
      case "trainRmse": return trainE;
      case "youRated": return youRated;
      case "epochs": return snap.epochs;
      case "rank": return rank;
      default: return snap.epochs > 0 ? testE : Infinity;
    }
  })();
  const done = useTask(task, value);
  const lU = useLink("U");
  const lV = useLink("V");
  const lP = useLink("pred");
  const lL = useLink("lambda");

  const youTop = (() => {
    if (!youRated) return null;
    let best = -1, bv = -Infinity;
    for (let j = 0; j < n; j++) if (!known.has(YOU * 100 + j) && predict(model, YOU, j) > bv) { bv = predict(model, YOU, j); best = j; }
    return best >= 0 ? world.items[best] : null;
  })();

  return (
    <Frame
      title={title}
      desc={`${snap.epochs} training rounds, rank ${rank}, λ ${fmt(lambda)}. Training error ${fmt(trainE, 2)}, error on hidden ratings ${fmt(testE, 2)}. You rated ${youRated} snacks.`}
      controls={
        <>
          <PlayButton playing={playing} onToggle={() => { if (snap.epochs >= MAX_EPOCHS) fresh(); setPlaying((p) => !p); }} />
          <Button onClick={() => { train(reduced ? MAX_EPOCHS : 50); }}>+{reduced ? "all" : "50"} rounds</Button>
          <Button onClick={() => fresh()}>↺ Reset</Button>
          <Button pressed={reveal} onClick={() => setReveal((r) => !r)}>Show hidden truth</Button>
          <Slider label="Tastes (rank)" value={rank} min={1} max={4} step={1} onChange={(v) => { setRank(v); fresh(v); }} />
          <span className="contents" {...lL.props}>
            <Slider label="λ (keep it simple)" value={lambda} min={0} max={0.3} step={0.01} onChange={setLambda} format={(v) => fmt(v)} color="var(--link-3)" />
          </span>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className={map ? "grid gap-4 md:grid-cols-[minmax(0,1fr)_minmax(0,0.8fr)]" : ""}>
        <div>
          <div className="grid gap-px text-center font-mono text-xs tabular-nums" style={{ gridTemplateColumns: `2.6rem repeat(${n}, minmax(0, 1fr))` }} role="group" aria-label="Ratings matrix: people by snacks">
            <div className="contents" aria-hidden>
              <span />
              {world.items.map((it) => (
                <span key={it.name} className="py-1 text-lg leading-none" title={it.name}>{it.icon}</span>
              ))}
            </div>
            {world.users.map((u, i) => (
              <div key={u} className="contents">
                <span aria-hidden className={`flex items-center justify-start pl-1 text-left ${i === YOU ? "font-bold text-accent" : ""}`} style={{ color: i === YOU ? undefined : "var(--link-1)" }}>{u}</span>
                {world.items.map((it, j) => {
                  const key = i * 100 + j;
                  const r = known.get(key);
                  const p = Math.min(5, Math.max(1, predict(model, i, j)));
                  const truth = i < YOU ? world.truth[i][j] : undefined;
                  const isTest = testKey.has(key) && r === undefined;
                  const trained = snap.epochs > 0;
                  const shade = r !== undefined ? (r - 1) / 4 : trained ? (p - 1) / 4 : 0;
                  return (
                    <button
                      key={j}
                      type="button"
                      onClick={() => clickCell(i, j)}
                      aria-label={`${u}, ${it.name}: ${r !== undefined ? `rated ${r}` : trained ? `guess ${fmt(p, 1)}` : "unknown"}${reveal && isTest ? `, truth ${truth}` : ""}`}
                      className="relative flex min-h-9 items-center justify-center rounded-sm border"
                      style={{
                        borderColor: r !== undefined ? "var(--link-2)" : lP.on ? "var(--accent)" : "var(--line)",
                        borderStyle: r !== undefined ? "solid" : "dashed",
                        background: `color-mix(in srgb, var(--accent) ${Math.round(shade * (r !== undefined ? 60 : 45))}%, transparent)`,
                      }}
                      {...(r === undefined ? lP.props : {})}
                    >
                      {r !== undefined ? <strong>{r}</strong> : trained ? <em className="text-ink/80">{fmt(p, 1)}</em> : <span className="text-muted">?</span>}
                      {reveal && isTest && <span className="absolute right-0.5 top-0 text-[9px] leading-none" style={{ color: "var(--link-3)" }}>{truth}</span>}
                    </button>
                  );
                })}
              </div>
            ))}
          </div>
          <p className="mt-2 text-xs text-muted">Solid = a real rating · dashed = the model&apos;s guess · tap a cell to rate it{reveal ? " · yellow corner = hidden true rating" : ""}</p>
          <Errors hist={snap.hist} trainE={trainE} testE={testE} trained={snap.epochs > 0} />
          <p className="mt-1 text-sm" aria-live="polite">
            {youRated === 0 ? <span className="text-muted">Row “You” is empty: with no ratings, every guess for you is just the average ({fmt(mu, 1)}).</span> : youTop ? <>Top pick for you: <span className="text-lg">{youTop.icon}</span> {youTop.name}</> : null}
          </p>
        </div>
        {map && <TasteMap trained={snap.epochs > 0} model={model} world={world} uOn={lU.on} vOn={lV.on} uProps={lU.props} vProps={lV.props} />}
      </div>
    </Frame>
  );
}

function Errors({ hist, trainE, testE, trained }: { hist: [number, number][]; trainE: number; testE: number; trained: boolean }) {
  const W = 300, H = 60;
  const hi = Math.max(1.6, ...hist.map((h) => Math.max(h[0], h[1])));
  const X = (i: number) => (hist.length > 1 ? (i / (hist.length - 1)) * (W - 4) + 2 : 2);
  const Y = (v: number) => H - 4 - (v / hi) * (H - 10);
  const line = (k: 0 | 1) => hist.map((h, i) => `${X(i)},${Y(h[k])}`).join(" ");
  return (
    <div className="mt-2 font-mono text-xs tabular-nums">
      <p className="flex flex-wrap gap-x-4">
        <span style={{ color: "var(--link-2)" }}>known-rating error {trained ? fmt(trainE, 2) : "—"}</span>
        <span style={{ color: "var(--accent)" }}>hidden-rating error {trained ? fmt(testE, 2) : "—"}</span>
      </p>
      {hist.length > 1 && (
        <svg viewBox={`0 0 ${W} ${H}`} className="mt-1 h-12 w-full max-w-xs" aria-hidden>
          <line x1={0} x2={W} y1={H - 4} y2={H - 4} stroke="var(--line)" />
          <polyline points={line(0)} fill="none" stroke="var(--link-2)" strokeWidth={2} />
          <polyline points={line(1)} fill="none" stroke="var(--accent)" strokeWidth={2} />
        </svg>
      )}
    </div>
  );
}

function TasteMap({ trained, model, world, uOn, vOn, uProps, vProps }: { trained: boolean; model: MF; world: ReturnType<typeof makeTasteWorld>; uOn: boolean; vOn: boolean; uProps: object; vProps: object }) {
  const S = 260;
  const c = (vec: number[], f: number) => vec[f] ?? 0;
  const all = [...model.U, ...model.V].flatMap((v) => [Math.abs(c(v, 0)), Math.abs(c(v, 1))]);
  const sc = (S / 2 - 22) / Math.max(0.3, ...all);
  const P = (v: number[]) => [S / 2 + c(v, 0) * sc, S / 2 - (model.k > 1 ? c(v, 1) : 0) * sc] as const;
  return (
    <figure className="m-0">
      <svg viewBox={`0 0 ${S} ${S}`} className="mx-auto w-full max-w-xs" role="img" aria-label={`Taste map: each person and snack placed by the first ${Math.min(2, model.k)} learned taste numbers; people lie near snacks they like.`}>
        <rect x={0.5} y={0.5} width={S - 1} height={S - 1} rx={10} fill="none" stroke="var(--line)" />
        <line x1={S / 2} x2={S / 2} y1={8} y2={S - 8} stroke="var(--line)" strokeDasharray="3 3" />
        <line x1={8} x2={S - 8} y1={S / 2} y2={S / 2} stroke="var(--line)" strokeDasharray="3 3" />
        <g {...vProps}>
          {model.V.map((v, j) => {
            const [x, y] = P(v);
            return (
              <text key={j} x={x} y={y + 6} fontSize={vOn ? 22 : 17} textAnchor="middle" style={{ transition: "none" }}>{world.items[j].icon}</text>
            );
          })}
        </g>
        <g {...uProps}>
          {model.U.map((u, i) => {
            const [x, y] = P(u);
            const you = i === YOU;
            return (
              <g key={i}>
                <circle cx={x} cy={y} r={(uOn ? 2 : 0) + (you ? 13 : 9)} fill={you ? "var(--accent)" : "var(--link-1)"} fillOpacity={0.9} />
                <text x={x} y={y + 4} fontSize={you ? 9 : 10} textAnchor="middle" fill="var(--bg)" fontWeight={700}>{you ? "You" : world.users[i][0]}</text>
              </g>
            );
          })}
        </g>
      </svg>
      <figcaption className="mt-1 text-center text-xs text-muted">Taste map: learned taste 1 (→){model.k > 1 ? " and 2 (↑)" : " only — rank 1 is a single line"}{trained ? "" : " · random until trained"}</figcaption>
    </figure>
  );
}

export const demo: RatingsMatrixFillProps = { rank: 2 };
