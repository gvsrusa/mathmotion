"use client";
// @visual view
// @height 720
// Attention with tiny 2-D vectors you can grab: a query (blue) shines over keys (green); dot
// products → softmax weights → weighted sum of values (yellow) = the output (orange). Scenes: a noisy
// party, a Bahdanau-style translation alignment, and "self" mode where every word makes its own
// q = xW_Q and k = xW_K. Maths: lib/ml/transformer.ts (attend, selfAttention). Written from scratch.
import { useMemo, useRef, useState } from "react";
import { Button, Frame, PlayButton, Slider, fmt, useRaf } from "../../shared";
import { Choice } from "../../fourier/kit";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";
import { attend, entropy, rotScale, selfAttention, type Vec } from "@/lib/ml/transformer";
import { Arrow, Handle2D, PlaneGrid, WBar, heat, toS, toSy, useInView } from "./kit";

type Scene = "party" | "translate" | "self";
export type QuerySpotlightProps = {
  /** "party" (default): guests at a noisy party; "translate": an English word looking over a French
   * sentence (Bahdanau et al. 2015 alignment); "self": self-attention, each word makes q and k. */
  scene?: Scene;
  /** Scenes the learner can switch between (default: just `scene`). */
  scenes?: Scene[];
  /** Sharpness β multiplying every score before softmax (default 1; 0 = everyone heard equally). */
  sharpness?: number;
  /** Start the query sweeping round the circle (default false). */
  autoplay?: boolean;
  /** self scene: turn of W_Q and W_K in degrees (defaults 70 and 0). */
  turnQ?: number;
  turnK?: number;
  /** self scene: which word asks (default the last). */
  query?: number;
  title?: string;
  /**
   * on: "argmax" (index of the key with the largest weight), "weight" (that weight, 2 dp),
   * "entropy" (nats, 2 dp; 0 = listening to one key), "sharpness" (β), "query" (self: asking word).
   */
  task?: TaskSpec & { on?: "argmax" | "weight" | "entropy" | "sharpness" | "query" };
};

type Item = { name: string; k: Vec; v: Vec; says: string };
const PARTY: Item[] = [
  { name: "Sam", says: "goal!", k: [1.7, 0.2], v: [1.6, -0.6] },
  { name: "Ana", says: "la la la", k: [-0.3, 1.7], v: [-0.4, 1.6] },
  { name: "DJ", says: "BOOM", k: [-1.5, 0.9], v: [-1.5, -0.3] },
  { name: "Gran", says: "tomatoes", k: [-0.6, -1.6], v: [0.4, -1.5] },
  { name: "Kim", says: "pass!", k: [1.1, 1.2], v: [1.2, 0.8] },
];
const PARTY_Q: { label: string; q: Vec }[] = [
  { label: "I love football", q: [1.6, 0.3] },
  { label: "I love music", q: [-0.6, 1.6] },
  { label: "I'm bored", q: [0.2, 0.2] },
];
// "the black cat sleeps" → "le chat noir dort": adjective after the noun in French
const FRENCH: Item[] = [
  { name: "le", says: "the", k: [-1.6, -0.9], v: [-1.5, -0.9] },
  { name: "chat", says: "cat", k: [1.5, 1.0], v: [1.5, 1.0] },
  { name: "noir", says: "black", k: [-0.5, 1.7], v: [-0.5, 1.7] },
  { name: "dort", says: "sleeps", k: [1.0, -1.5], v: [1.0, -1.5] },
];
const ENGLISH_Q: { label: string; q: Vec }[] = [
  { label: "the", q: [-1.5, -0.8] },
  { label: "black", q: [-0.4, 1.6] },
  { label: "cat", q: [1.5, 0.9] },
  { label: "sleeps", q: [0.9, -1.5] },
];
const WORDS = ["the", "cat", "sat", "because", "it", "was", "tired"];
const EMB: Vec[] = [[-1.4, -0.6], [1.4, 0.5], [0.3, -1.4], [-1.0, 0.9], [0.6, 1.2], [-0.3, -0.9], [1.0, -0.6]];

const S = 300;

/**
 * QuerySpotlight — grab the blue query arrow (or press Play to sweep it) and watch every key light
 * up by how much the query listens to it. Panel: each key's score q·k × β, its softmax weight (bar)
 * and the output o = Σ wᵢvᵢ drawn as an orange arrow among the yellow value arrows. Keys are
 * draggable too. "self" scene: words are 2-D embeddings x; turning W_Q and W_K changes every q and
 * k, and a small heatmap shows all rows at once (W_Q = W_K makes every word mostly hear itself).
 * Links: "q" (1 blue), "k" (2 green), "v" (3 yellow), "w" / "out" (5 accent), "beta" (4 pink).
 */
export function QuerySpotlight({ scene: sc0 = "party", scenes, sharpness = 1, autoplay = false, turnQ = 70, turnK = 0, query: q0, title, task }: QuerySpotlightProps) {
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const svg = useRef<SVGSVGElement>(null);
  const [box, inView] = useInView<HTMLDivElement>();
  const [scene, setScene] = useState<Scene>(sc0);
  const [beta, setBeta] = useState(sharpness);
  const [q, setQ] = useState<Vec>(sc0 === "translate" ? ENGLISH_Q[2].q : PARTY_Q[0].q);
  const [keysP, setKeysP] = useState<Vec[]>(PARTY.map((g) => g.k));
  const [keysT, setKeysT] = useState<Vec[]>(FRENCH.map((g) => g.k));
  const [emb, setEmb] = useState<Vec[]>(EMB);
  const [aq, setAq] = useState(turnQ);
  const [ak, setAk] = useState(turnK);
  const [qi, setQi] = useState(q0 ?? WORDS.length - 1);
  const [playing, setPlaying] = useState(autoplay);
  const lq = useLink("q"), lk = useLink("k"), lv = useLink("v"), lw = useLink("w"), lo = useLink("out"), lb = useLink("beta");

  useRaf(playing && inView, (dt) => {
    if (scene === "self") return;
    const a = Math.atan2(q[1], q[0]) + dt * 0.9, r = Math.max(1.2, Math.hypot(q[0], q[1]));
    setQ([Math.round(r * Math.cos(a) * 100) / 100, Math.round(r * Math.sin(a) * 100) / 100]);
  });

  const items = scene === "party" ? PARTY : FRENCH;
  const keys = scene === "party" ? keysP : keysT;
  const setKeys = scene === "party" ? setKeysP : setKeysT;

  const sa = useMemo(() => (scene === "self" ? selfAttention(emb, rotScale((aq * Math.PI) / 180), rotScale((ak * Math.PI) / 180), rotScale(0), { scale: beta }) : null), [scene, emb, aq, ak, beta]);
  const res = useMemo(() => {
    if (sa) return { scores: sa.scores[qi], weights: sa.weights[qi], out: sa.out[qi], q: sa.Q[qi], K: sa.K, V: sa.V };
    const r = attend(q, keys, items.map((g) => g.v), { scale: beta });
    return { ...r, q, K: keys, V: items.map((g) => g.v) };
  }, [sa, qi, q, keys, items, beta]);

  const names = scene === "self" ? WORDS : items.map((g) => g.name);
  const am = res.weights.indexOf(Math.max(...res.weights));
  const H = entropy(res.weights);
  const value = { argmax: am, weight: Math.round(res.weights[am] * 100) / 100, entropy: Math.round(H * 100) / 100, sharpness: beta, query: qi }[task?.on ?? "argmax"];
  const done = useTask(task, value);
  const say = (w: number[]) => {
    const a = w.indexOf(Math.max(...w));
    announce(`Listening most to ${names[a]}, ${Math.round(w[a] * 100)} percent.`);
  };

  const sceneOpts = (scenes ?? [sc0]).map((id) => ({ id, label: id === "party" ? "noisy party" : id === "translate" ? "translate" : "self-attention" }));
  const presets = scene === "party" ? PARTY_Q : scene === "translate" ? ENGLISH_Q : [];
  const spot = Math.atan2(res.q[1], res.q[0]);
  const cone = (() => {
    const c = S / 2, r = S * 0.62, sp = 0.18 + 0.9 / (1 + beta * Math.hypot(res.q[0], res.q[1]));
    const p = (a: number) => `${c + r * Math.cos(a)},${c - r * Math.sin(a)}`;
    return `M${c},${c} L${p(spot - sp)} A${r},${r} 0 0 0 ${p(spot + sp)} Z`;
  })();

  const controls = (
    <>
      {sceneOpts.length > 1 && (
        <Choice
          label="scene"
          value={scene}
          options={sceneOpts}
          onChange={(v) => {
            setScene(v);
            setPlaying(false);
            if (v === "translate") setQ(ENGLISH_Q[2].q);
            if (v === "party") setQ(PARTY_Q[0].q);
          }}
        />
      )}
      {scene !== "self" && <PlayButton playing={playing} onToggle={() => setPlaying(!playing)} />}
      <span className="contents" {...lb.props}>
        <Slider label="sharpness β" value={beta} min={0} max={4} step={0.25} onChange={(v) => { setBeta(v); say(res.weights); }} format={(v) => fmt(v, 2)} color="var(--link-4)" />
      </span>
      {scene === "self" && (
        <>
          <Slider label="turn W_Q" value={aq} min={-180} max={180} step={5} onChange={setAq} format={(v) => `${v}°`} color="var(--link-1)" />
          <Slider label="turn W_K" value={ak} min={-180} max={180} step={5} onChange={setAk} format={(v) => `${v}°`} color="var(--link-2)" />
        </>
      )}
    </>
  );

  return (
    <Frame
      title={title ?? (scene === "party" ? "Who do you listen to at a noisy party?" : scene === "translate" ? "Which French word does each English word look at?" : "Self-attention: every word asks and answers")}
      desc={`Query ${scene === "self" ? `from ${WORDS[qi]}` : ""} listens most to ${names[am]} with weight ${fmt(res.weights[am], 2)}. Sharpness ${beta}. Entropy ${fmt(H, 2)} nats.`}
      controls={controls}
    >
      <TaskBanner task={task} done={done} />
      {presets.length > 0 && (
        <div className="mb-2 flex flex-wrap items-center gap-1.5" role="group" aria-label="Query presets">
          <span className="mr-1 text-xs tracking-wider text-muted">{scene === "party" ? "you are thinking:" : "English word:"}</span>
          {presets.map((p) => (
            <Button key={p.label} onClick={() => { setPlaying(false); setQ(p.q); }}>
              {p.label}
            </Button>
          ))}
        </div>
      )}
      {scene === "self" && (
        <div className="mb-2 flex flex-wrap items-center gap-1" role="group" aria-label="Which word asks">
          <span className="mr-1 text-xs tracking-wider text-muted">asking word:</span>
          {WORDS.map((w, i) => (
            <Button key={w} pressed={i === qi} onClick={() => { setQi(i); say(sa!.weights[i]); }}>
              {w}
            </Button>
          ))}
        </div>
      )}
      <div ref={box} className="flex flex-wrap items-start gap-4">
        <div className="w-full max-w-[340px] flex-none">
          <svg ref={svg} viewBox={`-26 -4 ${S + 52} ${S + 8}`} className="w-full select-none rounded-lg" role="group" aria-label="Query and key arrows; drag the handles">
            <PlaneGrid S={S} />
            <path d={cone} fill="var(--link-1)" opacity={reduced ? 0.08 : 0.12} aria-hidden />
            {res.K.map((k, i) => {
              const w = res.weights[i];
              return (
                <g key={i} {...lk.props}>
                  <circle cx={toS(k[0], S)} cy={toSy(k[1], S)} r={8 + 26 * w} fill="var(--accent)" opacity={0.12 + 0.5 * w} aria-hidden {...lw.props} />
                  <Arrow v={k} S={S} color="var(--link-2)" width={lk.on ? 3.4 : 2} opacity={0.35 + 0.65 * Math.sqrt(w)} />
                  <text x={toS(k[0], S) + (k[0] >= 0 ? 10 : -10)} y={toSy(k[1], S) - 10} textAnchor={k[0] >= 0 ? "start" : "end"} fontSize={12} fill="var(--ink)" className="font-mono" aria-hidden>
                    {names[i]}
                    {w >= 0.05 ? ` ${Math.round(w * 100)}%` : ""}
                  </text>
                </g>
              );
            })}
            {scene === "self"
              ? emb.map((x, i) => (
                  <Handle2D key={i} p={x} S={S} r={i === qi ? 7 : 5} color={i === qi ? "var(--link-1)" : "var(--muted)"} label={`embedding of ${WORDS[i]}`} svg={svg} onMove={(p) => setEmb(emb.map((e, j) => (j === i ? p : e)))} />
                ))
              : keys.map((k, i) => <Handle2D key={i} p={k} S={S} r={6} color="var(--link-2)" label={`key of ${names[i]}`} svg={svg} onMove={(p) => setKeys(keys.map((e, j) => (j === i ? p : e)))} />)}
            <g {...lq.props}>
              <Arrow v={res.q} S={S} color="var(--link-1)" width={lq.on ? 4.5 : 3.2} />
            </g>
            {scene !== "self" && <Handle2D p={q} S={S} r={11} color="var(--link-1)" label="query (what you are listening for)" svg={svg} onMove={(p) => { setPlaying(false); setQ(p); }} />}
            {scene === "self" && <text x={6} y={16} fontSize={11} fill="var(--muted)" className="font-mono" aria-hidden>dots = words x · arrows = q, k</text>}
          </svg>
        </div>
        <div className="min-w-0 flex-1 basis-64 text-sm">
          <table className="w-full border-separate border-spacing-y-1 font-mono text-xs">
            <thead className="text-muted">
              <tr>
                <th className="text-left font-normal" style={{ color: "var(--link-2)" }}>key</th>
                <th className="text-right font-normal">β·q·k</th>
                <th className="pl-2 text-left font-normal" style={{ color: "var(--accent)" }}>softmax weight</th>
              </tr>
            </thead>
            <tbody>
              {names.map((n, i) => (
                <tr key={n} className={i === am ? "text-accent" : ""}>
                  <td className="pr-1 whitespace-nowrap">
                    {n}
                    {scene !== "self" && <span className="text-muted"> “{items[i].says}”</span>}
                  </td>
                  <td className="px-1 text-right tabular-nums">{fmt(res.scores[i], 2)}</td>
                  <td className="pl-2" {...lw.props}>
                    <WBar w={res.weights[i]} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <ValueMix V={res.V} w={res.weights} out={res.out} names={names} lv={lv} lo={lo} />
          {sa && <MiniHeat W={sa.weights} names={WORDS} qi={qi} />}
          <p className="mt-2 text-xs text-muted">
            {beta === 0 ? "β = 0: every key gets the same share. Mush!" : H < 0.3 ? "Almost all attention on one key: a hard pick." : `Spread (entropy) ${fmt(H, 2)} of max ${fmt(Math.log(names.length), 2)} nats.`}
          </p>
        </div>
      </div>
    </Frame>
  );
}

function ValueMix({ V, w, out, names, lv, lo }: { V: Vec[]; w: number[]; out: Vec; names: string[]; lv: ReturnType<typeof useLink>; lo: ReturnType<typeof useLink> }) {
  const s = 150;
  return (
    <div className="mt-2 flex items-center gap-3">
      <svg viewBox={`0 0 ${s} ${s}`} className="w-32 flex-none" aria-label={`Output vector x ${fmt(out[0], 2)}, y ${fmt(out[1], 2)}: the weighted mix of the values`} role="img">
        <PlaneGrid S={s} />
        <g {...lv.props}>
          {V.map((v, i) => (
            <Arrow key={i} v={v} S={s} color="var(--link-3)" width={lv.on ? 2.6 : 1.6} opacity={0.3 + 0.7 * Math.sqrt(w[i])} />
          ))}
        </g>
        <g {...lo.props}>
          <Arrow v={out} S={s} color="var(--accent)" width={lo.on ? 4.5 : 3.4} />
        </g>
      </svg>
      <p className="min-w-0 text-xs">
        <span style={{ color: "var(--link-3)" }}>values v</span> (what each one says) mixed by the weights give the{" "}
        <span style={{ color: "var(--accent)" }}>output o = Σ w·v</span> = ({fmt(out[0], 2)}, {fmt(out[1], 2)}). You mostly hear <b>{names[w.indexOf(Math.max(...w))]}</b>.
      </p>
    </div>
  );
}

function MiniHeat({ W, names, qi }: { W: number[][]; names: string[]; qi: number }) {
  return (
    <div className="mt-3 overflow-x-auto" tabIndex={0} role="group" aria-label="All attention weights, rows ask, columns answer">
      <p className="mb-1 font-mono text-xs text-muted">every word at once (row asks, column answers)</p>
      <table className="border-separate border-spacing-0.5 font-mono text-[10px]">
        <tbody>
          <tr>
            <td />
            {names.map((n) => (
              <td key={n} className="px-0.5 text-center text-muted">{n.slice(0, 4)}</td>
            ))}
          </tr>
          {W.map((r, i) => (
            <tr key={i}>
              <td className={`pr-1 text-right ${i === qi ? "text-accent" : "text-muted"}`}>{names[i]}</td>
              {r.map((w, j) => (
                <td key={j} className="h-5 w-8 rounded-sm text-center" style={{ background: heat(w), outline: i === qi ? "1px solid var(--link-1)" : undefined }}>
                  {w >= 0.2 ? Math.round(w * 100) : ""}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export const demo: QuerySpotlightProps = { scenes: ["party", "translate", "self"] };
