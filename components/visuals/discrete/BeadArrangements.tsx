"use client";
// @visual ssr
// @height 600
import { useMemo, useState } from "react";
import { Button, Frame, Slider } from "../shared";
import { combinations, factorial, nCk, perm, permutationsOf } from "@/lib/math/discrete";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type BeadArrangementsProps = {
  /** distinct beads available (2–7) */
  n?: number;
  /** slots on the string (1–n) */
  k?: number;
  /** does order matter? true = permutations (a string), false = combinations (a handful) */
  order?: boolean;
  /** beads may be reused (n^k strings) — only with order */
  repeat?: boolean;
  /** show n, k sliders and the order switch */
  controls?: boolean;
  /** list every arrangement (when there are at most 120) */
  list?: boolean;
  /** puzzle mode: keep the count and the not-yet-built arrangements hidden until all are found (default false) */
  hideUnfound?: boolean;
  title?: string;
  /** on: "count" = number of arrangements for the current n, k, order; "found" = different arrangements you built; "k" / "n" = slider values */
  task?: TaskSpec & { on?: "count" | "found" | "k" | "n" };
};

const COLORS = ["var(--link-1)", "var(--link-2)", "var(--link-3)", "var(--link-4)", "var(--accent)", "var(--ink)", "var(--muted)"];
const NAMES = "ABCDEFG";

function Bead({ i, size = 28, faded = false }: { i: number; size?: number; faded?: boolean }) {
  return (
    <svg width={size} height={size} viewBox="0 0 28 28" aria-hidden className="inline-block shrink-0" style={{ opacity: faded ? 0.35 : 1 }}>
      <circle cx={14} cy={14} r={12} fill={COLORS[i]} />
      <text x={14} y={18.5} textAnchor="middle" fontSize={12} fontWeight={700} fill="var(--surface)">{NAMES[i]}</text>
    </svg>
  );
}

/**
 * Arranging beads: permutations vs combinations. Tap beads to thread them onto k slots; each
 * slot shows how many choices were left (n, n−1, …), so the count n·(n−1)·…·(n−k+1) = n!/(n−k)!
 * appears as a product. Switch "order matters" off and the arrangements that use the same beads
 * collapse into one handful — k! of them each — giving C(n,k) = n!/(k!(n−k)!). With `list` every
 * arrangement is shown (grouped by handful) and the ones you built are ticked.
 * `hideUnfound` turns it into a puzzle: only the arrangements you built are listed and the count stays
 * hidden until you have found them all.
 * Props: n, k, order, repeat, controls, list, hideUnfound, task { on: "count" | "found" | "k" | "n" }.
 * Links: "n" (1), "k" (2), "kfact" (3, the k! orderings of one handful), "count" (5).
 */
export function BeadArrangements({ n: n0 = 4, k: k0 = 2, order: o0 = true, repeat: r0 = false, controls = true, list = true, hideUnfound = false, title = "Arranging beads", task }: BeadArrangementsProps) {
  const [n, setN] = useState(Math.max(2, Math.min(7, n0)));
  const [k, setK] = useState(Math.max(1, Math.min(n0, k0)));
  const [order, setOrder] = useState(o0);
  const [repeat, setRepeat] = useState(r0 && o0);
  const [slots, setSlots] = useState<number[]>([]);
  const [found, setFound] = useState<string[]>([]);
  const [lastNew, setLastNew] = useState(false);
  const announce = useAnnounce();
  const L = { n: useLink("n"), k: useLink("k"), kf: useLink("kfact"), count: useLink("count") };

  const rep = repeat && order;
  const count = rep ? n ** k : order ? perm(n, k) : nCk(n, k);
  const keyOf = (s: number[]) => (order ? s.join("") : [...s].sort().join(""));
  const value = task?.on === "found" ? found.length : task?.on === "k" ? k : task?.on === "n" ? n : count;
  const done = useTask(task, value);

  const groups = useMemo(() => {
    if (rep || perm(n, k) > 120) return null;
    return combinations(n, k).map((c) => ({ key: c.join(""), perms: permutationsOf(c) }));
  }, [n, k, rep]);

  const reset = () => {
    setSlots([]);
    setFound([]);
  };
  const tap = (b: number) => {
    // a finished string stays on show; the next bead starts a new one
    const base = slots.length >= k ? [] : slots;
    if (!rep && base.includes(b)) return;
    const s = [...base, b];
    setSlots(s);
    if (s.length === k) {
      const key = keyOf(s);
      const isNew = !found.includes(key);
      if (isNew) setFound([...found, key]);
      setLastNew(isNew);
      const name = order ? s.map((i) => NAMES[i]).join("") : `{${[...s].sort().map((i) => NAMES[i]).join(", ")}}`;
      announce(`${name}: ${isNew ? `new! ${found.length + 1} of ${count} found` : "you already had that one"}.`);
    }
  };
  const optionsAt = (i: number) => (rep ? n : n - i);

  const formula = rep ? (
    <>
      <span style={{ color: "var(--link-1)" }}>{n}</span>
      <sup style={{ color: "var(--link-2)" }}>{k}</sup>
    </>
  ) : order ? (
    <>
      {Array.from({ length: k }, (_, i) => (
        <span key={i}>
          {i > 0 && " × "}
          <span style={{ color: i === 0 ? "var(--link-1)" : undefined }}>{n - i}</span>
        </span>
      ))}{" "}
      = <span style={{ color: "var(--link-1)" }}>{n}</span>!/({n}−<span style={{ color: "var(--link-2)" }}>{k}</span>)!
    </>
  ) : (
    <>
      {perm(n, k)} ÷ <span {...L.kf.props} style={{ color: "var(--link-3)", textDecoration: L.kf.on ? "underline" : undefined }}>{k}!</span> = {perm(n, k)} ÷{" "}
      <span style={{ color: "var(--link-3)" }}>{factorial(k)}</span>
    </>
  );

  return (
    <Frame
      title={title}
      desc={`${n} beads, ${k} slots, order ${order ? "matters" : "does not matter"}${rep ? ", beads can repeat" : ""}. ${count} arrangements. You built ${found.length}. Current: ${slots.map((i) => NAMES[i]).join("") || "empty"}.`}
      controls={
        controls && (
          <>
            <Slider label="n beads" value={n} min={2} max={7} onChange={(v) => { setN(v); setK(Math.min(k, v)); reset(); }} color="var(--link-1)" />
            <Slider label="k slots" value={k} min={1} max={n} onChange={(v) => { setK(v); reset(); }} color="var(--link-2)" />
            <Button pressed={order} onClick={() => { setOrder(!order); reset(); }}>order matters: {order ? "yes" : "no"}</Button>
            {order && <Button pressed={repeat} onClick={() => { setRepeat(!repeat); reset(); }}>repeats: {repeat ? "yes" : "no"}</Button>}
          </>
        )
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mb-3 flex flex-wrap items-center justify-center gap-2" role="group" aria-label="Bead pool" {...L.n.props}>
        {Array.from({ length: n }, (_, b) => {
          const used = !rep && slots.length < k && slots.includes(b);
          return (
            <button
              key={b}
              type="button"
              onClick={() => tap(b)}
              disabled={used}
              aria-label={`bead ${NAMES[b]}${used ? " (used)" : slots.length >= k ? " (starts a new string)" : ""}`}
              className="rounded-full border-2 p-0.5 disabled:opacity-30"
              style={{ borderColor: L.n.on ? "var(--link-1)" : "transparent" }}
            >
              <Bead i={b} size={36} />
            </button>
          );
        })}
      </div>
      <div className="mb-2 flex flex-wrap items-end justify-center gap-2" {...L.k.props}>
        {Array.from({ length: k }, (_, i) => (
          <div key={i} className="flex flex-col items-center gap-1">
            {slots[i] !== undefined ? (
              <button
                type="button"
                aria-label={`slot ${i + 1}: bead ${NAMES[slots[i]]}. Press to take it and the beads after it off.`}
                onClick={() => setSlots(slots.slice(0, i))}
                className="flex h-11 w-11 items-center justify-center rounded-full border-2 border-dashed"
                style={{ borderColor: L.k.on ? "var(--link-2)" : "var(--line)" }}
              >
                <Bead i={slots[i]} size={34} />
              </button>
            ) : (
              // empty slots are not buttons: beads always fill the next free slot
              <div
                role="img"
                aria-label={`slot ${i + 1}: empty${i === slots.length ? " (the next bead goes here)" : ""}`}
                className="flex h-11 w-11 items-center justify-center rounded-full border-2 border-dashed"
                style={{ borderColor: L.k.on ? "var(--link-2)" : i === slots.length ? "var(--muted)" : "var(--line)" }}
              />
            )}
            {order && <span className="font-mono text-xs text-muted" title="choices for this slot">{optionsAt(i)}</span>}
          </div>
        ))}
        {slots.length > 0 && <Button onClick={() => setSlots([])}>empty string</Button>}
      </div>
      <p className="mb-2 text-center text-sm text-muted" aria-hidden>
        {slots.length >= k
          ? `${lastNew ? "New one!" : order ? "You already made that string." : "You already have that handful."} Tap any bead to start again.`
          : slots.length > 0
            ? `Tap a bead for slot ${slots.length + 1}. Tap a filled slot to take beads off.`
            : "Tap a bead: it goes into slot 1."}
      </p>
      {hideUnfound && found.length < count ? (
        <p className="mb-2 text-center font-mono text-base">
          found <span className="font-bold text-accent">{found.length}</span> so far — how many are there?
        </p>
      ) : (
      <p className="mb-2 text-center font-mono text-base">
        {hideUnfound && <span className="mr-2 text-ok">All found!</span>}
        {formula} = <span className="font-bold text-accent" {...L.count.props} style={{ outline: L.count.on ? "2px solid var(--accent)" : undefined }}>{count}</span>
        <span className="ml-3 text-sm text-muted">· built {found.length}</span>
      </p>
      )}
      {list && groups && (
        <div className="max-h-72 overflow-y-auto rounded-lg border border-line p-2" tabIndex={0} role="region" aria-label={`${title}: all arrangements`}>
          <ul className="grid grid-cols-[repeat(auto-fill,minmax(9.5rem,1fr))] gap-1.5">
            {groups.map((g) => {
              const got = order ? g.perms.map((p) => found.includes(p.join(""))) : [found.includes(g.key)];
              if (hideUnfound && !got.some(Boolean)) return null;
              return (
                <li key={g.key} className={`flex flex-wrap items-center gap-1 rounded-md border px-1.5 py-1 ${L.kf.on && !order ? "border-[var(--link-3)]" : "border-line"}`}>
                  {(order ? g.perms : [g.perms[0]]).map((p, j) => (hideUnfound && !got[j] ? null : (
                    <span key={j} className={`flex items-center rounded ${got[j] ? "bg-ok/15 ring-1 ring-ok" : ""}`} title={p.map((i) => NAMES[i]).join("")}>
                      {p.map((b, t) => (
                        <Bead key={t} i={b} size={k > 3 ? 14 : 18} />
                      ))}
                    </span>
                  )))}
                  {!order && k > 1 && (
                    <span className="text-xs" style={{ color: "var(--link-3)" }}>
                      = {factorial(k)} orders
                    </span>
                  )}
                  {!order && got[0] && <span className="text-xs text-ok">✓</span>}
                </li>
              );
            })}
          </ul>
        </div>
      )}
      {list && !groups && <p className="text-center text-sm text-muted">{rep ? "With repeats the list is not drawn" : "Too many to list"} — the formula still counts them.</p>}
    </Frame>
  );
}

export const demo: BeadArrangementsProps = { n: 4, k: 2 };
