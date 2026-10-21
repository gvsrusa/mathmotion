"use client";
// @visual view
// @height 620
import { useMemo, useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { makeDataset, type DatasetName, type Pt } from "@/lib/ml/nn";
import { CLASS_NAMES, PlaneGrid, PlanePoints, Pills, classColor, type EditMode } from "./aiKit";

export const DATASET_LABELS: Record<DatasetName, string> = {
  circle: "Circle", rings: "Rings", xor: "XOR", spiral: "Spiral", moons: "Moons", gauss: "Two blobs", blobs: "Many blobs", linear: "Line",
};

export type Dataset2DProps = {
  /** starting preset: circle | rings | xor | spiral | moons | gauss | blobs | linear (default "xor") */
  preset?: DatasetName;
  /** presets offered as buttons (default all); [] hides the row */
  presets?: DatasetName[];
  /** explicit starting points instead of a preset: [{x, y, label}] in [−1, 1]² */
  points?: Pt[];
  /** number of generated points (default 120) */
  n?: number;
  /** noise 0–0.5 (default 0.1); shows a slider unless `fixed` */
  noise?: number;
  /** classes for "blobs" and for the class picker (2–5, default 2) */
  classes?: number;
  seed?: number;
  /** hide the noise slider and preset buttons */
  fixed?: boolean;
  title?: string;
  /**
   * Visual exercise. `on`: "count" (number of points), "orange" | "blue" (points of class 1 / class 0),
   * "balance" (fraction of class 1, 0–1), "spread" (mean distance from the origin).
   */
  task?: TaskSpec & { on?: "count" | "orange" | "blue" | "balance" | "spread" };
};

/**
 * Dataset2D — a labelled 2D dataset you can shape by hand: the raw material for every classifier lesson.
 * Pick a preset (circle, rings, XOR, spiral, moons, blobs, line), change the noise, then drag points,
 * click to add points of the chosen class or switch to Erase. Keyboard: the plane is one Tab stop; arrows
 * move a cursor, Enter adds, G grabs the nearest point, Delete removes it, 1–5 pick the class.
 * Class colours: 0 blue (`--link-1`), 1 orange (`--accent`), 2 green, 3 pink, 4 yellow.
 * Links: "class-a" (1 blue, the class-0 points), "class-b" (5 accent, the class-1 points), "data" (2 green, the point count).
 */
export function Dataset2D({ preset = "xor", presets, points: given, n = 120, noise: noise0 = 0.1, classes = 2, seed = 1, fixed = false, title = "Your dataset: drag, add, erase", task }: Dataset2DProps) {
  const [name, setName] = useState<DatasetName | null>(given ? null : preset);
  const [noise, setNoise] = useState(noise0);
  const [pts, setPts] = useState<Pt[]>(() => given ?? makeDataset(preset, n, noise0, seed, classes));
  const [mode, setMode] = useState<EditMode>("add");
  const [cls, setCls] = useState(1);
  const k = name === "blobs" ? Math.max(2, classes) : classes;
  const aL = useLink("class-a");
  const bL = useLink("class-b");
  const dL = useLink("data");

  const regen = (nm: DatasetName, nz = noise) => {
    setName(nm);
    setPts(makeDataset(nm, n, nz, seed, classes));
  };
  const counts = useMemo(() => Array.from({ length: Math.max(k, 2) }, (_, c) => pts.filter((p) => p.label === c).length), [pts, k]);
  const spread = pts.length ? pts.reduce((s, p) => s + Math.hypot(p.x, p.y), 0) / pts.length : 0;
  const tv = { count: pts.length, orange: counts[1], blue: counts[0], balance: pts.length ? counts[1] / pts.length : 0, spread };
  const done = useTask(task, tv[task?.on ?? "count"]);
  const opts = presets ?? (Object.keys(DATASET_LABELS) as DatasetName[]);

  return (
    <Frame
      title={title}
      desc={`${pts.length} points${name ? ` from the ${DATASET_LABELS[name]} preset` : ""}: ${counts.map((c, i) => `${c} ${CLASS_NAMES[i]}`).join(", ")}. Mean distance from the centre ${fmt(spread)}.`}
      controls={
        <>
          {!fixed && opts.length > 0 && <Pills label="Preset" value={name ?? ("" as DatasetName)} options={opts.map((o) => ({ v: o, label: DATASET_LABELS[o] }))} onChange={(v) => regen(v)} />}
          {!fixed && <Slider label="Noise" value={noise} min={0} max={0.5} step={0.05} onChange={(v) => { setNoise(v); if (name) regen(name, v); }} />}
          <Pills label="Tool" value={mode} options={[{ v: "add", label: "＋ Add" }, { v: "erase", label: "✕ Erase" }]} onChange={setMode} />
          <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Class to add">
            <span className="mr-1 text-xs text-muted">Class</span>
            {Array.from({ length: k }, (_, c) => (
              <button key={c} type="button" aria-pressed={cls === c} onClick={() => setCls(c)} className="flex min-h-9 items-center gap-1.5 rounded-md border border-line px-2 py-1 text-xs aria-pressed:border-accent">
                <span className="inline-block h-3 w-3 rounded-full" style={{ background: classColor(c) }} aria-hidden />
                {CLASS_NAMES[c]}
              </button>
            ))}
          </div>
          <Button onClick={() => setPts([])}>Clear</Button>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mx-auto w-full max-w-md">
        <div className="relative aspect-square w-full overflow-hidden rounded-xl border border-line bg-surface-2">
          <PlanePoints points={pts} editable mode={mode} activeClass={cls} classes={k} onChange={(p) => { setPts(p); setName(null); }} onClass={setCls} r={6.5}>
            <PlaneGrid />
            {aL.on && pts.filter((p) => p.label === 0).map((p, i) => <circle key={`a${i}`} cx={(p.x + 1) * 200} cy={(1 - p.y) * 200} r={11} fill="none" stroke="var(--link-1)" strokeWidth={2} />)}
            {bL.on && pts.filter((p) => p.label === 1).map((p, i) => <circle key={`b${i}`} cx={(p.x + 1) * 200} cy={(1 - p.y) * 200} r={11} fill="none" stroke="var(--accent)" strokeWidth={2} />)}
          </PlanePoints>
        </div>
        <p className="mt-2 flex flex-wrap gap-x-4 gap-y-1 font-mono text-xs text-muted">
          <span {...dL.props} style={{ color: dL.on ? "var(--link-2)" : undefined }}>n = {pts.length}</span>
          {counts.map((c, i) => (
            <span key={i} {...(i === 0 ? aL.props : i === 1 ? bL.props : {})} style={{ color: classColor(i) }}>
              {CLASS_NAMES[i]} {c}
            </span>
          ))}
        </p>
      </div>
    </Frame>
  );
}

export const demo: Dataset2DProps = { preset: "moons", noise: 0.1 };
