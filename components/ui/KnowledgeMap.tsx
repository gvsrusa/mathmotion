"use client";
import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";
import { byId, lessonHref, levels, nodes, pathTo, successors, topics, type Node } from "@/lib/curriculum";
import { isAiLevel, ringRadius } from "@/lib/curriculum";
import type { Pos, TopicLabel } from "@/lib/mapLayout";
import { useProgress } from "@/lib/progress";
import { readyNext } from "@/lib/stats";
import { useAnnounce } from "./Providers";
import { Thumb } from "./Thumb";
import { t } from "@/lib/i18n";

const WORLD = 2000; // half-width of the world box; the outermost ring (L15) sits just inside
type Cam = { k: number; x: number; y: number };

export function KnowledgeMap({ pos, topicLabels }: { pos: Pos[]; topicLabels: TopicLabel[] }) {
  const P = useMemo(() => new Map(pos.map((p) => [p.id, p])), [pos]);
  const done = new Set(useProgress().completed);
  const ready = new Set(readyNext(done, nodes, Infinity).map((n) => n.id));
  const announce = useAnnounce();
  const [cam, setCam] = useState<Cam>({ k: 1, x: 0, y: 0 });
  const [sel, setSel] = useState<string | null>(null);
  const [target, setTarget] = useState<string | null>(null);
  const [view, setView] = useState<"graph" | "list">("graph");
  const svg = useRef<SVGSVGElement>(null);
  const pointers = useRef(new Map<number, { x: number; y: number }>());
  const lastPinch = useRef<number | null>(null);

  // ?target=id → path, ?level=L3 → zoom to that ring (read once; static export has no server params)
  useEffect(() => {
    const q = new URLSearchParams(location.search);
    const tg = q.get("target");
    /* eslint-disable react-hooks/set-state-in-effect -- one-time sync from the URL */
    if (tg && byId.has(tg)) {
      setTarget(tg);
      setSel(tg);
    }
    const lv = q.get("level");
    if (lv && levels.some((l) => l.id === lv)) setCam({ k: WORLD / (ringRadius(lv) + 160), x: 0, y: 0 });
    /* eslint-enable react-hooks/set-state-in-effect */
  }, []);

  const path = useMemo(() => (target ? pathTo(target, done) : []), [target, done.size]); // eslint-disable-line react-hooks/exhaustive-deps
  const onPath = new Set(path);
  const selNode = sel ? byId.get(sel) : undefined;
  const related = new Set(selNode ? [...selNode.prerequisites, ...successors(selNode.id).map((s) => s.id), selNode.id] : []);

  /** Convert a client point to world coordinates. */
  const toWorld = (cx: number, cy: number, c = cam) => {
    const r = svg.current!.getBoundingClientRect();
    const s = Math.max((2 * WORLD) / r.width, (2 * WORLD) / r.height); // meet
    return { x: ((cx - r.left - r.width / 2) * s) / c.k - c.x, y: ((cy - r.top - r.height / 2) * s) / c.k - c.y };
  };
  const zoomAt = (factor: number, cx?: number, cy?: number) =>
    setCam((c) => {
      const k = Math.min(14, Math.max(0.8, c.k * factor));
      if (cx === undefined || cy === undefined) return { ...c, k };
      const w = toWorld(cx, cy, c);
      // keep the world point under the cursor fixed
      return { k, x: c.x + (w.x + c.x) * (c.k / k - 1), y: c.y + (w.y + c.y) * (c.k / k - 1) };
    });

  // world units per screen pixel at zoom 1 (viewBox "meet"), so labels/nodes keep a fixed on-screen size
  const [unit, setUnit] = useState(5);
  useEffect(() => {
    const el = svg.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setUnit((2 * WORLD) / Math.min(e.contentRect.width, e.contentRect.height)));
    ro.observe(el);
    return () => ro.disconnect();
  }, [view]);

  useEffect(() => {
    const el = svg.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      zoomAt(Math.exp(-e.deltaY * 0.0015), e.clientX, e.clientY);
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  });

  const onPointerMove = (e: React.PointerEvent) => {
    const prev = pointers.current.get(e.pointerId);
    if (!prev) return;
    // capture only once it's a drag, so plain clicks still reach the nodes
    if (!svg.current!.hasPointerCapture(e.pointerId)) {
      if (Math.hypot(e.clientX - prev.x, e.clientY - prev.y) < 4) return;
      svg.current!.setPointerCapture(e.pointerId);
    }
    pointers.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
    const pts = [...pointers.current.values()];
    if (pts.length === 2) {
      const d = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
      if (lastPinch.current) zoomAt(d / lastPinch.current, (pts[0].x + pts[1].x) / 2, (pts[0].y + pts[1].y) / 2);
      lastPinch.current = d;
      return;
    }
    const r = svg.current!.getBoundingClientRect();
    const s = Math.max((2 * WORLD) / r.width, (2 * WORLD) / r.height);
    setCam((c) => ({ ...c, x: c.x + ((e.clientX - prev.x) * s) / c.k, y: c.y + ((e.clientY - prev.y) * s) / c.k }));
  };

  const choose = (id: string) => {
    setSel(id);
    const n = byId.get(id)!;
    announce(`${n.title}, ${n.level}. ${n.built ? "Ready to learn." : "Coming soon."}`);
  };
  const routeTo = (id: string) => {
    setTarget(id);
    setSel(id);
    const steps = pathTo(id, done);
    announce(`${steps.length} steps to ${byId.get(id)!.title}.`);
  };

  const k = cam.k;
  const tier = k < 1.8 ? 0 : k < 4 ? 1 : 2; // levels → topics → lessons
  const fs = (px: number) => (px * unit) / k; // screen px → world units

  return (
    <div className="mt-4">
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <label className="flex flex-1 basis-64 items-center gap-2 text-sm">
          <span className="shrink-0 font-semibold">{t("map.pathTo")}</span>
          <input
            list="map-nodes"
            placeholder="e.g. Euler's Formula, Grover's Search…"
            className="min-w-0 flex-1 rounded-lg border border-line bg-surface px-3 py-2"
            onChange={(e) => {
              const n = nodes.find((x) => x.title === e.target.value);
              if (n) routeTo(n.id);
            }}
          />
          <datalist id="map-nodes">
            {nodes.map((n) => (
              <option key={n.id} value={n.title} />
            ))}
          </datalist>
        </label>
        {target && (
          <button type="button" onClick={() => setTarget(null)} className="rounded-lg border border-line px-3 py-2 text-sm">
            Clear path
          </button>
        )}
        <div className="ml-auto flex gap-1" role="group" aria-label="View">
          {(["graph", "list"] as const).map((v) => (
            <button key={v} type="button" aria-pressed={view === v} onClick={() => setView(v)} className="rounded-lg border border-line px-3 py-2 text-sm aria-pressed:border-accent aria-pressed:text-accent">
              {v === "graph" ? t("map.graph") : t("map.list")}
            </button>
          ))}
        </div>
      </div>

      {view === "graph" ? (
        <div className="relative overflow-hidden rounded-2xl border border-line bg-[#030303]" style={{ height: "min(72vh, 760px)" }}>
          <svg
            ref={svg}
            viewBox={`${-WORLD} ${-WORLD} ${2 * WORLD} ${2 * WORLD}`}
            className="h-full w-full cursor-grab touch-none select-none active:cursor-grabbing"
            aria-label="Knowledge map. Use the list view for a keyboard-friendly version."
            role="img"
            onPointerDown={(e) => pointers.current.set(e.pointerId, { x: e.clientX, y: e.clientY })}
            onPointerMove={onPointerMove}
            onPointerUp={(e) => {
              pointers.current.delete(e.pointerId);
              lastPinch.current = null;
            }}
            onPointerCancel={(e) => pointers.current.delete(e.pointerId)}
          >
            <g transform={`scale(${k}) translate(${cam.x} ${cam.y})`}>
              {levels.map((l) => (
                <g key={l.id}>
                  <circle r={ringRadius(l.id)} fill="none" stroke={isAiLevel(l.id) ? "#3a2410" : "#222"} strokeWidth={fs(1)} />
                </g>
              ))}
              {nodes.flatMap((n) =>
                n.prerequisites.map((p) => {
                  const a = P.get(p)!;
                  const b = P.get(n.id)!;
                  const hot = (onPath.has(p) && onPath.has(n.id)) || (sel && (n.id === sel || p === sel));
                  return (
                    <line key={`${p}-${n.id}`} x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke={hot ? "#ff7a00" : "#ffffff"} strokeOpacity={hot ? 0.9 : 0.07} strokeWidth={fs(hot ? 2 : 1)} />
                  );
                }),
              )}
              {tier === 1 &&
                topicLabels.map((tl) => (
                  <text key={tl.id} x={tl.x} y={tl.y - fs(10)} textAnchor="middle" fontSize={fs(12)} fill="#bbb">
                    {tl.title}
                  </text>
                ))}
              {nodes.map((n) => {
                const p = P.get(n.id)!;
                const isDone = done.has(n.id);
                const dim = (sel && !related.has(n.id) && !onPath.has(n.id)) || (target && !onPath.has(n.id) && !related.has(n.id));
                return (
                  <g key={n.id} transform={`translate(${p.x} ${p.y})`} opacity={dim ? 0.25 : 1} onClick={() => choose(n.id)} className="cursor-pointer">
                    {ready.has(n.id) && <circle r={fs(11)} fill="none" stroke="#ff7a00" strokeWidth={fs(1.5)} className="ready-pulse" />}
                    <circle
                      r={fs(n.built ? 6 : 3.5)}
                      fill={isDone ? "#ff7a00" : n.built ? "#ff7a00" : "#0b0b0b"}
                      fillOpacity={isDone ? 1 : n.built ? 0.75 : 1}
                      stroke={onPath.has(n.id) ? "#ff7a00" : n.built ? "#ffb066" : "#777"}
                      strokeWidth={fs(onPath.has(n.id) || n.id === sel ? 3 : 1.2)}
                      style={isDone ? { filter: "drop-shadow(0 0 8px #ff7a00)" } : undefined}
                    />
                    {onPath.has(n.id) && (
                      <text y={-fs(9)} textAnchor="middle" fontSize={fs(10)} fill="#ff7a00" className="font-mono">
                        {path.indexOf(n.id) + 1}
                      </text>
                    )}
                    {(tier === 2 || n.id === sel) && (
                      <text y={fs(16)} textAnchor="middle" fontSize={fs(12)} fill={n.built ? "#fff" : "#aaa"} stroke="#000" strokeWidth={fs(3)} paintOrder="stroke">
                        {n.title}
                      </text>
                    )}
                  </g>
                );
              })}
              {/* level names sit in the node-free wedge at 12 o'clock, drawn last so nothing covers them */}
              {tier === 0 &&
                levels.map((l) => (
                  <text key={l.id} y={-ringRadius(l.id) + fs(4)} textAnchor="middle" fontSize={fs(12)} fill={isAiLevel(l.id) ? "#d08a4a" : "#999"} stroke="#000" strokeWidth={fs(3)} paintOrder="stroke" className="pointer-events-none font-mono">
                    {l.id} {l.title}
                  </text>
                ))}
            </g>
          </svg>
          <div className="absolute right-3 top-3 flex flex-col gap-1">
            <button type="button" aria-label="Zoom in" onClick={() => zoomAt(1.5)} className="h-9 w-9 rounded-lg border border-line bg-surface text-lg">+</button>
            <button type="button" aria-label="Zoom out" onClick={() => zoomAt(1 / 1.5)} className="h-9 w-9 rounded-lg border border-line bg-surface text-lg">−</button>
            <button type="button" aria-label="Reset view" onClick={() => setCam({ k: 1, x: 0, y: 0 })} className="h-9 w-9 rounded-lg border border-line bg-surface">⟲</button>
          </div>
          <ul className="absolute bottom-3 left-3 flex flex-wrap gap-3 rounded-lg bg-black/70 px-3 py-2 text-xs text-white">
            <li><span className="mr-1 inline-block h-2.5 w-2.5 rounded-full bg-[#ff7a00]/75" />{t("map.legend.built")}</li>
            <li><span className="mr-1 inline-block h-2.5 w-2.5 rounded-full border border-[#777]" />{t("map.legend.stub")}</li>
            <li><span className="mr-1 inline-block h-2.5 w-2.5 rounded-full bg-[#ff7a00] shadow-[0_0_8px_#ff7a00]" />{t("map.legend.done")}</li>
            <li><span className="mr-1 inline-block h-2.5 w-2.5 rounded-full border border-[#ff7a00]" />{t("map.legend.ready")}</li>
          </ul>
        </div>
      ) : (
        <MapList done={done} onPath={onPath} />
      )}

      {(selNode || path.length > 0) && (
        <div className="mt-4 grid gap-4 md:grid-cols-2">
          {selNode && <NodeCard n={selNode} onRoute={() => routeTo(selNode.id)} />}
          {path.length > 0 && (
            <section aria-labelledby="path-h" className="rounded-2xl border border-line bg-surface p-4">
              <h2 id="path-h" className="font-semibold">
                Path to {byId.get(target!)!.title} · <span className="text-muted">{t("map.steps", { n: path.length })}</span>
              </h2>
              <ol className="mt-2 max-h-72 list-decimal space-y-1 overflow-y-auto pl-6 text-sm">
                {path.map((id) => {
                  const n = byId.get(id)!;
                  return (
                    <li key={id}>
                      <Link href={lessonHref(n)} className={n.built ? "text-ink underline" : "text-muted"}>
                        {n.title}
                      </Link>
                      {!n.built && <span className="text-muted"> · soon</span>}
                    </li>
                  );
                })}
              </ol>
            </section>
          )}
        </div>
      )}
    </div>
  );
}

function NodeCard({ n, onRoute }: { n: Node; onRoute: () => void }) {
  return (
    <section aria-label={n.title} className="rounded-2xl border border-line bg-surface p-4">
      <p className="font-mono text-xs text-muted">
        {n.level} · {n.topicTitle} · {n.built ? t("map.legend.built") : `Phase ${n.phase}`}
      </p>
      <h2 className="mt-1 text-lg font-semibold">{n.title}</h2>
      <p className="mt-1 text-sm text-muted">Visual: {n.visual}</p>
      {n.built && <Thumb key={n.id} id={n.id} className="mt-3 aspect-video max-w-sm" />}
      <div className="mt-3 flex flex-wrap gap-2">
        <Link href={lessonHref(n)} className="rounded-lg bg-accent px-3 py-1.5 text-sm font-semibold text-accent-ink">
          {n.built ? "Open lesson" : "Preview"}
        </Link>
        <button type="button" onClick={onRoute} className="rounded-lg border border-line px-3 py-1.5 text-sm">
          {t("map.pathTo")} here
        </button>
      </div>
    </section>
  );
}

function MapList({ done, onPath }: { done: Set<string>; onPath: Set<string> }) {
  return (
    <div className="grid gap-4 md:grid-cols-2">
      {levels.map((l) => (
        <section key={l.id} aria-labelledby={`lv-${l.id}`} className="rounded-2xl border border-line bg-surface p-4">
          <h2 id={`lv-${l.id}`} className="font-semibold">
            <span className="font-mono text-accent">{l.id}</span> {l.title}
          </h2>
          {topics
            .filter((tp) => tp.level === l.id)
            .map((tp) => (
              <div key={tp.id} className="mt-2">
                <h3 className="text-xs uppercase tracking-wide text-muted">{tp.title}</h3>
                <ul className="mt-1 space-y-0.5 text-sm">
                  {nodes
                    .filter((n) => n.topic === tp.id)
                    .map((n) => (
                      <li key={n.id}>
                        <Link href={lessonHref(n)} className={n.built ? "underline" : "text-muted"}>
                          {n.title}
                        </Link>
                        {done.has(n.id) && <span className="text-ok"> ✓</span>}
                        {onPath.has(n.id) && <span className="text-accent"> ← on path</span>}
                        {!n.built && <span className="sr-only"> (coming soon)</span>}
                      </li>
                    ))}
                </ul>
              </div>
            ))}
        </section>
      ))}
    </div>
  );
}
