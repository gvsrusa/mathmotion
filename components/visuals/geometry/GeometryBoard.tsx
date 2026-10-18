"use client";
// @visual view
// @height 600
import { useEffect, useId, useRef, useState } from "react";
import { Button, Frame } from "../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useAnnounce } from "@/components/ui/Providers";

/* Minimal typing of the parts of JSXGraph we use (its own d.ts is huge and loose). */
type El = {
  id: string;
  elType: string;
  name?: string;
  X?: () => number;
  Y?: () => number;
  point1?: El;
  point2?: El;
  center?: El;
  Radius?: () => number;
  label?: El | null;
  setAttribute: (a: object) => void;
};
type Board = {
  create: (type: string, parents: unknown[], attrs?: object) => El;
  on: (ev: string, h: (e: Event) => void) => void;
  getAllObjectsUnderMouse: (e: Event) => unknown[];
  getUsrCoordsOfMouse: (e: Event) => [number, number];
  removeObject: (el: El) => void;
  objects: Record<string, unknown>;
  resizeContainer: (w: number, h: number, dontSet?: boolean, dontSetBox?: boolean) => void;
  setBoundingBox: (bb: number[], keepAspect?: boolean) => void;
  update: () => void;
};
type JXGLib = { JSXGraph: { initBoard: (el: HTMLElement, attrs: object) => Board; freeBoard: (b: Board) => void } };

export type Tool = "move" | "point" | "segment" | "line" | "circle" | "intersect" | "midpoint" | "perpBisector";
export type Preset = "equilateral" | "perpBisector" | "angleBisector" | "hexagon";
type Check = "equilateral" | "midpoint" | "perpBisector" | "angleBisector" | "hexagon" | "points" | "lines" | "circles";
type Kind = "given" | "point" | "line" | "circle";
type Obj = { el: El; kind: Kind };
type Stats = Record<Check, number> & { summary: string };

export type GeometryBoardProps = {
  points?: Record<string, [number, number]>;
  tools?: Tool[];
  preset?: Preset;
  view?: [number, number, number, number];
  height?: number;
  title?: string;
  task?: TaskSpec & { on?: Check };
};

const ALL_TOOLS: Tool[] = ["move", "point", "segment", "line", "circle", "intersect", "midpoint", "perpBisector"];
const TOOL_LABEL: Record<Tool, string> = {
  move: "Move",
  point: "Point",
  segment: "Segment",
  line: "Line",
  circle: "Compass",
  intersect: "Intersect",
  midpoint: "Midpoint",
  perpBisector: "⊥ Bisector",
};
const TOOL_HINT: Record<Tool, string> = {
  move: "Drag the black points. Everything built from them follows.",
  point: "Tap anywhere to drop a point (on a line or circle, it sticks to it).",
  segment: "Tap two points (or empty spots) to join them.",
  line: "Tap two points: the straightedge draws the whole line through them.",
  circle: "Tap the centre, then a point the circle must pass through.",
  intersect: "Tap two lines or circles to mark where they cross.",
  midpoint: "Tap two points to mark the point halfway between.",
  perpBisector: "Tap two points: get the line that cuts them in half at a right angle.",
};
const PRESET_POINTS: Record<Preset, Record<string, [number, number]>> = {
  equilateral: { A: [-1.2, -1], B: [1.2, -1] },
  perpBisector: { A: [-2, -0.5], B: [2, 0.5] },
  // AB shorter than AC so the copied point D lands well away from C, and E stays in view
  angleBisector: { A: [-4, -2], B: [0, -2], C: [-1, 3.5] },
  hexagon: { A: [0, 0], B: [2.2, 0] },
};
const PRESET_STEPS: Record<Preset, number> = { equilateral: 4, perpBisector: 5, angleBisector: 4, hexagon: 5 };
const PRESET_TITLE: Record<Preset, string> = {
  equilateral: "Euclid I.1: an equilateral triangle",
  perpBisector: "Bisect a segment",
  angleBisector: "Bisect an angle",
  hexagon: "A hexagon from one compass setting",
};

function palette() {
  const cs = getComputedStyle(document.documentElement);
  const v = (n: string, f: string) => cs.getPropertyValue(n).trim() || f;
  return {
    ink: v("--ink", "#fff"),
    muted: v("--muted", "#a3a3a3"),
    accent: v("--accent", "#ff7a00"),
    l1: v("--link-1", "#56b4e9"),
    l2: v("--link-2", "#009e73"),
    l3: v("--link-3", "#f0e442"),
    l4: v("--link-4", "#cc79a7"),
    surface: v("--surface", "#0b0b0b"),
  };
}
type Pal = ReturnType<typeof palette>;

function style(kind: Kind, p: Pal, selected = false) {
  const sel = selected ? { strokeColor: p.accent, strokeWidth: kind === "given" || kind === "point" ? 3 : 4 } : {};
  const label = { strokeColor: p.ink, fontSize: 15, display: "internal", offset: [8, 10] };
  if (kind === "given")
    return { fillColor: p.ink, strokeColor: p.surface, strokeWidth: 2, size: 5, highlightFillColor: p.accent, highlightStrokeColor: p.accent, label, ...sel };
  if (kind === "point")
    return { fillColor: p.accent, strokeColor: p.surface, strokeWidth: 2, size: 4, highlightFillColor: p.accent, highlightStrokeColor: p.ink, label, ...sel };
  if (kind === "circle")
    return { strokeColor: p.l1, strokeWidth: 2, fillColor: "none", highlightStrokeColor: p.accent, highlightFillColor: "none", ...sel };
  return { strokeColor: p.ink, strokeOpacity: 0.85, strokeWidth: 2, highlightStrokeColor: p.accent, ...sel };
}

const xy = (e: El): [number, number] => [e.X?.() ?? NaN, e.Y?.() ?? NaN];
const finite = (p: [number, number]) => Number.isFinite(p[0]) && Number.isFinite(p[1]);

/**
 * A compass-and-straightedge construction board (JSXGraph). Tools (`tools` limits them):
 * move, point, segment, line, circle ("compass": centre + a point on it), intersect (tap two
 * curves), midpoint, perpBisector. Free points are draggable (mouse, touch, or Tab to a point and
 * use the arrow keys); everything built from them follows. `points` sets the given points
 * (default A, B). `preset` loads a classic construction you can step through: "equilateral"
 * (Euclid I.1), "perpBisector", "angleBisector" (vertex A, arms B and C), "hexagon".
 * `view` = [xmin, ymax, xmax, ymin]. Task `on`: "equilateral" (1 once three points form an exact
 * equilateral triangle), "midpoint" (1 once a constructed point is the midpoint of A and B),
 * "perpBisector" (1 once a line is the perpendicular bisector of AB), "angleBisector" (1 once a
 * line bisects angle BAC), "hexagon" (number of points on the circle centre A through B),
 * "points" / "lines" / "circles" (counts of constructed objects). Colours follow the theme.
 */
export function GeometryBoard({
  points,
  tools = ALL_TOOLS,
  preset,
  view = [-6, 4, 6, -4],
  height = 360,
  title,
  task,
}: GeometryBoardProps) {
  const box = useRef<HTMLDivElement>(null);
  const wrap = useRef<HTMLDivElement>(null);
  const rawId = useId();
  const boxId = `jxg-${rawId.replace(/[^a-zA-Z0-9]/g, "")}`;
  const [tool, setTool] = useState<Tool>(preset ? "move" : tools.includes("circle") ? "circle" : tools[0]);
  const [stats, setStats] = useState<Stats | null>(null);
  const [step, setStep] = useState(0);
  const [caption, setCaption] = useState("");
  const [failed, setFailed] = useState(false);
  const announce = useAnnounce();
  const api = useRef<{
    setTool: (t: Tool) => void;
    undo: () => void;
    clear: () => void;
    runStep: (i: number) => string | null;
    steps: number;
  } | null>(null);
  const given = points ?? (preset ? PRESET_POINTS[preset] : { A: [-2, -1], B: [2, -1] });
  const givenKey = JSON.stringify(given);
  const viewKey = view.join(",");
  const value = stats && task?.on ? stats[task.on] : stats && task ? stats.points : NaN;
  const done = useTask(task, value);

  useEffect(() => {
    let cancelled = false;
    let board: Board | null = null;
    let lib: JXGLib | null = null;
    let ro: ResizeObserver | null = null;
    let mo: MutationObserver | null = null;
    const el = box.current;
    if (!el) return;
    const givenPts = JSON.parse(givenKey) as Record<string, [number, number]>;
    const bb = viewKey.split(",").map(Number);
    const boxHeight = height;

    import("jsxgraph")
      .then((mod) => {
        if (cancelled) return;
        lib = ((mod as unknown as { default?: JXGLib }).default ?? mod) as unknown as JXGLib;
        board = lib.JSXGraph.initBoard(el, {
          boundingbox: bb,
          keepaspectratio: true,
          axis: false,
          grid: false,
          showCopyright: false,
          showNavigation: false,
          pan: { enabled: false },
          zoom: { enabled: false },
          keyboard: { enabled: true, dx: 6, dy: 6, panShift: false, panCtrl: false },
          resize: { enabled: false },
        });
        const b = board;
        // JSXGraph marks its box as a "region" landmark; it's an interactive widget, not page structure.
        el.setAttribute("role", "application");
        el.setAttribute("aria-label", "Construction board: points can be focused and moved with arrow keys");
        let pal = palette();
        let objs: Obj[] = [];
        const history: El[][] = [];
        let picks: El[] = [];
        let currentTool: Tool = tool;
        const used = new Set<string>(Object.keys(givenPts));
        const nextName = () => {
          for (let i = 0; ; i++) {
            const base = String.fromCharCode(65 + (i % 26)) + (i >= 26 ? String(Math.floor(i / 26)) : "");
            if (!used.has(base)) {
              used.add(base);
              return base;
            }
          }
        };
        const add = (e: El, kind: Kind, group: El[]) => {
          objs.push({ el: e, kind });
          group.push(e);
          return e;
        };
        const alive = () => {
          objs = objs.filter((o) => !!b.objects[o.el.id]);
        };
        const pointObjs = () => objs.filter((o) => (o.kind === "given" || o.kind === "point") && finite(xy(o.el)));
        const near = (p: [number, number], skip?: El) =>
          pointObjs().find((o) => o.el !== skip && Math.hypot(xy(o.el)[0] - p[0], xy(o.el)[1] - p[1]) < 1e-6)?.el;

        // ---- construction primitives (each records what it made in `group`) ----
        const mkPoint = (x: number, y: number, g: El[], kind: Kind = "point", name?: string) =>
          add(b.create("point", [x, y], { name: name ?? nextName(), tabindex: 0, ...style(kind, pal) }), kind, g);
        const mkGlider = (x: number, y: number, on: El, g: El[]) => add(b.create("glider", [x, y, on], { name: nextName(), ...style("point", pal) }), "point", g);
        const mkSegment = (p: El, q: El, g: El[]) => add(b.create("segment", [p, q], style("line", pal)), "line", g);
        const mkLine = (p: El, q: El, g: El[]) => add(b.create("line", [p, q], style("line", pal)), "line", g);
        const mkCircle = (c: El, p: El, g: El[]) => add(b.create("circle", [c, p], style("circle", pal)), "circle", g);
        const mkMidpoint = (p: El, q: El, g: El[]) => {
          const [a, c] = [xy(p), xy(q)];
          const hit = near([(a[0] + c[0]) / 2, (a[1] + c[1]) / 2]);
          if (hit) return hit;
          return add(b.create("midpoint", [p, q], { name: nextName(), ...style("point", pal) }), "point", g);
        };
        const mkPerpBisector = (p: El, q: El, g: El[]) => {
          const s = b.create("segment", [p, q], { visible: false });
          g.push(s);
          const m = b.create("midpoint", [p, q], { visible: false, name: "" });
          g.push(m);
          return add(b.create("perpendicular", [s, m], style("line", pal)), "line", g);
        };
        /** Intersections of two curves; reuses existing points; `which` picks one by a scoring function. */
        const mkIntersect = (c1: El, c2: El, g: El[], which?: (p: [number, number]) => number) => {
          const lines = c1.elType !== "circle" && c2.elType !== "circle";
          // probe where each intersection currently is, with throwaway hidden elements
          const probe = (lines ? [0] : [0, 1]).map((i) => {
            const t = b.create("intersection", [c1, c2, i], { visible: false, withLabel: false, name: "" });
            const p = xy(t);
            b.removeObject(t);
            return { i, p };
          });
          let keep = probe.filter(({ p }, k) => finite(p) && !probe.slice(0, k).some((d) => Math.hypot(d.p[0] - p[0], d.p[1] - p[1]) < 1e-6));
          if (which && keep.length > 1) keep = [keep.reduce((best, c) => (which(c.p) > which(best.p) ? c : best))];
          return keep.map(({ i, p }) => near(p) ?? add(b.create("intersection", [c1, c2, i], { name: nextName(), ...style("point", pal) }), "point", g));
        };

        // ---- given points ----
        const byName: Record<string, El> = {};
        const initGiven = () => {
          for (const [name, [x, y]] of Object.entries(givenPts)) byName[name] = mkPoint(x, y, [], "given", name);
        };
        initGiven();
        const G = (n: string) => byName[n] ?? Object.values(byName)[0];

        // ---- presets ----
        type StepFn = () => string;
        const steps: StepFn[] = [];
        const st: Record<string, El> = {};
        const group = (f: (g: El[]) => string): StepFn => () => {
          const g: El[] = [];
          const msg = f(g);
          history.push(g);
          return msg;
        };
        if (preset === "equilateral") {
          steps.push(
            group((g) => { st.c1 = mkCircle(G("A"), G("B"), g); return "Compass on A, open to B: draw a circle. Every point on it is |AB| from A."; }),
            group((g) => { st.c2 = mkCircle(G("B"), G("A"), g); return "Same opening, centre B: every point on this circle is |AB| from B."; }),
            group((g) => { const [c] = mkIntersect(st.c1, st.c2, g, (p) => p[1]); st.C = c; return `Where they cross, ${c.name} is |AB| from both A and B.`; }),
            group((g) => { mkSegment(G("A"), G("B"), g); mkSegment(G("B"), st.C, g); mkSegment(st.C, G("A"), g); return "Join the three points: all sides equal, an equilateral triangle."; }),
          );
        } else if (preset === "perpBisector") {
          steps.push(
            group((g) => { st.c1 = mkCircle(G("A"), G("B"), g); return "Circle centred A through B."; }),
            group((g) => { st.c2 = mkCircle(G("B"), G("A"), g); return "Circle centred B through A (same radius)."; }),
            group((g) => { const ps = mkIntersect(st.c1, st.c2, g); [st.P, st.Q] = ps; return "The two crossing points are each the same distance from A as from B."; }),
            group((g) => { st.l = mkLine(st.P, st.Q, g); return "The line through them is the perpendicular bisector."; }),
            group((g) => { st.s = mkSegment(G("A"), G("B"), g); const [m] = mkIntersect(st.l, st.s, g); return `It meets AB at ${m?.name ?? "M"}, the exact midpoint, at a right angle.`; }),
          );
        } else if (preset === "angleBisector") {
          steps.push(
            group((g) => { st.ab = mkSegment(G("A"), G("B"), g); st.ac = mkLine(G("A"), G("C"), g); st.ac.setAttribute({ straightFirst: false }); return "The angle at A, between AB and the ray AC."; }),
            group((g) => { st.c = mkCircle(G("A"), G("B"), g); const C = xy(G("C")); const [d] = mkIntersect(st.c, st.ac, g, (p) => -Math.hypot(p[0] - C[0], p[1] - C[1])); st.D = d; return `Compass on A through B marks ${d.name} on the other arm, as far from A as B is.`; }),
            group((g) => { st.c2 = mkCircle(G("B"), st.D, g); st.c3 = mkCircle(st.D, G("B"), g); const A = xy(G("A")); const [e] = mkIntersect(st.c2, st.c3, g, (p) => Math.hypot(p[0] - A[0], p[1] - A[1])); st.E = e; return `Two equal circles around B and ${st.D.name} cross at ${e.name}.`; }),
            group((g) => { mkLine(G("A"), st.E, g); return `Line A${st.E.name} splits the angle into two equal halves.`; }),
          );
        } else if (preset === "hexagon") {
          let ring: El[] = [];
          let frontier: El[] = [];
          const walk = (g: El[]) => {
            const made: El[] = [];
            for (const p of frontier) {
              const c = mkCircle(p, G("A"), g);
              c.setAttribute({ strokeOpacity: 0.45, dash: 2 });
              for (const q of mkIntersect(st.c0, c, g)) if (!ring.includes(q) && !made.includes(q)) made.push(q);
            }
            ring = [...ring, ...made];
            frontier = made;
          };
          steps.push(
            group((g) => { st.c0 = mkCircle(G("A"), G("B"), g); ring = [G("B")]; frontier = [G("B")]; return "Compass on A through B. Now keep that same opening."; }),
            group((g) => { walk(g); return "Put the compass on B: it cuts the circle twice, one radius away on each side."; }),
            group((g) => { walk(g); return "Repeat from the two new points…"; }),
            group((g) => { walk(g); return "…and the sixth point lands exactly: six radii fit around the circle."; }),
            group((g) => {
              const A = xy(G("A"));
              const ang = (p: El) => Math.atan2(xy(p)[1] - A[1], xy(p)[0] - A[0]);
              const sorted = ring.slice().sort((p, q) => ang(p) - ang(q));
              sorted.forEach((p, i) => mkSegment(p, sorted[(i + 1) % sorted.length], g).setAttribute({ strokeColor: pal.accent, strokeWidth: 3 }));
              return "Join them: a regular hexagon whose side equals the radius.";
            }),
          );
        }

        // ---- measurement for tasks ----
        const measure = (): Stats => {
          alive();
          const pts = pointObjs();
          const P = pts.map((o) => xy(o.el));
          const cons = objs.filter((o) => o.kind !== "given");
          const A = byName.A ? xy(byName.A) : P[0];
          const B = byName.B ? xy(byName.B) : P[1];
          const C = byName.C ? xy(byName.C) : undefined;
          const d = (p: [number, number], q: [number, number]) => Math.hypot(p[0] - q[0], p[1] - q[1]);
          let equilateral = 0;
          for (let i = 0; i < P.length && !equilateral; i++)
            for (let j = i + 1; j < P.length && !equilateral; j++)
              for (let k = j + 1; k < P.length; k++) {
                const [a, bb2, c] = [d(P[i], P[j]), d(P[j], P[k]), d(P[k], P[i])];
                if (a > 0.3 && Math.abs(a - bb2) < 1e-6 * a && Math.abs(a - c) < 1e-6 * a) {
                  equilateral = 1;
                  break;
                }
              }
          const M: [number, number] = [(A[0] + B[0]) / 2, (A[1] + B[1]) / 2];
          const midpoint = pts.some((o) => o.kind === "point" && d(xy(o.el), M) < 1e-6) ? 1 : 0;
          const lineObjs = cons.filter((o) => o.kind === "line" && o.el.point1 && o.el.point2);
          const dirOf = (o: Obj) => {
            const p = xy(o.el.point1!);
            const q = xy(o.el.point2!);
            const L = d(p, q) || 1;
            return { p, u: [(q[0] - p[0]) / L, (q[1] - p[1]) / L] as [number, number] };
          };
          const onLine = (x: [number, number], p: [number, number], u: [number, number]) => Math.abs((x[0] - p[0]) * u[1] - (x[1] - p[1]) * u[0]) < 1e-6;
          const AB = d(A, B) || 1;
          const ab: [number, number] = [(B[0] - A[0]) / AB, (B[1] - A[1]) / AB];
          const perpBisector = lineObjs.some((o) => {
            const { p, u } = dirOf(o);
            return onLine(M, p, u) && Math.abs(u[0] * ab[0] + u[1] * ab[1]) < 1e-6;
          })
            ? 1
            : 0;
          let angleBisector = 0;
          if (C) {
            const AC = d(A, C) || 1;
            const ac = [(C[0] - A[0]) / AC, (C[1] - A[1]) / AC];
            angleBisector = lineObjs.some((o) => {
              const { p, u } = dirOf(o);
              const along = u[0] * (ab[0] + ac[0]) + u[1] * (ab[1] + ac[1]);
              return onLine(A, p, u) && Math.abs(u[0] * (ab[0] - ac[0]) + u[1] * (ab[1] - ac[1])) < 1e-6 && Math.abs(along) > 1e-6;
            })
              ? 1
              : 0;
          }
          const R = d(A, B);
          const onRing: [number, number][] = [];
          for (const p of P) if (Math.abs(d(p, A) - R) < 1e-6 * Math.max(1, R) && !onRing.some((q) => d(p, q) < 1e-6)) onRing.push(p);
          const count = (k: Kind) => cons.filter((o) => o.kind === k).length;
          const summary = `${pts.length} points, ${cons.filter((o) => o.kind === "line").length} lines or segments, ${cons.filter((o) => o.kind === "circle").length} circles.`;
          return {
            equilateral,
            midpoint,
            perpBisector,
            angleBisector,
            hexagon: onRing.length,
            points: cons.filter((o) => o.kind === "point").length,
            lines: count("line"),
            circles: count("circle"),
            summary,
          };
        };
        let raf = 0;
        const refresh = () => {
          if (raf) return;
          raf = requestAnimationFrame(() => {
            raf = 0;
            if (!cancelled) setStats(measure());
          });
        };
        b.on("update", refresh);

        // ---- tool interaction ----
        const restyle = (e: El, selected: boolean) => {
          const o = objs.find((x) => x.el === e);
          if (o) e.setAttribute(style(o.kind, pal, selected));
        };
        const clearPicks = () => {
          picks.forEach((p) => restyle(p, false));
          picks = [];
        };
        const hits = (evt: Event) => {
          const under = b.getAllObjectsUnderMouse(evt) as El[];
          const mine = objs.filter((o) => under.includes(o.el));
          return {
            point: mine.find((o) => o.kind === "given" || o.kind === "point")?.el,
            curve: mine.find((o) => o.kind === "line" || o.kind === "circle")?.el,
          };
        };
        b.on("down", (evt: Event) => {
          if (currentTool === "move") return;
          const [x0, y0] = b.getUsrCoordsOfMouse(evt);
          const [x, y] = [Math.round(x0 * 10) / 10, Math.round(y0 * 10) / 10];
          const h = hits(evt);
          if (currentTool === "intersect") {
            if (!h.curve || picks.includes(h.curve)) return;
            picks.push(h.curve);
            restyle(h.curve, true);
            if (picks.length === 2) {
              const g: El[] = [];
              const made = mkIntersect(picks[0], picks[1], g);
              clearPicks();
              history.push(g);
              announce(made.length ? `Marked ${made.map((m) => m.name).join(" and ")}.` : "Those two do not cross.");
              refresh();
            }
            return;
          }
          if (currentTool === "point") {
            if (h.point) return;
            const g: El[] = [];
            const p = h.curve ? mkGlider(x, y, h.curve, g) : mkPoint(x, y, g);
            history.push(g);
            announce(`Point ${p.name}.`);
            refresh();
            return;
          }
          // two-point tools
          const g: El[] = [];
          const p = h.point ?? mkPoint(x, y, g);
          if (picks.includes(p)) return;
          if (g.length) history.push(g);
          picks.push(p);
          restyle(p, true);
          if (picks.length < 2) return;
          const [P1, P2] = picks;
          const g2: El[] = [];
          if (currentTool === "segment") mkSegment(P1, P2, g2);
          if (currentTool === "line") mkLine(P1, P2, g2);
          if (currentTool === "circle") mkCircle(P1, P2, g2);
          if (currentTool === "midpoint") mkMidpoint(P1, P2, g2);
          if (currentTool === "perpBisector") mkPerpBisector(P1, P2, g2);
          history.push(g2);
          clearPicks();
          announce(`${TOOL_LABEL[currentTool]} from ${P1.name} and ${P2.name}.`);
          refresh();
        });

        const removeGroup = (g: El[]) => {
          for (const e of [...g].reverse()) if (b.objects[e.id]) b.removeObject(e);
        };
        api.current = {
          setTool: (t) => {
            currentTool = t;
            clearPicks();
          },
          undo: () => {
            clearPicks();
            const g = history.pop();
            if (g) removeGroup(g);
            alive();
            refresh();
          },
          clear: () => {
            clearPicks();
            while (history.length) removeGroup(history.pop()!);
            alive();
            for (const k of Object.keys(st)) delete st[k];
            used.clear();
            for (const n of Object.keys(givenPts)) used.add(n);
            refresh();
          },
          runStep: (i) => (steps[i] ? steps[i]() : null),
          steps: steps.length,
        };

        // ---- theme + size ----
        const recolor = () => {
          pal = palette();
          for (const o of objs) {
            o.el.setAttribute(style(o.kind, pal));
            o.el.label?.setAttribute({ strokeColor: pal.ink });
          }
          b.update();
        };
        mo = new MutationObserver(recolor);
        mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme", "class"] });
        let lastW = el.clientWidth;
        const outer = el.parentElement ?? el;
        ro = new ResizeObserver(() => {
          const w = outer.clientWidth;
          if (!w || Math.abs(w - lastW) < 1) return;
          lastW = w;
          b.resizeContainer(w, boxHeight, false, true);
          b.setBoundingBox(bb, true);
        });
        ro.observe(outer);
        refresh();
      })
      .catch(() => setFailed(true));

    return () => {
      cancelled = true;
      ro?.disconnect();
      mo?.disconnect();
      api.current = null;
      if (board && lib) lib.JSXGraph.freeBoard(board);
      el.replaceChildren();
    };
    // tool is read once at init; later changes go through api.setTool
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [givenKey, viewKey, preset, height]);

  const pickTool = (t: Tool) => {
    setTool(t);
    api.current?.setTool(t);
    announce(TOOL_HINT[t]);
  };
  const next = () => {
    const msg = api.current?.runStep(step);
    if (msg) {
      setStep(step + 1);
      setCaption(msg);
      announce(msg);
    }
  };
  const all = () => {
    let i = step;
    let msg: string | null = null;
    while (api.current && i < api.current.steps) msg = api.current.runStep(i++) ?? msg;
    setStep(i);
    if (msg) setCaption(msg);
  };
  const reset = () => {
    api.current?.clear();
    setStep(0);
    setCaption("");
    announce("Cleared. Only the given points are left.");
  };
  const total = preset ? PRESET_STEPS[preset] : 0;

  return (
    <Frame
      title={title ?? (preset ? PRESET_TITLE[preset] : "Compass & straightedge")}
      desc={`Construction board. Tool: ${TOOL_LABEL[tool]}. ${stats?.summary ?? ""}`}
      controls={
        <>
          {preset && (
            <div className="flex flex-wrap items-center gap-2">
              <Button onClick={next}>{step === 0 ? "▶ Start" : "Next step →"}</Button>
              <Button onClick={all}>Show all</Button>
              <span className="font-mono text-xs text-muted">
                step {Math.min(step, total || step)}
                {total ? ` / ${total}` : ""}
              </span>
            </div>
          )}
          <div className="flex flex-wrap gap-2" role="group" aria-label="Tools">
            {tools.map((t) => (
              <Button key={t} pressed={tool === t} onClick={() => pickTool(t)}>{TOOL_LABEL[t]}</Button>
            ))}
            <Button onClick={() => api.current?.undo()}>↶ Undo</Button>
            <Button onClick={reset}>Clear</Button>
          </div>
          <p className="w-full text-sm text-muted" aria-live="polite">{caption || TOOL_HINT[tool]}</p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {failed ? (
        <p className="text-sm text-bad">The construction board could not load.</p>
      ) : (
        <div
          ref={wrap}
          className="w-full overflow-hidden rounded-xl border border-line"
          style={{
            backgroundColor: "var(--bg)",
            backgroundImage: "linear-gradient(var(--grid) 1px, transparent 1px), linear-gradient(90deg, var(--grid) 1px, transparent 1px)",
            backgroundSize: "28px 28px",
          }}
        >
          <div id={boxId} ref={box} className="relative w-full touch-none" style={{ height }} />
        </div>
      )}
    </Frame>
  );
}

export const demo: GeometryBoardProps = { preset: "equilateral" };
