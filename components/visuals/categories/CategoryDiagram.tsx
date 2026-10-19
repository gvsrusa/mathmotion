"use client";
// @visual view
// @height 620
import { useMemo, useState } from "react";
import { Frame, Button } from "../shared";
import { ArrowDefs, Choice } from "../numbertheory2/svgkit";
import {
  arrow,
  cyclicCategory,
  functorProblems,
  homSet,
  idName,
  LIST_COMPONENTS,
  LIST_MAPS,
  naturalitySquare,
  pathComposite,
  squareCategory,
  triangleCategory,
  type Category,
} from "@/lib/math/categories";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type CategoryDiagramProps = {
  /** "compose" = click arrows to compose paths; "functor" = build F from a triangle into a square; "natural" = a naturality square for list functions. */
  mode?: "compose" | "functor" | "natural";
  /** compose mode: "square" (commutative), "square-x" (two different diagonals), "triangle", "monoid" (a group as one object). */
  preset?: "square" | "square-x" | "triangle" | "monoid";
  /** Draw identity loops. */
  identities?: boolean;
  /** compose task: the arrow the path should compose to (e.g. "d"). */
  goal?: string;
  /** natural mode: starting component ("reverse", "take2", "twice", "sort", "dedupe") and map ("inc", "dbl", "neg", "mod3"). */
  eta?: string;
  f?: string;
  title?: string;
  /**
   * on: "goal" 1 when the clicked path (≥ 2 arrows) composes to `goal` | "length" path length |
   * "functor" number of distinct objects hit by a valid functor (0 if invalid) | "broken" 1 if the naturality
   * square fails | "natural" 1 if the chosen component commutes for every map and list.
   */
  task?: TaskSpec & { on?: "goal" | "length" | "functor" | "broken" | "natural" };
};

type Pos = Record<string, [number, number]>;
type Bend = Record<string, number>;
const LAYOUT: Record<string, { pos: Pos; bend: Bend; loop?: Record<string, number> }> = {
  square: { pos: { A: [80, 60], B: [320, 60], C: [80, 260], D: [320, 260] }, bend: { d: 0 } },
  "square-x": { pos: { A: [80, 60], B: [320, 60], C: [80, 260], D: [320, 260] }, bend: { d: -40, e: 40 } },
  triangle: { pos: { X: [70, 250], Y: [200, 60], Z: [330, 250] }, bend: {} },
  monoid: { pos: { "•": [200, 170] }, bend: {}, loop: { r1: -90, r2: 90 } },
};
const COLS = ["var(--link-1)", "var(--link-2)", "var(--link-3)", "var(--link-4)", "var(--accent)", "var(--ink)", "var(--muted)"];
const OBJ_R = 22;

function arrowPath(p: [number, number], q: [number, number], bend: number) {
  const [x1, y1] = p;
  const [x2, y2] = q;
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.hypot(dx, dy) || 1;
  const nx = -dy / len;
  const ny = dx / len;
  const cx = (x1 + x2) / 2 + nx * bend;
  const cy = (y1 + y2) / 2 + ny * bend;
  // shorten both ends to the object circles
  const s = (ax: number, ay: number, bx: number, by: number) => {
    const l = Math.hypot(bx - ax, by - ay) || 1;
    return [ax + ((bx - ax) / l) * (OBJ_R + 4), ay + ((by - ay) / l) * (OBJ_R + 4)];
  };
  const [sx, sy] = s(x1, y1, cx, cy);
  const [ex, ey] = s(x2, y2, cx, cy);
  return { d: `M${sx},${sy} Q${cx},${cy} ${ex},${ey}`, lx: (sx + 2 * cx + ex) / 4 + nx * 14, ly: (sy + 2 * cy + ey) / 4 + ny * 14 };
}
function loopPath(p: [number, number], angleDeg: number, size = 46) {
  const a = (angleDeg * Math.PI) / 180;
  const [x, y] = p;
  const sp = 0.45;
  const p1 = [x + Math.cos(a - sp) * OBJ_R, y + Math.sin(a - sp) * OBJ_R];
  const p2 = [x + Math.cos(a + sp) * (OBJ_R + 3), y + Math.sin(a + sp) * (OBJ_R + 3)];
  const c1 = [x + Math.cos(a - 0.6) * (OBJ_R + size), y + Math.sin(a - 0.6) * (OBJ_R + size)];
  const c2 = [x + Math.cos(a + 0.6) * (OBJ_R + size), y + Math.sin(a + 0.6) * (OBJ_R + size)];
  return { d: `M${p1[0]},${p1[1]} C${c1[0]},${c1[1]} ${c2[0]},${c2[1]} ${p2[0]},${p2[1]}`, lx: x + Math.cos(a) * (OBJ_R + size * 0.85), ly: y + Math.sin(a) * (OBJ_R + size * 0.85) + 5 };
}

const label = (n: string) => (n.startsWith("id_") ? `id${n.slice(3)}` : n);

/** One diagram of a finite category: objects as circles, arrows as clickable curves. */
function Diagram({
  C,
  layout,
  identities,
  highlight,
  onArrow,
  dy = 0,
  scale = 1,
  idPrefix,
  ringOf,
}: {
  C: Category;
  layout: (typeof LAYOUT)[string];
  identities: boolean;
  highlight: Record<string, string>;
  onArrow?: (name: string) => void;
  dy?: number;
  scale?: number;
  idPrefix: string;
  ringOf?: Record<string, string[]>;
}) {
  const P = (o: string): [number, number] => [layout.pos[o][0] * scale + (1 - scale) * 200, layout.pos[o][1] * scale + dy];
  return (
    <g>
      <ArrowDefs id={idPrefix} colors={COLS} />
      {C.arrows.map((a) => {
        const isId = a.name === idName(a.src);
        if (isId && !identities) return null;
        const col = highlight[a.name];
        const ci = col ? COLS.indexOf(col) : 6;
        let geo;
        if (a.src === a.tgt) {
          const ang = isId ? (layout.loop ? 180 : layout.pos[a.src][1] < 160 ? -90 : 90) : (layout.loop?.[a.name] ?? 90);
          geo = loopPath(P(a.src), ang, isId ? 34 : 54);
        } else geo = arrowPath(P(a.src), P(a.tgt), layout.bend[a.name] ?? 0);
        const stroke = col ?? "var(--muted)";
        const interactive = !!onArrow;
        return (
          <g
            key={a.name}
            {...(interactive
              ? {
                  role: "button",
                  tabIndex: 0,
                  "aria-label": `arrow ${label(a.name)} from ${a.src} to ${a.tgt}`,
                  onClick: () => onArrow!(a.name),
                  onKeyDown: (e: React.KeyboardEvent) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      onArrow!(a.name);
                    }
                  },
                  className: "cursor-pointer outline-none [&:focus-visible>path]:stroke-[5]",
                }
              : {})}
          >
            <path d={geo.d} fill="none" stroke="transparent" strokeWidth={16} />
            <path d={geo.d} fill="none" stroke={stroke} strokeWidth={col ? 3.5 : 2} markerEnd={`url(#${idPrefix}-${ci < 0 ? 6 : ci})`} strokeDasharray={isId ? "4 4" : undefined} />
            <text x={geo.lx} y={geo.ly} textAnchor="middle" fontSize={16} fill={col ?? "var(--ink)"} className="font-mono" fontStyle="italic">
              {label(a.name)}
            </text>
          </g>
        );
      })}
      {C.objects.map((o) => {
        const [x, y] = P(o);
        const rings = ringOf?.[o] ?? [];
        return (
          <g key={o} aria-hidden>
            {rings.map((c, i) => (
              <circle key={i} cx={x} cy={y} r={OBJ_R + 4 + i * 5} fill="none" stroke={c} strokeWidth={3} />
            ))}
            <circle cx={x} cy={y} r={OBJ_R} fill="var(--surface-2)" stroke="var(--ink)" strokeWidth={2} />
            <text x={x} y={y + 6} textAnchor="middle" fontSize={18} fill="var(--ink)" className="font-mono">
              {o}
            </text>
          </g>
        );
      })}
    </g>
  );
}

/**
 * Objects and arrows. Compose: click arrows one after another to travel a path; its composite is
 * looked up (g∘f means "f, then g"). In the square, both routes A → D can be compared: a commutative
 * square gives the same arrow. Identity loops do nothing when composed. "monoid" shows a group as
 * a one-object category. Functor: choose where F sends X, Y, Z and u, v, w; the checker tests
 * F(v∘u) = F(v)∘F(u). Natural: a naturality square for list functions — η then map f vs map f then η.
 * Links: "path" (slot 5, the clicked path), "compose" (slot 1, composite readout), "id" (slot 4, identities),
 * "eta" (slot 2, η arrows in the naturality square), "fmap" (slot 1, map f arrows).
 */
export function CategoryDiagram({ mode = "compose", preset = "square", identities = false, goal, eta: eta0 = "reverse", f: f0 = "inc", title, task }: CategoryDiagramProps) {
  const [pre, setPre] = useState(preset);
  const [ids, setIds] = useState(identities);
  const [path, setPath] = useState<string[]>([]);
  const announce = useAnnounce();
  const Lpath = useLink("path");
  const Lcomp = useLink("compose");
  const Lid = useLink("id");
  const Leta = useLink("eta");
  const Lmap = useLink("fmap");
  const C = useMemo(
    () => (pre === "square" ? squareCategory(true) : pre === "square-x" ? squareCategory(false) : pre === "triangle" ? triangleCategory() : cyclicCategory(3)),
    [pre],
  );
  const comp = pathComposite(C, path);

  // functor state
  const [commD, setCommD] = useState(false);
  const Cf = useMemo(() => triangleCategory(), []);
  const Df = useMemo(() => squareCategory(commD), [commD]);
  const [Fo, setFo] = useState<Record<string, string>>({ X: "A", Y: "B", Z: "D" });
  const [Fa, setFa] = useState<Record<string, string>>({ u: "f", v: "g", w: "e" });
  const arrOpts = (a: string) => {
    const A = arrow(Cf, a);
    return homSet(Df, Fo[A.src], Fo[A.tgt]);
  };
  const FaFixed = Object.fromEntries(["u", "v", "w"].map((a) => [a, arrOpts(a).includes(Fa[a]) ? Fa[a] : (arrOpts(a)[0] ?? "")]));
  const problems = mode === "functor" ? functorProblems(Cf, Df, { obj: Fo, arr: FaFixed }) : [];

  // natural state
  const LISTS = [
    [3, 1, 2, 1],
    [2, 5, 5, 0],
    [4, -1, 7],
  ];
  const [eta, setEta] = useState(eta0);
  const [fm, setFm] = useState(f0);
  const [li, setLi] = useState(0);
  const sq = naturalitySquare(eta, fm, LISTS[li]);
  const allNatural = Object.keys(LIST_MAPS).every((f) => LISTS.every((xs) => naturalitySquare(eta, f, xs).commutes));

  const value =
    task?.on === "length"
      ? path.length
      : task?.on === "functor"
        ? problems.length
          ? 0
          : new Set(Object.values(Fo)).size
        : task?.on === "broken"
          ? sq.commutes
            ? 0
            : 1
          : task?.on === "natural"
            ? allNatural
              ? 1
              : 0
            : comp !== null && path.length >= 2 && comp === goal
              ? 1
              : 0;
  const done = useTask(task, value);

  const click = (name: string) => {
    const A = arrow(C, name);
    const last = path.length ? arrow(C, path[path.length - 1]) : null;
    const np = last && last.tgt === A.src ? [...path, name] : [name];
    setPath(np);
    const c = pathComposite(C, np);
    announce(np.length > 1 ? `Path ${np.map(label).join(" then ")} composes to ${c ? label(c) : "nothing"}.` : `Start at ${A.src}: ${label(name)} goes to ${A.tgt}.`);
  };

  const compose = () => {
    const hl: Record<string, string> = {};
    path.forEach((p) => (hl[p] = "var(--accent)"));
    if (comp && path.length > 1) hl[comp] = hl[comp] ?? "var(--link-1)";
    if (ids && Lid.on) C.objects.forEach((o) => (hl[idName(o)] = "var(--link-4)"));
    const routes =
      pre === "square" || pre === "square-x"
        ? { top: pathComposite(C, ["f", "g"]), bottom: pathComposite(C, ["h", "k"]) }
        : null;
    const formula = path.length > 1 ? [...path].reverse().map(label).join(" ∘ ") : null;
    return (
      <>
        <svg viewBox="0 0 400 330" className="mx-auto w-full max-w-md select-none" role="group" aria-label="Category diagram: click arrows to compose">
          <g {...Lpath.props} strokeWidth={Lpath.on ? 2 : 1}>
            <Diagram C={C} layout={LAYOUT[pre]} identities={ids} highlight={hl} onArrow={click} idPrefix="cd" />
          </g>
        </svg>
        <div className="mt-2 font-mono text-sm" aria-live="polite">
          {path.length === 0 ? (
            <p className="text-muted">Click an arrow to start a path; click arrows that start where you are to continue.</p>
          ) : (
            <p>
              path: <span className="text-accent">{path.map(label).join(" → then ")}</span>
              {formula && (
                <span {...Lcomp.props} style={{ color: "var(--link-1)", fontWeight: Lcomp.on ? 700 : 400 }}>
                  {" "}
                  = {formula} = {comp ? label(comp) : "?"}
                </span>
              )}
              <span className="text-muted">
                {" "}
                · {arrow(C, path[0]).src} → {arrow(C, path[path.length - 1]).tgt}
              </span>
            </p>
          )}
          {routes && (
            <p className={routes.top === routes.bottom ? "text-ok" : "text-bad"}>
              g ∘ f = {routes.top} and k ∘ h = {routes.bottom}: {routes.top === routes.bottom ? "the square commutes ✓" : "the square does not commute ✗"}
            </p>
          )}
          {pre === "monoid" && <p className="text-muted">One object, arrows = rotations by 0°, 120°, 240°. Composing adds angles: a group is a one-object category.</p>}
        </div>
      </>
    );
  };

  const functor = () => {
    const Xc: Record<string, string> = { X: "var(--link-1)", Y: "var(--link-2)", Z: "var(--link-3)" };
    const Ac: Record<string, string> = { u: "var(--link-1)", v: "var(--link-2)", w: "var(--link-4)" };
    const rings: Record<string, string[]> = {};
    Object.entries(Fo).forEach(([o, t]) => (rings[t] = [...(rings[t] ?? []), Xc[o]]));
    const hl: Record<string, string> = {};
    Object.entries(FaFixed).forEach(([a, t]) => t && (hl[t] = Ac[a]));
    return (
      <>
        <svg viewBox="0 0 400 560" className="mx-auto w-full max-w-md select-none" role="img" aria-label="Functor from a triangle category to a square category">
          <text x={10} y={22} fontSize={15} fill="var(--muted)" className="font-mono">
            category C
          </text>
          <Diagram C={Cf} layout={LAYOUT.triangle} identities={false} highlight={Ac} scale={0.7} dy={-10} idPrefix="fc" ringOf={{ X: [Xc.X], Y: [Xc.Y], Z: [Xc.Z] }} />
          <line x1={20} x2={380} y1={200} y2={200} stroke="var(--line)" />
          <text x={200} y={224} fontSize={16} textAnchor="middle" fill="var(--ink)" className="font-mono">
            ↓ F
          </text>
          <text x={10} y={250} fontSize={15} fill="var(--muted)" className="font-mono">
            category D
          </text>
          <Diagram C={Df} layout={LAYOUT["square-x"]} identities={false} highlight={hl} dy={250} idPrefix="fd" ringOf={rings} />
        </svg>
        <div className="mt-2 font-mono text-sm" aria-live="polite">
          {problems.length ? (
            <p className="text-bad">✗ not a functor: {problems.slice(0, 2).join("; ")}</p>
          ) : (
            <p className="text-ok">✓ F is a functor: F(v∘u) = F(v)∘F(u) and identities go to identities.</p>
          )}
        </div>
      </>
    );
  };

  const natural = () => {
    const show = (xs: number[]) => `[${xs.join(",").replace(/-/g, "−")}]`;
    const box = (x: number, y: number, w: number, h: number, lines: { t: string; c: string }[], cap: string) => (
      <g>
        <rect x={x} y={y} width={w} height={h} rx={8} fill="var(--surface-2)" stroke="var(--line)" />
        <text x={x + 8} y={y + 16} fontSize={14} fill="var(--muted)" className="font-mono">
          {cap}
        </text>
        {lines.map((l, i) => (
          // shrink long lists so they stay inside the box (monospace ≈ 0.6 em per character)
          <text key={i} x={x + w / 2} y={y + 37 + i * 20} textAnchor="middle" fontSize={Math.min(15, (w - 12) / (l.t.length * 0.6))} fill={l.c} className="font-mono">
            {l.t}
          </text>
        ))}
      </g>
    );
    return (
      <>
        <svg viewBox="0 0 400 310" className="mx-auto w-full max-w-md select-none" role="img" aria-label="Naturality square">
          <ArrowDefs id="nat" colors={["var(--link-1)", "var(--link-2)"]} />
          {box(4, 10, 150, 50, [{ t: show(LISTS[li]), c: "var(--ink)" }], "List X")}
          {box(206, 10, 190, 50, [{ t: show(sq.mapped), c: "var(--ink)" }], "List Y (map f)")}
          {box(4, 222, 150, 50, [{ t: show(sq.eta), c: "var(--ink)" }], "List X (η)")}
          {box(206, 222, 190, 78, [
            { t: show(sq.down), c: "var(--link-2)" },
            { t: show(sq.right), c: "var(--link-1)" },
          ], "→↓ green · ↓→ blue")}
          <g {...Lmap.props}>
            <line x1={158} x2={200} y1={35} y2={35} stroke="var(--link-1)" strokeWidth={Lmap.on ? 4 : 2.5} markerEnd="url(#nat-0)" />
            <line x1={158} x2={200} y1={247} y2={247} stroke="var(--link-1)" strokeWidth={Lmap.on ? 4 : 2.5} markerEnd="url(#nat-0)" />
            <text x={190} y={80} textAnchor="middle" fontSize={14} fill="var(--link-1)" className="font-mono">
              map f: {LIST_MAPS[fm].label}
            </text>
          </g>
          <g {...Leta.props}>
            <line x1={79} x2={79} y1={64} y2={216} stroke="var(--link-2)" strokeWidth={Leta.on ? 4 : 2.5} markerEnd="url(#nat-1)" />
            <line x1={301} x2={301} y1={64} y2={216} stroke="var(--link-2)" strokeWidth={Leta.on ? 4 : 2.5} markerEnd="url(#nat-1)" />
            <text x={190} y={196} textAnchor="middle" fontSize={14} fill="var(--link-2)" className="font-mono">
              η = {LIST_COMPONENTS[eta].label}
            </text>
          </g>
          <text x={190} y={150} textAnchor="middle" fontSize={40} fill={sq.commutes ? "var(--ok)" : "var(--bad)"}>
            {sq.commutes ? "✓" : "✗"}
          </text>
        </svg>
        <p className="mt-2 font-mono text-sm" aria-live="polite">
          {sq.commutes ? <span className="text-ok">Both routes agree.</span> : <span className="text-bad">The routes disagree: this square does not commute.</span>}{" "}
          <span className="text-muted">
            {allNatural ? `“${LIST_COMPONENTS[eta].label}” commutes for every f tried: it looks natural.` : `“${LIST_COMPONENTS[eta].label}” fails for some f: not natural.`}
          </span>
        </p>
      </>
    );
  };

  const controls =
    mode === "compose" ? (
      <>
        <Choice
          label="category"
          value={pre}
          options={[
            { id: "square", label: "square" },
            { id: "square-x", label: "two diagonals" },
            { id: "triangle", label: "triangle" },
            { id: "monoid", label: "one object" },
          ]}
          onChange={(v) => {
            setPre(v);
            setPath([]);
          }}
        />
        <span {...Lid.props}>
          <Button pressed={ids} onClick={() => setIds((v) => !v)}>
            identity loops
          </Button>
        </span>
        <Button onClick={() => setPath([])}>Clear path</Button>
      </>
    ) : mode === "functor" ? (
      <>
        {["X", "Y", "Z"].map((o) => (
          <Choice
            key={o}
            label={`F(${o})`}
            value={Fo[o]}
            options={["A", "B", "C", "D"].map((t) => ({ id: t, label: t }))}
            onChange={(t) => {
              setFo((s) => ({ ...s, [o]: t }));
              announce(`F sends ${o} to ${t}.`);
            }}
          />
        ))}
        {["u", "v", "w"].map((a) => {
          const opts = arrOpts(a);
          // a single possible arrow is shown as text, not as a button that can do nothing
          return opts.length === 1 ? (
            <span key={a} className="font-mono text-sm">
              <span className="text-muted">F({a}) =</span> {label(opts[0])} <span className="text-muted">(only arrow)</span>
            </span>
          ) : opts.length ? (
            <Choice key={a} label={`F(${a})`} value={FaFixed[a]} options={opts.map((t) => ({ id: t, label: label(t) }))} onChange={(t) => setFa((s) => ({ ...s, [a]: t }))} />
          ) : (
            <span key={a} className="font-mono text-sm text-bad">
              F({a}): no arrow {Fo[arrow(Cf, a).src]} → {Fo[arrow(Cf, a).tgt]}
            </span>
          );
        })}
        <Button pressed={commD} onClick={() => setCommD((v) => !v)}>
          D commutes (d = e)
        </Button>
      </>
    ) : (
      <>
        <Choice label="η" value={eta} options={Object.entries(LIST_COMPONENTS).map(([id, c]) => ({ id, label: c.label }))} onChange={setEta} />
        <Choice label="f" value={fm} options={Object.entries(LIST_MAPS).map(([id, c]) => ({ id, label: c.label }))} onChange={setFm} />
        <Choice label="list" value={li} options={LISTS.map((l, i) => ({ id: i, label: `[${l.join(",").replace(/-/g, "−")}]` }))} onChange={setLi} />
      </>
    );

  return (
    <Frame
      title={title ?? (mode === "compose" ? "Objects and arrows" : mode === "functor" ? "A functor F: C → D" : "A naturality square")}
      desc={
        mode === "compose"
          ? `Path ${path.map(label).join(", ") || "empty"}${comp && path.length > 1 ? `, composite ${label(comp)}` : ""}.`
          : mode === "functor"
            ? problems.length
              ? `Not a functor: ${problems[0]}`
              : "F is a functor."
            : `η = ${eta}, f = ${fm}: ${sq.commutes ? "commutes" : "does not commute"}.`
      }
      controls={controls}
    >
      <TaskBanner task={task} done={done} />
      {mode === "compose" ? compose() : mode === "functor" ? functor() : natural()}
    </Frame>
  );
}

export const demo: CategoryDiagramProps = { mode: "compose", preset: "square", goal: "d" };
