"use client";
// @visual ssr
// @height 520
import { useState } from "react";
import { Button, Frame } from "../shared";
import { functionKind, relationProps, type Arrow } from "@/lib/math/discrete";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

type On = "function" | "injective" | "surjective" | "bijective" | "reflexive" | "symmetric" | "transitive" | "antisymmetric" | "equivalence" | "arrows";

export type ArrowDiagramProps = {
  /** "function": arrows from a set X to a set Y; "relation": arrows inside one set */
  mode?: "function" | "relation";
  /** labels of X (or of the one set in relation mode) */
  domain?: string[];
  /** labels of Y (function mode) */
  codomain?: string[];
  /** starting arrows as [from, to] index pairs */
  arrows?: Arrow[];
  /** allow adding / removing arrows */
  editable?: boolean;
  title?: string;
  /** on: a property name → 1 when it holds (e.g. "bijective", "equivalence"); "arrows" = number of arrows */
  task?: TaskSpec & { on?: On };
};

const has = (a: Arrow[], x: number, y: number) => a.some(([p, q]) => p === x && q === y);
const CLS = ["var(--link-1)", "var(--link-2)", "var(--link-3)", "var(--link-4)", "var(--accent)", "var(--muted)"];

function head(x1: number, y1: number, x2: number, y2: number, s = 9) {
  const a = Math.atan2(y2 - y1, x2 - x1);
  const r = (v: number) => v.toFixed(2);
  const p = (d: number) => `${r(x2 - s * Math.cos(a + d))},${r(y2 - s * Math.sin(a + d))}`;
  return `M${r(x2)},${r(y2)} L${p(0.45)} L${p(-0.45)} Z`;
}

/**
 * Arrow diagrams for relations and functions. Function mode: tap an element of X, then one of Y,
 * to add or remove an arrow; badges say whether the arrows form a function (every x has exactly
 * one arrow), and whether it is injective (no y hit twice), surjective (every y hit) or bijective —
 * each ✗ names the culprit. Relation mode: arrows inside one set (tap an element twice for a
 * loop); badges test reflexive, symmetric, antisymmetric and transitive (a missing shortcut is
 * drawn dashed), and an equivalence relation colours its classes. Props: mode, domain, codomain,
 * arrows, editable, task { on: property name | "arrows" }. Links: "domain" (1), "codomain" (2), "arrow" (5).
 */
export function ArrowDiagram({ mode = "function", domain = ["1", "2", "3"], codomain = ["a", "b", "c"], arrows: a0 = [], editable = true, title, task }: ArrowDiagramProps) {
  const [arrows, setArrows] = useState<Arrow[]>(a0);
  const [from, setFrom] = useState<number | null>(null);
  const announce = useAnnounce();
  const lX = useLink("domain");
  const lY = useLink("codomain");
  const lA = useLink("arrow");
  const nx = domain.length;
  const ny = mode === "function" ? codomain.length : nx;
  const fk = functionKind(nx, ny, arrows);
  const rp = relationProps(nx, arrows);
  const nameX = (i: number) => domain[i];
  const nameY = (j: number) => (mode === "function" ? codomain[j] : domain[j]);

  const props: Record<Exclude<On, "arrows">, boolean> = {
    function: fk.isFunction, injective: fk.injective, surjective: fk.surjective, bijective: fk.bijective,
    reflexive: rp.reflexive, symmetric: rp.symmetric, transitive: rp.transitive, antisymmetric: rp.antisymmetric, equivalence: rp.equivalence,
  };
  const value = task?.on === "arrows" || !task?.on ? arrows.length : props[task.on] ? 1 : 0;
  const done = useTask(task, value);

  const toggle = (x: number, y: number) => {
    const on = !has(arrows, x, y);
    setArrows(on ? [...arrows, [x, y]] : arrows.filter(([p, q]) => !(p === x && q === y)));
    announce(`${on ? "Added" : "Removed"} arrow ${nameX(x)} → ${nameY(y)}.`);
  };
  const tapX = (i: number) => {
    if (!editable) return;
    if (mode === "relation" && from !== null) {
      toggle(from, i);
      setFrom(null);
      return;
    }
    setFrom(from === i ? null : i);
    announce(`Arrow from ${nameX(i)}: now choose where it goes.`);
  };
  const tapY = (j: number) => {
    if (!editable || from === null) return;
    toggle(from, j);
    setFrom(null);
  };

  // reasons for ✗
  const why: Record<string, string> = {};
  if (mode === "function") {
    const none = fk.out.findIndex((c) => c === 0);
    const many = fk.out.findIndex((c) => c > 1);
    why.function = many >= 0 ? `${nameX(many)} has ${fk.out[many]} arrows` : none >= 0 ? `${nameX(none)} has no arrow` : "";
    const twice = fk.inn.findIndex((c) => c > 1);
    const never = fk.inn.findIndex((c) => c === 0);
    why.injective = !fk.isFunction ? "not a function" : twice >= 0 ? `${nameY(twice)} is hit twice` : "";
    why.surjective = !fk.isFunction ? "not a function" : never >= 0 ? `${nameY(never)} is never hit` : "";
    why.bijective = !fk.isFunction ? "not a function" : !fk.injective ? "not injective" : !fk.surjective ? "not surjective" : "";
  } else {
    const noLoop = domain.findIndex((_, i) => !has(arrows, i, i));
    why.reflexive = noLoop >= 0 ? `no loop at ${nameX(noLoop)}` : "";
    const asym = arrows.find(([p, q]) => !has(arrows, q, p));
    why.symmetric = asym ? `${nameX(asym[0])}→${nameX(asym[1])} but not back` : "";
    const both = arrows.find(([p, q]) => p !== q && has(arrows, q, p));
    why.antisymmetric = both ? `${nameX(both[0])}⇄${nameX(both[1])}` : "";
    why.transitive = rp.missing ? `needs ${nameX(rp.missing[0])}→${nameX(rp.missing[1])}` : "";
    why.equivalence = !rp.reflexive ? "not reflexive" : !rp.symmetric ? "not symmetric" : !rp.transitive ? "not transitive" : "";
  }
  const badges = (mode === "function" ? ["function", "injective", "surjective", "bijective"] : ["reflexive", "symmetric", "transitive", "antisymmetric", "equivalence"]) as Exclude<On, "arrows">[];

  const W = 400;
  let svg: React.ReactNode;
  if (mode === "function") {
    const H = Math.max(nx, ny) * 52 + 50;
    const py = (i: number, n: number) => 40 + ((i + 0.5) * (H - 60)) / n;
    const X = 90;
    const Y = 310;
    svg = (
      <svg viewBox={`0 0 ${W} ${H}`} className="mx-auto w-full max-w-md" role="group" aria-label="Arrow diagram from X to Y">
        <ellipse cx={X} cy={H / 2 + 10} rx={58} ry={(H - 40) / 2} fill="none" stroke="var(--link-1)" strokeWidth={lX.on ? 4 : 2} {...lX.props} />
        <ellipse cx={Y} cy={H / 2 + 10} rx={58} ry={(H - 40) / 2} fill="none" stroke="var(--link-2)" strokeWidth={lY.on ? 4 : 2} {...lY.props} />
        <text x={X} y={20} textAnchor="middle" fontSize={15} fontWeight={700} fill="var(--link-1)">X</text>
        <text x={Y} y={20} textAnchor="middle" fontSize={15} fontWeight={700} fill="var(--link-2)">Y</text>
        <g {...lA.props}>
          {arrows.map(([i, j], k) => {
            const x1 = X + 16, y1 = py(i, nx), x2 = Y - 18, y2 = py(j, ny);
            const bad = fk.out[i] > 1;
            const col = bad ? "var(--bad)" : "var(--accent)";
            return (
              <g key={k}>
                <line x1={x1} y1={y1} x2={x2} y2={y2} stroke={col} strokeWidth={lA.on ? 4 : 2.5} />
                <path d={head(x1, y1, x2, y2)} fill={col} />
              </g>
            );
          })}
        </g>
        {domain.map((d, i) => (
          <Node key={d + i} x={X} y={py(i, nx)} label={d} sel={from === i} color="var(--link-1)" warn={mode === "function" && fk.out[i] !== 1} onTap={() => tapX(i)} aria={`Element ${d} of X${from === i ? ", selected" : ""}`} editable={editable} />
        ))}
        {codomain.map((d, j) => (
          <Node key={d + j} x={Y} y={py(j, ny)} label={d} sel={false} color="var(--link-2)" warn={fk.inn[j] !== 1} onTap={() => tapY(j)} aria={`Element ${d} of Y${from !== null ? `: draw arrow from ${nameX(from)}` : ""}`} editable={editable && from !== null} />
        ))}
      </svg>
    );
  } else {
    const H = 340;
    const cx = W / 2, cy = H / 2, R = 105;
    const pos = (i: number) => {
      const t = -Math.PI / 2 + (2 * Math.PI * i) / nx;
      return [Math.round(100 * (cx + R * Math.cos(t))) / 100, Math.round(100 * (cy + R * Math.sin(t))) / 100];
    };
    const classOf = (i: number) => rp.classes.findIndex((c) => c.includes(i));
    const curve = (i: number, j: number, dashed = false, key: string | number = 0) => {
      const [x1, y1] = pos(i);
      const [x2, y2] = pos(j);
      const col = dashed ? "var(--muted)" : "var(--accent)";
      if (i === j) {
        const ox = (x1 - cx) / R, oy = (y1 - cy) / R;
        const lx = x1 + ox * 30, ly = y1 + oy * 30;
        return <circle key={key} cx={+lx.toFixed(2)} cy={+ly.toFixed(2)} r={14} fill="none" stroke={col} strokeWidth={lA.on ? 4 : 2.5} />;
      }
      const dx = x2 - x1, dy = y2 - y1, L = Math.hypot(dx, dy);
      const ux = dx / L, uy = dy / L;
      const sx = x1 + ux * 18, sy = y1 + uy * 18, ex = x2 - ux * 18, ey = y2 - uy * 18;
      const bend = has(arrows, j, i) || dashed ? 22 : 0;
      const mx = (sx + ex) / 2 - uy * bend, my = (sy + ey) / 2 + ux * bend;
      return (
        <g key={key}>
          <path d={`M${sx.toFixed(2)},${sy.toFixed(2)} Q${mx.toFixed(2)},${my.toFixed(2)} ${ex.toFixed(2)},${ey.toFixed(2)}`} fill="none" stroke={col} strokeWidth={lA.on ? 4 : 2.5} strokeDasharray={dashed ? "5 4" : undefined} />
          <path d={head(mx, my, ex, ey)} fill={col} />
        </g>
      );
    };
    svg = (
      <svg viewBox={`0 0 ${W} ${H}`} className="mx-auto w-full max-w-md" role="group" aria-label="Relation on one set">
        <circle cx={cx} cy={cy} r={R + 52} fill="none" stroke="var(--link-1)" strokeWidth={lX.on ? 4 : 1.5} strokeOpacity={0.6} {...lX.props} />
        <g {...lA.props}>
          {arrows.map(([i, j], k) => curve(i, j, false, k))}
          {rp.missing && !rp.transitive && curve(rp.missing[0], rp.missing[1], true, "miss")}
        </g>
        {domain.map((d, i) => {
          const [x, y] = pos(i);
          return (
            <Node key={d + i} x={x} y={y} label={d} sel={from === i} color={rp.equivalence ? CLS[classOf(i) % CLS.length] : "var(--link-1)"} warn={false} onTap={() => tapX(i)} aria={`Element ${d}${from === i ? ", selected: choose the arrow's end" : ""}`} editable={editable} />
          );
        })}
      </svg>
    );
  }

  const dTitle = title ?? (mode === "function" ? "Is it a function?" : "Properties of a relation");
  return (
    <Frame
      title={dTitle}
      desc={`${arrows.length} arrows: ${arrows.map(([i, j]) => `${nameX(i)}→${nameY(j)}`).join(", ") || "none"}. ${badges.map((b) => `${b}: ${props[b] ? "yes" : "no"}`).join(", ")}.${mode === "relation" && rp.equivalence ? ` Classes: ${rp.classes.map((c) => `{${c.map(nameX).join(", ")}}`).join(" ")}.` : ""}`}
      controls={
        editable && (
          <>
            <span className="text-sm text-muted">{from === null ? (mode === "function" ? "Tap an element of X to start an arrow." : "Tap a start element, then its end (tap the same one twice for a loop).") : `From ${nameX(from)}: tap where it goes.`}</span>
            <Button onClick={() => { setArrows([]); setFrom(null); }}>clear arrows</Button>
            <Button onClick={() => { setArrows(a0); setFrom(null); }}>↺ reset</Button>
          </>
        )
      }
    >
      <TaskBanner task={task} done={done} />
      <ul className="mb-2 flex flex-wrap justify-center gap-1.5" aria-label="Properties">
        {badges.map((b) => (
          <li key={b} className={`rounded-full border px-2.5 py-0.5 text-xs ${props[b] ? "border-ok text-ok" : "border-line text-muted"}`}>
            {props[b] ? "✓" : "✗"} {b}
            {!props[b] && why[b] && <span className="ml-1 opacity-80">({why[b]})</span>}
          </li>
        ))}
      </ul>
      {svg}
      {mode === "relation" && rp.equivalence && (
        <p className="text-center text-sm">
          classes: <span className="font-mono">{rp.classes.map((c) => `{${c.map(nameX).join(", ")}}`).join("  ")}</span>
        </p>
      )}
    </Frame>
  );
}

function Node({ x, y, label, sel, color, warn, onTap, aria, editable }: { x: number; y: number; label: string; sel: boolean; color: string; warn: boolean; onTap: () => void; aria: string; editable: boolean }) {
  return (
    <g
      role="button"
      tabIndex={editable ? 0 : -1}
      aria-label={aria}
      aria-disabled={!editable}
      onClick={onTap}
      onKeyDown={(e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          onTap();
        }
      }}
      className={`${editable ? "cursor-pointer" : ""} outline-none [&:focus-visible>circle]:stroke-[var(--ink)]`}
    >
      <circle cx={x} cy={y} r={16} fill={sel ? "var(--accent)" : "var(--surface)"} stroke={warn ? "var(--bad)" : color} strokeWidth={sel ? 3 : 2.5} />
      <text x={x} y={y + 5} textAnchor="middle" fontSize={14} fill={sel ? "var(--surface)" : "var(--ink)"} className="font-mono">
        {label}
      </text>
    </g>
  );
}

export const demo: ArrowDiagramProps = { mode: "function", arrows: [[0, 0], [1, 0], [2, 1]] };
