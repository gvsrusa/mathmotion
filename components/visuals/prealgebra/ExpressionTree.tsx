"use client";
// @visual ssr
// @height 460
import { useMemo, useRef, useState } from "react";
import { motion } from "motion/react";
import { Button, Frame, PlayButton, useRaf } from "../shared";
import { allSteps, evalExpr, leftToRight, nextStep, numStr, opSymbol, parseExpr, type ExprNode, type Op } from "@/lib/math/prealgebra";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce, useReducedMotion } from "@/components/ui/Providers";

export type ExpressionTreeProps = {
  /** Starting expression: numbers, + − × ÷ (or * /), ^ and parentheses. */
  expr?: string;
  /** Show a text box so the learner can type their own expression. */
  editable?: boolean;
  /** Show the "left-to-right" wrong answer next to the right one. */
  compare?: boolean;
  title?: string;
  /** on "steps": number of evaluation steps taken; "result": value of the (typed) expression. */
  task?: TaskSpec & { on: "steps" | "result" };
  /** With an editable "result" task: the typed expression only counts if it keeps the starting
   *  numbers and operations in the same order (only brackets may be added or removed). */
  bracketsOnly?: boolean;
};

/** Numbers and operators of an expression, brackets and spaces removed (for `bracketsOnly`). */
const skeleton = (s: string) => s.replace(/×|·|\*/g, "×").replace(/÷|\//g, "÷").replace(/−|-/g, "−").replace(/[\s()]/g, "");

type Lay = { path: string; node: ExprNode; x: number; y: number; parent?: string };

const groupOf = (op: Op) => (op === "^" ? "pow" : op === "*" || op === "/" ? "muldiv" : "addsub");
const SLOT = { paren: 1, pow: 2, muldiv: 3, addsub: 4 } as const;

function layout(root: ExprNode) {
  const out: Lay[] = [];
  let leaf = 0;
  let depth = 0;
  const walk = (n: ExprNode, path: string, d: number, parent?: string): number => {
    depth = Math.max(depth, d);
    if (n.kind === "num") {
      const x = leaf++;
      out.push({ path, node: n, x, y: d, parent });
      return x;
    }
    const lx = walk(n.left, path + "L", d + 1, path);
    const rx = walk(n.right, path + "R", d + 1, path);
    const x = (lx + rx) / 2;
    out.push({ path, node: n, x, y: d, parent });
    return x;
  };
  walk(root, "", 0);
  return { nodes: out, leaves: leaf, depth };
}

/**
 * Order of operations as a tree. The expression is parsed into a tree whose branches show what
 * must be known first; each Step collapses the next ready node (parentheses → powers → × ÷ → + −,
 * ties left to right) and the value climbs up into its parent. The text above highlights the
 * piece being worked on. Props: expr, editable (type your own), compare (show the wrong
 * left-to-right answer), task { on: "steps" | "result" }.
 * Links: "paren" (1, blue), "pow" (2, green), "muldiv" (3, yellow), "addsub" (4, pink), "result" (5, accent).
 */
export function ExpressionTree({ expr = "2 + 3 × (4 − 1)^2", editable = false, compare = false, title = "Expression tree", task, bracketsOnly = false }: ExpressionTreeProps) {
  const [src, setSrc] = useState(expr);
  const [k, setK] = useState(0);
  const [playing, setPlaying] = useState(false);
  const acc = useRef(0);
  const announce = useAnnounce();
  const reduced = useReducedMotion();
  const parsed = useMemo(() => {
    try {
      return { tree: parseExpr(src), err: null };
    } catch (e) {
      return { tree: null, err: (e as Error).message };
    }
  }, [src]);
  const tree = parsed.tree;
  const steps = useMemo(() => (tree ? allSteps(tree) : []), [tree]);
  // the path collapsed at each step (same paths in the original tree)
  const paths = useMemo(() => steps.slice(0, -1).map((s) => nextStep(s)!), [steps]);
  const total = paths.length;
  const step = Math.min(k, total);
  const cur = steps[step];
  const next = cur ? nextStep(cur) : null;
  const value = tree ? evalExpr(tree) : NaN;
  const sameSkeleton = !bracketsOnly || skeleton(src) === skeleton(expr);
  const done = useTask(task, task?.on === "steps" ? step : sameSkeleton ? value : NaN);
  const L = { paren: useLink("paren"), pow: useLink("pow"), muldiv: useLink("muldiv"), addsub: useLink("addsub"), result: useLink("result") };

  const go = (n: number) => {
    const s = Math.max(0, Math.min(total, n));
    setK(s);
    if (s === step) return;
    const p = s > step ? paths[s - 1] : null;
    const after = steps[s];
    announce(
      s === total
        ? `Done: the value is ${numStr(value)}.`
        : p !== null
          ? `Step ${s}: now ${textOf(after)}.`
          : `Back to step ${s}: ${textOf(after)}.`,
    );
  };
  useRaf(playing, (dt) => {
    acc.current += dt;
    if (acc.current > 1.1) {
      acc.current = 0;
      if (step >= total) setPlaying(false);
      else go(step + 1);
    }
  });

  if (!tree || !cur)
    return (
      <Frame title={title} desc="The expression could not be read." controls={editable && <ExprInput src={src} setSrc={(s) => { setSrc(s); setK(0); }} />}>
        <p className="text-sm text-bad">Could not read “{src}”: {parsed.err}. Use numbers, + − × ÷ ^ and brackets.</p>
      </Frame>
    );

  const { nodes, leaves, depth } = layout(tree);
  const collapsed = new Set(paths.slice(0, step));
  // a node is hidden when some ancestor has collapsed
  const hidden = (p: string) => [...collapsed].some((c) => p.length > c.length && p.startsWith(c));
  const W = Math.max(320, leaves * 64);
  const H = 70 + depth * 70;
  const X = (x: number) => (leaves === 1 ? W / 2 : 36 + (x / (leaves - 1)) * (W - 72));
  const Y = (y: number) => 34 + y * 70;
  const byPath = new Map(nodes.map((n) => [n.path, n]));
  const valOf = (p: string) => numStr(evalExpr(byPath.get(p)!.node));
  const spring = reduced ? { duration: 0 } : { type: "spring" as const, stiffness: 260, damping: 26 };

  return (
    <Frame
      title={title}
      desc={`Expression ${textOf(cur)}. Step ${step} of ${total}.${step === total ? ` Value ${numStr(value)}.` : ""}`}
      controls={
        <>
          <Button onClick={() => go(step - 1)}>◀ Back</Button>
          <Button onClick={() => go(step + 1)}>Step ▶</Button>
          <PlayButton playing={playing} onToggle={() => { if (step >= total) go(0); setPlaying((p) => !p); }} />
          <Button onClick={() => { setPlaying(false); go(0); }}>Reset</Button>
          <span className="font-mono text-sm text-muted">
            step {step}/{total}
          </span>
          {editable && <ExprInput src={src} setSrc={(s) => { setSrc(s); setK(0); setPlaying(false); }} />}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {!sameSkeleton && (
        <p className="mb-1 text-center text-sm text-bad">Only add brackets: keep the numbers and signs of {expr} in the same order.</p>
      )}
      <p className="mb-2 min-h-8 text-center font-mono text-lg sm:text-2xl" aria-live="off">
        <Rendered n={cur} path="" hi={next} />
        {step === total && (
          <span className="ml-2 text-muted" {...L.result.props}>
            ← the value
          </span>
        )}
      </p>
      {compare && !/[()^]/.test(src) && (
        <p className="mb-2 text-center text-sm">
          <span className="text-ok">Right order: {numStr(value)}</span>
          <span className="mx-3 text-muted">vs.</span>
          <span className="text-bad">plain left-to-right: {numStr(leftToRight(src))}</span>
        </p>
      )}
      <div className="overflow-x-auto">
        <svg viewBox={`0 0 ${W} ${H}`} className="mx-auto w-full" style={{ maxWidth: W, minWidth: Math.min(W, 300) }} role="img" aria-label={`Tree of ${textOf(tree)}`}>
          {nodes.map((n) =>
            n.parent !== undefined && !hidden(n.path) && !collapsed.has(n.parent) ? (
              <line key={`e${n.path}`} x1={X(byPath.get(n.parent)!.x)} y1={Y(byPath.get(n.parent)!.y)} x2={X(n.x)} y2={Y(n.y)} stroke="var(--line)" strokeWidth={2} />
            ) : null,
          )}
          {nodes.map((n) => {
            const gone = hidden(n.path);
            const isCollapsed = collapsed.has(n.path);
            const parent = n.parent !== undefined ? byPath.get(n.parent)! : n;
            const pos = gone ? { x: X(parent.x), y: Y(parent.y) } : { x: X(n.x), y: Y(n.y) };
            // hidden children fly into the parent that swallowed them
            const owner = gone ? [...collapsed].filter((c) => n.path.startsWith(c)).sort((a, b) => a.length - b.length)[0] : null;
            const target = owner !== null ? byPath.get(owner)! : null;
            const at = target ? { x: X(target.x), y: Y(target.y) } : pos;
            const isOp = n.node.kind === "op" && !isCollapsed;
            const group = n.node.kind === "op" ? groupOf(n.node.op) : null;
            const slot = group ? SLOT[group] : 0;
            const ready = next === n.path;
            const isRoot = n.path === "" && step === total;
            const link = isRoot ? L.result : group ? L[group] : null;
            const parenLink = n.node.paren && n.node.kind === "op" && !isCollapsed;
            const color = isRoot ? "var(--accent)" : isOp ? `var(--link-${slot})` : isCollapsed ? "var(--ink)" : "var(--ink)";
            return (
              <motion.g key={n.path} initial={false} animate={{ x: at.x, y: at.y, opacity: gone ? 0 : 1 }} transition={spring} {...(link?.props ?? {})}>
                {parenLink && (
                  <circle r={27} fill="none" stroke="var(--link-1)" strokeWidth={L.paren.on ? 4 : 2} strokeDasharray="5 4" {...L.paren.props} />
                )}
                <circle
                  r={isOp ? 20 : 19}
                  fill={ready ? "var(--accent)" : "var(--surface)"}
                  fillOpacity={ready ? 0.22 : 1}
                  stroke={ready ? "var(--accent)" : color}
                  strokeWidth={ready || link?.on ? 4 : isCollapsed ? 2.5 : 2}
                />
                <text textAnchor="middle" dy="0.36em" fontSize={isOp ? 20 : valOf(n.path).length > 4 ? 12 : 16} fill={color} className="font-mono font-bold">
                  {n.node.kind === "op" && !isCollapsed ? opSymbol(n.node.op) : isCollapsed || n.node.kind === "op" ? valOf(n.path) : numStr(n.node.value)}
                </text>
              </motion.g>
            );
          })}
        </svg>
      </div>
      <p className="mt-1 text-center text-xs text-muted">
        <span style={{ color: "var(--link-1)" }}>( ) brackets</span> · <span style={{ color: "var(--link-2)" }}>^ powers</span> ·{" "}
        <span style={{ color: "var(--link-3)" }}>× ÷</span> · <span style={{ color: "var(--link-4)" }}>+ −</span> · orange = next
      </p>
    </Frame>
  );
}

function textOf(n: ExprNode): string {
  const inner = n.kind === "num" ? numStr(n.value) : `${textOf(n.left)} ${opSymbol(n.op)} ${textOf(n.right)}`;
  return n.paren && n.kind === "op" ? `(${inner})` : inner;
}

function Rendered({ n, path, hi }: { n: ExprNode; path: string; hi: string | null }): React.ReactNode {
  const body =
    n.kind === "num" ? (
      <span>{n.value < 0 ? `(${numStr(n.value)})` : numStr(n.value)}</span>
    ) : (
      <>
        <Rendered n={n.left} path={path + "L"} hi={hi} />
        <span style={{ color: `var(--link-${SLOT[groupOf(n.op)]})` }}> {opSymbol(n.op)} </span>
        <Rendered n={n.right} path={path + "R"} hi={hi} />
      </>
    );
  const wrapped = n.paren && n.kind === "op" ? (
    <>
      <span style={{ color: "var(--link-1)" }}>(</span>
      {body}
      <span style={{ color: "var(--link-1)" }}>)</span>
    </>
  ) : (
    body
  );
  return hi === path ? <span className="rounded-md bg-accent/25 px-1 outline outline-2 outline-accent">{wrapped}</span> : wrapped;
}

function ExprInput({ src, setSrc }: { src: string; setSrc: (s: string) => void }) {
  return (
    <label className="flex min-w-0 flex-1 basis-56 items-center gap-2 text-sm">
      <span className="shrink-0">Your expression</span>
      <input
        value={src}
        onChange={(e) => setSrc(e.target.value)}
        spellCheck={false}
        className="min-w-0 flex-1 rounded-lg border border-line bg-surface px-2 py-1 font-mono"
      />
    </label>
  );
}

export const demo: ExpressionTreeProps = { expr: "2 + 3 × (4 − 1)^2", editable: true, compare: true };
