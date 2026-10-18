"use client";
// @visual ssr
// @height 560
import { useId, useMemo, useRef, useState } from "react";
import { Button, Frame } from "../shared";
import { TokenPad, parseOr } from "./kit";
import { parseProp, regionName, regionsOf, show } from "@/lib/math/discrete";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type VennDiagramProps = {
  /** 2 or 3 sets */
  sets?: 2 | 3;
  /** display names for A, B, C (e.g. ["Cats", "Dogs"]) — the letters stay A, B, C in formulas */
  names?: string[];
  /** "shade": tap regions to shade them; "build": type a set expression and its region lights up */
  mode?: "shade" | "build";
  /** starting expression in build mode, e.g. "A ∩ B" */
  expr?: string;
  /** target expression: its regions are hatched; matching them solves "match" */
  goal?: string;
  /** how many elements sit in each region, indexed by region code (bit 0 = in A, bit 1 = in B, bit 2 = in C; 0 = outside) */
  counts?: number[];
  title?: string;
  /** on: "match" = 1 when your regions equal the goal's, "regions" = number of shaded regions, "size" = elements in the shaded part (needs counts) */
  task?: TaskSpec & { on?: "match" | "regions" | "size" };
};

const LET = ["A", "B", "C"];
const GEO = {
  2: { w: 400, h: 240, c: [[150, 125], [250, 125]], r: 82, lab: { 0: [30, 32], 1: [112, 125], 2: [288, 125], 3: [200, 125] } as Record<number, number[]> },
  3: {
    w: 400, h: 280, c: [[163, 108], [237, 108], [200, 172]], r: 76,
    lab: { 0: [30, 32], 1: [128, 88], 2: [272, 88], 3: [200, 80], 4: [200, 222], 5: [156, 160], 6: [244, 160], 7: [200, 130] } as Record<number, number[]>,
  },
};
const NAMED = ["A ∪ B", "A ∩ B", "A \\ B", "B \\ A", "Aᶜ", "Bᶜ", "(A ∪ B)ᶜ", "(A ∩ B)ᶜ", "(A \\ B) ∪ (B \\ A)", "A ∩ B ∩ C", "A ∪ B ∪ C", "(A ∪ B) ∩ C", "A ∪ (B ∩ C)", "A ∩ (B ∪ C)"];

/**
 * Venn diagrams for 2 or 3 sets. In "shade" mode tap regions (or use the region buttons) to shade
 * them; in "build" mode type an expression with ∪ ∩ \ ᶜ and its region lights up at once. A `goal`
 * expression is hatched so the learner can match it; `counts` puts numbers of elements in the
 * regions, so the size of any shaded set (inclusion–exclusion) can be read off. When the shading
 * equals a common expression, its name is shown. Props: sets, names, mode, expr, goal, counts,
 * task { on: "match" | "regions" | "size" }. Links: "A" (1), "B" (2), "C" (3), "shade" (5).
 */
export function VennDiagram({ sets = 2, names, mode = "shade", expr = "A ∩ B", goal, counts, title = "Venn diagram", task }: VennDiagramProps) {
  const k = sets === 3 ? 3 : 2;
  const G = GEO[k];
  const letters = LET.slice(0, k);
  const uid = useId().replace(/:/g, "");
  const svgRef = useRef<SVGSVGElement>(null);
  const [shaded, setShaded] = useState<number[]>([]);
  const [src, setSrc] = useState(expr);
  const announce = useAnnounce();
  const links = [useLink("A"), useLink("B"), useLink("C")];
  const lShade = useLink("shade");

  const parsed = useMemo(() => (mode === "build" ? parseOr(src) : null), [mode, src]);
  const okLetters = (s: string) => [...s.matchAll(/[A-Za-z]/g)].every((m) => letters.includes(m[0]));
  const regions = mode === "build" ? (parsed && okLetters(src) ? regionsOf(parsed, letters) : []) : [...shaded].sort((a, b) => a - b);
  const goalR = goal ? regionsOf(parseProp(goal), letters) : null;
  const match = !!goalR && goalR.length === regions.length && goalR.every((m, i) => regions[i] === m);
  const size = counts ? regions.reduce((s, m) => s + (counts[m] ?? 0), 0) : NaN;
  const regionKey = regions.join(",");
  const named = NAMED.filter((e) => okLetters(e)).find((e) => regionsOf(parseProp(e), letters).join(",") === regionKey);
  const value = task?.on === "regions" ? regions.length : task?.on === "size" ? size : match ? 1 : 0;
  const done = useTask(task, value);

  const label = (i: number) => (names?.[i] ? `${names[i]} (${letters[i]})` : letters[i]);
  const toggle = (m: number) => {
    if (mode !== "shade") return;
    const on = !shaded.includes(m);
    const next = on ? [...shaded, m] : shaded.filter((x) => x !== m);
    setShaded(next);
    announce(`${on ? "Shaded" : "Unshaded"} the region ${regionName(m, names?.slice(0, k).length === k ? names.slice(0, k) : letters)}. ${next.length} region${next.length === 1 ? "" : "s"} shaded.`);
  };
  const codeAt = (x: number, y: number) => G.c.reduce((m, [cx, cy], i) => ((x - cx) ** 2 + (y - cy) ** 2 <= G.r ** 2 ? m | (1 << i) : m), 0);
  const onClick = (e: React.MouseEvent<SVGSVGElement>) => {
    const svg = svgRef.current;
    const ctm = svg?.getScreenCTM();
    if (!svg || !ctm) return;
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(ctm.inverse());
    if (p.x < 10 || p.y < 10 || p.x > G.w - 10 || p.y > G.h - 10) return;
    toggle(codeAt(p.x, p.y));
  };

  const regionShape = (m: number, fill: string, op = 1) => {
    let node: React.ReactNode = <rect x={10} y={10} width={G.w - 20} height={G.h - 20} fill={fill} fillOpacity={op} mask={`url(#${uid}-x${m})`} />;
    letters.forEach((_, i) => {
      if ((m >> i) & 1) node = <g clipPath={`url(#${uid}-c${i})`}>{node}</g>;
    });
    return <g key={`${fill}-${m}`}>{node}</g>;
  };
  const all = Array.from({ length: 2 ** k }, (_, m) => m);

  return (
    <Frame
      title={title}
      desc={`${k} sets ${letters.map((_, i) => label(i)).join(", ")}. ${regions.length ? `Shaded: ${regions.map((m) => regionName(m, letters)).join("; ")}.` : "Nothing shaded."}${named ? ` That is ${named}.` : ""}${goal ? (match ? " Matches the goal." : " Not the goal yet.") : ""}${counts ? ` ${size} elements shaded.` : ""}`}
      controls={
        mode === "build" ? (
          <TokenPad src={src} setSrc={setSrc} tokens={[...letters, "∪", "∩", "\\", "ᶜ", "(", ")"]} label="Set expression" />
        ) : (
          <>
            <div className="flex flex-wrap gap-1.5" role="group" aria-label="Regions">
              {all.map((m) => (
                <Button key={m} pressed={shaded.includes(m)} onClick={() => toggle(m)}>
                  {regionName(m, names?.slice(0, k).length === k ? names.slice(0, k) : letters)}
                </Button>
              ))}
            </div>
            <Button onClick={() => setShaded([])}>clear</Button>
          </>
        )
      }
    >
      <TaskBanner task={task} done={done} />
      <p className="mb-1 min-h-7 text-center font-mono text-lg" {...lShade.props}>
        {mode === "build" ? (
          parsed && okLetters(src) ? show(parsed, "set") : <span className="text-muted">{src || "…"}</span>
        ) : named ? (
          <>
            shaded = <span className="text-accent">{named}</span>
          </>
        ) : (
          <span className="text-sm text-muted">{regions.length ? `${regions.length} region${regions.length > 1 ? "s" : ""} shaded` : "tap a region"}</span>
        )}
        {counts && <span className="ml-3 text-base">|·| = <span className="font-bold text-accent">{size}</span></span>}
      </p>
      <svg ref={svgRef} viewBox={`0 0 ${G.w} ${G.h}`} className={`mx-auto w-full max-w-lg ${mode === "shade" ? "cursor-pointer" : ""}`} onClick={onClick} role="img" aria-label="Venn diagram (use the region buttons to shade)">
        <defs>
          {G.c.map(([cx, cy], i) => (
            <clipPath key={i} id={`${uid}-c${i}`}>
              <circle cx={cx} cy={cy} r={G.r} />
            </clipPath>
          ))}
          {all.map((m) => (
            <mask key={m} id={`${uid}-x${m}`}>
              <rect x={0} y={0} width={G.w} height={G.h} fill="white" />
              {G.c.map(([cx, cy], i) => (!((m >> i) & 1) ? <circle key={i} cx={cx} cy={cy} r={G.r} fill="black" /> : null))}
            </mask>
          ))}
          <pattern id={`${uid}-h`} width={8} height={8} patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <line x1={0} y1={0} x2={0} y2={8} stroke="var(--ink)" strokeWidth={2} strokeOpacity={0.55} />
          </pattern>
        </defs>
        <rect x={10} y={10} width={G.w - 20} height={G.h - 20} rx={8} fill="none" stroke="var(--line)" strokeWidth={2} />
        <text x={G.w - 18} y={30} textAnchor="end" fontSize={14} fill="var(--muted)">U</text>
        {regions.map((m) => regionShape(m, "var(--accent)", lShade.on ? 0.85 : 0.55))}
        {goalR?.map((m) => regionShape(m, `url(#${uid}-h)`))}
        {G.c.map(([cx, cy], i) => (
          <circle key={i} cx={cx} cy={cy} r={G.r} fill="none" stroke={`var(--link-${i + 1})`} strokeWidth={links[i].on ? 5 : 2.5} {...links[i].props} />
        ))}
        {letters.map((l, i) => {
          const [cx, cy] = G.c[i];
          const dx = k === 2 ? (i === 0 ? -1 : 1) : i === 2 ? 0 : i === 0 ? -0.8 : 0.8;
          const dy = k === 2 ? -0.82 : i === 2 ? 1 : -0.8;
          return (
            <text key={l} x={cx + dx * G.r * 0.92} y={cy + dy * G.r * 0.92 + (dy > 0 ? 16 : -4)} textAnchor="middle" fontSize={15} fontWeight={700} fill={`var(--link-${i + 1})`}>
              {names?.[i] ?? l}
            </text>
          );
        })}
        {counts &&
          all.map((m) => (
            <text key={m} x={G.lab[m][0]} y={G.lab[m][1] + 5} textAnchor="middle" fontSize={15} className="font-mono" fill="var(--ink)">
              {counts[m] ?? 0}
            </text>
          ))}
      </svg>
      {goal && (
        <p className={`mt-1 text-center text-sm ${match ? "text-ok" : "text-muted"}`}>
          {match ? "✓ Your region is exactly the hatched goal." : mode === "build" ? "Write an expression for the hatched region." : "Shade exactly the hatched region."}
        </p>
      )}
    </Frame>
  );
}

export const demo: VennDiagramProps = { sets: 3, mode: "build", expr: "A ∩ (B ∪ C)" };
