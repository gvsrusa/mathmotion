"use client";
// @visual view
// @height 560
import { useMemo, useState } from "react";
import { Frame, Slider, Button, fmt } from "../shared";
import { Choice } from "../numbertheory2/svgkit";
import { padicDigits, padicDist, splitDepth, valuation } from "@/lib/math/frontiers";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";

export type PadicTreeProps = {
  /** Prime at start: 2, 3, 5 or 7 (default 3). */
  p?: number;
  /** Offer the prime picker (default true). */
  pickP?: boolean;
  /** Integers a and b whose paths are traced (defaults 1 and 10). */
  a?: number;
  b?: number;
  title?: string;
  /** on: "dist" |a − b|_p (default) | "v" v_p(a − b) (capped at the drawn depth) | "a" | "b" | "p". */
  task?: TaskSpec & { on?: "dist" | "v" | "a" | "b" | "p" };
};

const DEPTH: Record<number, number> = { 2: 8, 3: 5, 5: 3, 7: 3 };
const W = 640;
const H = 330;
const TOP = 26;
const LEFT = 96; // room for the mod pᵏ labels

type Node = { k: number; r: number; x: number; len: number; L: number };

/**
 * The p-adic integers ℤ_p as an infinite p-ary tree. Level k sorts integers by their remainder mod pᵏ:
 * each node splits into p children by the next base-p digit (read from the right). Two integers are
 * p-adically close when their paths share a long trunk — |a − b|_p = p^(−v), where v = v_p(a − b) is
 * the depth at which the paths split. Leaves drawn with gaps form Cantor-like dust: ℤ_p is compact and
 * totally disconnected. Pick p, move a and b, or press "b = a + pᵏ" to push b ever closer to a.
 * Links: "a" (slot 1, path/digits of a), "b" (slot 2, path/digits of b), "split" (slot 5, the split node /
 * the distance), "p" (slot 3, the prime).
 */
export function PadicTree({ p: p0 = 3, pickP = true, a: a0 = 1, b: b0 = 10, title, task }: PadicTreeProps) {
  const [p, setP] = useState([2, 3, 5, 7].includes(p0) ? p0 : 3);
  const [a, setA] = useState(a0);
  const [b, setB] = useState(b0);
  const [kPow, setKPow] = useState(0);
  const announce = useAnnounce();
  const La = useLink("a");
  const Lb = useLink("b");
  const Ls = useLink("split");
  const Lp = useLink("p");
  const depth = DEPTH[p];
  const lam = p === 2 ? 0.62 : p === 3 ? 0.5 : 0.32;

  const levels = useMemo(() => {
    const out: Node[][] = [[{ k: 0, r: 0, x: LEFT + (W - LEFT - 12) / 2, len: W - LEFT - 12, L: LEFT }]];
    for (let k = 1; k <= depth; k++) {
      const row: Node[] = [];
      const pk = Math.pow(p, k - 1);
      for (const n of out[k - 1]) {
        const len = n.len * lam;
        for (let d = 0; d < p; d++) {
          const L = n.L + (d * (n.len - len)) / (p - 1);
          row.push({ k, r: n.r + d * pk, x: L + len / 2, len, L });
        }
      }
      out.push(row);
    }
    return out;
  }, [p, depth, lam]);
  const y = (k: number) => TOP + (k * (H - TOP - 30)) / depth;
  const index = useMemo(() => levels.map((row) => new Map(row.map((n) => [n.r, n]))), [levels]);
  const find = (k: number, r: number) => index[k].get(r)!;
  const path = (n: number) => {
    const d = padicDigits(n, p, depth);
    let r = 0;
    const nodes = [levels[0][0]];
    for (let k = 1; k <= depth; k++) {
      r += d[k - 1] * Math.pow(p, k - 1);
      nodes.push(find(k, r));
    }
    return nodes;
  };
  const pa = path(a);
  const pb = path(b);
  const v = valuation(a - b, p);
  const sd = splitDepth(a, b, p, depth);
  const dist = padicDist(a, b, p);

  const setPrime = (q: number) => {
    setP(q);
    setKPow(0);
    announce(`p = ${q}. Distance between ${a} and ${b} is ${fmt(padicDist(a, b, q), 4)}.`);
  };
  const closer = () => {
    const k = kPow + 1 > depth ? 1 : kPow + 1;
    const nb = a + Math.pow(p, k);
    setKPow(k);
    setB(nb);
    announce(`b = a + ${p}^${k} = ${nb}. Distance ${fmt(padicDist(a, nb, p), 5)}.`);
  };

  const value = task?.on === "v" ? Math.min(v, depth) : task?.on === "a" ? a : task?.on === "b" ? b : task?.on === "p" ? p : dist;
  const done = useTask(task, value);
  const digits = (n: number) => padicDigits(n, p, Math.min(depth, 6)).slice().reverse().join(p > 9 ? "," : "");
  const line = (ns: Node[], col: string, on: boolean, off = 0) =>
    ns.slice(1).map((n, i) => (
      <line key={i} x1={ns[i].x + off} y1={y(i)} x2={n.x + off} y2={y(i + 1)} stroke={col} strokeWidth={on ? 5 : 3} strokeLinecap="round" />
    ));

  return (
    <Frame
      title={title ?? "The p-adic tree"}
      desc={`p = ${p}. a = ${a} has last digits ${digits(a)}; b = ${b} has ${digits(b)}. Their paths split at depth ${v === Infinity ? "never" : v}, so the p-adic distance is ${fmt(dist, 5)}.`}
      controls={
        <>
          {pickP && <Choice label="prime p" value={p} options={[2, 3, 5, 7].map((q) => ({ id: q, label: String(q) }))} onChange={setPrime} />}
          <Slider label="a" value={a} min={-20} max={100} onChange={(x) => (setA(x), setKPow(0))} color="var(--link-1)" />
          <Slider label="b" value={b} min={-20} max={400} onChange={(x) => (setB(x), setKPow(0))} color="var(--link-2)" />
          <Button onClick={closer}>
            b = a + {p}
            <sup>{kPow + 1 > depth ? 1 : kPow + 1}</sup>
          </Button>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={`A ${p}-ary tree ${depth} levels deep with the paths of ${a} and ${b}.`}>
        {levels.slice(1).map((row, k) =>
          row.map((n) => {
            const parent = find(k, n.r % Math.pow(p, k));
            return <line key={`${k}-${n.r}`} x1={parent.x} y1={y(k)} x2={n.x} y2={y(k + 1)} stroke="var(--line)" strokeWidth={depth - k > 3 ? 1.5 : 1} />;
          }),
        )}
        {levels[depth].map((n) => (
          <rect key={n.r} x={n.L} y={y(depth) + 6} width={Math.max(1, n.len)} height={6} fill="var(--muted)" opacity={0.6} />
        ))}
        <g {...Lb.props}>{line(pb, "var(--link-2)", Lb.on, 2)}</g>
        <g {...La.props}>{line(pa, "var(--link-1)", La.on, -2)}</g>
        <g {...Ls.props}>
          <circle cx={pa[sd].x} cy={y(sd)} r={Ls.on ? 11 : 8} fill="var(--accent)" />
          <text x={pa[sd].x + (pa[sd].x > W * 0.65 ? -14 : 14)} y={y(sd) + (sd === 0 ? 20 : 4)} textAnchor={pa[sd].x > W * 0.65 ? "end" : "start"} fontSize={22} fill="var(--accent)" fontWeight={700}>
            {sd >= depth ? (v === Infinity ? "same point" : `split below depth ${depth}`) : `split at depth ${sd}`}
          </text>
        </g>
        <text x={LEFT + (W - LEFT - 12) / 2 + 12} y={20} fontSize={22} fill="var(--muted)">
          ℤ
          <tspan baselineShift="sub" fontSize={16} fill="var(--link-3)" fontWeight={Lp.on ? 700 : 400} {...Lp.props}>
            {p}
          </tspan>
        </text>
        {Array.from({ length: depth }, (_, k) => (
          <text key={k} x={2} y={y(k + 1) + 7} fontSize={23} fill="var(--muted)">
            mod {p}
            <tspan baselineShift="super" fontSize={16}>
              {k + 1}
            </tspan>
          </text>
        ))}
      </svg>
      <div className="mt-2 grid gap-1 font-mono text-sm sm:grid-cols-2" aria-live="polite">
        <p style={{ color: "var(--link-1)", fontWeight: La.on ? 700 : 400 }} {...La.props}>
          a = {a} = …{digits(a)}
          <sub>{p}</sub>
        </p>
        <p style={{ color: "var(--link-2)", fontWeight: Lb.on ? 700 : 400 }} {...Lb.props}>
          b = {b} = …{digits(b)}
          <sub>{p}</sub>
        </p>
        <p {...Ls.props}>
          v<sub>{p}</sub>(a − b) = {v === Infinity ? "∞" : v}
        </p>
        <p {...Ls.props}>
          |a − b|<sub>{p}</sub> ={" "}
          <span className="text-accent" style={{ fontWeight: 700 }}>
            {v === Infinity ? "0" : v === 0 ? "1" : `1/${Math.pow(p, v)}`}
          </span>
          <span className="text-muted"> (real distance {Math.abs(a - b)})</span>
        </p>
      </div>
    </Frame>
  );
}

export const demo: PadicTreeProps = { p: 3, a: 1, b: 10 };
