"use client";
// @visual view
// @height 760
import { useMemo, useRef, useState } from "react";
import { Frame, Slider, Button, fmt } from "../../shared";
import { Mascot } from "../../Mascot";
import { useLink } from "@/components/lesson/LessonContext";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useAnnounce } from "@/components/ui/Providers";
import { clsLoss, fitLine, regLoss, regLossGrad, type ClsLoss, type RegLoss } from "@/lib/ml/foundations";
import { Axes, Legend, clamp, lin, pts, sliderKeys, svgPoint } from "./parts";

export type LossShapesProps = {
  /** "regression" (squared, absolute, Huber vs a residual) or "classification" (0-1, hinge, log-loss vs a margin). */
  mode?: "regression" | "classification";
  /** Starting residual r (regression) or margin m (classification). Default 1.5 / 0.5. */
  value?: number;
  /** Huber threshold δ (default 1). */
  delta?: number;
  /** Regression only: show the tug-of-war board with the draggable troublemaker point (default true). */
  tug?: boolean;
  /** Starting height of the troublemaker (data units 0–12, default 4.5: roughly on the line). */
  outlier?: number;
  title?: string;
  /**
   * on: "r" (residual / margin slider value), "pull" (MSE slope − MAE slope of the tug-of-war lines: how far the
   * troublemaker drags squared loss compared with absolute loss), "ratio" (squared loss ÷ absolute loss at r).
   */
  task?: TaskSpec & { on?: "r" | "pull" | "ratio" };
};

const REG: { k: RegLoss; label: string; c: number }[] = [
  { k: "mse", label: "squared", c: 1 },
  { k: "mae", label: "absolute", c: 2 },
  { k: "huber", label: "Huber", c: 4 },
];
const CLS: { k: ClsLoss; label: string; c: number }[] = [
  { k: "zeroOne", label: "0-1 (right/wrong)", c: 3 },
  { k: "hinge", label: "hinge", c: 1 },
  { k: "log", label: "log-loss", c: 2 },
];

// The tug-of-war data: seven honest points near y = 1 + 0.5x, plus one troublemaker at x = 9.
const BX = [1, 2, 3, 4, 5, 6, 7];
const BY = [1.6, 1.9, 2.7, 2.8, 3.6, 3.9, 4.6];
const TX = 9;

/**
 * LossShapes — how much does a mistake hurt? Regression mode: a tug-of-war board where eight points pull a line with
 * springs (spring thickness = the point's pull, dLoss/dr). Drag the orange troublemaker point and watch the squared-loss
 * line get dragged while the absolute and Huber lines hold firm. Below, the three loss curves against a residual
 * slider, with live values. Classification mode: 0-1, hinge and log-loss against the margin m = y·f(x), with a number
 * line showing which side of the boundary the example lands on. Links: "mse" (1 blue), "mae" (2 green), "huber"
 * (4 pink), "r" (5 accent, the residual/margin marker); classification: "zeroOne" (3 yellow), "hinge" (1), "log" (2).
 */
export function LossShapes({ mode = "regression", value, delta: d0 = 1, tug = true, outlier = 4.5, title, task }: LossShapesProps) {
  const reg = mode === "regression";
  const [r, setR] = useState(value ?? (reg ? 1.5 : 0.5));
  const [delta, setDelta] = useState(d0);
  const [ty, setTy] = useState(outlier);
  const [active, setActive] = useState<RegLoss>("mse");
  const announce = useAnnounce();

  const xs = useMemo(() => [...BX, TX], []);
  const ys = [...BY, ty];
  const lines = useMemo(() => {
    const yy = [...BY, ty];
    return Object.fromEntries(REG.map((l) => [l.k, fitLine(l.k, xs, yy, delta)])) as Record<RegLoss, { a: number; b: number }>;
  }, [xs, ty, delta]);
  const pull = lines.mse.b - lines.mae.b;
  const ratio = reg ? regLoss("mse", r) / Math.max(1e-9, regLoss("mae", r)) : 0;
  const tv = task?.on === "pull" ? pull : task?.on === "ratio" ? ratio : r;
  const done = useTask(task, tv);

  const curves = reg ? REG : CLS;
  const loss = (k: string, v: number) => (reg ? regLoss(k as RegLoss, v, delta) : clsLoss(k as ClsLoss, v));
  const vals = curves.map((c) => ({ ...c, v: loss(c.k, r) }));
  const desc = reg
    ? `Residual ${fmt(r)}: ${vals.map((v) => `${v.label} loss ${fmt(v.v)}`).join(", ")}. Troublemaker at height ${fmt(ty, 1)}; squared-loss slope ${fmt(lines.mse.b)}, absolute ${fmt(lines.mae.b)}, Huber ${fmt(lines.huber.b)}.`
    : `Margin ${fmt(r)} (${r > 0 ? "right side" : "wrong side"}): ${vals.map((v) => `${v.label} ${fmt(v.v)}`).join(", ")}.`;

  return (
    <Frame
      title={title ?? (reg ? "Tug of war: how hard does each mistake pull?" : "Classification losses: how wrong is wrong?")}
      desc={desc}
      controls={
        <>
          <Slider label={reg ? "residual r" : "margin m"} value={r} min={-3} max={3} step={0.05} onChange={setR} format={(v) => fmt(v)} color="var(--accent)" />
          {reg && <Slider label="Huber δ" value={delta} min={0.2} max={3} step={0.1} onChange={setDelta} format={(v) => fmt(v, 1)} color="var(--link-4)" />}
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      {reg && tug && (
        <TugBoard
          ys={ys}
          ty={ty}
          setTy={(v) => {
            setTy(v);
          }}
          onRelease={() => announce(`Squared-loss line slope ${fmt(lines.mse.b)}, absolute ${fmt(lines.mae.b)}.`)}
          lines={lines}
          active={active}
          setActive={setActive}
          delta={delta}
        />
      )}
      <LossCurves curves={curves} r={r} loss={loss} reg={reg} delta={delta} />
      <div className="mt-2 grid grid-cols-3 gap-2">
        {vals.map((v) => (
          <div key={v.k} className="rounded-lg border border-line px-2 py-1.5">
            <div className="truncate text-[11px] text-muted">{v.label}</div>
            <div className="font-mono text-lg tabular-nums" style={{ color: `var(--link-${v.c})` }}>
              {fmt(v.v)}
            </div>
            <div className="mt-1 h-1.5 rounded bg-line">
              <div className="h-1.5 rounded" style={{ width: `${clamp(v.v / (reg ? 9 : 3.1), 0, 1) * 100}%`, background: `var(--link-${v.c})` }} />
            </div>
          </div>
        ))}
      </div>
      {!reg && <MarginLine m={r} />}
    </Frame>
  );
}

function TugBoard({
  ys,
  ty,
  setTy,
  onRelease,
  lines,
  active,
  setActive,
  delta,
}: {
  ys: number[];
  ty: number;
  setTy: (v: number) => void;
  onRelease: () => void;
  lines: Record<RegLoss, { a: number; b: number }>;
  active: RegLoss;
  setActive: (k: RegLoss) => void;
  delta: number;
}) {
  const W = 360;
  const H = 230;
  const sx = lin(0, 10, 26, W - 10);
  const sy = lin(0, 12, H - 22, 10);
  const svg = useRef<SVGSVGElement>(null);
  const drag = useRef(false);
  const links = { mse: useLink("mse"), mae: useLink("mae"), huber: useLink("huber") };
  const L = lines[active];
  const xs = [...BX, TX];
  const springs = xs.map((x, i) => {
    const res = ys[i] - (L.a + L.b * x);
    const g = Math.abs(regLossGrad(active, res, delta));
    return { x, y: ys[i], yl: L.a + L.b * x, g };
  });
  const gMax = Math.max(1, ...springs.map((s) => s.g));
  const zig = (x: number, y1: number, y2: number) => {
    const n = 8;
    const p = [`M${x},${y1}`];
    for (let k = 1; k < n; k++) p.push(`L${x + (k % 2 ? 4 : -4)},${y1 + ((y2 - y1) * k) / n}`);
    p.push(`L${x},${y2}`);
    return p.join(" ");
  };
  const setFromPointer = (e: React.PointerEvent) => setTy(clamp(Math.round(sy.inv(svgPoint(e, svg.current, W, H)[1]) * 10) / 10, 0, 12));
  const trouble = ys[ys.length - 1];
  const verdict =
    Math.abs(lines.mse.b - lines.mae.b) > 0.35
      ? { pose: "oops" as const, say: "The squared line got dragged away by one point!" }
      : { pose: "point" as const, say: "Drag the orange troublemaker up or down." };
  return (
    <div className="relative">
      <div className="mb-2 flex flex-wrap items-center gap-2" role="group" aria-label="Show springs for">
        <span className="text-xs text-muted">springs for:</span>
        {REG.map((l) => (
          <Button key={l.k} pressed={active === l.k} onClick={() => setActive(l.k)}>
            <span style={{ color: `var(--link-${l.c})` }}>{l.label}</span>
          </Button>
        ))}
      </div>
      <svg
        ref={svg}
        viewBox={`0 0 ${W} ${H}`}
        className="w-full touch-none select-none"
        role="group"
        aria-label="Eight points pulling three fitted lines with springs; the orange point can be dragged"
        onPointerDown={(e) => {
          drag.current = true;
          (e.target as Element).setPointerCapture?.(e.pointerId);
          setFromPointer(e);
        }}
        onPointerMove={(e) => drag.current && setFromPointer(e)}
        onPointerUp={() => {
          drag.current = false;
          onRelease();
        }}
      >
        <Axes sx={sx} sy={sy} xTicks={[0, 2, 4, 6, 8, 10]} yTicks={[0, 4, 8, 12]} />
        {springs.map((s, i) => (
          <path key={i} d={zig(sx(s.x), sy(s.y), sy(s.yl))} fill="none" stroke={`var(--link-${REG.find((l) => l.k === active)!.c})`} strokeOpacity={0.85} strokeWidth={1.4 + (5 * s.g) / gMax} strokeLinejoin="round" />
        ))}
        {REG.map((l) => {
          const ln = lines[l.k];
          const lk = links[l.k];
          return (
            <line
              key={l.k}
              x1={sx(0)}
              x2={sx(10)}
              y1={sy(clamp(ln.a, -2, 14))}
              y2={sy(clamp(ln.a + ln.b * 10, -2, 14))}
              stroke={`var(--link-${l.c})`}
              strokeWidth={lk.on ? 5 : active === l.k ? 3 : 2}
              strokeDasharray={l.k === "mae" ? "7 4" : l.k === "huber" ? "2 3" : undefined}
              {...lk.props}
            />
          );
        })}
        {BX.map((x, i) => (
          <circle key={x} cx={sx(x)} cy={sy(ys[i])} r={5} fill="var(--ink)" />
        ))}
        <g
          role="slider"
          tabIndex={0}
          aria-label="Troublemaker height"
          aria-valuemin={0}
          aria-valuemax={12}
          aria-valuenow={ty}
          aria-valuetext={`height ${fmt(ty, 1)}`}
          onKeyDown={sliderKeys(ty, 0.5, 0, 12, (v) => {
            setTy(v);
            onRelease();
          })}
          className="cursor-grab outline-none focus-visible:[&>circle]:stroke-[var(--ink)]"
        >
          <circle cx={sx(TX)} cy={sy(trouble)} r={22} fill="transparent" />
          <circle cx={sx(TX)} cy={sy(trouble)} r={9} fill="var(--accent)" stroke="var(--surface)" strokeWidth={3} />
          <text x={sx(TX)} y={sy(trouble) - 14} textAnchor="middle" fontSize={11} fill="var(--accent)">
            drag me
          </text>
        </g>
      </svg>
      <div className="mt-1 flex items-end gap-2">
        <Mascot pose={verdict.pose} say={verdict.say} size={48} />
      </div>
      <Legend
        items={REG.map((l) => ({ label: `${l.label} line, slope ${fmt(lines[l.k].b)}`, color: `var(--link-${l.c})`, dash: l.k !== "mse" }))}
      />
    </div>
  );
}

function LossCurves({
  curves,
  r,
  loss,
  reg,
  delta,
}: {
  curves: { k: string; label: string; c: number }[];
  r: number;
  loss: (k: string, v: number) => number;
  reg: boolean;
  delta: number;
}) {
  const W = 360;
  const H = 200;
  const yMax = reg ? 9 : 4;
  const sx = lin(-3, 3, 30, W - 10);
  const sy = lin(0, yMax, H - 34, 10);
  const grid = Array.from({ length: 121 }, (_, i) => -3 + i * 0.05);
  const lr = useLink("r");
  const lk = Object.fromEntries(curves.map((c) => [c.k, c])) as Record<string, { c: number }>;
  const l1 = useLink(curves[0].k);
  const l2 = useLink(curves[1].k);
  const l3 = useLink(curves[2].k);
  const ls = [l1, l2, l3];
  return (
    <div className="mt-3">
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={`${reg ? "Loss against residual" : "Loss against margin"}; marker at ${fmt(r)}`}>
        <Axes sx={sx} sy={sy} xTicks={[-3, -2, -1, 0, 1, 2, 3]} yTicks={reg ? [0, 3, 6, 9] : [0, 1, 2, 3, 4]} xLabel={reg ? "residual r = y − ŷ" : "margin m = y·f(x)"} yLabel="loss" />
        {reg && (
          <>
            <line x1={sx(-delta)} x2={sx(-delta)} y1={sy(0)} y2={sy(yMax)} stroke="var(--link-4)" strokeDasharray="2 4" strokeOpacity={0.6} />
            <line x1={sx(delta)} x2={sx(delta)} y1={sy(0)} y2={sy(yMax)} stroke="var(--link-4)" strokeDasharray="2 4" strokeOpacity={0.6} />
          </>
        )}
        {!reg && <rect x={sx(-3)} y={sy(yMax)} width={sx(0) - sx(-3)} height={sy(0) - sy(yMax)} fill="var(--bad)" opacity={0.07} />}
        {curves.map((c, i) => (
          <polyline
            key={c.k}
            points={pts(grid, grid.map((v) => (loss(c.k, v) <= yMax * 1.02 ? loss(c.k, v) : NaN)), sx, sy)}
            fill="none"
            stroke={`var(--link-${lk[c.k].c})`}
            strokeWidth={ls[i].on ? 5 : 2.5}
            strokeDasharray={c.k === "mae" || c.k === "log" ? "7 4" : c.k === "huber" ? "2 3" : undefined}
            {...ls[i].props}
          />
        ))}
        <line x1={sx(r)} x2={sx(r)} y1={sy(0)} y2={sy(yMax)} stroke="var(--accent)" strokeWidth={lr.on ? 4 : 1.5} {...lr.props} />
        {curves.map((c) => {
          const v = loss(c.k, r);
          return v <= yMax ? <circle key={c.k} cx={sx(r)} cy={sy(v)} r={5} fill={`var(--link-${lk[c.k].c})`} stroke="var(--surface)" strokeWidth={2} /> : null;
        })}
      </svg>
      <Legend items={curves.map((c) => ({ label: c.label, color: `var(--link-${c.c})`, dash: c.k === "mae" || c.k === "log" || c.k === "huber" }))} />
    </div>
  );
}

function MarginLine({ m }: { m: number }) {
  const W = 360;
  const H = 70;
  const sx = lin(-3, 3, 20, W - 20);
  const msg = m <= 0 ? "Wrong side of the line: every loss hurts." : m < 1 ? "Right side, but too close: hinge still nags." : "Right side and far away: hinge is happy, log-loss almost.";
  return (
    <div className="mt-3">
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={`The example sits at margin ${fmt(m)}. ${msg}`}>
        <rect x={sx(-3)} y={18} width={sx(0) - sx(-3)} height={22} fill="var(--bad)" opacity={0.18} />
        <rect x={sx(0)} y={18} width={sx(3) - sx(0)} height={22} fill="var(--ok)" opacity={0.18} />
        <rect x={sx(0)} y={18} width={sx(1) - sx(0)} height={22} fill="var(--link-1)" opacity={0.18} />
        <line x1={sx(0)} x2={sx(0)} y1={10} y2={48} stroke="var(--ink)" strokeWidth={2} />
        <text x={sx(0)} y={62} fontSize={11} textAnchor="middle" fill="var(--muted)">
          boundary
        </text>
        <text x={sx(1)} y={62} fontSize={11} textAnchor="middle" fill="var(--link-1)">
          m = 1
        </text>
        <text x={sx(-2.2)} y={62} fontSize={11} textAnchor="middle" fill="var(--bad)">
          wrong side
        </text>
        <text x={sx(2.2)} y={62} fontSize={11} textAnchor="middle" fill="var(--ok)">
          right side
        </text>
        <circle cx={sx(m)} cy={29} r={9} fill="var(--accent)" stroke="var(--surface)" strokeWidth={2} />
      </svg>
      <p className="text-sm text-muted">{msg}</p>
    </div>
  );
}

export const demo: LossShapesProps = { mode: "regression", outlier: 11 };
