"use client";
// @visual ssr
// @height 440
import { useState } from "react";
import { Button, Frame, Slider, fmt } from "../shared";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { coinStackVolume, sectionArea, solidVolume, type SolidKind } from "@/lib/math/geometry";

export type CavalieriStackProps = {
  kind?: SolidKind;
  coins?: number;
  shear?: number;
  wiggle?: number;
  R?: number;
  H?: number;
  kinds?: SolidKind[];
  title?: string;
  task?: TaskSpec & { on?: "coins" | "shear" | "wiggle" | "volume" | "H" | "R" };
};

const S = 46; // px per unit
const GROUND = 238;
const LABEL: Record<SolidKind, string> = { cylinder: "cylinder", cone: "cone", prism: "square prism", pyramid: "square pyramid" };

/**
 * Cavalieri's principle with coin stacks. Left: a straight stack; right: the same coins slid
 * sideways (`shear` = slant, `wiggle` = wavy push). Same slices at every height ⇒ same volume.
 * `kind`: cylinder | cone | prism | pyramid (R = radius or square side, H = height), `coins` 3–40.
 * `kinds` limits the shape buttons. Readout: coin-stack volume vs exact (base × height, ⅓ for
 * cone/pyramid). Task `on`: "coins", "shear", "wiggle", "volume" (exact), "H", "R".
 * Links: base (slot 1, bottom coin), h (slot 2, height bar), V (slot 5, the sheared stack).
 */
export function CavalieriStack({
  kind: k0 = "cylinder",
  coins = 12,
  shear: s0 = 0,
  wiggle: w0 = 0,
  R: R0 = 1,
  H: H0 = 3,
  kinds = ["cylinder", "cone", "prism", "pyramid"],
  title = "Slide the coins",
  task,
}: CavalieriStackProps) {
  const [kind, setKind] = useState<SolidKind>(k0);
  const [n, setN] = useState(coins);
  const [shear, setShear] = useState(s0);
  const [wiggle, setWiggle] = useState(w0);
  const [R, setR] = useState(R0);
  const [H, setH] = useState(H0);
  const announce = useAnnounce();
  const L = { base: useLink("base"), h: useLink("h"), V: useLink("V") };
  const exact = solidVolume(kind, R, H);
  const stack = coinStackVolume(kind, R, H, n);
  const value = { coins: n, shear, wiggle, volume: exact, H, R }[task?.on ?? "volume"];
  const done = useTask(task, value);
  const round = kind === "cylinder" || kind === "cone";
  const dh = H / n;

  const coinsAt = (x0: number, sheared: boolean) =>
    Array.from({ length: n }, (_, i) => {
      const hMid = (i + 0.5) * dh;
      const half = round ? Math.sqrt(sectionArea(kind, R, H, hMid) / Math.PI) : Math.sqrt(sectionArea(kind, R, H, hMid)) / 2;
      const off = sheared ? shear * hMid + wiggle * 0.4 * Math.sin((hMid / H) * Math.PI * 2) : 0;
      const cx = x0 + off * S;
      const y = GROUND - (i + 1) * dh * S;
      const w = half * 2 * S;
      const hh = Math.max(1, dh * S - 0.8);
      return { i, cx, y, w, hh };
    });

  const drawStack = (x0: number, sheared: boolean) => (
    <g {...(sheared ? L.V.props : {})}>
      {coinsAt(x0, sheared).map(({ i, cx, y, w, hh }) => {
        const isBase = i === 0;
        const fill = isBase ? "var(--link-1)" : sheared ? "var(--link-5)" : "var(--muted)";
        const op = isBase ? (L.base.on ? 0.9 : 0.6) : sheared ? (L.V.on ? 0.75 : 0.45) : 0.35;
        return (
          <g key={i} {...(isBase ? L.base.props : {})}>
            <rect x={cx - w / 2} y={y} width={Math.max(w, 0.5)} height={hh} rx={round ? Math.min(3, hh / 2) : 0} fill={fill} fillOpacity={op} stroke="var(--ink)" strokeOpacity={0.35} strokeWidth={0.6} />
            {round && w > 1 && <ellipse cx={cx} cy={y} rx={w / 2} ry={Math.min(4, w / 8)} fill={fill} fillOpacity={op * 0.7} stroke="var(--ink)" strokeOpacity={0.3} strokeWidth={0.5} />}
          </g>
        );
      })}
    </g>
  );

  const set = (f: (v: number) => void, label: string) => (v: number) => {
    f(v);
    announce(`${label} ${fmt(v)}. Volume still ${fmt(exact, 3)}.`);
  };

  return (
    <Frame
      title={title}
      desc={`${LABEL[kind]}, base ${fmt(R)}, height ${fmt(H)}, ${n} coins. Slant ${fmt(shear)}, wiggle ${fmt(wiggle)}. Both stacks have volume ${fmt(stack, 3)}; exact ${fmt(exact, 3)}.`}
      controls={
        <>
          {kinds.length > 1 && (
            <div className="flex flex-wrap gap-2" role="group" aria-label="Shape">
              {kinds.map((k) => (
                <Button key={k} pressed={kind === k} onClick={() => { setKind(k); announce(`${LABEL[k]}: volume ${fmt(solidVolume(k, R, H), 3)}.`); }}>
                  {LABEL[k]}
                </Button>
              ))}
            </div>
          )}
          <Slider label="slant" value={shear} min={0} max={0.45} step={0.05} onChange={set(setShear, "Slant")} format={(v) => fmt(v)} />
          <Slider label="wiggle" value={wiggle} min={0} max={1} step={0.05} onChange={set(setWiggle, "Wiggle")} format={(v) => fmt(v)} />
          <Slider label="coins" value={n} min={3} max={40} onChange={set(setN, "Coins")} />
          <Slider label="height" value={H} min={1} max={4} step={0.5} onChange={set(setH, "Height")} color="var(--link-2)" format={(v) => fmt(v)} />
          <Slider label={round ? "radius" : "side"} value={R} min={0.5} max={1.5} step={0.25} onChange={set(setR, round ? "Radius" : "Side")} color="var(--link-1)" format={(v) => fmt(v)} />
          <p className="font-mono text-sm tabular-nums">
            <span style={{ color: "var(--link-5)" }}>V</span> = <span style={{ color: "var(--link-1)" }}>base {fmt(sectionArea(kind, R, H, 0), 3)}</span> ×{" "}
            <span style={{ color: "var(--link-2)" }}>h {fmt(H)}</span>
            {kind === "cone" || kind === "pyramid" ? " ÷ 3" : ""} = <span style={{ color: "var(--link-5)" }}>{fmt(exact, 3)}</span>
            <span className="text-muted"> (coins: {fmt(stack, 3)})</span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <svg viewBox="0 40 440 220" className="w-full" role="img" aria-label="Two coin stacks: one straight, one slid sideways">
        <line x1={0} y1={GROUND} x2={440} y2={GROUND} stroke="var(--muted)" />
        {drawStack(88, false)}
        {drawStack(250, true)}
        <g {...L.h.props}>
          <line x1={12} y1={GROUND} x2={12} y2={GROUND - H * S} stroke="var(--link-2)" strokeWidth={L.h.on ? 5 : 2.5} />
          <text x={18} y={GROUND - H * S + 14} fontSize={15} fill="var(--link-2)">h</text>
        </g>
        <text x={88} y={255} textAnchor="middle" fontSize={14} fill="var(--muted)">straight</text>
        <text x={250} y={255} textAnchor="middle" fontSize={14} fill="var(--muted)">slid</text>
      </svg>
    </Frame>
  );
}

export const demo: CavalieriStackProps = { shear: 0.3 };
