"use client";
// @visual view
// @height 560
import { useState } from "react";
import { Line, MovablePoint, Point, Polygon, Text, Vector } from "mafs";
import { Button, Frame, Slider, fmt } from "../shared";
import { Plane } from "../Plane";
import { TaskBanner, useTask, type TaskSpec } from "@/components/lesson/Task";
import { useLink } from "@/components/lesson/LessonContext";
import { useAnnounce } from "@/components/ui/Providers";
import { applyAll, applyTransform, mismatch, signedArea, type Transform, type V2 } from "@/lib/math/geometry";

type Kind = Transform["type"];
type Axis = "x" | "y" | "y=x" | "y=-x";
export type TransformPlaygroundProps = {
  mode?: Kind;
  modes?: Kind[];
  shape?: V2[];
  goal?: Transform[];
  title?: string;
  task?: TaskSpec & { on?: "match" | "deg" | "k" | "steps" };
};

// an asymmetric "flag" so turns and flips are visible
const FLAG: V2[] = [[1, 1], [1.5, 1], [1.5, 2], [2.5, 2], [2.5, 2.5], [1.5, 2.5], [1.5, 3], [3, 3], [3, 3.5], [1, 3.5]];
const snap = ([x, y]: V2): V2 => [Math.round(x), Math.round(y)];
const NAME: Record<Kind, string> = { translate: "Translate", rotate: "Rotate", reflect: "Reflect", dilate: "Dilate" };

function describe(T: Transform) {
  switch (T.type) {
    case "translate":
      return `slide by (${fmt(T.dx)}, ${fmt(T.dy)})`;
    case "rotate":
      return `turn ${fmt(T.deg)}° about (${fmt(T.cx ?? 0)}, ${fmt(T.cy ?? 0)})`;
    case "reflect":
      return `flip in the line ${T.axis === "x" ? "y = 0" : T.axis === "y" ? "x = 0" : T.axis}`;
    case "dilate":
      return `scale ×${fmt(T.k)} from (${fmt(T.cx ?? 0)}, ${fmt(T.cy ?? 0)})`;
  }
}
function rule(T: Transform) {
  if (T.type === "translate") return `(x, y) → (x ${T.dx < 0 ? "−" : "+"} ${fmt(Math.abs(T.dx))}, y ${T.dy < 0 ? "−" : "+"} ${fmt(Math.abs(T.dy))})`;
  if (T.type === "reflect") return { x: "(x, y) → (x, −y)", y: "(x, y) → (−x, y)", "y=x": "(x, y) → (y, x)", "y=-x": "(x, y) → (−y, −x)" }[T.axis];
  if (T.type === "rotate" && !T.cx && !T.cy) {
    const m: Record<string, string> = { "90": "(x, y) → (−y, x)", "-90": "(x, y) → (y, −x)", "180": "(x, y) → (−x, −y)", "-180": "(x, y) → (−x, −y)", "0": "(x, y) → (x, y)" };
    if (m[String(T.deg)]) return m[String(T.deg)];
  }
  if (T.type === "dilate" && !T.cx && !T.cy) return `(x, y) → (${fmt(T.k)}x, ${fmt(T.k)}y)`;
  return describe(T);
}

/**
 * Move a flag-shaped polygon with the four rigid/similarity moves. `mode`: translate (drag the
 * green arrow tip), rotate (angle slider, drag the yellow centre), reflect (pick a mirror line),
 * dilate (scale slider, drag the centre). "Keep" stacks the move so the next one composes onto
 * the image. `modes` limits the buttons; `shape` replaces the flag (list of [x, y]); `goal` is a
 * list of transforms whose result is drawn as a dashed target. Task `on`: "match" (largest vertex
 * distance to the goal — use `atMost: 0.01`), "deg", "k", "steps" (moves kept). Links: pre
 * (slot 1, original), img (slot 5, image), vector (slot 2), center (slot 3), mirror (slot 4).
 */
export function TransformPlayground({
  mode: m0 = "translate",
  modes = ["translate", "rotate", "reflect", "dilate"],
  shape = FLAG,
  goal,
  title = "Move the flag",
  task,
}: TransformPlaygroundProps) {
  const [mode, setMode] = useState<Kind>(m0);
  const [vec, setVec] = useState<V2>([3, -1]);
  const [deg, setDeg] = useState(90);
  const [center, setCenter] = useState<V2>([0, 0]);
  const [axis, setAxis] = useState<Axis>("y");
  const [k, setK] = useState(2);
  const [kept, setKept] = useState<Transform[]>([]);
  const announce = useAnnounce();
  const L = { pre: useLink("pre"), img: useLink("img"), vector: useLink("vector"), center: useLink("center"), mirror: useLink("mirror") };

  const T: Transform =
    mode === "translate"
      ? { type: "translate", dx: vec[0], dy: vec[1] }
      : mode === "rotate"
        ? { type: "rotate", deg, cx: center[0], cy: center[1] }
        : mode === "reflect"
          ? { type: "reflect", axis }
          : { type: "dilate", k, cx: center[0], cy: center[1] };
  const base = applyAll(kept, shape);
  const img = base.map((p) => applyTransform(T, p));
  const target = goal ? applyAll(goal, shape) : null;
  const err = target ? mismatch(img, target) : NaN;
  const value = { match: err, deg, k, steps: kept.length }[task?.on ?? "match"];
  const done = useTask(task, value);
  const collapsed = Math.abs(signedArea(img)) < 1e-9; // dilation by k = 0 squashes the flag to a point
  const flipped = !collapsed && Math.sign(signedArea(img)) !== Math.sign(signedArea(shape));
  const areaRatio = Math.abs(signedArea(img) / signedArea(shape));

  const say = (next: Transform) => {
    const im = applyAll([...kept, next], shape);
    const hit = target && mismatch(im, target) < 0.01;
    announce(`${describe(next)}.${hit ? " It lands exactly on the target!" : ""}`);
  };
  const keep = () => {
    setKept((ks) => [...ks, T]);
    announce(`Kept: ${describe(T)}. The next move starts from here.`);
  };
  const mirrorPts: Record<Axis, [V2, V2]> = { x: [[-1, 0], [1, 0]], y: [[0, -1], [0, 1]], "y=x": [[-1, -1], [1, 1]], "y=-x": [[-1, 1], [1, -1]] };
  const ink = (on: boolean, w: number) => (on ? w + 2 : w);

  return (
    <Frame
      title={title}
      desc={`${NAME[mode]}: ${describe(T)}. ${kept.length ? `${kept.length} earlier moves kept. ` : ""}${flipped ? "The image is flipped (mirror image). " : ""}Area × ${fmt(areaRatio)}.${target ? ` Distance to target ${fmt(err)}.` : ""}`}
      controls={
        <>
          {modes.length > 1 && (
            <div className="flex flex-wrap gap-2" role="group" aria-label="Move">
              {modes.map((m) => (
                <Button key={m} pressed={mode === m} onClick={() => setMode(m)}>{NAME[m]}</Button>
              ))}
            </div>
          )}
          {mode === "translate" && (
            <>
              <Slider label="right" value={vec[0]} min={-6} max={6} onChange={(v) => { setVec([v, vec[1]]); say({ type: "translate", dx: v, dy: vec[1] }); }} color="var(--link-2)" />
              <Slider label="up" value={vec[1]} min={-6} max={6} onChange={(v) => { setVec([vec[0], v]); say({ type: "translate", dx: vec[0], dy: v }); }} color="var(--link-2)" />
            </>
          )}
          {mode === "rotate" && <Slider label="angle" value={deg} min={-180} max={180} step={15} onChange={(v) => { setDeg(v); say({ type: "rotate", deg: v, cx: center[0], cy: center[1] }); }} format={(v) => `${v}°`} />}
          {mode === "dilate" && <Slider label="scale k" value={k} min={-2} max={3} step={0.5} onChange={(v) => { setK(v); say({ type: "dilate", k: v, cx: center[0], cy: center[1] }); }} format={(v) => `×${fmt(v)}`} />}
          {(mode === "rotate" || mode === "dilate") && (
            <>
              <Slider label="centre x" value={center[0]} min={-5} max={5} onChange={(v) => setCenter([v, center[1]])} color="var(--link-3)" />
              <Slider label="centre y" value={center[1]} min={-5} max={5} onChange={(v) => setCenter([center[0], v])} color="var(--link-3)" />
            </>
          )}
          {mode === "reflect" && (
            <div className="flex flex-wrap gap-2" role="group" aria-label="Mirror line">
              {(["y", "x", "y=x", "y=-x"] as Axis[]).map((a) => (
                <Button key={a} pressed={axis === a} onClick={() => { setAxis(a); say({ type: "reflect", axis: a }); }}>
                  {a === "x" ? "x-axis" : a === "y" ? "y-axis" : a.replace("-", "−")}
                </Button>
              ))}
            </div>
          )}
          <div className="flex flex-wrap gap-2">
            <Button onClick={keep}>Keep → compose</Button>
            <Button onClick={() => { setKept([]); announce("Back to the original flag."); }}>Reset</Button>
          </div>
          <p className="w-full font-mono text-sm">
            <span style={{ color: "var(--link-5)" }}>{rule(T)}</span>
            <span className="text-muted">
              {"  "}· {collapsed ? "squashed to a point" : flipped ? "flipped" : "same handedness"} · area ×{fmt(areaRatio)}
              {kept.length > 0 && ` · kept: ${kept.map((x) => NAME[x.type]).join(" → ")}`}
              {target && ` · off target by ${fmt(err)}`}
            </span>
          </p>
        </>
      }
    >
      <TaskBanner task={task} done={done} />
      <div className="mx-auto w-full max-w-lg">
      <Plane view={{ x: [-7, 7], y: [-6, 6] }} square height={380}>
        {target && <Polygon points={target} color="var(--muted)" fillOpacity={0.05} strokeStyle="dashed" weight={2} />}
        {mode === "reflect" && (
          <g {...(L.mirror.props as React.SVGProps<SVGGElement>)}>
            <Line.ThroughPoints point1={mirrorPts[axis][0]} point2={mirrorPts[axis][1]} color="var(--link-4)" weight={ink(L.mirror.on, 2.5)} style="dashed" />
          </g>
        )}
        {kept.length > 0 && <Polygon points={shape} color="var(--link-1)" fillOpacity={0} weight={1} strokeStyle="dashed" strokeOpacity={0.5} />}
        <g {...(L.pre.props as React.SVGProps<SVGGElement>)}>
          <Polygon points={base} color="var(--link-1)" fillOpacity={L.pre.on ? 0.45 : 0.2} weight={ink(L.pre.on, 2)} />
        </g>
        <g {...(L.img.props as React.SVGProps<SVGGElement>)}>
          <Polygon points={img} color="var(--link-5)" fillOpacity={L.img.on ? 0.55 : 0.3} weight={ink(L.img.on, 2.5)} />
        </g>
        {/* corner marker so the turn is easy to follow */}
        <Point x={base[0][0]} y={base[0][1]} color="var(--link-1)" />
        <Point x={img[0][0]} y={img[0][1]} color="var(--link-5)" />
        {mode === "translate" && (
          <>
            <g {...(L.vector.props as React.SVGProps<SVGGElement>)}>
              <Vector tail={base[0]} tip={[base[0][0] + vec[0], base[0][1] + vec[1]]} color="var(--link-2)" weight={ink(L.vector.on, 3)} />
            </g>
            <MovablePoint
              point={[base[0][0] + vec[0], base[0][1] + vec[1]]}
              constrain={(p) => snap(p as V2)}
              onMove={(p) => {
                const v = snap([p[0] - base[0][0], p[1] - base[0][1]]);
                setVec(v);
                say({ type: "translate", dx: v[0], dy: v[1] });
              }}
              color="var(--link-2)"
            />
          </>
        )}
        {(mode === "rotate" || mode === "dilate") && (
          <>
            <g {...(L.center.props as React.SVGProps<SVGGElement>)}>
              {mode === "rotate" && <Line.Segment point1={center} point2={base[0]} color="var(--link-3)" style="dashed" weight={1.5} />}
              {mode === "rotate" && <Line.Segment point1={center} point2={img[0]} color="var(--link-3)" style="dashed" weight={1.5} />}
              {mode === "dilate" && <Line.Segment point1={center} point2={img[0]} color="var(--link-3)" style="dashed" weight={1.5} />}
            </g>
            <MovablePoint point={center} constrain={(p) => snap(p as V2)} onMove={(p) => setCenter(snap(p as V2))} color="var(--link-3)" />
            <Text x={center[0]} y={center[1]} attach="sw" size={13} color="var(--link-3)">centre</Text>
          </>
        )}
      </Plane>
      </div>
    </Frame>
  );
}

export const demo: TransformPlaygroundProps = { mode: "rotate" };
