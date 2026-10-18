# Building a MathMotion visual

Visuals are React client components in `components/visuals/` (subfolders allowed, e.g.
`components/visuals/linalg/MatrixTransform.tsx`). They are **auto-registered** by
`scripts/gen.mjs` — never edit `registry.gen.tsx` / `index.tsx` by hand.

## Registration contract
```tsx
"use client";
// @visual view          ← line 2. "ssr" = light SVG, server-rendered. "view" = client-only
// @height 440           ← optional placeholder height (px) while loading
import { Frame, Slider, Button, PlayButton, useRaf, fmt } from "@/components/visuals/shared";
...
export type MatrixTransformProps = { ... };   // serializable props only (strings, numbers, arrays, objects)
/** One-paragraph doc: what it shows, every prop, task values, link ids + colour slots. */
export function MatrixTransform(props: MatrixTransformProps) { ... }   // name == file name
export const demo: MatrixTransformProps = { ... };                       // shown on /components
```
Use `view` for anything with Mafs, three.js / @react-three/fiber, canvas, Web Workers or mathjs.
Props come from MDX on the server, so **no function props** — take expressions as strings
(`useExprFn(expr, scope)` from `@/lib/math/useExpr` parses with mathjs lazily).

## Must-haves (reviewed in the browser)
- Wrap in `<Frame title desc controls>` (desc = screen-reader description of the current state).
- **Cause → effect**: every input updates the picture immediately (target < 16 ms; precompute,
  memoise, move heavy loops to a Web Worker: `new Worker(new URL("./x.worker.ts", import.meta.url))`).
- **Keyboard**: every draggable thing also works with keys. Prefer `<Slider>` / `<Button>`; Mafs
  `MovablePoint` is keyboard-accessible already; custom SVG handles need `role="slider"`,
  `tabIndex={0}`, `aria-value*` and arrow-key handlers.
- **Narration**: `const announce = useAnnounce()` (from `@/components/ui/Providers`) on meaningful
  changes ("Determinant 2: area doubled").
- **Reduced motion**: `useReducedMotion()` → show a static key frame / final state; `useRaf`
  already pauses itself.
- **Exercises**: accept an optional `task?: TaskSpec & { on?: ... }`, compute the value, call
  `const done = useTask(task, value)` and render `<TaskBanner task={task} done={done} />`
  (from `@/components/lesson/Task`). Document what `on` options mean.
- **Linked formulas**: `const l = useLink("det")` → spread `l.props` on the SVG element and
  thicken/brighten when `l.on`. Colour with `var(--link-N)` (1 blue, 2 green, 3 yellow, 4 pink,
  5 = accent orange) and document the id→slot mapping so `<LinkedFormula links>` can match.
- **Theme**: only CSS variables (`var(--ink)`, `--muted`, `--line`, `--surface`, `--accent`,
  `--link-1..5`, `--ok`, `--bad`). Works in dark and light themes. No hard-coded white/black
  except inside three.js canvases (which stay dark).
- **375 px wide**: SVG with `viewBox` + `className="w-full"`; controls wrap. No horizontal scroll.
- **3D**: three.js via `@react-three/fiber` + `@react-three/drei`; give a 2D fallback when WebGL
  is missing (see `Helix3D.tsx`). The `<Canvas>` gets `aria-hidden`; controls are real buttons.
- **Math accuracy**: put the numeric core in `lib/math/<area>.ts` as pure functions and add
  `tests/unit/<area>.test.ts` (Vitest). Visuals call those functions.

Existing building blocks: `Plane` (themed Mafs), `FunctionPlot`, `NumberLine`, `UnitCircle`,
`FormulaMorph`, `LinkedFormula`, `Mascot`, `shared.tsx` helpers, `lib/math/{complex,series,calculus,numbers,expr}.ts`.
Libraries available: mafs, three, @react-three/fiber, @react-three/drei, motion, gsap, flubber,
d3-force, mathjs, jsxgraph (import dynamically inside a `view` visual), katex.
Do not add npm dependencies.
