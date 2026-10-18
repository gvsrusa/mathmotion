# Audit — l3a (10 lessons)

How I reviewed: read every MDX file and the full source of every visual it uses (plus `lib/math/geometry.ts` and `algebra.ts`). Took per-figure screenshots at 375 px and 1280 px (dark theme), and spot-checked light theme on tessellations and pi-circumference. Then drove **every visual task to ✓** with Playwright, using keyboard input where the control allows it and mouse clicks on the JSXGraph board. That run also confirmed each task is ✗ before the learner acts. Solved every `<Exercise>` with node.

| Lesson | Verdict | Found | Fixed | Open |
|---|---|---|---|---|
| points-lines-angles | 🔧 | (1) Hydration mismatch on every AngleRays figure: server and client `Math.cos` differ in the last bits, so the console logged 4 errors (shot.mjs flagged them). (2) In cross/transversal mode, dragging below the vertex used `abs(atan2)` and mirrored the line instead of following it. | Coordinates rounded to 0.01 in `pt()`; pointer now maps d<0 to d+180. | — |
| triangles | 🔧 | The angle wedges (r = 1) were hidden under the drag-handle halos at 375 px, yet the Hook is about "the three coloured angles". Corner labels sat under the handles too. | Wedge radius now adapts: 0.4 × the shorter adjacent side, clamped to 0.6–1.6. The proof's copied wedges use the same radius, so the three angles line up on the dashed line. Labels moved further out. | — |
| pythagoras | ✅ | Rearrangement poses checked by hand: they are rigid and exact. Tasks c=5 (3,4) and c=10 (6,8) are reachable. Every exercise is correct. | — | — |
| pi-circumference | 🔧 | The 1d/2d/3d stick labels were about 9 px on a phone. | Labels and "+0.14d" raised to 13 (viewBox units). | The "C ÷ d = 3.14159…" readout is π by construction (C = π·d), not a measurement. The roll itself is real: no slipping, and arc length = rotation × r. |
| circle-area | 🔧 | The task said "cut ≥32 slices **and rearrange**" but passed as soon as there were 32 slices. | New task `on: "strip"` in CircleSlices (slice count only once fully rearranged, else 0), used in the MDX. | — |
| area-volume | 🔧 | The "straight"/"slid"/"h" labels were about 9 px on a phone. | Raised to 14/15. Cone task (V = π) is reachable with R=1, H=3. | — |
| polyhedra-euler | 🔧 | (1) The See step told learners to "erase map lines one at a time", but the visual had no way to do that. (2) The Student block said Euler's formula "explains" the five regular solids, then gave only the angle argument. | (1) Polyhedron3D gets a real **Erase a line** button in flat mode. Union-find over faces: each press removes a line between two different regions (E−1, F−1), peeling from the outside in, until a tree is left (E = V−1, F = 1). Then the button becomes Restore. Counts, colours and face labels update live. MDX rewritten to use it. (2) Added the actual Euler derivation, 1/p + 1/q = 1/2 + 1/E, with the cube as a check. | — |
| geometric-transformations | 🔧 | (1) "Two flips make a turn": after Keep, the blue flag *is* the mirrored flag, so you couldn't see that the result is a quarter-turn of the start. (2) Dilation k = 0 reported "flipped". | (1) After any Keep, a dashed outline of the original flag is drawn; prose updated to point at it. (2) A collapsed image now shows "squashed to a point". | — |
| tessellations | 🔧 | (1) **Bug:** sliders at 0.35+0.35+0.1 gave a total of 0.7999…, so the "≥ 0.8" task stayed ✗. (2) There was no on-screen readout of the "bump size" the task asks for. (3) Corner and tiling labels were about 9 px on a phone. | (1) Total rounded. (2) New readout: "total bump size (ignoring − signs) = …". Task prompt reworded for kids. (3) Labels raised to 13/14. | — |
| compass-straightedge | 🔧 | (1) **Desktop blocker:** in "Find the midpoint" (A(−2,−1), B(2,−1)) the lower circle crossing is at y = −4.46, outside the visible ±4. It couldn't be tapped, so the task couldn't be done on desktop. (2) Angle-bisector preset: D landed on top of C (labels overlapped) and E was clipped at the edge. (3) The preset boards offered Midpoint/⊥ Bisector "cheat" tools in a lesson about compass and ruler only. (4) Rigorous block: "closed under square roots" needs "of its positive elements". | (1) Task given A(−2,0), B(2,0), so both crossings at (0, ±3.46) are visible. Done end to end at 1280 and 375. (2) Preset points changed (AB shorter than AC). perpBisector preset nudged so its crossings sit well inside the view. (3) Presets limited to the classical tools in MDX. (4) Fixed. | LinkedFormula colours are all slot 1 and GeometryBoard has no `useLink`, so hovering the formula highlights nothing (it's informational only). |

Totals: ✅ 1 · 🔧 9 · ⚠️ 0. Every exercise key, tolerance, hint and explanation checked; no exercise changed.

## Shared-visual changes (all backward-compatible, same props and defaults)
Each of these visuals is used only by lessons in this group. The one exception is GeometryBoard, which the Playground also uses (`components/ui/PlaygroundTools.tsx`, free construction, no preset), so it is unaffected. Defaults are unchanged except where noted.
- `algebra/AngleRays`: rounded SVG coordinates; drag below the vertex follows the line.
- `algebra/TriangleLab`: adaptive wedge radius; label offset.
- `geometry/CircleUnroll`, `CavalieriStack`, `Tessellation`: bigger labels. Tessellation also gets the bump-size readout and the rounded total.
- `geometry/CircleSlices`: new task `on: "strip"`. Existing options are unchanged.
- `geometry/Polyhedron3D`: new "Erase a line" button, shown only when fully flat.
- `geometry/TransformPlayground`: dashed outline of the original after Keep; "squashed to a point" at k = 0.
- `geometry/GeometryBoard`: `PRESET_POINTS` for angleBisector and perpBisector changed. This is a visual change to those two presets only.

## Needs a shared-file change
None.

## Kid-readability observations
- Hooks and Plays read well (FK 2.6–5.0). Every Play has a "try this" Dot line.
- polyhedra-euler's See step was the one place a 12-year-old would ask "what do I do here?". It now has a button.
- tessellations "add up to at least 0.8" was ambiguous with negative slider values. The prompt now says "ignoring minus signs" and there is a readout.
- triangles Play uses "alternate angles". That term is taught in the prerequisite (points-lines-angles), so it was left as is.

## Verify
`npm run gen`, `tsc`, `eslint` (changed files) ✓. `npm test`: 640 passed. `check-mdx` on all 10 ✓. `npm run build` ✓. e2e desktop + mobile: 32 passed, 2 skipped. `interact.mjs`: 10/10 lessons with 0 dead controls, 0 bad keys, 0 errors. `shot.mjs` on points-lines-angles now shows 0 console errors.
