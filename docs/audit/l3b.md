# Audit — l3b (10 lessons)

Method: read every MDX and visual source; looked at every figure at 1280 and 375 px (dark, plus a
light-theme spot check); solved every visual task with the keyboard only, using a Playwright script
(all 18 turn ✓); solved every exercise by hand/node; read the Rigorous blocks.

| Lesson | Verdict | Found | Fixed | Open |
|---|---|---|---|---|
| coordinate-geometry | 🔧 fixed | Arrow keys did nothing on the draggable points: Mafs moves them by a small step, then the visual's integer snap rounded them back. Only Shift (steps of 2) worked, so the "exactly 5 apart" task could not be done by keyboard (5 needs an odd leg). Readout showed `−4²` (which means −16). Circle equation showed `(x + 0)²`. See said "B swings round… traces a circle" but nothing swung. Distance + midpoint LinkedFormula ran off the screen at 375 px | `constrain` = snap on MovablePoint (keys now step by 1); `(−4)²`; `x²` when the centre coordinate is 0; new **Swing B round A** button animates B round the circle, tracing it (reduced motion: no animation); split the formula into two LinkedFormulas | — |
| conic-sections | 🔧 fixed | Labels on the side view and flat view were about 7 px at 375 px ("the cut, laid flat", the conic's name). Rigorous said "all nondegenerate conics are equivalent over RP²", which is false for empty ones (x²+y²+1=0) | Bigger labels; Rigorous now says "with real points" and adds what the type means at infinity. Checked: e = sin45°/cos30° = 0.816, parabola at 60° (task + preset), two hyperbola branches show at 78° | — |
| radians-unit-circle | 🔧 fixed | See said "Switch the dial to degrees", but there is no dial (the next circle is fixed in degrees) | Reworded: says that circle reads degrees while s still counts radius-lengths (90° ↔ s ≈ 1.57) | — |
| sine-cosine-waves | 🔧 fixed | Wave-mode UnitCircle: the π tick labels and θ were about 5 px at 375 px (700-wide viewBox) | Larger text in wave mode only (shared UnitCircle, see Notes). Checked: cos = sin(θ+π/2) wording, table, period task B=2, keyboard reaches sin = 1 and cos = −1 | — |
| tangent | 🔧 fixed | Hook said tan "vanishes completely" at the top. A kid reads that as 0, but tan is undefined there. Play said "Stretch the radius", but it stretches by itself. SlopeExplorer was titled "= tan of the angle" but showed no angle. Graph's "2π" label was cut off | "has no value at all"; Play says what is dashed and what to drag; new opt-in `angle` prop on SlopeExplorer marks θ and reads out "θ = 36.9°, tan θ = 0.75" next to the slope; wider graph viewBox | — |
| trig-identities | 🔧 fixed | Hook's Dot said "the bar on the right", but at 375 px the bar sits below. The Student proof said α "reappears at its top corner"; in this picture it is at P, where the two triangles meet (the top corner has 90° − α). α/β slider labels were not colour-coded | Dot line has no position word; proof corrected; sliders coloured to match the α/β arcs. Checked: rectangle edges match the formulas, sin 75° = 0.966, θ = 30° gives sin² = ¼ | — |
| laws-sines-cosines | 🔧 fixed | See said "Now press Circumcircle", but that figure had the circle on already, so pressing hid it. Prose says each ratio "is the diameter", but the readout never showed 2R. Rigorous SSA rule was wrong for obtuse A: "one if a ≥ b" fails at a = b, where there is no triangle | Circle starts off, so pressing reveals it; readout adds "= 2R (R = …)" while the circle is on; SSA rule now split into acute and obtuse cases. Checked: √57 = 7.55, 5√2 = 7.07, b sin A = a gives one triangle, C = 90° reachable at (9, 8) | — |
| polar-coordinates | 🔧 fixed | The **k** slider stayed visible for Cardioid/Circle/Spiral, where it changed nothing (a dead control). Readout showed `2*sin(k*θ)`. Grid numbers were 9 px and the "r < 0" note 11 px. "r = θ/8 … like a snail shell" is wrong: θ/8 is an Archimedean spiral, and a snail shell is logarithmic | Sliders for parameters the current formula doesn't use are hidden; readout shows `2·sin(k·θ)`; bigger labels; analogy changed to a vinyl record groove. Checked petal rule (k odd → k petals, k even → 2k) | — |
| vectors | 🔧 fixed | Play's Dot said "Turn on Components", but it was already on (pressing turned it off). Components showed only the sum's steps, not the "blue's across + green's across" the prose describes | Components starts off; in add mode it now draws the sum's steps split into u's part (blue) and v's part (green), with a readout line "across 3 + 2 = 5, up −2 + 4 = 2" | — |
| dot-cross-product | 🔧 fixed | The cross-product LinkedFormula had nothing to light up (only the dot-product figure was near it, and the 3D view ignored hover). See said "the cross product only works in 3D", while Rigorous mentions R⁷ | Added a cross-mode figure after that formula. Hover now thickens the u, v and u×v arrows and the parallelogram in 3D and underlines the matching readout terms. Analogy reworded ("needs a third direction to point in — it lives in 3D"). Checked: 11, 45°, area-6 task, v×u = −u×v | — |

## Notes

**Changes to shared visuals (backward compatible: same props, same default behaviour):**
- `UnitCircle`: wave mode only, larger θ label (13 → 20) and π tick labels (10 → 20), so they read at 375 px. Circle-only mode is unchanged. Also used by `euler-formula` (`wave="both"`); its e2e passes.
- `SlopeExplorer` (also used by `linear-functions`):
  - `constrain={snap}` on both points, so arrow keys step by one grid unit (before: plain arrows did nothing, Shift jumped 2). Dragging is unchanged.
  - New opt-in `angle` prop (default off): marks θ and shows tan θ in the readout. New link id `theta` (slot 3).
- Used only by this group: `DistanceMidpoint`, `ConeSlice3D`, `TangentCircle`, `IdentityTriangle`, `TriangleSolver`, `PolarPlot`, `VectorAdd`, `DotCross`.

**For other reviewers / shared files (not changed by me):**
- **Keyboard bug in other visuals.** A Mafs `MovablePoint` that snaps only inside `onMove` ignores plain arrow keys when the snap is coarser than about span/50: Mafs moves the point a little, then the snap rounds it back. Fix: pass the same snap as `constrain`. `geometry/TransformPlayground` snaps to integers exactly this way (centre point and vector tip). The half-unit snaps in TriangleLab, CompleteSquare, LineIntersection and InequalityRegion probably still move, but in steps of 0.5. `scripts/audit/interact.mjs` cannot see this bug, because it only presses buttons and sliders, not handle keys. Worth adding a key press on each `[tabindex=0]` handle.
- **e2e flake.** `tests/e2e/lessons.spec.ts` failed once on radians-unit-circle (desktop) with an axe `color-contrast` error inside a `FormulaMorph` (`.min-h-24` KaTeX). The scan probably caught the morph mid-fade. Two reruns, and the full group run, were clean. Suggest waiting for the morph to settle, or excluding it from the contrast check while it is fading.

**Kid readability:** Hook and Play reading grades are 1.7–3.8, and every Play has a "try this" Dot prompt. The main kid problems were instructions that did not match the screen ("press Circumcircle", "turn on Components", "switch the dial", "bar on the right"); all are fixed. One left as is, not wrong: the radians "track-widths" analogy is a bit abstract for a 12-year-old.

**Verify:**
- `npm run gen`, `tsc`, eslint (changed files): clean.
- `npm test`: 640/640 pass.
- `check-mdx`: ✓ for all 10 lessons.
- `npm run build`: OK.
- e2e: 32 passed for the group, plus the SlopeExplorer/UnitCircle lessons (euler-formula, linear-functions).
- `interact.mjs`: 0 dead controls, 0 bad keys, 0 errors.
- Keyboard task script: all 18 tasks done, none solved on load.
