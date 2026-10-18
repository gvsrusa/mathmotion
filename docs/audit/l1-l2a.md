# Audit — l1-l2a (14 lessons)

I opened every lesson at 375 px and 1280 px (light theme spot-checked on equations), read the MDX and visual sources, and solved every exercise by hand.
A Playwright script (keyboard only) drove all 22 visual tasks to ✓ at both widths, and none was already solved on load.
I also operated the Hook and Play controls: Step/Play, fold, swing, cheat mode, × (−1), pie/line, lids, cube, "add instead".

| Lesson | Verdict | Found | Fixed | Open |
|---|---|---|---|---|
| order-of-operations | 🔧 fixed | The bracket task (make 2 + 3 × 4 equal 20) could be passed by typing `20` | New `bracketsOnly` prop on ExpressionTree: the task counts only if the numbers and signs are unchanged, and a hint shows otherwise | — |
| ratios-rates | 🔧 fixed | Dot said "flour on top, milk underneath", but the double number line is vertical (left/right). "Add instead" was said to make the batter "runny", but it makes it too thick for k > 1. The Rigorous block called b/a "the ratio's value" (that is a/b). The left height label (e.g. 17.5) could clip at the edge | Prose corrected; RatioScaler moved right a little and shrinks long labels | — |
| exponents-roots | 🔧 fixed | Said the yellow border "wraps around" the square; it is an L-shaped strip on two sides | Prose corrected | — |
| scientific-notation | 🔧 fixed | "Each tiny step of the slider makes the frame 10× bigger", but the slider step is 0.1 (×1.26). The grey squares were called "inside" (some are outside). The analogy said 5×10⁸ is "halfway (×10 sense)" between 10⁸ and 10⁹; halfway is ≈3.2×10⁸. Ruler labels ~10 px on mobile | Prose corrected; ruler labels enlarged | — |
| number-systems | 🔧 fixed | Exercise said "right triangle … its diagonal" (a triangle has no diagonal, and Pythagoras isn't a prerequisite). The magnifier printed errors as `1.4e-2` to L1 learners | Exercise now says rectangle (same key, 10); error shown as a decimal (0.014) | — |
| mean-median-mode | 🔧 fixed | The stats line wrapped mid-item at 375 px ("mode =" / "3") | Each stat kept on one line | Blocks are ~25 px wide on a phone (11 positions in 640 units), so dragging by touch is fiddly. Arrow keys and +/− blocks work. Not changed |
| charts | 🔧 fixed | Axis ticks were uneven (1, 3, 4, 5, 7) and could repeat (duplicate React keys). The ± buttons were ~20 px touch targets. The Cleveland–McGill ranking was slightly misstated | Whole-number tick steps; ± buttons ≥ 32 px; ranking corrected | — |
| variables | 🔧 fixed | In mystery mode, "Open lids" showed the learner's guess, not what is really inside (misleading). The Rigorous block equated "agree under every assignment" with "same polynomial" without saying when that holds | Button now says "Put my guess inside" and a caption labels the guess; Rigorous block says "over an infinite field" | — |
| equations | 🔧 fixed | In 4x − 3 = x + 9 the red −1 tiles ran off the left pan onto the stand (forced minimum of 3 tiles per row) | BalanceScale stacks the tiles above the x boxes when fewer than 3 fit beside them | — |
| coordinate-plane | 🔧 fixed | The Hook never said how to move the point. Quadrant sign labels (~9 px) and target letters were too small on mobile | Hook instruction added; labels enlarged | — |
| linear-functions | 🔧 fixed | **Arrow keys could not move SlopeExplorer's points** (snapping was done in onMove, so each 0.24-unit key step rounded back), so both Try tasks were impossible by keyboard. Points on the same spot showed "vertical line". The equation read "+ −2", and the readout wrapped mid-item | Snapping moved to Mafs `constrain`; same-spot message; proper "− 2" sign; no-wrap | — |
| systems-of-equations | 🔧 fixed | The test-point line wrapped badly. The Rigorous claim that det A = 0 gives "empty or a whole line" ignores zero rows | Snapping moved to `constrain`; no-wrap; Rigorous claim qualified | — |
| inequalities | 🔧 fixed | **The overlap task could not be done by keyboard** (same snapping bug). The number-line pointer was a ~10 px touch target. The LinkedFormula "sign flips" chip was wired to the pink test pointer (meaningless) | `constrain` snapping; press/drag anywhere on the number line; new `flip` link that highlights the relation sign | Line-mode number line is small on a phone (viewBox 640×162); readable, not changed |
| absolute-value | 🔧 fixed | The "fold here" label was ~10 px on mobile | Enlarged | — |

## Notes
- **Changes to shared visuals.** All are backward-compatible: same props, same default behaviour.
  - `SlopeExplorer` (also used by `L3/trigonometry/tangent`):
    - snapping goes through `constrain`, so arrow keys work;
    - message when both points are on the same spot;
    - sign shown properly ("− 2", not "+ −2");
    - no-wrap readout.
  - `ExpressionTree`: new optional prop `bracketsOnly`.
  - `InequalityRegion`: new link id `flip`; press or drag anywhere on the line-mode number line.
  - The other prealgebra visuals I touched are used only by this group's lessons.
- **Probable bug in other groups' visuals (not fixed, not my lessons).** These snap a Mafs `MovablePoint` inside `onMove` without `constrain`, the same pattern that froze keyboard movement here. The step is span/50 units, so a fine snap (quarters) may still move, but integer snapping will not:
  - `geometry/DistanceMidpoint`
  - `geometry/TransformPlayground` (centre point)
  - `ComplexPlane` (quarter snap)
- **Exercises.** No ids were reordered, inserted or removed. The only exercise edited is number-systems #3 (wording and hint; the key is still 10). All props remain static literals.
- **Kid readability.**
  - Hook and Play text is short and concrete, and every Play has a "try this" Dot line.
  - Jargon appears in the Student/Rigorous blocks only.
  - The coordinate-plane Hook was the only one that lacked an instruction.
- **Verify.** All green:
  - gen, tsc, eslint;
  - unit tests 640/640;
  - check-mdx ✓ ×14;
  - build;
  - e2e desktop + mobile 40 passed, 2 skipped;
  - `interact.mjs`: 0 dead controls, 0 bad keys, 0 errors.
