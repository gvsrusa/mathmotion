# Audit — l4b (10 lessons)

Method: read every MDX + visual source; solved every exercise by hand/node; drove every visual task
to ✓ with Playwright (sliders, keyboard probes, Step/Play); screenshots of every figure at 375 px and
1280 px (WebGL via SwiftShader); measured formula overflow at 375 px at Rigorous depth; checked the
Helix3D camera orientation against the complex plane. All 31 exercises are correct as keyed.

| Lesson | Verdict | Found | Fixed | Open |
|---|---|---|---|---|
| euler-formula (flagship) | 🔧 | (1) Hook Dot said "each arrow is smaller than the last", but at θ = π the terms grow first (1, 3.14, 4.93, 5.17, …); See prose said "shrinking fast" too. (2) Helix3D showed the circle **mirrored** end-on (+real on the left, so counter-clockwise looked clockwise) and the "Top → cos" view showed −cos. (3) Series task "within a hair of −1 (at least 9 terms)" only checked the term count: at 9 terms the gap is 0.079, and moving θ away from π still passed. (4) Raw TeX `e^{iθ}` showed in figure titles, a plot label and helix captions. (5) The Student even/odd split formula ran 198 px past the edge at 375 px. (6) Wave tick labels on the UnitCircle were 4.5 px on phones. (7) Helix circle/waves were small. | (1) Hook and See text now say the arrows grow at first and then n! wins. (2) Real part mapped to −z, so end-on shows +real right / +imag up and top-down shows +cos up (checked in screenshots); cameras moved closer. (3) SeriesBuilder complex mode gained `task.on: "error"` (gap \|S − e^{iθ}\|, now also shown in the readout) and `task.theta` (θ must be held). The task is now "keep θ = π, gap < 0.01", which needs 11 terms. (4) Changed to `e^(iθ)`. (5) Split with `aligned`. (6) UnitCircle labels resize on narrow screens. (7) Closer cameras. | — |
| convergence-tests | 🔧 | Play Dot: "½ + ¼ + ⅛ + … settles on 2" (that sum is 1; the visual's series starts at 1). The wall analogy's "where it breaks" was muddled. PartialSums labels 7.9–9.7 px on phones. The LinkedFormula needed horizontal scrolling at 375 px. | Now "1 + ½ + ¼ + …". Rewrote the analogy and where it breaks. Larger label fonts. Formula split over two lines. | The gap task can be solved by raising p instead of adding terms. Minor, left as is. |
| partial-derivatives | 🔧 | The definition formula overflowed by 8 px at 375 px. Everything else checked out: saddle slopes, exercises (4, 7, sin x), both tasks, the Rigorous counterexample. | Tightened the TeX. | — |
| gradient | ✅ | Checked: steepest-slope argument, the η < 1/3 bound for x² + 3y², exercises (10, ⊥, 2), both tasks reachable (φ = 20–35°; lr ≈ 0.046–0.317). | — | Play animation is slow only under software WebGL (useRaf caps dt). |
| multiple-integrals | 🔧 | The NameIt formula overflowed by 41 px. The columns visuals parked the probe at the edge (1, 0.5), so the x₀/y₀ dot was clipped and confusing. Checked: 40/3, Fubini counterexample ±π/4, midpoint error, task needs n ≥ 17 (max 30). | Formula split over three lines. `point={[0, 0]}` on the 4 columns visuals. | — |
| jacobian | 🔧 | Hook said "rows become circles, columns become spokes". It is the other way round: columns are fixed r and become circles. The change-of-variables formula overflowed by 152 px. | Hook corrected (with r/θ named). Formula split over three lines. | — |
| divergence-curl | 🔧 | Dot said "I'm the white dot. Drag me around!" (Dot is the orange mascot, and the probe's dot is hidden under the paddle wheel). VectorField axis labels 7.9 px on phones. | Dot now says to grab the orange paddle wheel. Axis labels 12 → 15 user units. | — |
| line-surface-integrals | ✅ | Checked: work values (Hook 4, Play 6), 8π circulation, flux 2πr² → r = 2, path-independence task, Rigorous statements. | — | — |
| green-stokes-gauss | ✅ | Checked: curl 2 / div 2x+2y field, cell sums equal edge circulation, area 9π, 4π (Gauss), both tasks. | — | The FormulaMorph Gauss frame wraps awkwardly at 375 px (shared component). |
| parametric-curves | 🔧 | The Etch A Sketch "where it breaks" was false ("a real Etch A Sketch draws when the clock stops"). Hook called a Lissajous figure a "knot". The cycloid floated small in a mostly empty plot on phones. The speed task "t > 0" was solved at t = 0. The LinkedFormula overflowed by 177 px. | Rewrote where the analogy breaks; "looping pattern". ParametricPen height now follows the view's aspect ratio. The `speed` task value only counts for t > 0. Formula split over two lines. | — |

## Shared-visual changes (all backward-compatible)
- **SeriesBuilder** (taylor-series also uses it): optional `task.on: "error"` and `task.theta`; the
  default task is unchanged (number of terms). The view now fits every partial sum up to 20 terms for
  the current θ, so arrows no longer run off-screen at large θ. The readout adds "gap". Default title
  and label read `e^(iθ)`.
- **Helix3D** (euler only): orientation fix and closer cameras.
- **UnitCircle**: labels get larger on narrow screens, only when `wave` is shown.
- **VectorField**: axis label font 12 → 15. **PartialSums** (convergence-tests only): label fonts +1–2.
- **ParametricPen** (parametric-curves only): plot height follows the view's aspect ratio (200–340 px);
  the `speed` task ignores t = 0.

## Needs a shared-file change (not done)
- None required. Nice to have: FormulaMorph could allow a manual line break inside a frame (the Gauss frame).

## Kid-readability
Hook+Play grade 2.7–4.8, all within target. The main kid-facing fixes were statements that were false
for simplicity (the Euler arrows, the geometric sum, the Jacobian rows/columns) and one confusing
instruction (the "white dot"). Every Play has a concrete "try this" prompt.

## Verify
gen + tsc + eslint clean; `npm test` 640/640; check-mdx ✓ ×10; build ✓; e2e desktop+mobile 28 passed /
2 skipped; interact sweep (21f60ea script) on all 10: 0 dead controls, 0 bad keys, 0 errors.
