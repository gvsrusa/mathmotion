# Audit — l8a (17 lessons)

How I checked: read every MDX file and every visual it uses (`analysis/*`, `complex/*`, `algebra2/*`, `topology/*`), plus the `lib/math` helpers behind the numbers. Solved all 60 exercises by hand or in node, and every key was right. Checked the maths in every Depth block. Two examples:
- the Galois proof that x⁵ − x − 1 has group S₅: x⁵ + x + 1 = (x² + x + 1)(x³ + x² + 1) mod 2
- the residue estimate πR/(R² − 1)

Drove all 25 visual tasks to ✓ in a real browser with a Playwright script, using only keyboard, sliders, buttons and taps. Checked that tight targets can be reached with each control's step:
- ζ zero at 21.022 ± 0.01
- ceiling within 0.001 of √2
- Lebesgue error ≤ 0.015, reached at 34 layers
- GF(9) primitive element

An automatic check measured every SVG label's size in px at 375 px wide, and I looked at screenshots of every figure at 375 px. I spot-checked the light theme. `interact.mjs` (main's 21f60ea) reports 0 dead controls, 0 bad keys and 0 errors for all 17 lessons. e2e passes: 46 passed, 2 skipped.

**Sweep flags:**
- **finite-fields, "GF(8)" / "GF(9)" do nothing (figures 5–6):** these were one-option Field pickers whose only button was already selected. The picker is now hidden when it offers only one field.
- **holomorphic-maps, "w-view ×1" does nothing:** by design. ×1 is the zoom already selected, and the ×0.5, ×2 and ×4 buttons work. The new sweep no longer flags it.

| Lesson | Verdict | Found | Fixed | Open |
|---|---|---|---|---|
| sequences-completeness | 🔧 fixed | Play said "press **Only rationals (ℚ)**… the line turns to dust", but that button starts pressed (pressing it switches ℚ *off*); readout "a_4"; all number-line labels ≈ 8.9 px on phones; long label "S = {…} (dots: …)" | Prose now describes the starting state and what the button does; subscript a₄; labels grow on narrow screens (≥ 11.5 px); the S label is split over two lines; magnifier caption shortened | — |
| compactness | 🔧 fixed | Play claimed "two sets suffice" without saying how to see it; labels ≈ 8.9 px | Prose says to press **Greedy subcover**; labels grow on phones | — |
| uniform-convergence | 🔧 fixed | "Find N(ε)" button only made a screen-reader announcement (looked dead); "f_5" with a raw underscore; labels 8.4–9.5 px | Button renamed **Jump to N(ε)**: it moves n to N. It is hidden in task figures so it can't solve the task; subscripts f₅ / fₙ; labels grow on phones | — |
| measure-lebesgue | 🔧 fixed | In Dirichlet + Lebesgue mode the "layers" slider changed nothing visible (dead); labels ≈ 8.9 px | Slider hidden in that mode; labels grow on phones | — |
| holomorphic-maps | 🔧 fixed | See said "Now press **Show grid image**", but that figure already starts in grid view; colour-wheel legend ≈ 10.3 px | Prose rewritten to match; legend larger. ("w-view ×1" flag: by design, see above.) | — |
| cauchy-integral | 🔧 fixed | Maths, all 4 exercises and the task are correct; winding labels "n=1" ≈ 10.2 px | Labels larger (shared ContourIntegral) | — |
| residues | 🔧 fixed | Hook said "each pole contributes its own fixed amount" while the shown total is 0, which is confusing | Hook adds "here they happen to cancel to 0" | — |
| riemann-zeta | 🔧 fixed | Play said the sum "spirals away" at t = 0, where it actually runs off along the real line; σ slider can land on s = 1 (the pole), giving ζ = ∞ and NaN coordinates in the SVG; Z(t) axis labels clipped at top, bottom and right; zero dots ≈ 2.6 px; keyboard step 0.05 on the t-handle could not land within 0.01 of a zero; labels ≈ 8.9 px | Prose fixed; s = 1 handled: the view centres on the partial sums and says "s = 1 is the pole"; axis labels kept inside; zero dots larger; handle step 0.01 (Shift = 0.5); labels grow on phones | — |
| groups | ✅ good | Maths (D₄ relations, Lagrange, cube-group order, ord(RU) = 105), both tasks and the exercises all check out | — | — |
| rings-fields | 🔧 fixed | Hook said "three hops of four hours", but the clock draws four hops of three; "rows ringed pink contain a 0 somewhere" is true of every row (column 0) | Both sentences corrected | — |
| finite-fields | 🔧 fixed | One-option Field pickers (sweep flag); GF(8) table entries ≈ 8.5 px on phones, and GF(16) would be ≈ 4 px even on desktop | Picker hidden when it has one option; operation tables never shrink entries below 11 px — big tables scroll sideways in a focusable container | — |
| galois-theory | 🔧 fixed | Coefficient-plane labels (b1…b4, c = −1) ≈ 10.7 px; all 4 exercises, the task and the S₅ proof check out | Labels larger | — |
| open-sets-continuity | ✅ good | Preimage maths ([0, 0.6) for the tear), both tasks (keyboard), exercises and the ε–δ proof check out | — | — |
| homeomorphism | 🔧 fixed | Student block: "A ball has χ = 2" (a solid ball has χ = 1; the sphere has 2) | Now "A sphere (the skin of a ball) has χ = 2" | — |
| mobius-klein | ✅ good | χ values, classification and embedding argument correct; Klein flip task works by keyboard | — | — |
| fundamental-group | ✅ good | π₁ / H₁ statements correct; both tasks work (preset loop, torus class to a⁰b⁰ then shrink) | — | — |
| knot-theory | ✅ good | Tricolouring counts (9 / 3 / 3), the Fox colouring rule and the determinants are correct; colouring works by mouse, touch and keyboard; move task works | — | — |

## Notes
- **Shared-visual changes.** All are backward-compatible: same props, same default behaviour on desktop. Every visual is used only by these lessons except where noted.
  - New hook `components/visuals/analysis/useMinFont.ts` (not a visual). It returns a label font size that keeps SVG text ≥ 11.5 px when a 600-unit viewBox shrinks on phones; on desktop it returns the old size. Used in:
    - NestedIntervals, OpenCover, EpsilonTube and LebesgueSlices
    - ZetaStrip (line view and strip view)
  - `algebra2/kit.tsx` `OpTable` (used only by SymmetryGroup, RingClock and FiniteFieldGrid): enforces an 11 px minimum for table entries. When that makes the table wider than its column, it scrolls sideways in a `tabIndex=0` group.
  - `FiniteFieldGrid`: the Field picker is hidden when `fields` has one entry.
  - `EpsilonTube`: "Find N(ε)" becomes "Jump to N(ε)", which sets n = N; it is hidden when a `task` is set.
  - `LebesgueSlices`: the layers slider is hidden for Dirichlet in Lebesgue mode.
  - `ZetaStrip`: handles the pole at s = 1; t-handle keyboard step is now 0.01.
  - `ContourIntegral` and `DomainColoring`: label sizes only.
  - `RootShuffle`: label sizes only.
- **Shared-file requests:** none.
- **Kid readability:** in every lesson the Hook and Play have a "try this" prompt (prose or Dot) and introduce terms in words first. Remaining jargon ("preimage", "Galois group") is defined at the point of use.
- **Minor, left as is:**
  - RingClock's "Find the inverse of 3 mod 10" figure already prints 3⁻¹ = 7 in its readout. It is not a task, so nothing can be cheated.
  - MugDonut's NameIt link for "handle" only underlines the legend.
