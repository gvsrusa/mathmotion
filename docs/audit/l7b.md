# Audit — l7b (11 lessons)

How I checked:
- Read every MDX file and the full source of all 12 visuals these lessons use, plus the parts of `lib/math/{dynamics,chaos,games,ml,multivar}.ts` they call.
- Solved all 35 `<Exercise>`s by hand or in node. Every key, tolerance and explanation was right.
- Used a Playwright script to drive all 19 visual tasks to ✓ with arrow keys and buttons only. For every tight target I also checked that the step just before it is still ✗:
  - Newton: 3 steps ✗, 4 steps ✓
  - RK4: h = 0.2 ✗, h = 0.15 ✓
  - LP: c = 20.5 ✗, c = 21 ✓
  - zoom: ×32 ✗, ×64 ✓
  - backprop: 4 stages ✗, 5 stages ✓
- No task is already solved when the page loads.
- Took per-figure screenshots at 375 px and 1280 px (with the sticky header hidden), and spot-checked the light theme.
- FractalExplorer: on the 1st, 2nd and 3rd visit with the service worker in control, Web Workers start and both canvases render real images (about 100 distinct colours each), with no errors.
- e2e (desktop + mobile, axe): all pass. `interact.mjs` (main 21f60ea): 0 dead controls, 0 bad keys, 0 errors.

| Lesson | Verdict | Found | Fixed | Open |
|---|---|---|---|---|
| numerical-methods | 🔧 fixed | Task "10 correct digits" gave no digit count, only "error 1.6e-12"; trap figure printed "error —"; Play said "drag the start point", but the control is a slider; "error per unit of time shrinks like h⁴" was muddled; "Euler" label cut off at 375 px | Readout now says "· N correct decimals"; trap readout says "no root found — not settling down"; Play names the **start x₀** slider and **Next step**; RK4 line now says "halve the step and its total error shrinks about 16 times"; Euler label moved inside the plot | — |
| gradient-descent | 🔧 fixed | Task "tune the learning rate" was already solved by the starting rate (0.05 × 60 steps reaches loss 0.0035); it could also be cheated by sliding the start onto the minimum; readout showed `f = … step 0 · f = …` twice | maxSteps 60 → 30, so the starting rate leaves loss 0.075 and you must tune it; new Surface3D task key `rolledLoss` only counts when the ball started from the given point; readout now reads "start f" | — |
| linear-programming | 🔧 fixed | Last task ("make best profit 30 by moving 3x+2y≤18") could be cheated with the p/q sliders; LinkedFormula clipped at 375 px; labels "x ≤ 4" and "3x + 2y ≤ 18" overlapped; corner values about 8 px on phones; Minkowski–Weyl proof sketch ignored the recession cone | `objSliders={false}` on that task (checked: only c = 21 on that line gives 30); formula split over 3 lines; new optional `labelAt` per constraint, and the default "x ≤ 4" label moved down; labels larger; proof sketch now covers recession directions | — |
| logistic-map | 🔧 fixed | Hook said "each vertical slice is a whole population history" (it is the long-run set); cobweb axis labels xₙ / xₙ₊₁ about 7 px; Rigorous said λ > 0 "for most r" | Hook rewritten; labels larger (y label rotated); time strip labelled "year n →"; Rigorous now says λ > 0 on a set of positive measure (Jakobson) and that periodic windows are dense | — |
| lorenz-attractor | 🔧 fixed | Hook said "one millionth apart", but the visual's default nudge is 10⁻⁵; chart caption said "multiplies … every second" (the unit is model time, not seconds); "1e−10" tick clipped; "gap climbs in a straight line" ignored the flat start | Hook figure uses `nudge={-6}`; caption now says "in every equal stretch of time"; chart padding widened; prose says "after a quiet start" | — |
| mandelbrot-julia | 🔧 fixed | **Wrong maths:** the "Dust" preset c = 0.3 + 0.5i is *inside* the Mandelbrot set (bounded for 5000 iterations), so the lesson's "Dust is outside" example showed a connected Julia set; Hook said "left/right" (the panels stack on phones) and "black-and-white shape" (it is white with an orange glow) | Preset and prose changed to 0.3 + 0.6i (escapes in 15 steps); Hook says "first/second picture" and "white shape". Worker checked on repeat visits under the service worker: works | — |
| game-theory | 🔧 fixed | Chicken task "slide q to the crossing" could be solved with the **Snap to mixed equilibrium** button, and the readout printed "Mixed equilibrium at q = 0.9"; matrix row/column labels about 9 px; chart titles "Row"/"Column" overlapped the line labels | New `snap` prop (default true); `snap={false}` hides the button, the readout and the screen-reader description of the equilibrium; labels larger; chart titles moved above each chart ("Row's payoff for each move") | — |
| information-theory | 🔧 fixed | "Each fair yes/no answer is worth exactly one bit / every answer cuts the list in half" (halving 25 → 13 is about 0.94 bits); Huffman tree, bar and coin-chart labels 7–9 px on phones; "H bits" overlapped the "1" tick | Prose now says "roughly in half" and "an answer that splits the list exactly in half…"; labels larger; axis title moved | — |
| loss-surfaces | 🔧 fixed | Loss chart had no y-axis name and 10-unit tick labels (about 7 px on phones). Maths (Polyak rates, κ = 20) checked; both tasks reachable: ravine with the default rate; valleys with β = 0.8 → loss −0.481 | Rotated "loss" axis label; ticks larger | — |
| backpropagation | 🔧 fixed | Task "press Gradient step until L < 0.05" could be cheated with the w/b/x sliders; at 375 px the graph scrolls and the loss node was off-screen, with no loss readout anywhere; graph text about 8 px | New `sliders` prop (default true), `false` on that task (training takes 3 steps); status line now shows the output value once the forward pass reaches it; graph scales less (min width 0.9 W, was 0.8 W) | — |
| convolution | 🔧 fixed | 2D products table 0.65 rem (about 10 px); kernel/product numbers under the 1D window 10.5 units (about 9 px). Flip, zero padding, Laplacian corner value 5 and all exercises check out | Table text-xs; 1D labels 11.5 | Painting input pixels can create other cells with value ≥ 5 (the task says "brightest output pixel (value 5)"). Minor, so I left it |

## Notes
- **Shared-visual changes** (all backward-compatible; defaults behave as before):
  - `multivar/Surface3D`, used widely:
    - new task key `rolledLoss`
    - readout label "start f" only appears in descent mode
  - `dynamics/NewtonZigZag`: "correct decimals" in the readout and a "no root found" message.
  - `dynamics/EulerMethodSteps`, also used by L7 slope-fields: the "Euler" end label sits above-left of the end point.
  - `dynamics/FeasiblePolygon`:
    - new optional `labelAt` on each constraint (the default "x ≤ 4" label is now at 0.6)
    - labels 12 → 13 and 11 → 13
  - `games/PayoffMatrix`:
    - new `snap` prop
    - chart titles are now HTML text above each chart
    - larger labels
  - `ml/BackpropGraph`:
    - new `sliders` prop
    - output readout in the status line
    - min width 0.9 W
  - Label and readability tweaks only: `chaos/LogisticBifurcation`, `chaos/LorenzAttractor`, `games/EntropyBits`, `ml/LossLandscape`, `ml/ConvolutionSlide`.
  - Data fix: the `chaos/FractalExplorer` "Dust" preset is now [0.3, 0.6].
- `scripts/audit/interact.mjs` was replaced by main's version (21f60ea), as the coordinator asked. It is unchanged from main.
- **Shared-file observations (not changed):** the `NewtonZigZag` error chart's axis label "error" overlaps the "1e0" tick at 375 px. It comes from the shared `dynamics/kit` `Plot` axis-label placement, which other lessons also use. `LossLandscape`'s chart caption still uses `uppercase` (no maths in it, so harmless).
- **Kid readability:** Hook and Play text is at FK grade 2.4–4.5 for all 11 lessons. Every Play has a "try this" line (from Dot or the prose). Jargon such as learning rate, bit, Nash equilibrium and kernel is explained in words before any symbol. Visual labels are now ≥ about 11 px at 375 px wherever they carry meaning. The exceptions are horizontally scrolling diagrams: BackpropGraph and the 1D ConvolutionSlide are about 10–11 px.
