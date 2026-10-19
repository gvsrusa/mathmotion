# Audit — l7a (14 lessons)

How I checked: read every MDX file and every visual it uses (`VectorField`, `EulerMethodSteps`, `GrowthModels`, `SpringPendulum`, `EquilibriumBowls`, `PredatorPrey`, `SIRSim`, `HeatGrid`, `VibratingString`, `SoapFilm`, `ModeSum`, `Epicycles`, `WindingMachine`, `LaplaceSpirals`, plus `lib/math/dynamics.ts`). Solved all 46 exercises by hand or in node, and every key was right. Checked numbers in node, for example: the Lotka–Volterra default loop period is 7.7, the SIR final size for R₀ = 2 is 0.797, and 2·Si(π)/π = 1.179.

Drove all 21 visual tasks to ✓ in a real browser with a Playwright script, using keyboard sliders, handles and clicks. I also confirmed that the shortcuts listed below no longer solve the tasks. Ran per-figure screenshots plus a layout probe at 375 px: it flags display formulas wider than the screen and SVG text under about 10.5 px on screen. After the fixes it reports 0 overflowing formulas and 0 small labels.

`interact.mjs` (main's 21f60ea version): 0 dead controls, 0 bad keys, 0 errors.

| Lesson | Verdict | Found | Fixed | Open |
|---|---|---|---|---|
| slope-fields | 🔧 fixed | The seed-on-tap field also showed the div/curl probe (green ring, paddle wheel, "div F / curl F"), which is off-topic and confusing; "1 trajectories"; "Euler" end label clipped at the right edge; 3 formulas wider than 375 px; axis hints "x →/↑ y" about 8 px on phones | `probeShow="none"`; singular/plural fixed; label moved inside the plot; formulas split; axis hints are now 12 px HTML labels | — |
| growth-models | 🔧 fixed | Div/curl probe on the slope field; slope-field axes are x/y but the prose uses t/P; Dot said the curve "ends on K" (with a small r it doesn't get there by t = 16) | `probeShow="none"`; title says "time t across, P up"; "heads for K" | — |
| harmonic-oscillator | 🔧 fixed | **Real bug:** the page crashed ("undefined is not iterable"). Cause: on a busy main thread the first rAF timestamp can come *before* the `performance.now()` taken in `useRaf`'s effect. That gives a negative `dt`, so `t` goes negative, `sol[Math.round(t/DT)]` is `sol[-1]` (undefined), and `const [x, v] = …` throws and unmounts the whole lesson. Reproduced every time by shifting rAF timestamps 40 ms back. Also: Dot pointed to "the orange loop on the right" (it sits below the graph); prose said "switch to the pendulum" but the button reads "Spring ⇄"; NameIt figure had forcing on, so hovering ζ lit nothing (the envelope only draws when F = 0); 2 formulas too wide; div/curl probe | `useRaf` clamps dt to [0, 0.05] (shared fix, protects every visual); SpringPendulum also clamps `idx`/`t` at 0. Prose fixed; NameIt starts with F = 0 and a line about raising push F; formulas split; probe hidden | — |
| phase-portraits | 🔧 fixed | Task "Move the sliders to make a stable spiral" could be done with the one-click **stable spiral** preset; analogy said a linear system has "exactly one rest point" (false when Δ = 0); formula too wide; div/curl probe on 3 fields | New `presets={false}` prop hides the preset buttons on the task; "(unless Δ = 0, when a whole line of points stays put)"; formula split; probe hidden | — |
| stability | 🔧 fixed | "Tame the spiral" task could also be done with a preset; Rigorous Lyapunov step was loose: V = energy is not positive about the valley, V̇ ≤ 0 only gives stability, and asymptotic stability needs LaSalle; "every hill looks like a tilted plane"; 2 formulas too wide; div/curl probe | `presets={false}`; Rigorous now uses V − V(±1, 0) and LaSalle's invariance principle; analogy is now "every smooth curve looks straight"; formulas split; probe hidden | — |
| lotka-volterra | 🔧 fixed | "The loop on the right" (it sits below on phones); 3 formulas too wide; div/curl probe | "The blue loop"; formulas split; probe hidden | — |
| sir-model | 🔧 fixed | Dot said "push vaccination past the yellow threshold", but the yellow *line* is S = 1/R₀, not the vaccination threshold; LinkedFormula too wide; div/curl probe | Dot explains the yellow herd-immunity number and that the blue curve then starts under the yellow line; formula split; probe hidden | — |
| heat-equation | 🔧 fixed | Rod "hot/cold" labels about 7 px on phones; "· worker / · main thread" debug text in the readout; Dot's rumour analogy said "everyone ends up halfway between…" (wrong); heat-kernel formula too wide | Labels are now 12 px HTML; debug text removed; Dot says "drifts toward … until the whole town agrees"; kernel written as u = ∫Φ(x−y,t)g(y)dy plus Φ | — |
| wave-equation | 🔧 fixed | "Silence the second mode" could be cheated by pressing **Mode 1**/**Mode 3**, or by plucking at height 0 (b₂ = 0 with no pluck); every label about 6–7 px on phones (mode numbers, travel labels, hint); Choice buttons about 30 px tall; See said "Switch to Two travelling waves" when it is already on | b₂ task only counts a real pluck (shape "pluck", height ≥ 0.1); labels are 12 px HTML; Choice buttons ≥ 44 px; prose fixed | — |
| laplace-equation | 🔧 fixed | Prose said "press **Relax**" (buttons are ▶ Play / Relax ×1); "hover" only (no touch); Rigorous said Re(z²) "is the saddle above" (the wire uses cosine blends, so it is only close) | Prose names the real buttons, adds "or tap", and says "close to the saddle" | — |
| separation-of-variables | 🔧 fixed | "Rebuild the box by hand: set b₁ = 4/π" was solved by **Fit a box**; "Flip the string — set the time" could be done by dragging b₁ to −1 at t = 0; axis and clock labels about 6 px on phones | New `fit={false}` prop hides the Fit buttons; flip task now checks the time t (π ± 0.2); labels are 12 px HTML | — |
| fourier-series | 🔧 fixed | Wave axis labels and spectrum caption about 7 px on phones | Labels keep ≥ 12 px on screen (measured with a new `useSvgUnits` hook); caption is HTML | — |
| fourier-transform | 🔧 fixed | "Find the hidden note" showed a **Tone 1 = 2.5/s** slider, which gives the answer away; signal-strip labels about 7 px on phones | New `toneSliders={false}` prop on the task; strip labels ≥ 12 px | — |
| laplace-transform | 🔧 fixed | Response-strip labels about 7 px on phones | Labels ≥ 12 px | — |

## Notes
- **Shared-visual changes.** All are backward-compatible: same props, same default behaviour.
  - `components/visuals/shared.tsx` `useRaf`: dt is clamped to ≥ 0. This is the root-cause fix for the harmonic-oscillator crash. Any visual that indexes a precomputed run by accumulated time was exposed to it (also `PredatorPrey`, `SIRSim`, …).
  - `fourier/kit.tsx`:
    - `Choice` buttons are now `min-h-11` (44 px), matching the central Button fix. Also used by algebra2/quantum visuals.
    - New helper `useSvgUnits`.
  - `VectorField`:
    - axis hints are now HTML text (12 px)
    - "1 trajectory" singular
    - also used by many L6/L8 lessons; the visual change is only the label rendering
  - New opt-out props, all on by default:
    - `EquilibriumBowls presets` (L7 only)
    - `ModeSum fit`
    - `WindingMachine toneSliders`
  - `VibratingString`: the `b2` task value only counts a real pluck.
  - `SpringPendulum`: clamps the time index at 0. It is also used by L9 lagrangian-hamiltonian.
  - `EulerMethodSteps`: end label placement. It is also used by L7 numerical-methods.
  - Label sizes in `HeatGrid`, `ModeSum`, `Epicycles`, `WindingMachine` and `LaplaceSpirals`.
- **Pattern for other reviewers:** `VectorField` with `seedOnClick` turns on the div/curl probe by default. Slope-field and phase-portrait lessons elsewhere probably want `probeShow="none"` too.
- **No shared-file requests.**
- **Kid readability:** Hook and Play are at FK grade 2.6–5.3 for all 14 lessons. Each Play has a "try this" line.
- **Left as is (minor):**
  - The `seeds ≥ N` tasks ("drop 3 trajectories… do any cross?") count taps rather than checking the observation.
  - The resonance task can also be met by lowering ω₀ to the push frequency. That is still resonance.
