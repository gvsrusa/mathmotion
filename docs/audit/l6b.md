# Audit — l6b (15 lessons)

How I checked: read every MDX file, every visual it uses, `lib/math/probability.ts`, `lib/math/stochastic.ts` and `lib/math/computation.ts`. Solved every exercise by hand and checked the numbers in node, including:
- binomial tails
- Bayes odds
- Monty Fall
- the TM step counts: unary add 8, bb2 6 steps / 4 ones, bb3 14 steps / 6 ones, 111 → 1000
- the Gödel numbers 93312 and 243000000
- bubble sort's 45 comparisons and the binary-search bound of 20

Drove all 31 visual tasks to ✓ in a real browser with a Playwright script. It uses only keyboard, sliders and buttons, and checks that each task is not solved on load and that the known cheats no longer pass. Measured labels at 375 px and looked at figure screenshots.

**Do the simulations converge to the theory?** All of them are seeded Monte-Carlo runs (`useSim` with Mulberry32), and every count came out where theory says:

| Simulation | Run | Simulated | Theory |
|---|---|---|---|
| Two-dice sum, average | 1k rolls | 7.09 | 7 |
| Monty Hall, stick / switch | 10k games | 33.6% / 66.7% | ⅓ / ⅔ |
| Monty Hall, 10 doors (unit test) | 40k games | within 1% | 0.1 / 0.9 |
| Galton board, mean bin | 1k balls | 5.01 | np = 5 |
| CLT, sd of means (exponential, n = 10) | — | 0.633 | σ/√n = 0.632 |
| CLT, sd of means (die, n = 4) | — | 0.852 | 0.854 |
| 90% confidence intervals, coverage | 1000 nets | 90.6% | 90% |
| 1D random walk, rms | n = 400 | 19.95 | √400 = 20 |
| Gambler's ruin, win share | 300 games | 27.3% | 30% (within one sd, ±2.6%) |
| Gambler's ruin, game length | 300 games | 21.7 | 21 |
| Markov chain, TV gap to π | 1000 hops | 0.012 | 0 |

| Lesson | Verdict | Found | Fixed | Open |
|---|---|---|---|---|
| probability-basics | 🔧 fixed | The "shade at-least-one-6" task could be solved by pressing the **a 6 shows** preset, or by shading *any* 11 squares. Dot said "press +1000, freq creeps up to P", but the event starts empty (P = 0). Grid labels were about 9 px on phones | The task now checks the exact set of squares (`match="any6"`) and the presets are hidden for it. Dot tells kids to shade squares first, and the bar creeps *toward* P. Labels made larger | — |
| conditional-bayes | 🔧 fixed | Maths, exercises and both tasks were right (the prior for a 50% posterior is 0.091 and is reachable with the slider step). Labels in the area square were about 10 px | Labels made larger | — |
| monty-hall | 🔧 fixed | The simulation never modelled the host: it just returned `pick ≠ car`, which assumes the answer. The first game's car was placed by `(seed·7) mod n`. Labels were small, and "goat" was about 7 px with 10 doors | `montyHallGame` now simulates the host, who knows where the car is and leaves one other door closed (picked at random when you hold the car); switching takes that door. Added a 10-door unit test. The first car comes from a seeded RNG. Labels made larger | — |
| distributions | 🔧 fixed | Hook said the pile is "the same smooth hill every time". Bin labels were about 9 px | Now says "nearly the same". Labels made larger | — |
| clt | 🔧 fixed | Hook said averages of 5 exponential waits are "nearly a symmetric bell" (their skewness is 0.89). Dot said every population is a bell "by n = 10". The yellow bracket was called "the width of the bell". With the **die** population, means sit on a 1/n grid but were binned into 0.1-wide bins, so the bars looked like a comb sitting well above the normal curve | Hook now says "much closer to a bell". Dot now says n = 30. The bracket is described as one SE either side of μ. Die means now get one bar per possible value, and the curve is scaled to match. Labels made larger | — |
| sampling-ci | 🔧 fixed | The LinkedFormula wrote "x̄ ± z*σ/√n ∋ μ", as if every interval contains μ. The width task could be passed by switching to the 80% nets | The formula is just the interval; the prose says it catches μ in a share C of samples. The width task now only counts at the starting 95% level. Labels made larger | — |
| hypothesis-tests | 🔧 fixed | Hook said 60 of 100 heads is extreme "under 5% of the time". The exact two-sided binomial p is 0.057; 0.0455 is only the normal approximation | Hook now says "about 5%". The Student block adds the exact value and calls 60 heads a borderline case. Labels made larger | — |
| regression | 🔧 fixed | The "springs" were a generic damped animation toward the precomputed fit, so the springs pulled nothing. Both r-tasks could be cheated: **trend** preset, or **− point** (which deletes the outlier) | The stick is now pulled by real spring forces: force Σkeᵢ and torque Σkeᵢ(xᵢ−5), with friction. It comes to rest where the normal equations hold. New `presets={false}` hides the presets and ± point on both tasks. Tick labels made larger | — |
| markov-chains | 🔧 fixed | Maths and exercises right. The 0.75 target is reachable (a = 0.1, b = 0.3). Legend about 9.5 px | Legend shortened and made larger; state and bar labels made larger | — |
| random-walks | 🔧 fixed | Maths right (Pólya 0.34, ruin formulas, duration 21). Axis labels about 9.5 px | Labels made larger | — |
| algorithms-complexity | 🔧 fixed | Two display formulas ran off the edge at 375 px. Chart tick labels were about 7.5–8 px | Both formulas split over two lines. Tick, legend and lane labels made larger; BigOChart's left margin widened | — |
| boolean-algebra | 🔧 fixed | The analogy claimed "a real switch can't produce NOT" (a normally-closed switch can). Gate names were about 6 px on phones. The De Morgan formula ran off the edge | The analogy now says the real difference: gates are driven by other gates' outputs, which needs relays or transistors. Gate, input and output labels made larger. Formula split over two lines | — |
| automata | 🔧 fixed | Maths and exercises right (1011 ends in r₂; the mod-5 DFA needs 5 states). "start" was 8.7 px and state names like "even" 9.5 px | Labels made larger | — |
| turing-machines | 🔧 fixed | Hook said the machine turns "the trailing 1" into 0, but 1011 has two trailing 1s. The formula said d ∈ {L, R}, but the machines also use S. The formula ran off the edge. The palindrome task was passed by typing "a" or an empty tape | Hook corrected. Formula now reads d ∈ {L, R, S}, with a note that S is a shortcut, and is split over two lines. New `minInput={4}` prop means only tapes of 4+ symbols count. Labels made larger | — |
| godel-incompleteness | 🔧 fixed | The "build 0 = 0" task was solved by the **0 = 0** example button. The code numbers on the symbol keys were 10 px | New `examples={false}` prop hides the example buttons for that task. Codes made 12 px | — |

## Notes
- **Shared visuals**: every one I changed is used only by these lessons (checked with grep), so other groups are not affected.
  - New props, all backward-compatible (off by default):
    - `DiceGrid`: `presets`, `match`, and task `on: "match"`
    - `RegressionSprings`: `presets`
    - `TuringMachineSim`: `minInput`
    - `GodelSentence`: `examples`
  - Behaviour changes:
    - `ConfidenceNets`: the width task only counts at the starting confidence level
    - `RegressionSprings`: the line now really is pulled by its springs; it rests at the same least-squares line as before
    - `CLTSim`: die means get one bar per possible value
    - `lib/math/probability.ts`: `montyHallGame` simulates the host (same win probabilities)
  - Labels made larger in all 17 visuals: everything in the Fixed column above, plus `ProbabilitySim`. Most are now 10.3–11 px at 375 px, against 6.4–10 px before.
- `scripts/audit/interact.mjs` was taken from main (21f60ea), as the coordinator asked.
- **Kids' reading**: Hook and Play text sit between FK grade 1 and 6. The computation lessons (TM, Gödel) lean on words like "state" and "provable" that Dot doesn't explain, but the visuals carry the idea. I left them as they are.
- **Nothing needs a change outside these files.**
