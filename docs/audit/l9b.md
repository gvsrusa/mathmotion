# Audit — l9b (16 lessons)

Method: read every MDX file and every visual it uses (plus `lib/math/fields.ts`, `strings.ts`, `frontiers.ts`).
Checked key numbers in node/vitest: Jones of the trefoil = t + t³ − t⁴; the figure-eight polynomial; the
Langlands point counts and η-product coefficients for every prime ≤ 47 (all match; a₁₉ = a₂₉ = 0);
Migdal–Kadanoff fixed point 0.3047. Solved every `<Exercise>` by hand (all keys correct). Drove all 31 visual
tasks with a Playwright script (keyboard for sliders, clicks for buttons): every one is reachable and none
is already solved on load. Took screenshots of each figure at 375 px and checked for labels under 11 px.
Ran the new `interact.mjs` (21f60ea): 0 dead controls, 0 bad keys, 0 errors.
Special focus: stating each claim with the right certainty (proved maths vs. conjecture vs. unconfirmed physics).

| Lesson | Verdict | Found | Fixed | Open |
|---|---|---|---|---|
| fields-fock-space | 🔧 fixed | +/− buttons 28 px; ω labels 10 px on phones; "ħω₀" unit never defined; vacuum label small | 44 px buttons, 11 px labels, unit shown as "ħ (k = m = 1)", bigger vacuum label | — |
| path-integrals-feynman | 🔧 fixed | Hook said arrows are "on the right" (the panels stack on phones); "least action" where the rule is stationary action | wording for any layout; says stationary action (least action for the free particle) | — |
| renormalization | 🔧 fixed | Dot said "up (white)", which is wrong in the light theme; flow and level labels 10 px | names the two colours instead of white/dark; 12 px / 11 px labels | — |
| noether-theorem | ✅ good | all three symmetries, both tasks, derivation and the U(1) current check out | — | — |
| gauge-fiber-bundles | 🔧 fixed | "∮A is the magnetic flux" (it is qΦ_B/ħ); realWorld called U(1)×SU(2) "electromagnetism and the weak force"; "base circle" label 8.7 px | ∮A = qΦ_B/ħ; says electroweak (U(1) is hypercharge); label 14 | — |
| extra-dimensions | 🔧 fixed | **Overclaim**: "any extra circle is smaller than 10⁻¹⁹ m" (ignores dimensions only gravity feels); Kaluza–Klein stated as fact ("explains charge"); string theory and Calabi–Yau stated without "if"; "holonomy lies in SU(3)" gives one spinor; size/shape order swapped; "ladder on the left" | adds the gravity-only case (tabletop limit of a few hundredths of a mm) and says there is no evidence yet; "would explain", plus why simple KK fails; "*if* it describes our world… still unconfirmed"; holonomy exactly SU(3); h¹¹ = size, h²¹ = shape; layout-neutral wording; hose label fits 375 px | — |
| dualities-susy | 🔧 fixed | **Wrong fact**: "predicted 609,250 conics" (Katz knew that count in 1986); T-duality called "exact" with no caveat; SUSY sentence read as if the electron were the photon's partner; HMS given with no status; Dot's "listen… on the right"; spectrum labels 9 px and overlapping | reproduced conics, predicted cubics (and the Ellingsrud–Strømme bug story); "all orders in perturbation theory, believed exact"; photino/selectron; HMS proved in some cases (Seidel, Sheridan), open in general; 12 px labels moved clear of the lines | — |
| noncommutative-geometry | 🔧 fixed | matrix labels "B·A"/"A·B" sat under blue/green, clashing with the formula's AB/BA colours; trace on projections said to "fill ℤ+θℤ" (it is (ℤ+θℤ)∩[0,1]); Chamseddine–Connes read as if it were new tested physics; ring labels 8 px | labels "A then B" / "B then A"; correct range; says it is a classical reformulation, not a tested theory; 14–15 px | — |
| tqft-quantum-groups | 🔧 fixed | "build every surface — a ball"; Reshetikhin–Turaev called "the rigorous form" of Witten's path integral; realWorld said topological quantum computers exist and that quantum groups were "born from" TQFT; piece buttons 36 px | "skin of a ball"; a rigorous construction of the theory Witten derived (the path integral itself is not rigorous); "proposed… none built at scale", quantum groups came from solvable models; 44 px | — |
| anyons-jones | 🔧 fixed | **Overclaim**: "companies are building qubits from anyons"; credited AJL with BQP-completeness; toric code called "the" QEC code; open Jones-unknot question not mentioned; swap buttons 36 px | "trying to… none convincingly shown"; AJL = efficient algorithm, BQP-complete for plat closures with k ≥ 5; "a code… one of the simplest"; adds the open question; 44 px | — |
| langlands | 🔧 fixed | Hook said "on the left / on the right" (the panels stack on phones); axis labels 10 px | names Continent 1 / 2; 13 px. All maths checked (11a3, a₁₁ = 1, 5-torsion) | — |
| homotopy-type-theory | 🔧 fixed | Play said "switch the hole on" but it was already on; "points are things (or proofs)" is muddled; univalence not marked as an axiom; ∞-topos claim vague; labels 7–9 px | reworded; axiom in book HoTT, a theorem in cubical; Shulman 2019 and the open conjecture named; 14–23 px labels | — |
| condensed-perfectoid | 🔧 fixed | "mod pᵏ" labels 7 px; garbled sentence "The new numbers of all infinite paths"; analogy "no gaps" contradicts the dust picture | tree moved right so the labels can be 23 px (≈11 px on a phone); both sentences rewritten | — |
| millennium-problems | 🔧 fixed | BSD "proved for analytic rank 0 and 1" (only the rank part is); Navier–Stokes kid text said "from a perfectly calm start" (calm water stays calm); "P = NP would break encryption overnight"; BSD presented as a plain observation | rank part proved, leading-term formula only in special cases; "perfectly smooth flow"; "practical algorithm… could"; "noticed… tend to… conjectured" | — |
| proof-assistants-ai | 🔧 fixed | **Factual error**: said the kernel *rejects* `sorry`. In real Lean it compiles with a warning and depends on the axiom `sorryAx`. Exercise #5 and the visual said "rejected"; the AI paragraph left out the statement-checking caveat and was out of date (2024 only); tactic buttons 30 px | "Lean flags it: rests on sorryAx, does not count as proved" (prose, visual, exercise #5 text fixed in place, answer index unchanged); 2025 gold-medal results and the caveat that the *statement* must still be checked; 44 px | — |
| philosophy-of-math | 🔧 fixed | the Gödel statement had no "effectively axiomatised" condition; "constructive logic is the logic of proof assistants" (Lean is classical); a compass label ran off the right edge; small marks | adds "with rules a computer could check"; "native logic of type theory…"; Structuralism label moved left; bigger marks | — |

Totals: ✅ 1 · 🔧 15 · ⚠️ 0.

## Notes
- **Shared visuals:** none of the visuals I edited are shared with lessons outside this group. The changes were all
  sizes and wording (SpringMattress, LatticeZoom, TwistedRibbon, GardenHose, TDuality, NoncommutingGrid,
  CobordismPants, BraidAnyons, LanglandsBridge, PathsBetweenProofs, PadicTree, MillenniumDoors, ProofStepper,
  PhilosophyCompass). LanglandsBridge is also used by millennium-problems (same group). Props and behaviour are unchanged.
- **Shared-file request:** the `Choice` pickers in `numbertheory2/svgkit.tsx` (no min height, about 30 px) and
  `algebra2/kit.tsx` (`min-h-9`, 36 px) are below the 44 px touch target. Several of my visuals use them. I left
  them alone to avoid merge clashes; one central `min-h-11` change would fix every lesson that uses them.
- `scripts/audit/interact.mjs` taken from main (21f60ea). Its `docs/audit/automated.partial.json` output is not committed.
- **Kid readability:** every Hook and Play scores grade 2.4–6.4. The kid lines in the Millennium cards were checked
  one by one.
