# Phase 1 — automated sweep results (2026-10-18)

**Final re-sweep after all fixes (Phase 4):** 215 lessons, 6690 controls incl. arrow keys on every
draggable point — 0 dead, 698/698 keys accepted, 0 wrong answers accepted, 0 errors, 0 pre-solved
tasks. Playwright + axe 529/529; app sweep 28/28; 0 broken links. The tables below are the
*before* state.

Scripts: `scripts/audit/interact.mjs`, `readability.mjs`, `links.mjs` (re-runnable; see headers).
Raw data: `docs/audit/automated.json`.

## Totals
| Check | Result |
|---|---|
| Lessons swept (desktop, Rigorous depth, all lazy visuals mounted) | 215 |
| Visual figures / controls operated | 1287 / 6723 |
| Controls that changed nothing (after a second try) | 9, in 4 lessons |
| Exercises: correct key accepted | 695 / 695 |
| Exercises accepting a deliberately wrong answer | 0 |
| Runtime errors | 1 lesson (harmonic-oscillator) |
| Tasks already solved on page load | 1 (integration-techniques) |
| Internal links in the static export | 225 pages, 0 broken |
| Hook+Play reading grade (Flesch–Kincaid) | every lesson ≤ 7; medians L0 2.3 … L8 4.2 |

165 of 1287 figures animate on their own; for those the dead-control check is blind (it can miss a
dead control, never invent one) — Phase 2 reviewers operate those by hand.

## Flags (handed to the Phase 2 reviewers)
| Lesson | Flag | Likely cause (to confirm) |
|---|---|---|
| L7/odes/harmonic-oscillator | pageerror "undefined is not iterable"; a control click then hung | real bug |
| L4/integrals/integration-techniques | a task is ✓ before the learner does anything | start value = target |
| L8/abstract-algebra/finite-fields | "GF(8)", "GF(9)" buttons change nothing in figs 5–6 | already-selected option, or locked visual |
| L8/category-theory/categories | "d", "idD" buttons change nothing in fig 3 | same |
| L8/complex-analysis/holomorphic-maps | "w-view ×1" changes nothing | zoom already ×1 |
| L6/combinatorics/permutations-combinations | "slot 2: empty" changes nothing | empty slot click is a no-op by design? |

Readability caveat: the formula measures sentence and word length, not jargon; a short sentence
full of undefined terms scores well. Kid-readability is judged by hand in Phase 2.
