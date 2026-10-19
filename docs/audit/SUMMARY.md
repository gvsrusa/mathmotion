# MathMotion quality audit — summary (2026-10-18)

Question asked: *Is everything working? Any dummy code? Can kids understand it?*
Plan: [`PLAN.md`](PLAN.md). Per-group detail: `l0.md` … `l9b.md`. App: [`app.md`](app.md).
Automated baseline: [`automated.md`](automated.md).

## Short answers
- **Working:** every lesson and app feature was operated in a real browser. Before the audit
  there were real faults (a visual crash that blanked a lesson, a hydration error on /progress,
  keyboard-impossible tasks, dead controls); all found ones are fixed and re-verified.
- **Dummy code:** there were no TODO/placeholder stubs, but a few visuals *pretended*:
  the Monty Hall sim returned the known answer instead of modelling the host; the regression
  "springs" eased toward a precomputed fit; "Find N(ε)" only announced text; Lean's kernel was
  said to reject `sorry`. All now do the real thing. Every one of the 698 exercise answer keys
  was checked and was correct.
- **Kids:** L0–L2 Hook/Play text and Dot's lines were rewritten where needed for ages 6–12,
  controls are 44 px, labels ≥ ~11 px on phones. Reading grade of Hook+Play is ≤ 7 in every
  lesson (L0 median 2.3). Higher levels give kids the Hook and the visual; Student/Rigorous
  depth is aimed at teenagers and university students by design.

## Lessons (Phase 2: 16 reviewers, every control/task operated, every exercise solved)
| Group | Lessons | ✅ good | 🔧 fixed | ⚠️ open |
|---|---|---|---|---|
| L0 | 15 | 2 | 13 | 0 |
| L1 + L2a | 14 | 0 | 14 | 0 |
| L2b | 10 | 1 | 9 | 0 |
| L3a | 10 | 1 | 9 | 0 |
| L3b | 10 | 0 | 10 | 0 |
| L4a | 10 | 2 | 8 | 0 |
| L4b | 10 | 3 | 7 | 0 |
| L5 | 14 | 1 | 13 | 0 |
| L6a | 16 | 0 | 16 | 0 |
| L6b | 15 | 0 | 15 | 0 |
| L7a | 14 | 0 | 14 | 0 |
| L7b | 11 | 0 | 11 | 0 |
| L8a | 17 | 5 | 12 | 0 |
| L8b | 16 | 1 | 15 | 0 |
| L9a | 17 | 0 | 17 | 0 |
| L9b | 16 | 1 | 15 | 0 |
| **Total** | **215** | **17** | **198** | **0** |

### What kinds of problems were found
| Kind | Examples |
|---|---|
| Fake / misleading behaviour | Monty Hall host not simulated; regression springs fake; buttons that only changed a label; "erase map lines" with no erase control |
| Maths / science errors | 1/x range computed from the screen only; GR light-bending halves backwards; Mandelbrot "dust" preset inside the set; ½+¼+… "settles on 2"; Lie rotation axis; solid ball χ = 2; Leibniz 1675 claim |
| Overclaims | string theory/Calabi–Yau stated as fact; "companies are building anyon qubits"; BSD "proved" for rank ≤ 1; "no classical computer can find the period" |
| Tasks that could be cheated or were pre-solved | ~25 (typing the target, preset buttons, deleting instead of adding, start value = target) |
| Keyboard-impossible tasks | Mafs points snapped in `onMove` → arrow keys rounded back (SlopeExplorer, CompleteSquare, ComplexPlane, DistanceMidpoint, LineIntersection, InequalityRegion, TransformPlayground, TriangleLab) |
| Prose ≠ visual | buttons/colours/frogs named that weren't there; "left/right" when panels stack on phones |
| Phone legibility | many labels 5–9 px; ~40 formulas wider than 375 px; small touch targets |
| Crashes | SpringPendulum negative first frame → whole lesson unmounted (root-caused in `useRaf`) |

## Central fixes (help every lesson)
- Per-visual error boundary: one failing visual shows "hit a snag — Try again", never a blank page.
- `useRaf` clamps frame steps (fixes the crash class above for every animated visual).
- Axis-label density on all Mafs planes; no forced-uppercase titles/labels (α→A, ψ→Ψ); 44 px
  shared buttons/sliders/pickers; search Escape; /progress hydration; service worker keeps
  Web Workers (fractal/heat) working on repeat visits.
- Tooling kept for the future: `scripts/audit/interact.mjs` (presses every control incl. arrow
  keys on draggable points, checks answer keys both ways), `app.mjs` (28 feature checks),
  `readability.mjs`, `links.mjs`, and a `check-mdx` rule for single backslashes in JS strings.

## Known limits left (minor, documented in group reports)
- Galaxy map is pointer-only (list view is the keyboard path) — by design.
- 8 three.js visuals redraw every frame (`frameloop="demand"` would need per-visual invalidation);
  performance only.
- `dynamics/kit` Plot y-axis title can touch the top tick label at 375 px; Gödel table
  superscripts 10.5 px; mean-median-mode blocks fiddly to drag by touch (keys work); a couple of
  tasks have a second, harmless way to reach the target.
- Lesson prose is English only.
