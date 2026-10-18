# MathMotion quality audit — plan

_Started 2026-10-18, after 1.0.0. Goal: prove every lesson and feature really works (no dummy
code, no dead controls, correct answers), and that the kid-facing parts read at a kid's level._

## What the existing gate already proves
- Every lesson renders all six steps, has a visual and ≥3 exercises/tasks, no KaTeX errors,
  no console errors on load, axe-clean at 375 px and desktop (`tests/e2e/lessons.spec.ts`).
- Math modules are unit-tested (634 tests); MDX frontmatter matches the curriculum.

## What it does NOT prove (the gaps this audit closes)
1. **Controls work** — a button or slider could do nothing and still pass.
2. **Answer keys are right** — an `<Exercise answer>` could be wrong or unreachable by typing it.
3. **Tasks are achievable** — a visual `task` target could sit outside the control's range.
4. **Kid readability** — Hook/Play are meant for a 12-year-old (L0 for age 4+); never measured.
5. **Content accuracy** — prose, numbers and claims were checked by the authoring agents only.
6. **App features end to end** — map, search, paths, playground tools, symbols, history, XP/progress,
   theme/motion toggles, offline, gallery, Explain This were spot-checked, not swept.

## Phases

### Phase 1 — automated sweep (objective, repeatable; scripts kept in `scripts/audit/`)
- `interact.mjs`: every lesson in a real browser — scroll, press every button and move every slider
  in each visual; flag controls that change nothing, and any runtime/console error.
- Answer keys: type each `<Exercise>`'s own answer into the page → must say "Correct!".
- `readability.mjs`: Flesch–Kincaid grade of each lesson's Hook + Play prose (target ≤ 7; L0 ≤ 3).
- `links.mjs`: every internal link in the static export resolves.
- Output: `docs/audit/automated.md` (per-lesson table) — the input for Phase 2.

### Phase 2 — per-level deep review (agents in parallel, one worktree per group)
Each reviewer, for every lesson in its group: reads the MDX + visual source; uses the page in a
browser at 1280 and 375 px; works every control and every task to completion; solves every
exercise by hand and checks the key; checks the math/claims; checks Hook/Play for a 12-year-old
(L0: a 6-year-old); looks for fake/hard-coded behaviour. It **fixes** what it finds and writes
`docs/audit/<group>.md` (one row per lesson: verdict, issues found, fixes made, open items).

### Phase 3 — app-wide features
Map (galaxy + list, path-to, level filter), search (⌘K), paths, playground (all 9 tools),
symbols, history, gallery, Explain This, XP/progress/complete button persistence, theme & motion
toggles, keyboard-only use, offline + "save all lessons", 404, mobile nav. Fix + `docs/audit/app.md`.

### Phase 4 — merge, gate, deploy, summary
Full gate (unit, content, lint, build, Playwright+axe) → push (auto-deploys to Cloudflare) →
`docs/audit/SUMMARY.md` with findings, fixes and remaining known limits; ROADMAP updated.
