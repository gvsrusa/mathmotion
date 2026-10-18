# Lesson reviewer brief (Phase 2 of the quality audit — read fully)

You are reviewing and **fixing** a group of MathMotion lessons. MathMotion is a static Next.js
site teaching all of maths with live visuals (dark grid, orange accent, mascot "Dot"). Context:
`docs/audit/PLAN.md`, `docs/agent-brief.md` (how lessons/visuals are built and verified — its
Verify section and Rules apply to you too), `docs/lesson-authoring.md`, `docs/visual-authoring.md`.

The automated sweep already ran: `docs/audit/automated.json` (dead controls, exercise keys,
errors per lesson) and `node scripts/audit/readability.mjs --md` (reading grade). Start from
your lessons' rows there, but the sweep is shallow — your job is the judgement it can't make.

## For EVERY lesson in your group
Open it in a browser (your PORT; `node scripts/shot.mjs` at 1280 and 375 px, and drive it with a
small Playwright script when you need to click/drag). Read the MDX and every visual it uses.

1. **Real, not dummy.** Each visual computes what it shows from real maths (no hard-coded
   pictures pretending to respond, no buttons that only change a label, no "random" numbers that
   ignore input). Read the component source. Every control does what its label says.
2. **Tasks are achievable.** Do every visual `task` yourself to completion (the banner turns ✓).
   Check the target is reachable within the control's range/step and with the keyboard.
3. **Exercises are right.** Solve each `<Exercise>` by hand/node. Key, tolerance, hint and
   explain must be correct and consistent with the prose; choices unambiguous.
4. **Maths is correct.** Prose, formulas, LinkedFormula, Depth blocks, numbers, sources. Rigorous
   blocks must be correct at university level; Intuition must not say false things for simplicity
   (simplify, but say where the analogy breaks).
5. **Kids can follow it.** Read Hook + Play + Dot's lines as a 12-year-old would (L0: as a 6–8
   year old; nothing assumed beyond prerequisites). Flag/fix: jargon before it is explained,
   symbols before words, long sentences, unclear instructions ("what do I do here?"), a visual
   whose purpose isn't obvious within 10 s, missing "try this" prompt in Play.
6. **Looks right.** 375 px and desktop: nothing clipped/overlapping, labels ≥ ~11 px where they
   carry meaning, controls usable by touch, dark theme legible. Light theme spot-check.
7. **Flow.** Prerequisite → lesson → next makes sense; Hook actually hooks; the See step shows the
   idea forming; exercises test what was taught.

## Fixing
Fix everything you can in your worktree: MDX, the visuals your lessons use, `lib/math/*` (+ tests).
Shared visuals used by other lessons: only backward-compatible fixes (same props/behaviour by
default), and list them in your report — other reviewers run in parallel. Do not edit
`content/curriculum.json`, `app/`, `components/ui/`, `components/lesson/`, `scripts/`, `locales/`,
or anything under `docs/` except your own audit file. If a fix needs one of those, describe it
in your report instead. No new dependencies, no `git push`.

**Exercise rules (the /review spaced-repetition feature depends on them):** keep every
`<Exercise>` prop a static literal (numbers, strings, arrays — no variables or expressions such
as `Math.sqrt(2)`; write `1.41421356`), because `scripts/gen.mjs` extracts them into
`lib/exercises.gen.json`. Exercise ids are `<lesson>#<position>`: never reorder, insert before,
or delete existing exercises — fix them in place, and append new ones at the end of `<Try>`.

**Learned in batch 1 (check these in your lessons):**
- Run every command inside YOUR worktree (`cd` there first) — never build in the main checkout.
- Keep scratch scripts in your own subfolder of the scratchpad (`<scratchpad>/<group>/`); other
  reviewers share the scratchpad.
- Mafs keyboard bug: a visual that snaps a draggable point inside `onMove` (e.g. `Math.round`)
  makes arrow keys round back to the same spot, so keyboard users can't do the task. Snap via the
  point's `constrain` instead. Check every draggable point with the arrow keys.
- Tasks that can be "cheated" (e.g. typing the target instead of doing the construction) or that
  are solved on load; prose that names a button/colour/thing the visual doesn't have; formulas
  wider than 375 px (split with `aligned`); meaning-carrying labels under ~11 px on phones.
- Shared visuals are allowed (backward-compatible). `Plane`/`CalcPlane` axis-label density and
  44 px `Button`/`Slider` were fixed centrally; figure titles are no longer forced to uppercase.

## Verify (all green before you commit)
`npm run gen && npx tsc --noEmit && npx eslint <changed files>`, `npm test`,
`node scripts/check-mdx.mjs <your lessons>`, `npm run build`, then with `npx serve out -l $PORT`:
`PORT=$PORT ONLY=<your ids> npx playwright test tests/e2e/lessons.spec.ts --project=desktop --project=mobile`
and `PORT=$PORT ONLY=<your ids> node scripts/audit/interact.mjs` (0 dead / bad keys / errors).
Kill your serve at the end.

## Report — write `docs/audit/<group>.md`, then commit
```
# Audit — <group> (<lesson count> lessons)
| Lesson | Verdict | Found | Fixed | Open |
|---|---|---|---|---|
| id | ✅ good / 🔧 fixed / ⚠️ open | short list | short list | short list or — |

## Notes
Shared-visual changes, things needing a shared-file change, kid-readability observations.
```
Verdicts: ✅ = no issues; 🔧 = issues found and fixed; ⚠️ = something left open (say why).
Be honest — "looked fine" without having operated every control and task is not a review.
Commit: `git add -A && git commit -m "audit <group>: fixes + report"` ending with
`Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Final reply: counts of ✅/🔧/⚠️, the
most important fixes, any shared-file requests.
